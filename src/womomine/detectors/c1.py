"""C1 detector: passing an oncoming vehicle in a narrow road section.

``narrow_sections`` measures the road width along the subject's route and
returns the left/right boundaries.  This detector decides which oncoming
vehicles (heading difference at least 150 degrees) travel through, or are
about to travel through, the same narrow corridor:

* the pair has less than ``margin_m=1.5`` metres left after subtracting the two
  car widths from the measured width (spec 4 C1);
* the opponent's route enters the corridor between the two boundaries (a car
  beyond a median or barrier does not);
* the meeting region is the part of the narrow section occupied by both routes;
* sections inside intersections are excluded.

A pair that fails only the 1.5 m width line within ``near_miss_slack_m`` of it
is kept as a condition near-miss with the measured margin.  Evidence is judged
only by ``encounter.assess`` with ``DEFAULT_CONFIG``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon

from womomine import agent_facts, detector_support, geometry, narrow_sections
from womomine.context import ScenarioContext
from womomine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    condition_near_miss,
    evidence_near_misses,
)
from womomine.events import Event, EventType, IntentSource, NearMiss
from womomine.evidence import DEFAULT_CONFIG, EvidenceConfig
from womomine.narrow_sections import NarrowSection, WidthProfile
from womomine.types import AgentType

N_STEPS = 91
DT = 0.1


@dataclass(frozen=True)
class C1Config:
    """Thresholds for C1 with units and rationale.

    ``opposite_min_deg=150.0`` is the spec's opposite direction (same band as
    A1).  ``margin_m=1.5`` is spec 4 C1: road width minus both car widths must
    be less than 1.5 m for two cars not to pass comfortably side by side.
    ``near_miss_slack_m=0.5`` records pairs just above the line (half a metre
    is within road-width/parking measurement ambiguity) as near-misses with
    their measured margin.  ``screen_bbox_margin_m=80.0`` is a cheap spatial
    pre-screen before route extension and width measurement; it does not
    decide an event.
    """

    opposite_min_deg: float = 150.0
    margin_m: float = 1.5
    near_miss_slack_m: float = 0.5
    screen_sample_step_m: float = 4.0
    screen_bbox_margin_m: float = 80.0
    screen_corridor_m: float = 10.0
    evidence: EvidenceConfig = DEFAULT_CONFIG


CONFIG = C1Config()


@dataclass(frozen=True)
class _Candidate:
    agent: int
    region: np.ndarray
    route: np.ndarray


def _heading_difference_deg(ctx: ScenarioContext, a: int, b: int) -> float:
    facts = agent_facts.agent_facts(ctx)
    ha = facts.heading[int(a)]
    hb = facts.heading[int(b)]
    if not (np.isfinite(ha) and np.isfinite(hb)):
        return 0.0
    return float(
        abs(np.degrees(float(geometry.wrap_angle(float(ha) - float(hb)))))
    )


def _oncoming_candidates(
    ctx: ScenarioContext, subject: int, config: C1Config
) -> list[int]:
    facts = agent_facts.agent_facts(ctx)
    agents = ctx.scenario.agents
    s_idx = int(subject)
    if not bool(facts.valid_xy[s_idx].any()):
        return []
    margin = float(config.screen_bbox_margin_m)
    minx = float(facts.minx[s_idx]) - margin
    maxx = float(facts.maxx[s_idx]) + margin
    miny = float(facts.miny[s_idx]) - margin
    maxy = float(facts.maxy[s_idx]) + margin
    types = np.asarray(agents.types, dtype=np.int64)
    n = len(agents.ids)
    mask = (
        (types == int(AgentType.VEHICLE))
        & (np.arange(n) != s_idx)
        & np.isfinite(facts.minx)
        & (facts.maxx >= minx)
        & (facts.minx <= maxx)
        & (facts.maxy >= miny)
        & (facts.miny <= maxy)
    )
    hs = facts.heading[s_idx]
    if not np.isfinite(hs):
        return []
    others = np.flatnonzero(mask)
    if others.size == 0:
        return []
    ho = facts.heading[others]
    diff = np.abs(
        np.degrees(
            np.arctan2(
                np.sin(float(hs) - ho), np.cos(float(hs) - ho)
            )
        )
    )
    keep = np.isfinite(ho) & (diff >= config.opposite_min_deg - 1e-9)
    return [int(v) for v in others[keep].tolist()]


def _intersection_lane_ids(ctx: ScenarioContext) -> frozenset[int]:
    """Lanes identified as intersection connectors without building LaneGraph."""

    def compute() -> frozenset[int]:
        lanes = ctx.scenario.map.lanes
        table = agent_facts.lane_table(ctx)
        angle: dict[int, float] = {}
        for lid, dx, dy in zip(
            table.ids.tolist(), table.dirx.tolist(), table.diry.tolist(), strict=True
        ):
            angle[int(lid)] = float(np.arctan2(dy, dx))
        marked: set[int] = set()
        threshold = np.deg2rad(30.0)
        for lid, lane in lanes.items():
            lid_i = int(lid)
            exits = [int(v) for v in lane.exit_lanes if int(v) in lanes]
            if len(exits) >= 2:
                angles = [angle[v] for v in exits if v in angle]
                for i in range(len(angles)):
                    hit = False
                    for j in range(i + 1, len(angles)):
                        diff = abs(
                            float(geometry.wrap_angle(angles[i] - angles[j]))
                        )
                        if diff >= threshold:
                            marked.update(v for v in exits if v != lid_i)
                            hit = True
                            break
                    if hit:
                        break
            entries = [int(v) for v in lane.entry_lanes if int(v) in lanes]
            if len(entries) >= 2:
                angles = [angle[v] for v in entries if v in angle]
                for i in range(len(angles)):
                    hit = False
                    for j in range(i + 1, len(angles)):
                        diff = abs(
                            float(geometry.wrap_angle(angles[i] - angles[j]))
                        )
                        if diff >= threshold:
                            marked.add(lid_i)
                            hit = True
                            break
                    if hit:
                        break
        return frozenset(marked)

    return ctx.memo(("detectors.c1.intersection_lanes.v3",), compute)


def _region_in_intersection(
    ctx: ScenarioContext, points: np.ndarray, config: C1Config
) -> bool:
    del config
    inter_ids = _intersection_lane_ids(ctx)
    if not inter_ids:
        return False
    ids = agent_facts.lane_table(ctx).ids
    if ids.size == 0:
        return False
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] == 0:
        return False
    probe = arr if arr.shape[0] <= 3 else arr[[0, len(arr) // 2, -1]]
    for p in probe:
        lid = int(
            agent_facts.nearest_lane_id(
                ctx, p, None, max_distance_m=8.0
            )
        )
        if lid in inter_ids:
            return True
    return False


def _section_polygon(section: NarrowSection) -> Polygon | None:
    if section.left_boundary.shape[0] < 2:
        return None
    coords = np.vstack([section.left_boundary, section.right_boundary[::-1]])
    if not np.isfinite(coords).all():
        return None
    poly = shapely.make_valid(Polygon(coords))
    largest = geometry.largest_polygon(poly)
    if largest is None or largest.area <= 1e-4:
        return None
    return largest


def _route_samples(route: np.ndarray, step_m: float = 0.5) -> np.ndarray:
    pts = geometry.route_points(route)
    if pts is None:
        return np.zeros((0, 2), dtype=np.float64)
    prep = geometry.prepare_polyline(
        pts, assume_finite=True, need_bounds=False, need_headings=False
    )
    total = float(prep.total)
    if not np.isfinite(total) or total <= 1e-9:
        return np.zeros((0, 2), dtype=np.float64)
    n = max(2, int(np.ceil(total / max(0.1, step_m))) + 1)
    ss = np.linspace(0.0, total, n)
    return geometry.prepared_sample_positions(prep, ss)


def _opponent_span_in_section(
    section: NarrowSection,
    section_poly: Polygon,
    opponent_route: np.ndarray,
) -> tuple[float, float] | None:
    samples = _route_samples(opponent_route)
    if samples.shape[0] == 0:
        return None
    inside = np.asarray(
        shapely.contains_xy(section_poly, samples[:, 0], samples[:, 1]),
        dtype=bool,
    )
    if not np.any(inside):
        return None
    inside_pts = samples[inside]
    if section.centerline.shape[0] < 2:
        return None
    s_vals, _dist = geometry.project_polyline_many(
        section.centerline, inside_pts
    )[:2]
    total = float(geometry.polyline_length(section.centerline))
    finite = np.isfinite(s_vals)
    if not np.any(finite):
        return None
    s_vals = np.clip(s_vals[finite], 0.0, total)
    s_lo = float(np.min(s_vals))
    s_hi = float(np.max(s_vals))
    if s_hi < s_lo - 1e-9:
        return None
    return s_lo, s_hi


def _sub_section(
    section: NarrowSection, s_lo: float, s_hi: float
) -> tuple[Polygon | None, np.ndarray, np.ndarray, float]:
    """Polygon, centerline samples and min width for part of a section."""
    local = section.s - float(section.s[0])
    lo = max(0.0, float(s_lo))
    hi = min(float(local[-1]), float(s_hi))
    if hi < lo - 1e-9:
        return None, np.zeros((0, 2)), np.zeros((0, 2)), float("nan")
    if hi - lo < 1e-6:
        hi = min(float(local[-1]), lo + 0.5)
    mask = (local >= lo - 1e-9) & (local <= hi + 1e-9)
    idx = np.flatnonzero(mask)
    if idx.size < 2:
        # Include the nearest neighbouring sample so the polygon has area.
        i = int(np.argmin(np.abs(local - 0.5 * (lo + hi))))
        i0 = max(0, i - 1)
        i1 = min(local.shape[0] - 1, i + 1)
        idx = np.arange(i0, i1 + 1, dtype=np.int64)
    s_vals = local[idx]
    left = section.left_boundary[idx].copy()
    right = section.right_boundary[idx].copy()
    if s_vals[0] > lo + 1e-9:
        x = np.interp(lo, local, section.left_boundary[:, 0])
        y = np.interp(lo, local, section.left_boundary[:, 1])
        left = np.vstack([np.array([[x, y]], dtype=np.float64), left])
        x = np.interp(lo, local, section.right_boundary[:, 0])
        y = np.interp(lo, local, section.right_boundary[:, 1])
        right = np.vstack([np.array([[x, y]], dtype=np.float64), right])
        s_vals = np.concatenate([[lo], s_vals])
    if s_vals[-1] < hi - 1e-9:
        x = np.interp(hi, local, section.left_boundary[:, 0])
        y = np.interp(hi, local, section.left_boundary[:, 1])
        left = np.vstack([left, np.array([[x, y]], dtype=np.float64)])
        x = np.interp(hi, local, section.right_boundary[:, 0])
        y = np.interp(hi, local, section.right_boundary[:, 1])
        right = np.vstack([right, np.array([[x, y]], dtype=np.float64)])
        s_vals = np.concatenate([s_vals, [hi]])
    coords = np.vstack([left, right[::-1]])
    poly = shapely.make_valid(Polygon(coords))
    largest = geometry.largest_polygon(poly)
    if largest is None or largest.area <= 1e-4:
        return None, np.zeros((0, 2)), np.zeros((0, 2)), float("nan")
    center = np.column_stack(
        [
            np.interp(s_vals, local, section.centerline[:, 0]),
            np.interp(s_vals, local, section.centerline[:, 1]),
        ]
    )
    w_vals = np.interp(s_vals, local, section.width_m)
    return largest, np.asarray(center, dtype=np.float64), s_vals, float(np.min(w_vals))


def _corridor_route(
    section: NarrowSection, section_poly: Polygon, route: np.ndarray
) -> np.ndarray:
    """Route with its part inside the section moved onto the corridor centre.

    Evidence checks that two body-width routes overlap.  On a narrow road the
    two cars can still have a small positive gap between their bodies; the
    conflict is that both occupy the same narrow corridor.  Inside the section
    both routes are therefore represented on the corridor centreline while the
    observed trajectories remain the actual motion used for passage timing.
    """
    samples = _route_samples(route, 0.5)
    if samples.shape[0] < 2 or section.centerline.shape[0] < 2:
        return np.asarray(route, dtype=np.float64)
    inside = np.asarray(
        shapely.contains_xy(section_poly, samples[:, 0], samples[:, 1]),
        dtype=bool,
    )
    if not np.any(inside):
        return np.asarray(route, dtype=np.float64)
    s_vals, _dist, _idx = geometry.project_polyline_many(
        section.centerline, samples[inside]
    )
    total = float(geometry.polyline_length(section.centerline))
    s_clamped = np.clip(s_vals, 0.0, total)
    snapped = geometry.polyline_sample_positions(section.centerline, s_clamped)
    # Keep vertices where the route bends between samples; dense sampling is
    # already at 0.5 m and produces a clean polyline.
    out = samples.copy()
    out[inside] = snapped
    cleaned = geometry.route_points(out)
    if cleaned is None or cleaned.shape[0] < 2:
        return np.asarray(route, dtype=np.float64)
    return cleaned


def _candidate_for_opponent(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    opponent: int,
    config: C1Config,
    profile: WidthProfile,
    opponent_routes: list[np.ndarray] | None = None,
    runs: list[NarrowSection] | None = None,
) -> tuple[list[tuple[OpponentCandidate, NarrowSection, Polygon]], dict[str, float | int | None] | None]:
    if profile.s.shape[0] < 2:
        return [], None
    agents = ctx.scenario.agents
    _ls, width_s = geometry.agent_size(agents, subject)
    _lo, width_o = geometry.agent_size(agents, opponent)
    width_sum = float(width_s) + float(width_o)
    scan_width = width_sum + config.margin_m + config.near_miss_slack_m
    if runs is None:
        runs = narrow_sections.narrow_sections(profile, scan_width)
    else:
        runs = [
            run
            for run in runs
            if float(run.min_width_m) < scan_width - 1e-9
        ]
    if not runs:
        return [], None
    candidates: list[tuple[OpponentCandidate, NarrowSection, Polygon]] = []
    near_values: dict[str, float | int | None] | None = None
    near_margin = float("inf")
    seen_regions: list[bytes] = []
    for section in runs:
        section_poly = _section_polygon(section)
        if section_poly is None:
            continue
        routes_here = (
            opponent_routes
            if opponent_routes is not None
            else detector_support.agent_route_points(ctx, opponent)
        )
        for opp_route in routes_here:
            span = _opponent_span_in_section(section, section_poly, opp_route)
            if span is None:
                continue
            s_lo, s_hi = span
            region_poly, center, s_local, min_width = _sub_section(
                section, s_lo, s_hi
            )
            if region_poly is None or not np.isfinite(min_width):
                continue
            if _region_in_intersection(ctx, center, config):
                continue
            margin = float(min_width) - width_sum
            if margin < config.margin_m - 1e-9:
                reg = np.asarray(region_poly.exterior.coords[:-1], dtype=np.float64)
                key = reg.tobytes()
                if key in seen_regions:
                    continue
                seen_regions.append(key)
                candidates.append(
                    (
                        OpponentCandidate(
                            agent=int(opponent),
                            region=reg,
                            route=np.asarray(opp_route, dtype=np.float64),
                        ),
                        section,
                        section_poly,
                    )
                )
            elif margin < config.margin_m + config.near_miss_slack_m - 1e-9:
                values = {
                    "margin_m": float(margin),
                    "width_m": float(min_width),
                    "vehicle_width_sum_m": float(width_sum),
                    "s_from": float(section.s_from + s_lo),
                    "s_to": float(section.s_from + s_hi),
                }
                if float(margin) < near_margin:
                    near_margin = float(margin)
                    near_values = values
            break
    return candidates, near_values


def _analyze(ctx: ScenarioContext, config: C1Config) -> detector_support.Analysis:
    agents = ctx.scenario.agents
    n_agents = len(agents.ids)
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    for subject in ctx.subject_indices():
        idx = int(subject)
        if idx < 0 or idx >= n_agents:
            continue
        if int(agents.types[idx]) != int(AgentType.VEHICLE):
            continue
        oncoming = _oncoming_candidates(ctx, idx, config)
        if not oncoming:
            continue
        subject_options = agent_facts.extended_route(ctx, idx)
        if not subject_options:
            continue
        facts = agent_facts.agent_facts(ctx)
        route_cache: dict[int, list[np.ndarray]] = {}
        seeded_near: set[int] = set()
        for subject_route in subject_options:
            near_candidates: list[tuple[int, dict[str, float | int | None]]] = []
            raw_candidates: list[tuple[OpponentCandidate, NarrowSection, Polygon]] = []
            active_opponents: list[int] = []
            subject_pts = geometry.route_points(subject_route)
            if subject_pts is not None:
                smin = np.min(subject_pts, axis=0)
                smax = np.max(subject_pts, axis=0)
                corridor = float(config.screen_corridor_m)
            for opponent in oncoming:
                opp_key = int(opponent)
                if subject_pts is not None:
                    if not np.isfinite(facts.minx[opp_key]):
                        continue
                    if (
                        facts.maxx[opp_key] < smin[0] - corridor
                        or facts.minx[opp_key] > smax[0] + corridor
                        or facts.maxy[opp_key] < smin[1] - corridor
                        or facts.miny[opp_key] > smax[1] + corridor
                    ):
                        continue
                    opp_obs = facts.trajectory(opp_key)
                    if opp_obs.shape[0] == 0:
                        continue
                    dists = geometry.polyline_distances(opp_obs, subject_pts)
                    if not np.any(dists <= corridor + 1e-9):
                        continue
                active_opponents.append(opp_key)
            if not active_opponents:
                continue
            agents = ctx.scenario.agents
            _ls, width_s = geometry.agent_size(agents, idx)
            max_opp_width = 0.0
            for opp_key in active_opponents:
                _lo, width_o = geometry.agent_size(agents, opp_key)
                max_opp_width = max(max_opp_width, float(width_o))
            max_scan = (
                float(width_s)
                + max_opp_width
                + config.margin_m
                + config.near_miss_slack_m
            )
            coarse = narrow_sections.screen_widths(
                ctx,
                subject_route,
                exclude_agent=idx,
                sample_step_m=config.screen_sample_step_m,
            )
            if coarse.size == 0 or not bool(
                np.any(np.isfinite(coarse) & (coarse < max_scan - 1e-9))
            ):
                continue
            profile = narrow_sections.width_profile(
                ctx, subject_route, exclude_agent=idx
            )
            if profile.s.shape[0] < 2:
                continue
            max_runs = narrow_sections.narrow_sections(profile, max_scan)
            if not max_runs:
                continue
            run_boxes: list[tuple[float, float, float, float]] = []
            for run in max_runs:
                if run.centerline.shape[0] == 0:
                    continue
                pts = run.centerline
                run_boxes.append(
                    (
                        float(np.min(pts[:, 0])) - 70.0,
                        float(np.min(pts[:, 1])) - 70.0,
                        float(np.max(pts[:, 0])) + 70.0,
                        float(np.max(pts[:, 1])) + 70.0,
                    )
                )
            active: list[tuple[int, list[np.ndarray]]] = []
            for opp_key in active_opponents:
                if run_boxes:
                    if not np.isfinite(facts.minx[opp_key]):
                        continue
                    near_run = False
                    for bx0, by0, bx1, by1 in run_boxes:
                        if not (
                            facts.maxx[opp_key] < bx0
                            or facts.minx[opp_key] > bx1
                            or facts.maxy[opp_key] < by0
                            or facts.miny[opp_key] > by1
                        ):
                            near_run = True
                            break
                    if not near_run:
                        continue
                routes = route_cache.get(opp_key)
                if routes is None:
                    routes = agent_facts.extended_route(ctx, opp_key)
                    route_cache[opp_key] = routes
                if routes:
                    active.append((opp_key, routes))
            if not active:
                continue
            for opponent, routes in active:
                cands, near = _candidate_for_opponent(
                    ctx,
                    idx,
                    subject_route,
                    opponent,
                    config,
                    profile,
                    opponent_routes=routes,
                    runs=max_runs,
                )
                raw_candidates.extend(cands)
                if cands:
                    seeded_near.add(int(opponent))
                if near is not None:
                    near_candidates.append((int(opponent), near))
            groups: dict[tuple[object, ...], tuple[NarrowSection, Polygon, list[OpponentCandidate]]] = {}
            for cand, section, section_poly in raw_candidates:
                key = (
                    round(section.s_from, 3),
                    round(section.s_to, 3),
                    tuple(float(v) for v in section.centerline[0]),
                    tuple(float(v) for v in section.centerline[-1]),
                )
                group = groups.get(key)
                if group is None:
                    group = (section, section_poly, [])
                    groups[key] = group
                group[2].append(cand)
            for section, section_poly, group_cands in groups.values():
                subject_ev_route = _corridor_route(
                    section, section_poly, np.asarray(subject_route, dtype=np.float64)
                )
                candidates = [
                    OpponentCandidate(
                        agent=int(c.agent),
                        region=np.asarray(c.region, dtype=np.float64),
                        route=_corridor_route(
                            section,
                            section_poly,
                            np.asarray(c.route, dtype=np.float64),
                        ),
                    )
                    for c in group_cands
                ]
                encounter = Encounter(
                    type=EventType.C1,
                    subject=int(idx),
                    route=subject_ev_route,
                    candidates=tuple(candidates),
                    intent_source=IntentSource.OBSERVED,
                    evidence_config=config.evidence,
                )
                assessed = assess(ctx, encounter)
                if assessed.has_evidence:
                    events.append(build_event(ctx, assessed))
                near_misses.extend(evidence_near_misses(ctx, assessed))
            for opponent, values in near_candidates:
                if opponent in seeded_near:
                    continue
                encounter = detector_support.minimal_encounter(
                    EventType.C1,
                    int(idx),
                    subject_route,
                    config.evidence,
                )
                near_misses.append(
                    condition_near_miss(
                        ctx, encounter, opponent, "margin_m", values
                    )
                )
    events.sort(
        key=lambda e: (
            e.t_start if e.t_start is not None else 999,
            e.subject_id,
            e.event_id,
        )
    )
    near_misses.sort(
        key=lambda n: (
            n.subject_id,
            -1 if n.opponent_id is None else n.opponent_id,
            tuple(n.failed_conditions),
        )
    )
    return detector_support.Analysis(events=events, near_misses=near_misses)


def _cached_analysis(ctx: ScenarioContext, config: C1Config) -> detector_support.Analysis:
    return ctx.memo(("detectors.c1.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: C1Config = CONFIG) -> list[Event]:
    return list(_cached_analysis(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: C1Config = CONFIG) -> list[NearMiss]:
    return list(_cached_analysis(ctx, config).near_misses)


__all__ = ["C1Config", "CONFIG", "detect", "near_misses"]
