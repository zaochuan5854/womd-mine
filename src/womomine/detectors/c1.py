"""C1 detector: passing an oncoming vehicle in a narrow road section.

``narrow_sections`` measures the road width along the subject's route and
returns the left/right boundaries.  This detector decides which oncoming
vehicles travel through, or are about to travel through, the same narrow
corridor:

* the pair has less than ``margin_m=1.5`` metres left after subtracting the two
  car widths from the measured width (spec 4 C1);
* the opponent's route enters the corridor between the two boundaries (a car
  beyond a median or barrier does not);
* the meeting region is the part of the narrow section occupied by both routes;
* the direction difference (at least 150 degrees) is measured at the meeting
  place, using each route's local travel direction there, not a single
  scene-wide representative heading;
* sections inside intersections, judged with ``ctx.lane_graph``'s
  ``is_intersection_lane``, are excluded;
* when the same subject/opponent pair meets several narrow sections, only the
  first one encountered along the subject's route is kept.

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
from womomine.lane_paths import nearest_lane_id
from womomine.narrow_sections import NarrowSection, WidthProfile
from womomine.types import AgentType

N_STEPS = 91
DT = 0.1


@dataclass(frozen=True)
class C1Config:
    """Thresholds for C1 with units and rationale.

    ``opposite_min_deg=150.0`` is the spec's opposite direction (same band as
    A1), measured between the local route directions at the meeting place.
    ``margin_m=1.5`` is spec 4 C1: road width minus both car widths must be
    less than 1.5 m for two cars not to pass comfortably side by side.
    ``near_miss_slack_m=0.5`` records pairs just above the line (half a metre
    is within road-width/parking measurement ambiguity) as near-misses with
    their measured margin.  ``screen_bbox_margin_m=80.0`` and
    ``screen_corridor_m=10.0`` are cheap spatial pre-screens before route
    continuation and width measurement; they do not decide an event.
    ``meeting_lane_max_distance_m=4.0`` assigns the meeting point to the
    nearest lane the subject route uses for the intersection-lane check.
    """

    opposite_min_deg: float = 150.0
    margin_m: float = 1.5
    near_miss_slack_m: float = 0.5
    screen_sample_step_m: float = 4.0
    screen_bbox_margin_m: float = 80.0
    screen_corridor_m: float = 10.0
    meeting_lane_max_distance_m: float = 4.0
    route_extension_m: float = 55.0  # continuation beyond the observed route
    evidence: EvidenceConfig = DEFAULT_CONFIG


CONFIG = C1Config()


@dataclass(frozen=True)
class _Candidate:
    agent: int
    region: np.ndarray
    route: np.ndarray


def _nearby_vehicles(ctx: ScenarioContext, subject: int, config: C1Config) -> list[int]:
    """Spatial screen of other vehicles; direction is checked at the meeting."""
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
    return [int(v) for v in np.flatnonzero(mask).tolist()]


def _extended_route_options(
    ctx: ScenarioContext,
    agent: int,
    extension_m: float,
    *,
    back_m: float = 80.0,
    ahead_m: float = 120.0,
) -> list[detector_support.RouteOption]:
    return detector_support.lightweight_route_options(
        ctx,
        int(agent),
        float(extension_m),
        back_m=float(back_m),
        ahead_m=float(ahead_m),
    )

def _flat_observations(ctx: ScenarioContext):
    """All valid observed points of all agents in one flat table (scene memo)."""

    def build():
        facts = agent_facts.agent_facts(ctx)
        owners, steps = np.nonzero(facts.valid_xy & ((np.arange(N_STEPS)[None, :] % 2) == 0))
        pts = np.asarray(facts.xy[owners, steps], dtype=np.float64)
        return (
            np.ascontiguousarray(owners, dtype=np.int64),
            np.ascontiguousarray(steps, dtype=np.int64),
            np.ascontiguousarray(pts, dtype=np.float64),
        )

    return ctx.memo(("detectors.c1.flat_obs.v1",), build)


def _active_opponents_for_route(
    ctx: ScenarioContext,
    subject: int,
    subject_pts: np.ndarray,
    facts,
    corridor: float,
) -> list[int]:
    """Spatial and local-direction screen before loading candidate routes.

    All candidate trajectories are projected to the subject route in one
    batch.  The direction check here is deliberately loose and uses the local
    velocity/heading where the observed paths pass; the exact 150-degree test
    is still made at the meeting place later.
    """
    types = np.asarray(ctx.scenario.agents.types, dtype=np.int64)
    n = len(types)
    idx_arr = np.arange(n)
    smin = np.min(subject_pts, axis=0)
    smax = np.max(subject_pts, axis=0)
    cand_mask = (
        (types == int(AgentType.VEHICLE))
        & (idx_arr != int(subject))
        & np.isfinite(facts.minx)
        & (facts.maxx >= smin[0] - corridor)
        & (facts.minx <= smax[0] + corridor)
        & (facts.maxy >= smin[1] - corridor)
        & (facts.miny <= smax[1] + corridor)
    )
    if not bool(np.any(cand_mask)):
        return []
    flat_owner, flat_step, flat_pts = _flat_observations(ctx)
    selected = cand_mask[flat_owner]
    if not bool(np.any(selected)):
        return []
    all_opp = flat_owner[selected]
    all_steps = flat_step[selected]
    all_pts = flat_pts[selected]
    if subject_pts.shape[0] > 12:
        screen_pts = subject_pts[::2]
        if float(np.hypot(*(screen_pts[-1] - subject_pts[-1]))) > 1e-6:
            screen_pts = np.vstack([screen_pts, subject_pts[-1]])
    else:
        screen_pts = subject_pts
    subject_prep = geometry.prepare_polyline(
        np.ascontiguousarray(screen_pts, dtype=np.float64),
        assume_finite=True,
        need_bounds=False,
        need_headings=False,
    )
    dists = geometry.prepared_distances(subject_prep, all_pts)
    near_global = np.flatnonzero(dists <= corridor + 3.0 + 1e-9)
    if near_global.size == 0:
        return []
    near_opp = all_opp[near_global]
    near_steps = all_steps[near_global]
    near_pts = all_pts[near_global]
    _s, _d, _closest, tangents = geometry.prepared_locate_full_many(
        subject_prep, near_pts
    )
    vel = np.asarray(ctx.interp.vel[near_opp, near_steps], dtype=np.float64)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    dirs = np.zeros((near_global.shape[0], 2), dtype=np.float64)
    vel_ok = np.isfinite(vel).all(axis=1) & np.isfinite(speed) & (speed > 0.1)
    dirs[vel_ok] = vel[vel_ok] / speed[vel_ok, None]
    heading = np.asarray(ctx.interp.heading[near_opp, near_steps], dtype=np.float64)
    h_ok = (~vel_ok) & np.isfinite(heading)
    dirs[h_ok, 0] = np.cos(heading[h_ok])
    dirs[h_ok, 1] = np.sin(heading[h_ok])
    dir_ok = vel_ok | h_ok
    dots = tangents[:, 0] * dirs[:, 0] + tangents[:, 1] * dirs[:, 1]
    unique_opp, inverse = np.unique(near_opp, return_inverse=True)
    has_dir = np.bincount(inverse[dir_ok], minlength=unique_opp.shape[0]) > 0
    good_dir = dir_ok & (dots <= -0.7 + 1e-9)
    has_good = np.bincount(inverse[good_dir], minlength=unique_opp.shape[0]) > 0
    keep = (~has_dir) | has_good
    return [int(v) for v in unique_opp[keep].tolist()]

def _route_tangent_at(route: np.ndarray, point: np.ndarray) -> np.ndarray | None:
    pts = geometry.route_points(route)
    if pts is None or pts.shape[0] < 2:
        return None
    s_val, _dist = geometry.polyline_project(pts, point)
    if not np.isfinite(s_val):
        return None
    return geometry.polyline_tangent(pts, float(s_val))


def _meeting_heading_is_opposite(
    subject_route: np.ndarray,
    opponent_route: np.ndarray,
    meeting_point: np.ndarray,
    config: C1Config,
) -> bool:
    ts = _route_tangent_at(subject_route, meeting_point)
    to = _route_tangent_at(opponent_route, meeting_point)
    if ts is None or to is None:
        return False
    ang_s = float(np.arctan2(ts[1], ts[0]))
    ang_o = float(np.arctan2(to[1], to[0]))
    diff = abs(np.degrees(float(geometry.wrap_angle(ang_s - ang_o))))
    return diff >= float(config.opposite_min_deg) - 1e-9


def _meeting_in_intersection(
    ctx: ScenarioContext,
    meeting_point: np.ndarray,
    route_lanes: set[int],
    config: C1Config,
) -> bool:
    """Whether the nearest lane the subject route uses is an intersection lane."""
    map_lanes = ctx.scenario.map.lanes
    graph = ctx.lane_graph
    point = np.asarray(meeting_point, dtype=np.float64).reshape(2)
    best_lane = -1
    best_dist = float("inf")
    for lane_id in sorted(route_lanes):
        lid = int(lane_id)
        if lid not in map_lanes:
            continue
        s_val, _d = graph.project(lid, point)
        if not np.isfinite(s_val):
            continue
        xy, _heading = graph.point_at(lid, float(s_val))
        dist = float(np.hypot(point[0] - float(xy[0]), point[1] - float(xy[1])))
        if dist < best_dist:
            best_dist = dist
            best_lane = lid
    if best_lane < 0 or best_dist > float(config.meeting_lane_max_distance_m) + 1e-9:
        nearest = nearest_lane_id(
            ctx,
            point,
            None,
            max_distance_m=float(config.meeting_lane_max_distance_m),
        )
        if nearest < 0 or nearest not in map_lanes:
            return False
        best_lane = int(nearest)
    return bool(graph.is_intersection_lane(best_lane))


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
    out = samples.copy()
    out[inside] = snapped
    cleaned = geometry.route_points(out)
    if cleaned is None or cleaned.shape[0] < 2:
        return np.asarray(route, dtype=np.float64)
    return cleaned


def _candidate_for_opponent(
    ctx: ScenarioContext,
    subject: int,
    subject_option: detector_support.RouteOption,
    subject_lanes: set[int],
    opponent: int,
    config: C1Config,
    profile: WidthProfile,
    opponent_options: list[detector_support.RouteOption],
    runs: list[NarrowSection],
) -> tuple[
    tuple[OpponentCandidate, NarrowSection, Polygon] | None,
    dict[str, float | int | None] | None,
]:
    """First qualifying narrow section for one opponent (earliest along route)."""
    if profile.s.shape[0] < 2:
        return None, None
    agents = ctx.scenario.agents
    _ls, width_s = geometry.agent_size(agents, subject)
    _lo, width_o = geometry.agent_size(agents, opponent)
    width_sum = float(width_s) + float(width_o)
    scan_width = width_sum + config.margin_m + config.near_miss_slack_m
    relevant_runs = [
        run for run in runs if float(run.min_width_m) < scan_width - 1e-9
    ]
    if not relevant_runs:
        return None, None
    near_values: dict[str, float | int | None] | None = None
    for section in relevant_runs:
        section_poly = _section_polygon(section)
        if section_poly is None:
            continue
        for option in opponent_options:
            opp_route = np.asarray(option.points, dtype=np.float64)
            span = _opponent_span_in_section(section, section_poly, opp_route)
            if span is None:
                continue
            s_lo, s_hi = span
            region_poly, center, s_local, min_width = _sub_section(
                section, s_lo, s_hi
            )
            if region_poly is None or not np.isfinite(min_width):
                continue
            meeting_point = np.asarray(
                [region_poly.centroid.x, region_poly.centroid.y],
                dtype=np.float64,
            )
            if not _meeting_heading_is_opposite(
                subject_option.points, opp_route, meeting_point, config
            ):
                continue
            if _meeting_in_intersection(ctx, meeting_point, subject_lanes, config):
                continue
            margin = float(min_width) - width_sum
            if margin < config.margin_m - 1e-9:
                reg = np.asarray(region_poly.exterior.coords[:-1], dtype=np.float64)
                candidate = OpponentCandidate(
                    agent=int(opponent),
                    region=reg,
                    route=np.asarray(opp_route, dtype=np.float64),
                )
                return (candidate, section, section_poly), None
            if (
                near_values is None
                and margin < config.margin_m + config.near_miss_slack_m - 1e-9
            ):
                near_values = {
                        "margin_m": float(margin),
                        "width_m": float(min_width),
                        "vehicle_width_sum_m": float(width_sum),
                        "s_from": float(section.s_from + s_lo),
                        "s_to": float(section.s_from + s_hi),
                    }
    return None, near_values


def _section_key(section: NarrowSection) -> tuple[object, ...]:
    return (
        round(section.s_from, 3),
        round(section.s_to, 3),
        tuple(float(v) for v in section.centerline[0]),
        tuple(float(v) for v in section.centerline[-1]),
    )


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
        nearby = _nearby_vehicles(ctx, idx, config)
        if not nearby:
            continue
        subject_options = _extended_route_options(
            ctx,
            idx,
            float(config.route_extension_m),
            back_m=0.0,
            ahead_m=float(config.route_extension_m) + 20.0,
        )
        if not subject_options:
            continue
        facts = agent_facts.agent_facts(ctx)
        # Best selected candidate per opponent across all subject route options.
        selected: dict[
            int,
            tuple[float, int, detector_support.RouteOption, OpponentCandidate, NarrowSection, Polygon],
        ] = {}
        near_selected: dict[
            int,
            tuple[float, int, detector_support.RouteOption, dict[str, float | int | None]],
        ] = {}
        for route_idx, subject_option in enumerate(subject_options):
            subject_route = np.asarray(subject_option.points, dtype=np.float64)
            subject_pts = geometry.route_points(subject_route)
            if subject_pts is None or subject_pts.shape[0] < 2:
                continue
            subject_lanes = {
                int(v)
                for v in subject_option.lane_ids
                if int(v) in ctx.scenario.map.lanes
            }
            corridor = float(config.screen_corridor_m)
            active_opponents = _active_opponents_for_route(
                ctx, idx, subject_pts, facts, corridor
            )
            if not active_opponents:
                continue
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
                exclude_queue=False,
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
            active: list[tuple[int, list[detector_support.RouteOption]]] = []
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
                options = _extended_route_options(
                    ctx,
                    opp_key,
                    float(config.route_extension_m),
                    back_m=0.0,
                    ahead_m=float(config.route_extension_m) + 20.0,
                )
                if options:
                    active.append((opp_key, options))
            for opponent, options in active:
                candidate_record, near = _candidate_for_opponent(
                    ctx,
                    idx,
                    subject_option,
                    subject_lanes,
                    opponent,
                    config,
                    profile,
                    options,
                    max_runs,
                )
                if near is not None:
                    order = float(near["s_from"]) if near["s_from"] is not None else float("inf")
                    previous = near_selected.get(int(opponent))
                    if previous is None or order < previous[0]:
                        near_selected[int(opponent)] = (
                            order,
                            route_idx,
                            subject_option,
                            near,
                        )
                if candidate_record is not None:
                    cand, section, section_poly = candidate_record
                    order = float(section.s_from)
                    previous_cand = selected.get(int(opponent))
                    if previous_cand is None or order < previous_cand[0]:
                        selected[int(opponent)] = (
                            order,
                            route_idx,
                            subject_option,
                            cand,
                            section,
                            section_poly,
                        )
        # Group selected candidates by subject route option and section.
        groups: dict[
            tuple[object, ...],
            tuple[detector_support.RouteOption, NarrowSection, Polygon, list[OpponentCandidate]],
        ] = {}
        for _opponent, record in sorted(selected.items()):
            order, route_idx, subject_option, cand, section, section_poly = record
            key = (route_idx, *_section_key(section))
            group = groups.get(key)
            if group is None:
                group = (subject_option, section, section_poly, [])
                groups[key] = group
            group[3].append(cand)
        for subject_option, section, section_poly, group_cands in groups.values():
            subject_route = np.asarray(subject_option.points, dtype=np.float64)
            subject_ev_route = _corridor_route(section, section_poly, subject_route)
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
        for opponent, record in sorted(near_selected.items()):
            if opponent in selected:
                continue
            _order, _route_idx, subject_option, values = record
            encounter = detector_support.minimal_encounter(
                EventType.C1,
                int(idx),
                np.asarray(subject_option.points, dtype=np.float64),
                config.evidence,
            )
            near_misses.append(
                condition_near_miss(ctx, encounter, int(opponent), "margin_m", values)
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
    return ctx.memo(("detectors.c1.analysis.v2", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: C1Config = CONFIG) -> list[Event]:
    return list(_cached_analysis(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: C1Config = CONFIG) -> list[NearMiss]:
    return list(_cached_analysis(ctx, config).near_misses)


__all__ = ["C1Config", "CONFIG", "detect", "near_misses"]
