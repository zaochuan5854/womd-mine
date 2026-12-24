"""Where two agents' paths overlap.

This module answers only "which area do both bodies need". Whether anybody
reacted, who has priority and which event type applies are decided elsewhere.
All regions are (P,2) polygons accepted by ``evidence.assess_opponent``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon

from womomine import geometry
from womomine.context import ScenarioContext
from womomine.types import AgentType


@dataclass(frozen=True)
class RegionConfig:
    """Thresholds and extension lengths with units and rationale."""

    # Extension beyond the last observed sample.  ``lanes.future_paths`` uses
    # a 60 m horizon by default, and spec 3.2 lets an opponent arrive within
    # 6 s; at ~10 m/s urban speed that is 60 m.
    route_extension_m: float = 60.0
    # Below this observed arclength there is no reliable travel direction.
    min_motion_m: float = 0.5
    # Same branch cap as lanes.LaneGraphConfig.future_max_paths.
    max_routes: int = 8
    # Same buffer resolution and area floor as conflict's swept regions.
    path_buffer_quad_segs: int = 4
    min_region_area_m2: float = 0.05
    # A slice 1 m long starts at the first overlap and keeps PET at body
    # passage through that join point rather than across the shared lane.
    joining_length_m: float = 1.0
    # Lane geometry is densified at the same 2 m spacing as future_paths.
    lane_sample_step_m: float = 2.0
    # A last position farther than a lane width from its matched centerline
    # is treated as off-lane (map edge / unmatched trajectory) and extended
    # straight ahead.
    lane_max_lateral_m: float = 4.0
    merging_heading_max_rad: float = np.deg2rad(70.0)
    same_start_max_rad: float = np.pi / 4.0
    start_direction_window_m: float = 2.0


DEFAULT_CONFIG = RegionConfig()


@dataclass(frozen=True)
class AgentRoute:
    points: np.ndarray  # (P,2)
    observed_length: float  # arclength of the part that was really driven
    lane_ids: tuple[int, ...]  # lanes of the extension; empty when straight ahead


# ---------------------------------------------------------------------------
# Polyline helpers


def _polyline_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def _unit(vec: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-9:
        return None
    return np.asarray(vec, dtype=np.float64) / norm


def _polyline_project(points: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    if len(points) == 1:
        return 0.0, float(np.linalg.norm(points[0] - target))
    seg = np.diff(points, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    best_s = 0.0
    best_d = np.inf
    for k in range(len(seg)):
        l2 = float(seg_len[k] * seg_len[k])
        if l2 <= 1e-18:
            t = 0.0
        else:
            t = float((target - points[k]) @ seg[k]) / l2
            t = min(1.0, max(0.0, t))
        proj = points[k] + t * seg[k]
        dist = float(np.linalg.norm(target - proj))
        if dist < best_d:
            best_d = dist
            best_s = float(cum[k] + t * seg_len[k])
    return best_s, best_d


def _polyline_tangent(points: np.ndarray, s: float) -> np.ndarray | None:
    if len(points) < 2:
        return None
    seg = np.diff(points, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    if cum[-1] <= 1e-9:
        return None
    s = float(np.clip(s, 0.0, float(cum[-1])))
    k = int(np.searchsorted(cum, s, side="right") - 1)
    k = min(max(k, 0), len(seg) - 1)
    while k < len(seg) - 1 and seg_len[k] <= 1e-9:
        k += 1
    return _unit(seg[k])


def _end_direction(points: np.ndarray) -> np.ndarray | None:
    if len(points) >= 2:
        recent = points[-min(5, len(points)) :]
        disp = recent[-1] - recent[0]
        if float(np.linalg.norm(disp)) >= 0.05:
            u = _unit(disp)
            if u is not None:
                return u
        for k in range(len(points) - 2, -1, -1):
            u = _unit(points[k + 1] - points[k])
            if u is not None:
                return u
    return None


def _initial_direction(points: np.ndarray) -> np.ndarray | None:
    for k in range(len(points) - 1):
        u = _unit(points[k + 1] - points[k])
        if u is not None:
            return u
    return None


def _start_direction(points: np.ndarray, window_m: float = 2.0) -> np.ndarray | None:
    """Robust travel direction over the first ~``window_m`` of a polyline."""
    if len(points) < 2:
        return None
    cumulative = 0.0
    for k in range(1, len(points)):
        cumulative += float(np.linalg.norm(points[k] - points[k - 1]))
        if cumulative >= window_m or k == len(points) - 1:
            u = _unit(points[k] - points[0])
            if u is not None:
                return u
    return None


def _polygon_array(poly: Polygon) -> np.ndarray:
    return np.asarray(poly.exterior.coords, dtype=np.float64)


def _polygon_components(geom: Any, min_area: float) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    out: list[Polygon] = []

    def visit(g: Any) -> None:
        if g is None or g.is_empty:
            return
        if isinstance(g, Polygon):
            if g.area > min_area:
                out.append(g)
            return
        for part in getattr(g, "geoms", ()):
            visit(part)

    visit(geom)
    return out


def _component_route_s(points: np.ndarray, poly: Polygon) -> float:
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)
    return min(_polyline_project(points, pt)[0] for pt in coords)


# ---------------------------------------------------------------------------
# Routes


def _observed_polyline(
    ctx: ScenarioContext, agent: int, config: RegionConfig
) -> tuple[np.ndarray, float, int, int] | None:
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool) & np.isfinite(interp.xy[agent]).all(axis=-1)
    runs = geometry.true_runs(valid)
    if not runs:
        return None
    # Prefer the longest observed run; ties go to the later one because its
    # end and continuation are what the extension needs.
    run = max(runs, key=lambda ab: (ab[1] - ab[0], ab[1]))
    start, end = int(run[0]), int(run[1])
    pts = np.asarray(interp.xy[agent, start : end + 1], dtype=np.float64)
    if len(pts) >= 2:
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9
        pts = pts[keep]
    if len(pts) < 2:
        return None
    length = _polyline_length(pts)
    if length < config.min_motion_m:
        return None
    return pts, length, start, end


def _straight_route(
    points: np.ndarray,
    observed_length: float,
    config: RegionConfig,
) -> list[AgentRoute]:
    direction = _end_direction(points)
    if direction is None:
        return []
    end = points[-1] + direction * config.route_extension_m
    full = np.vstack([points, end[None, :]])
    return [
        AgentRoute(
            points=full,
            observed_length=float(observed_length),
            lane_ids=(),
        )
    ]


def _lane_point(graph: Any, lane_id: int, s: float) -> np.ndarray:
    xy, _ = graph.point_at(lane_id, float(s))
    return np.asarray(xy, dtype=np.float64)


def _lane_lengths(agent: int, scenario: Any, graph: Any) -> dict[int, float]:
    del agent
    lengths: dict[int, float] = {}
    for lid, lane in scenario.map.lanes.items():
        lengths[int(lid)] = _polyline_length(
            np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
        )
    return lengths


def _extend_routes_along_lanes(
    ctx: ScenarioContext,
    agent: int,
    points: np.ndarray,
    observed_length: float,
    run_start: int,
    run_end: int,
    config: RegionConfig,
) -> list[AgentRoute] | None:
    scenario = ctx.scenario
    lanes = scenario.map.lanes
    try:
        track = ctx.lane_track(agent)
    except (KeyError, IndexError, ValueError):
        return None
    lane_arr = getattr(track, "lane_id", None)
    if lane_arr is None:
        return None
    lane_id = -1
    for step in range(int(run_end), int(run_start) - 1, -1):
        value = int(np.asarray(lane_arr).reshape(-1)[step])
        if value >= 0 and value in lanes:
            lane_id = value
            break
    if lane_id < 0:
        return None
    try:
        graph = ctx.lane_graph
    except (KeyError, IndexError, ValueError):
        return None
    last_xy = points[-1]
    s_start, _d = graph.project(lane_id, last_xy)
    if not np.isfinite(s_start):
        return None
    probe = _lane_point(graph, lane_id, s_start)
    if not np.all(np.isfinite(probe)):
        return None
    if float(np.linalg.norm(probe - last_xy)) > config.lane_max_lateral_m:
        return None
    lengths = _lane_lengths(agent, scenario, graph)
    lane_len = float(lengths.get(lane_id, 0.0))
    if lane_len <= 0.0:
        return None
    s_start = float(np.clip(s_start, 0.0, lane_len))

    sample_step = max(config.lane_sample_step_m, 0.1)
    max_routes = int(config.max_routes)
    max_depth = 40
    budget = float(config.route_extension_m)

    def lane_samples(lid: int, s0: float, take: float) -> np.ndarray:
        n = max(1, int(np.ceil(take / sample_step)))
        ss = np.linspace(s0, s0 + take, n + 1)
        return np.asarray([_lane_point(graph, lid, float(sv)) for sv in ss], dtype=np.float64)

    # Each stack entry: (lane_id, s_cur, remaining, ext_parts, used_lanes, depth)
    leaves: list[tuple[list[np.ndarray], list[int]]] = []
    stack: list[tuple[int, float, float, list[np.ndarray], list[int], int]] = [
        (lane_id, s_start, budget, [], [], 1)
    ]
    while stack:
        if len(leaves) >= max_routes:
            break
        lid, s_cur, remaining, parts, used, depth = stack.pop()
        l_len = float(lengths.get(lid, 0.0))
        if l_len <= 0.0:
            if parts:
                leaves.append((parts, used))
            continue
        if remaining > 1e-9 and s_cur < l_len - 1e-9:
            take = min(l_len - s_cur, remaining)
            pts = lane_samples(lid, s_cur, take)
            new_parts = parts + [pts]
            new_used = used + ([lid] if not used or used[-1] != lid else [])
            new_remaining = remaining - take
            s_cur = s_cur + take
            if new_remaining <= 1e-9:
                leaves.append((new_parts, new_used))
                continue
            parts, used, remaining = new_parts, new_used, new_remaining
        if depth >= max_depth:
            if parts:
                leaves.append((parts, used))
            continue
        successors = [int(v) for v in lanes[lid].exit_lanes if int(v) in lanes and int(v) != lid]
        if not successors:
            if parts:
                leaves.append((parts, used))
            continue
        # Deterministic order: stack is LIFO, so push in reverse.
        for nxt in reversed(successors):
            stack.append((nxt, 0.0, remaining, list(parts), list(used), depth + 1))
        if len(leaves) >= max_routes:
            break

    if not leaves:
        return None
    routes: list[AgentRoute] = []
    for parts, used in leaves:
        if not parts:
            continue
        ext = np.vstack(parts)
        if ext.size == 0:
            continue
        full = np.vstack([points, ext])
        if len(full) >= 2:
            keep = np.ones(len(full), dtype=bool)
            keep[1:] = np.linalg.norm(np.diff(full, axis=0), axis=1) > 1e-9
            full = full[keep]
        if len(full) < 2:
            continue
        routes.append(
            AgentRoute(
                points=full,
                observed_length=float(observed_length),
                lane_ids=tuple(int(v) for v in used),
            )
        )
    return routes or None


def agent_routes(ctx: ScenarioContext, agent: int) -> list[AgentRoute]:
    """Observed path of an agent with every plausible extension (lanes or straight).

    Meant for opponents. A maneuver already carries the better ``route`` of its
    own agent. Several routes mean the observation does not tell which way the
    agent goes; the caller sees that instead of one silent guess. Empty when the
    agent never moves enough to have a direction.
    """
    cfg = DEFAULT_CONFIG
    try:
        agent = int(agent)
        agents = ctx.scenario.agents
        if agent < 0 or agent >= len(agents.ids):
            return []
    except (AttributeError, TypeError, ValueError):
        return []
    observed = _observed_polyline(ctx, agent, cfg)
    if observed is None:
        return []
    points, observed_length, run_start, run_end = observed
    agent_type = int(agents.types[agent])
    if agent_type == int(AgentType.PEDESTRIAN):
        return _straight_route(points, observed_length, cfg)
    lane_routes = _extend_routes_along_lanes(
        ctx, agent, points, observed_length, run_start, run_end, cfg
    )
    if lane_routes:
        return lane_routes
    return _straight_route(points, observed_length, cfg)


# ---------------------------------------------------------------------------
# Regions


def _sweep_for_route(
    ctx: ScenarioContext,
    agent: int,
    route: Any,
    config: RegionConfig,
) -> tuple[Polygon | None, np.ndarray | None]:
    points = geometry.route_points(route)
    if points is None:
        return None, None
    length, width = geometry.agent_size(ctx.scenario.agents, int(agent))
    poly = geometry.swept_path(
        points,
        0.5 * length,
        0.5 * width,
        config.path_buffer_quad_segs,
    )
    return poly, points


def crossing_region(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    opponent: int,
    opponent_route: np.ndarray,
) -> np.ndarray | None:
    """First area covered by both bodies on paths that cross or oppose.

    ``None`` when the body-width paths do not overlap, e.g. two vehicles
    entering different lanes of the same road.
    """
    cfg = DEFAULT_CONFIG
    sweep_s, pts_s = _sweep_for_route(ctx, subject, subject_route, cfg)
    sweep_o, _ = _sweep_for_route(ctx, opponent, opponent_route, cfg)
    if sweep_s is None or sweep_o is None or pts_s is None:
        return None
    common = shapely.make_valid(sweep_s.intersection(sweep_o))
    components = _polygon_components(common, cfg.min_region_area_m2)
    if not components:
        return None
    # Two or more overlap places: keep the one the subject reaches first.
    best = min(
        components,
        key=lambda comp: (
            _component_route_s(pts_s, comp),
            -float(comp.area),
        ),
    )
    return _polygon_array(best)


def _starts_together(
    pts_s: np.ndarray,
    pts_o: np.ndarray,
    subject_width: float,
    opponent_width: float,
    config: RegionConfig,
) -> bool:
    u_s = _start_direction(pts_s, config.start_direction_window_m)
    u_o = _start_direction(pts_o, config.start_direction_window_m)
    if u_s is None or u_o is None:
        return False
    dot = float(np.clip(u_s @ u_o, -1.0, 1.0))
    if float(np.arccos(dot)) > config.same_start_max_rad:
        return False
    rel = pts_o[0] - pts_s[0]
    lateral = abs(float(u_s[0] * rel[1] - u_s[1] * rel[0]))
    return lateral <= 0.5 * (subject_width + opponent_width)


def _start_on_other_route(
    start: np.ndarray,
    start_dir: np.ndarray | None,
    other: np.ndarray,
    max_offset: float,
    config: RegionConfig,
) -> bool:
    if start_dir is None:
        return False
    s, dist = _polyline_project(other, start)
    if dist > max_offset:
        return False
    tangent = _polyline_tangent(other, s)
    if tangent is None:
        return False
    dot = float(np.clip(start_dir @ tangent, -1.0, 1.0))
    return float(np.arccos(dot)) <= config.same_start_max_rad


def _route_lane_ids(ctx: ScenarioContext, agent: int, points: np.ndarray) -> list[int]:
    """Lane ids of the extension route matching ``points``, when available."""
    try:
        candidates = agent_routes(ctx, int(agent))
    except (KeyError, IndexError, TypeError, ValueError):
        return []
    for route in candidates:
        if (
            route.points.shape == points.shape
            and float(np.max(np.abs(route.points - points))) <= 1e-4
        ):
            return [int(v) for v in route.lane_ids]
    return []


def _lanes_show_branch_merge(
    ctx: ScenarioContext,
    subject: int,
    pts_s: np.ndarray,
    opponent: int,
    pts_o: np.ndarray,
) -> bool:
    """True when the two lane paths enter a shared lane from separate lanes."""
    lanes_s = _route_lane_ids(ctx, subject, pts_s)
    lanes_o = _route_lane_ids(ctx, opponent, pts_o)
    if not lanes_s or not lanes_o:
        return False
    lane_map = ctx.scenario.map.lanes
    shared = [lid for lid in lanes_s if lid in lanes_o]
    if not shared:
        return False
    lid = int(shared[0])
    i_s = lanes_s.index(lid)
    i_o = lanes_o.index(lid)
    if i_s == 0 and i_o == 0:
        return False
    lane = lane_map.get(lid)
    if lane is None:
        return False
    entries = {int(v) for v in lane.entry_lanes if int(v) in lane_map}
    if len(entries) <= 1:
        return False
    if i_s > 0 and int(lanes_s[i_s - 1]) in entries:
        return True
    return bool(i_o > 0 and int(lanes_o[i_o - 1]) in entries)


def _prefix_stays_behind(
    ahead: np.ndarray,
    behind: np.ndarray,
    half_sum: float,
    config: RegionConfig,
) -> bool:
    """Whether ``behind`` approaches ``ahead``'s start along the same line.

    Used only when both routes pass through a lane with several map entry
    lanes: a genuinely merging approach bends away from the lane line, while
    ordinary following approaches straight along it from behind.
    """
    u = _start_direction(ahead, config.start_direction_window_m)
    if u is None or len(behind) < 2:
        return True
    p0 = ahead[0]
    s_hit, _dist = _polyline_project(behind, p0)
    max_lateral = 0.0
    cumulative = 0.0
    for k in range(len(behind) - 1):
        p = behind[k]
        max_lateral = max(
            max_lateral,
            abs(float(u[0] * (p[1] - p0[1]) - u[1] * (p[0] - p0[0]))),
        )
        seg = float(np.linalg.norm(behind[k + 1] - behind[k]))
        if cumulative + seg >= s_hit:
            break
        cumulative += seg
    return max_lateral <= half_sum


def _paths_already_share_start(
    ctx: ScenarioContext,
    subject: int,
    pts_s: np.ndarray,
    opponent: int,
    pts_o: np.ndarray,
    width_s: float,
    width_o: float,
    config: RegionConfig,
) -> bool:
    half_sum = 0.5 * (width_s + width_o)
    if _starts_together(pts_s, pts_o, width_s, width_o, config):
        return True
    u_s = _start_direction(pts_s, config.start_direction_window_m)
    u_o = _start_direction(pts_o, config.start_direction_window_m)
    on_s = _start_on_other_route(pts_s[0], u_s, pts_o, half_sum, config)
    on_o = _start_on_other_route(pts_o[0], u_o, pts_s, half_sum, config)
    if not on_s and not on_o:
        return False
    if not _lanes_show_branch_merge(ctx, subject, pts_s, opponent, pts_o):
        return True
    if on_o:
        return _prefix_stays_behind(pts_s, pts_o, half_sum, config)
    return _prefix_stays_behind(pts_o, pts_s, half_sum, config)


def _clip_joining_start(
    poly: Polygon,
    direction: np.ndarray,
    lengths: list[float],
    min_area: float,
    config: RegionConfig,
) -> Polygon | None:
    u = _unit(direction)
    if u is None:
        return None
    v = np.array([-u[1], u[0]], dtype=np.float64)
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)
    p = coords @ u
    q = coords @ v
    p_min = float(np.min(p))
    p_max = float(np.max(p))
    q_lo = float(np.min(q)) - 1.0
    q_hi = float(np.max(q)) + 1.0
    span = p_max - p_min
    if span <= 1e-9:
        return None
    best: Polygon | None = None
    for length in lengths:
        take = min(float(length), span)
        p_hi = p_min + take
        corners = np.array(
            [
                p_min * u + q_lo * v,
                p_hi * u + q_lo * v,
                p_hi * u + q_hi * v,
                p_min * u + q_hi * v,
            ],
            dtype=np.float64,
        )
        clipped = poly.intersection(Polygon(corners))
        candidate = geometry.largest_polygon(shapely.make_valid(clipped))
        if candidate is None or candidate.area <= config.min_region_area_m2:
            continue
        if best is None or candidate.area > best.area:
            best = candidate
        if candidate.area >= min_area:
            return candidate
        if take >= span - 1e-9:
            break
    return best


def joining_region(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    opponent: int,
    opponent_route: np.ndarray,
) -> np.ndarray | None:
    """Short area where two paths that end up in the same lane start to overlap.

    It begins where the bodies can no longer be side by side, not at the point
    where the map joins the lanes, and it is short so that the time between the
    first body leaving and the second one entering is the real gap.

    The two agents must come from different places and then share a path for a
    while. If the one in front was already past the joining point when first
    observed, the area starts where its body was then. ``None`` when one simply
    follows the other in the same lane from the start, or when the paths touch
    at a shallow angle and part again (that is ``crossing_region``).
    """
    cfg = DEFAULT_CONFIG
    sweep_s, pts_s = _sweep_for_route(ctx, subject, subject_route, cfg)
    sweep_o, pts_o = _sweep_for_route(ctx, opponent, opponent_route, cfg)
    if sweep_s is None or sweep_o is None or pts_s is None or pts_o is None:
        return None
    _len_s, width_s = geometry.agent_size(ctx.scenario.agents, int(subject))
    len_o, width_o = geometry.agent_size(ctx.scenario.agents, int(opponent))
    # Same path from the first observed sample (ordinary following) is not a
    # join: the bodies were already unable to be side by side.  A shared lane
    # that has several entry lanes is the exception when the routes really
    # arrive from different approach lanes (a merge).
    if _paths_already_share_start(ctx, subject, pts_s, opponent, pts_o, width_s, width_o, cfg):
        return None
    common = shapely.make_valid(sweep_s.intersection(sweep_o))
    components = _polygon_components(common, 1e-6)
    if not components:
        return None
    ranked: list[tuple[tuple[float, float], Polygon]] = []
    for comp in components:
        s_s = _component_route_s(pts_s, comp)
        s_o = _component_route_s(pts_o, comp)
        ranked.append(((max(s_s, s_o), s_s + s_o), comp))
    ranked.sort(key=lambda item: (item[0], -float(item[1].area)))
    first = ranked[0][1]
    if first.area < cfg.min_region_area_m2:
        return None
    # Paths joining one lane must actually travel the same way through the
    # common area; crossing/opposing paths are crossing_region's job.
    centroid = np.asarray([first.centroid.x, first.centroid.y], dtype=np.float64)
    s_s_mid = _polyline_project(pts_s, centroid)[0]
    s_o_mid = _polyline_project(pts_o, centroid)[0]
    tan_s = _polyline_tangent(pts_s, s_s_mid)
    tan_o = _polyline_tangent(pts_o, s_o_mid)
    if tan_s is None or tan_o is None:
        return None
    if float(tan_s @ tan_o) < np.cos(cfg.merging_heading_max_rad):
        return None
    # Clip a short slice from the upstream end of the shared corridor.  Use
    # the average route direction there so neither route biases the slice.
    s_cent = _polyline_project(pts_s, centroid)[0]
    t_s = _polyline_tangent(pts_s, s_cent)
    s_cent_o = _polyline_project(pts_o, centroid)[0]
    t_o = _polyline_tangent(pts_o, s_cent_o)
    if t_s is None or t_o is None:
        return None
    direction = _unit(t_s + t_o)
    if direction is None:
        direction = t_s
    cap = max(cfg.joining_length_m, float(len_o))
    lengths: list[float] = []
    length = cfg.joining_length_m
    while length < cap - 1e-9:
        lengths.append(length)
        length *= 2.0
    lengths.append(cap)
    result = _clip_joining_start(
        first,
        direction,
        lengths,
        cfg.min_region_area_m2,
        cfg,
    )
    if result is None or result.area < cfg.min_region_area_m2:
        return None
    return _polygon_array(result)


def crosswalk_region(
    ctx: ScenarioContext,
    crosswalk_id: int,
    subject: int,
    subject_route: np.ndarray,
) -> np.ndarray | None:
    """Part of a crosswalk swept by the subject, or ``None`` if it is not crossed."""
    cfg = DEFAULT_CONFIG
    raw = ctx.scenario.map.crosswalks.get(int(crosswalk_id))
    if raw is None:
        return None
    coords = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
    if coords.shape[0] < 3 or not np.isfinite(coords).all():
        return None
    crosswalk = shapely.make_valid(Polygon(coords))
    if not isinstance(crosswalk, Polygon) or crosswalk.is_empty or crosswalk.area <= 0.0:
        crosswalk = geometry.largest_polygon(crosswalk)
        if crosswalk is None:
            return None
    sweep, _ = _sweep_for_route(ctx, subject, subject_route, cfg)
    if sweep is None:
        return None
    common = shapely.make_valid(crosswalk.intersection(sweep))
    poly = geometry.largest_polygon(common)
    if poly is None or poly.area < cfg.min_region_area_m2:
        return None
    return _polygon_array(poly)
