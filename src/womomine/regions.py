"""Where two agents' paths overlap.

This module answers only "which area do both bodies need". Whether anybody
reacted, who has priority and which event type applies are decided elsewhere.
All regions are (P,2) polygons accepted by ``evidence.assess_opponent``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon

from womomine import geometry, route_extension
from womomine.context import ScenarioContext


@dataclass(frozen=True)
class RegionConfig:
    """Thresholds and extension lengths with units and rationale."""

    # Below this observed arclength there is no reliable travel direction.
    min_motion_m: float = 0.5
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
    same_start_max_rad: float = np.pi / 4.0
    start_direction_window_m: float = 2.0
    # Looking back from the leading route's start: one 9 s observation at up
    # to ~13 m/s plus a margin, so a follower present in the observation is
    # covered even when the leader starts near the end of its observed path.
    backward_extension_m: float = 120.0
    # Cap for backward branches at lanes with several entry lanes.
    max_backward_paths: int = 16
    # Two agents share a road when, for a stretch of this length, they drive
    # along the same centre line in the same direction. Paths crossing at a
    # shallow angle overlap for longer than that but never line up, whereas a
    # merge followed by an early turn off, or a roundabout, does line up.
    same_road_min_m: float = 8.0
    same_road_offset_fraction: float = 0.6  # of the combined half widths
    same_road_max_angle_rad: float = np.deg2rad(8.0)
    same_road_chord_m: float = 4.0  # directions are taken over this length
    same_road_step_m: float = 1.0
    def __hash__(self) -> int:
        cached = getattr(self, "_hash_cache", None)
        if cached is not None:
            return cached
        value = hash(
            tuple(getattr(self, name) for name in self.__dataclass_fields__)
        )
        object.__setattr__(self, "_hash_cache", value)
        return value




DEFAULT_CONFIG = RegionConfig()


@dataclass(frozen=True)
class AgentRoute:
    points: np.ndarray  # (P,2)
    observed_length: float  # arclength of the part that was really driven
    lane_ids: tuple[int, ...]  # lanes of the extension; empty when straight ahead


# ---------------------------------------------------------------------------
# Polyline and polygon helpers


def _start_direction(points: np.ndarray, window_m: float = 2.0) -> np.ndarray | None:
    """Robust travel direction over the first approximately ``window_m``."""
    if len(points) < 2:
        return None
    cumulative = 0.0
    for k in range(1, len(points)):
        cumulative += float(np.linalg.norm(points[k] - points[k - 1]))
        if cumulative >= window_m or k == len(points) - 1:
            u = geometry.unit(points[k] - points[0])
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
    arclengths, _distances = geometry.polyline_arclengths(points, coords)
    return float(np.min(arclengths))


# ---------------------------------------------------------------------------
# Routes


def _observed_polyline(
    ctx: ScenarioContext, agent: int, config: RegionConfig
) -> tuple[np.ndarray, float, int, int] | None:
    res = geometry.observed_run_for(ctx, int(agent))
    if res is None:
        return None
    start, end, pts, length = res
    if len(pts) < 2:
        return None
    length = float(length)
    if length < config.min_motion_m:
        return None
    return pts, length, start, end


def agent_routes(ctx: ScenarioContext, agent: int) -> list[AgentRoute]:
    """Observed path of an agent with every plausible lane extension.

    The extension comes from ``ctx.future_paths`` (cached per agent and step),
    which is the shared lane-following implementation. ``future_paths`` starts
    at a given step, so it is called at the end of the observed run and the
    observed part is prepended; this keeps the full observed path while still
    reusing its lane extension and branching. A maneuver already carries the
    better ``route`` of its own agent. Several routes mean the observation does
    not tell which way the agent goes; the caller sees that instead of one
    silent guess. Empty when the agent never moves enough to have a direction.
    """
    idx = int(agent)
    return list(
        ctx.memo(
            ("regions.agent_routes", idx, DEFAULT_CONFIG),
            lambda: _agent_routes(ctx, idx, DEFAULT_CONFIG),
        )
    )


def _agent_routes(ctx: ScenarioContext, agent: int, cfg: RegionConfig) -> list[AgentRoute]:
    agent = int(agent)
    n_agents = len(ctx.scenario.agents.ids)
    if agent < 0 or agent >= n_agents:
        return []
    observed = _observed_polyline(ctx, agent, cfg)
    if observed is None:
        return []
    points, observed_length, _run_start, run_end = observed
    heading = float(ctx.heading64(int(agent))[int(run_end)])
    if not np.isfinite(heading) and points.shape[0] >= 2:
        delta = points[-1] - points[-2]
        if float(np.linalg.norm(delta)) > 1e-9:
            heading = float(np.arctan2(delta[1], delta[0]))
    routes: list[AgentRoute] = []
    for candidate in ctx.future_paths(agent, int(run_end)):
        raw = np.asarray(getattr(candidate, "points", candidate), dtype=np.float64).reshape(-1, 2)
        if raw.shape[0] == 0:
            continue
        ddx = float(raw[0, 0]) - float(points[-1, 0])
        ddy = float(raw[0, 1]) - float(points[-1, 1])
        starts_at_end = math.sqrt(ddx * ddx + ddy * ddy) <= 1e-3
        if starts_at_end and raw.shape[0] >= 2:
            # future_paths already joined the candidate to the observation with
            # route_extension; only remove the duplicated join point.
            full = np.vstack([points, raw[1:]])
        else:
            remaining = (
                geometry.polyline_length(raw) if raw.shape[0] >= 2 else 0.0
            )
            full = route_extension.extend_along(points, heading, raw, remaining)
        if full.shape[0] >= 2:
            fd = np.diff(full, axis=0)
            keep = np.ones(full.shape[0], dtype=bool)
            keep[1:] = np.sqrt(fd[:, 0] * fd[:, 0] + fd[:, 1] * fd[:, 1]) > 1e-9
            full = full[keep]
        if full.shape[0] < 2:
            continue
        lane_ids = tuple(int(v) for v in (getattr(candidate, "lane_ids", None) or ()))
        routes.append(
            AgentRoute(
                points=full,
                observed_length=float(observed_length),
                lane_ids=lane_ids,
            )
        )
    return routes


# ---------------------------------------------------------------------------
# Regions


def _sweep_polygon(
    ctx: ScenarioContext,
    agent: int,
    points: np.ndarray,
    config: RegionConfig,
) -> Polygon | None:
    length, width = geometry.agent_size(ctx.scenario.agents, int(agent))
    return geometry.swept_path(
        points,
        0.5 * length,
        0.5 * width,
        config.path_buffer_quad_segs,
    )


def _sweep_for_route(
    ctx: ScenarioContext,
    agent: int,
    route: Any,
    config: RegionConfig,
) -> tuple[Polygon | None, np.ndarray | None]:
    points = geometry.route_points(route)
    if points is None:
        return None, None
    poly = ctx.memo(
        ("regions.sweep", int(agent), points, config),
        lambda: _sweep_polygon(ctx, int(agent), points, config),
    )
    return poly, points


def _buffer_pieces(
    pieces: list[np.ndarray],
    half_w: float,
    config: RegionConfig,
) -> Any | None:
    polys: list[Polygon] = []
    for piece in pieces:
        poly = geometry.swept_path(piece, 0.0, float(half_w), config.path_buffer_quad_segs)
        if poly is not None and not poly.is_empty:
            polys.append(poly)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    return shapely.union_all(polys)


def _pair_sweeps(
    ctx: ScenarioContext,
    subject: int,
    pts_s: np.ndarray,
    opponent: int,
    pts_o: np.ndarray,
    config: RegionConfig,
    *,
    ext_s: np.ndarray | None = None,
    ext_o: np.ndarray | None = None,
    half_w_s: float | None = None,
    half_w_o: float | None = None,
) -> tuple[Any | None, Any | None]:
    """Sweeps restricted to the parts of each path near the other path.

    Parts farther than the summed half widths cannot contribute to the
    intersection, so buffering only the near pieces gives the same overlap.
    """
    if half_w_s is None or half_w_o is None:
        len_s, width_s = geometry.agent_size(ctx.scenario.agents, int(subject))
        len_o, width_o = geometry.agent_size(ctx.scenario.agents, int(opponent))
        half_w_s = 0.5 * float(width_s)
        half_w_o = 0.5 * float(width_o)
    else:
        len_s = len_o = 0.0
    if ext_s is None or ext_o is None:
        ext_s = geometry.extend_path_ends(pts_s, 0.5 * float(len_s))
        ext_o = geometry.extend_path_ends(pts_o, 0.5 * float(len_o))
    if ext_s is None or ext_o is None:
        return None, None
    limit = half_w_s + half_w_o + 1e-5
    pieces_s = geometry.clip_polyline_near(ext_s, ext_o, limit)
    pieces_o = geometry.clip_polyline_near(ext_o, ext_s, limit)
    if not pieces_s or not pieces_o:
        return None, None
    return (
        _buffer_pieces(pieces_s, half_w_s, config),
        _buffer_pieces(pieces_o, half_w_o, config),
    )


def route_sweep(
    ctx: ScenarioContext,
    agent: int,
    route: np.ndarray,
) -> object | None:
    """Body-width sweep polygon of one route (shared cache with crossing regions)."""
    cfg = DEFAULT_CONFIG
    pts = geometry.route_points(route)
    if pts is None:
        return None
    sweep, _ = _sweep_for_route(ctx, int(agent), pts, cfg)
    return sweep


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
    pts_s = geometry.route_points(subject_route)
    pts_o = geometry.route_points(opponent_route)
    if pts_s is None or pts_o is None:
        return None
    s_idx, o_idx = int(subject), int(opponent)
    return ctx.memo(
        ("regions.crossing", s_idx, pts_s, o_idx, pts_o, cfg),
        lambda: _crossing_region(ctx, s_idx, pts_s, o_idx, pts_o, cfg),
    )


def _route_sweep_bounds(
    ctx: ScenarioContext,
    agent: int,
    points: np.ndarray,
    config: RegionConfig,
) -> tuple[float, float, float, float] | None:
    if points.shape[0] < 2:
        return None
    length, width = geometry.agent_size(ctx.scenario.agents, int(agent))
    # Superset of the swept corridor: the path is extended by half a body
    # length at each end, then buffered by half a body width.
    pad = 0.5 * (float(length) + float(width)) + 1e-3
    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    return (
        float(mins[0]) - pad,
        float(mins[1]) - pad,
        float(maxs[0]) + pad,
        float(maxs[1]) + pad,
    )


def _route_sweep_bounds_cached(
    ctx: ScenarioContext,
    agent: int,
    points: np.ndarray,
    config: RegionConfig,
) -> tuple[float, float, float, float] | None:
    return ctx.memo(
        ("regions.sweep_bounds", int(agent), points, config),
        lambda: _route_sweep_bounds(ctx, int(agent), points, config),
    )


def _bounds_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _routes_could_overlap(
    ctx: ScenarioContext,
    subject: int,
    pts_s: np.ndarray,
    opponent: int,
    pts_o: np.ndarray,
) -> bool:
    """Necessary condition for two body-width swept paths to overlap.

    The sweeps extend each path by half a body length at both ends and buffer
    it by half the body width.  If the extended polylines are farther apart
    than the summed half widths, the buffers cannot intersect; pairs that are
    close enough are left to the exact polygon intersection.
    """
    length_s, width_s = geometry.agent_size(ctx.scenario.agents, int(subject))
    length_o, width_o = geometry.agent_size(ctx.scenario.agents, int(opponent))
    ext_s = geometry.extend_path_ends(pts_s, 0.5 * float(length_s))
    ext_o = geometry.extend_path_ends(pts_o, 0.5 * float(length_o))
    if ext_s is None or ext_o is None:
        return False
    margin = 0.5 * (float(width_s) + float(width_o)) + 1e-6
    return geometry.polylines_within_distance(ext_s, ext_o, margin)


def _crossing_region(
    ctx: ScenarioContext,
    subject: int,
    pts_s: np.ndarray,
    opponent: int,
    pts_o: np.ndarray,
    cfg: RegionConfig,
) -> np.ndarray | None:
    bounds_s = _route_sweep_bounds_cached(ctx, subject, pts_s, cfg)
    bounds_o = _route_sweep_bounds_cached(ctx, opponent, pts_o, cfg)
    if (
        bounds_s is None
        or bounds_o is None
        or not _bounds_overlap(bounds_s, bounds_o)
    ):
        return None
    length_s, width_s = geometry.agent_size(ctx.scenario.agents, int(subject))
    length_o, width_o = geometry.agent_size(ctx.scenario.agents, int(opponent))
    ext_s = geometry.extend_path_ends(pts_s, 0.5 * float(length_s))
    ext_o = geometry.extend_path_ends(pts_o, 0.5 * float(length_o))
    if ext_s is None or ext_o is None:
        return None
    margin = 0.5 * (float(width_s) + float(width_o)) + 1e-6
    if not geometry.polylines_within_distance(ext_s, ext_o, margin):
        return None
    sweep_s, sweep_o = _pair_sweeps(
        ctx, subject, pts_s, opponent, pts_o, cfg
    )
    if sweep_s is None or sweep_o is None:
        return None
    common = sweep_s.intersection(sweep_o)
    if not common.is_valid:
        common = shapely.make_valid(common)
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


def _lane_point(graph: Any, lane_id: int, s: float) -> np.ndarray:
    xy, _ = graph.point_at(lane_id, float(s))
    return np.asarray(xy, dtype=np.float64)


def _lane_start_backward_direction(lane: Any) -> np.ndarray | None:
    center = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    for k in range(len(center) - 1):
        u = geometry.unit(center[k + 1] - center[k])
        if u is not None:
            return -u
    return None


def _lane_matches_start(
    graph: Any,
    lane_id: int,
    start: np.ndarray,
    direction: np.ndarray | None,
    config: RegionConfig,
) -> float | None:
    s, offset = graph.project(lane_id, start)
    distance = abs(float(offset))
    if not np.isfinite(s) or not np.isfinite(distance):
        return None
    if distance > config.lane_max_lateral_m:
        return None
    if direction is not None:
        _xy, heading = graph.point_at(lane_id, float(s))
        if not np.isfinite(heading):
            return None
        tangent = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
        if float(np.clip(direction @ tangent, -1.0, 1.0)) < np.cos(config.same_start_max_rad):
            return None
    return distance


def _lane_at_route_start(
    ctx: ScenarioContext,
    agent: int,
    points: np.ndarray,
    direction: np.ndarray | None,
    config: RegionConfig,
) -> int | None:
    """Lane that the route starts on, from the lane track or map fallback."""
    map_lanes = ctx.scenario.map.lanes
    start = points[0]
    track = ctx.lane_track(int(agent))
    lane_arr = np.asarray(track.lane_id).reshape(-1)
    interp = ctx.interp
    xy = np.asarray(interp.xy[int(agent)], dtype=np.float64)
    valid = (
        np.asarray(interp.valid[int(agent)], dtype=bool)
        & np.isfinite(xy).all(axis=-1)
        & (lane_arr[: len(xy)] >= 0)
    )
    if np.any(valid):
        steps = np.flatnonzero(valid)
        distances = np.linalg.norm(xy[steps] - start, axis=1)
        k = int(np.argmin(distances))
        if float(distances[k]) <= config.lane_max_lateral_m:
            lane_id = int(lane_arr[int(steps[k])])
            if lane_id in map_lanes and (
                _lane_matches_start(ctx.lane_graph, lane_id, start, direction, config) is not None
            ):
                return lane_id

    graph = ctx.lane_graph
    best: tuple[float, int] | None = None
    for raw_lid, lane in map_lanes.items():
        lid = int(raw_lid)
        center = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
        if center.shape[0] == 0:
            continue
        margin = config.lane_max_lateral_m
        if (
            start[0] < float(np.min(center[:, 0])) - margin
            or start[0] > float(np.max(center[:, 0])) + margin
            or start[1] < float(np.min(center[:, 1])) - margin
            or start[1] > float(np.max(center[:, 1])) + margin
        ):
            continue
        distance = _lane_matches_start(graph, lid, start, direction, config)
        if distance is not None and (best is None or distance < best[0]):
            best = (distance, lid)
    return None if best is None else best[1]


def _append_shifted(
    back_points: list[np.ndarray],
    start: np.ndarray,
    direction: np.ndarray,
    length: float,
    step: float,
) -> None:
    if length <= 1e-9 or direction is None:
        return
    n = max(1, int(np.ceil(length / step)))
    for k in range(1, n + 1):
        point = start + direction * (length * k / n)
        if float(np.linalg.norm(point - back_points[-1])) > 1e-9:
            back_points.append(point)


def _backward_extension_paths(
    ctx: ScenarioContext,
    agent: int,
    points: np.ndarray,
    config: RegionConfig,
) -> list[np.ndarray]:
    """Paths from upstream of the route start, ordered far end -> route start.

    The leading route is extended backward along its lane. Lanes with several
    entry lanes produce one path per upstream lane. When the route is off-lane
    or the upstream lane is unknown, the extension goes straight backward.
    """
    start = points[0]
    direction = _start_direction(points, config.start_direction_window_m)
    step = max(config.lane_sample_step_m, 0.1)
    budget = float(config.backward_extension_m)
    lane_id = _lane_at_route_start(ctx, agent, points, direction, config)
    if lane_id is None or direction is None:
        back_points = [start.copy()]
        _append_shifted(
            back_points, start, -direction if direction is not None else None, budget, step
        )
        return [np.asarray(list(reversed(back_points)), dtype=np.float64)]

    graph = ctx.lane_graph
    map_lanes = ctx.scenario.map.lanes
    lane_lengths: dict[int, float] = {}

    def lane_length(lid: int) -> float:
        if lid not in lane_lengths:
            lane = map_lanes[lid]
            lane_lengths[lid] = geometry.polyline_length(lane.centerline)
        return lane_lengths[lid]

    s_start, _ = graph.project(lane_id, start)
    leaves: list[list[np.ndarray]] = []
    # (lane, s to traverse down to 0, backward points near->far, visited, remaining)
    stack: list[tuple[int, float, list[np.ndarray], tuple[int, ...], float]] = [
        (lane_id, float(s_start), [start.copy()], (lane_id,), budget)
    ]
    while stack:
        if len(leaves) >= config.max_backward_paths:
            break
        lid, s_cur, back_points, visited, remaining = stack.pop()
        total = lane_length(lid)
        s_cur = float(np.clip(s_cur, 0.0, total))
        take = min(s_cur, remaining)
        if take > 1e-9:
            n = max(1, int(np.ceil(take / step)))
            ss = np.linspace(s_cur, s_cur - take, n + 1)
            for sv in ss[1:]:
                point = _lane_point(graph, lid, float(sv))
                if float(np.linalg.norm(point - back_points[-1])) > 1e-9:
                    back_points.append(point)
            remaining -= take
            s_cur -= take
        if remaining <= 1e-9 or s_cur > 1e-6:
            leaves.append(back_points)
            continue
        lane = map_lanes[lid]
        predecessors = [
            int(v)
            for v in lane.entry_lanes
            if int(v) in map_lanes and int(v) != lid and int(v) not in visited
        ]
        if predecessors:
            for pred in reversed(predecessors):
                stack.append(
                    (
                        pred,
                        lane_length(pred),
                        list(back_points),
                        visited + (pred,),
                        remaining,
                    )
                )
        else:
            backward_dir = _lane_start_backward_direction(lane)
            if backward_dir is None:
                backward_dir = -direction
            _append_shifted(back_points, back_points[-1], backward_dir, remaining, step)
            leaves.append(back_points)
    return [np.asarray(list(reversed(pts)), dtype=np.float64) for pts in leaves]


def _route_start_on_path(
    behind_points: np.ndarray,
    extended_path: np.ndarray,
    max_offset: float,
    config: RegionConfig,
) -> bool:
    u = _start_direction(behind_points, config.start_direction_window_m)
    if u is None:
        return False
    s, distance = geometry.polyline_project(extended_path, behind_points[0])
    if not np.isfinite(distance) or distance > max_offset:
        return False
    tangent = geometry.polyline_tangent(extended_path, s)
    if tangent is None:
        return False
    angle = float(np.arccos(np.clip(u @ tangent, -1.0, 1.0)))
    return angle <= config.same_start_max_rad


def _came_from_different_place(
    ctx: ScenarioContext,
    ahead_agent: int,
    ahead_points: np.ndarray,
    behind_agent: int,
    behind_points: np.ndarray,
    ahead_width: float,
    behind_width: float,
    config: RegionConfig,
) -> bool:
    """Whether the behind vehicle started off the leading route's approach.

    Following means its start position and direction lie on the leading route
    extended backward along the lane (within the combined body width). When
    several upstream lanes are possible, matching any one counts as following.
    A follower also drives through the place where the leader started; one that
    enters further on (another roundabout entry, say) does not.
    """
    max_offset = 0.5 * (ahead_width + behind_width)
    if geometry.polyline_project(behind_points, ahead_points[0])[1] > max_offset:
        return True
    for backtrack in _backward_extension_paths(ctx, ahead_agent, ahead_points, config):
        if _route_start_on_path(behind_points, backtrack, max_offset, config):
            return False
    return True


def _share_a_road(
    route: np.ndarray, other: np.ndarray, half_width: float, config: RegionConfig
) -> bool:
    """Whether both routes line up on one centre line for a while."""
    step = config.same_road_step_m
    samples = geometry.polyline_sample_positions(
        route, np.arange(0.0, geometry.polyline_length(route), step)
    )
    lag = int(round(config.same_road_chord_m / step))
    if len(samples) <= lag:
        return False
    s_other, offset = geometry.polyline_arclengths(other, samples)
    nearest = geometry.polyline_sample_positions(other, s_other)
    chord, chord_other = samples[lag:] - samples[:-lag], nearest[lag:] - nearest[:-lag]
    norms = np.linalg.norm(chord, axis=1) * np.linalg.norm(chord_other, axis=1)
    aligned = np.sum(chord * chord_other, axis=1) >= norms * np.cos(config.same_road_max_angle_rad)
    aligned &= norms > 1e-9
    close = offset <= config.same_road_offset_fraction * half_width
    lined_up = aligned & close[lag:] & close[:-lag]
    return any(
        (b - a + lag) * step >= config.same_road_min_m for a, b in geometry.true_runs(lined_up)
    )


def _clip_joining_start(
    poly: Polygon,
    direction: np.ndarray,
    lengths: list[float],
    min_area: float,
    config: RegionConfig,
) -> Polygon | None:
    u = geometry.unit(direction)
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
    *,
    known_join: bool = False,
) -> np.ndarray | None:
    """Short area where two paths that end up in the same lane start to overlap.

    It begins where the bodies can no longer be side by side, not at the point
    where the map joins the lanes, and it is short so that the time between the
    first body leaving and the second one entering is the real gap.

    Two questions separate a merge or lane change from following and from a
    shallow crossing:

    1. Did they come from different places? The leading route is extended
       backward along its lane before the observation start (branching over
       all upstream lanes, or straight backward when off-lane). If the
       trailing vehicle's start position and direction lie on that extension
       within the combined body width, it was simply following: ``None``.
    2. Do they then use the same road? Somewhere both must follow the same
       centre line in the same direction; paths that touch at a shallow angle
       and part again give ``None``.

    With ``known_join`` the caller has the answer to both from ``maneuvers``
    (the two merge at one site from different lanes, or one changes into the
    lane of the other), so only the place is determined here. Shape alone knows
    less: a merge completed just before observation ends hardly lines up.

    If the leading vehicle was already past the joining point when first
    observed, the area starts where its body was then.
    """
    cfg = DEFAULT_CONFIG
    pts_s = geometry.route_points(subject_route)
    pts_o = geometry.route_points(opponent_route)
    if pts_s is None or pts_o is None:
        return None
    s_idx, o_idx = int(subject), int(opponent)
    return ctx.memo(
        ("regions.joining", s_idx, pts_s, o_idx, pts_o, bool(known_join), cfg),
        lambda: _joining_region(
            ctx, s_idx, pts_s, o_idx, pts_o, known_join=bool(known_join), cfg=cfg
        ),
    )


def _joining_region(
    ctx: ScenarioContext,
    subject: int,
    pts_s: np.ndarray,
    opponent: int,
    pts_o: np.ndarray,
    *,
    known_join: bool,
    cfg: RegionConfig,
) -> np.ndarray | None:
    bounds_s = _route_sweep_bounds_cached(ctx, subject, pts_s, cfg)
    bounds_o = _route_sweep_bounds_cached(ctx, opponent, pts_o, cfg)
    if (
        bounds_s is None
        or bounds_o is None
        or not _bounds_overlap(bounds_s, bounds_o)
    ):
        return None
    len_s, width_s = geometry.agent_size(ctx.scenario.agents, int(subject))
    len_o, width_o = geometry.agent_size(ctx.scenario.agents, int(opponent))
    ext_s = geometry.extend_path_ends(pts_s, 0.5 * float(len_s))
    ext_o = geometry.extend_path_ends(pts_o, 0.5 * float(len_o))
    if ext_s is None or ext_o is None:
        return None
    margin = 0.5 * (float(width_s) + float(width_o)) + 1e-6
    if not geometry.polylines_within_distance(ext_s, ext_o, margin):
        return None
    sweep_s, sweep_o = _pair_sweeps(
        ctx,
        subject,
        pts_s,
        opponent,
        pts_o,
        cfg,
        ext_s=ext_s,
        ext_o=ext_o,
        half_w_s=0.5 * float(width_s),
        half_w_o=0.5 * float(width_o),
    )
    if sweep_s is None or sweep_o is None:
        return None
    common = sweep_s.intersection(sweep_o)
    if not common.is_valid:
        common = shapely.make_valid(common)
    components = _polygon_components(common, cfg.min_region_area_m2)
    if not components:
        return None
    ranked: list[tuple[tuple[float, float], Polygon, float, float]] = []
    for comp in components:
        s_s = _component_route_s(pts_s, comp)
        s_o = _component_route_s(pts_o, comp)
        ranked.append(((max(s_s, s_o), s_s + s_o), comp, s_s, s_o))
    ranked.sort(key=lambda item: (item[0], -float(item[1].area)))
    _score, first, s_s_first, s_o_first = ranked[0]

    if not known_join:
        if s_s_first <= s_o_first:
            ahead_agent, ahead_pts, ahead_width = int(subject), pts_s, width_s
            behind_agent, behind_pts, behind_width = int(opponent), pts_o, width_o
        else:
            ahead_agent, ahead_pts, ahead_width = int(opponent), pts_o, width_o
            behind_agent, behind_pts, behind_width = int(subject), pts_s, width_s
        if not _came_from_different_place(
            ctx,
            ahead_agent,
            ahead_pts,
            behind_agent,
            behind_pts,
            ahead_width,
            behind_width,
            cfg,
        ):
            return None
        if not _share_a_road(pts_s, pts_o, 0.5 * (width_s + width_o), cfg):
            return None

    centroid = np.asarray([first.centroid.x, first.centroid.y], dtype=np.float64)
    s_cent_s = geometry.polyline_project(pts_s, centroid)[0]
    s_cent_o = geometry.polyline_project(pts_o, centroid)[0]
    t_s = geometry.polyline_tangent(pts_s, s_cent_s)
    t_o = geometry.polyline_tangent(pts_o, s_cent_o)
    if t_s is None or t_o is None:
        return None
    direction = geometry.unit(t_s + t_o)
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
    pts = geometry.route_points(subject_route)
    if pts is None:
        return None
    cid, s_idx = int(crosswalk_id), int(subject)
    return ctx.memo(
        ("regions.crosswalk", cid, s_idx, pts, cfg),
        lambda: _crosswalk_region(ctx, cid, s_idx, pts, cfg),
    )


def _crosswalk_polygon(ctx: ScenarioContext, crosswalk_id: int) -> Polygon | None:
    cid = int(crosswalk_id)

    def build() -> Polygon | None:
        raw = ctx.scenario.map.crosswalks.get(cid)
        if raw is None:
            return None
        coords = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
        if coords.shape[0] < 3 or not np.isfinite(coords).all():
            return None
        crosswalk = shapely.make_valid(Polygon(coords))
        if not isinstance(crosswalk, Polygon) or crosswalk.is_empty or crosswalk.area <= 0.0:
            crosswalk = geometry.largest_polygon(crosswalk)
        if crosswalk is None or crosswalk.is_empty or crosswalk.area <= 0.0:
            return None
        return crosswalk

    return ctx.memo(("regions.crosswalk_polygon", cid), build)


def _crosswalk_region(
    ctx: ScenarioContext,
    crosswalk_id: int,
    subject: int,
    pts: np.ndarray,
    cfg: RegionConfig,
) -> np.ndarray | None:
    crosswalk = _crosswalk_polygon(ctx, crosswalk_id)
    if crosswalk is None:
        return None
    bounds = _route_sweep_bounds_cached(ctx, subject, pts, cfg)
    if bounds is None:
        return None
    cw_bounds = tuple(float(v) for v in crosswalk.bounds)
    if not _bounds_overlap(bounds, cw_bounds):
        return None
    sweep, _ = _sweep_for_route(ctx, subject, pts, cfg)
    if sweep is None:
        return None
    common = shapely.make_valid(crosswalk.intersection(sweep))
    poly = geometry.largest_polygon(common)
    if poly is None or poly.area < cfg.min_region_area_m2:
        return None
    return _polygon_array(poly)
