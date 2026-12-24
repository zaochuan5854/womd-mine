"""A3: yielding to pedestrians/cyclists when turning at an intersection.

Definition (docs/event_spec.md 4.A3): the subject turns left or right and meets
a pedestrian or cyclist that crosses (or is trying to cross) its path between
the stop line and the crosswalk on the far side of the turn.

This detector only decides *who* meets *where*.  Turn recognition comes from
``maneuvers.turns.find_turns``; conflict regions come from ``regions``; evidence,
passage order and outcome come from ``encounter`` / ``evidence``; the signal
control recorded on the event comes from ``right_of_way.turn_signal_control``.
It does not decide whether a motion change was caused by an opponent, nor does
it filter on the signal state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from womomine import geometry, kinematics, regions
from womomine.context import ScenarioContext
from womomine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    condition_near_miss,
    evidence_near_misses,
)
from womomine.events import ConflictLocation, Event, EventType, NearMiss
from womomine.maneuvers.turns import Turn, TurnDirection, find_turns
from womomine.right_of_way import turn_signal_control
from womomine.types import AgentType

DT = kinematics.DT
N_STEPS = kinematics.N_STEPS


@dataclass(frozen=True)
class A3Config:
    """Thresholds for the A3-only conditions, with units and rationale.

    Movement and crossing-direction thresholds decide whether an opponent is
    crossing or trying to cross.  Arrival time, passage order and whether a
    motion change was caused by the opponent are left to ``evidence``.
    """

    # Opponent must actually move (a stationary person is not trying to cross).
    min_motion_m: float = 0.5  # same scale as regions' minimum route length
    moving_speed_mps: float = 0.25  # below noise of observed 10 Hz positions
    # Direction toward the crossing region.
    approach_cos: float = 0.30  # within ~72 degrees of the shortest way in
    # Crossing direction relative to the subject's path: exclude parallel
    # walkers on the sidewalk (within 30 degrees of the subject tangent).
    min_crossing_angle_deg: float = 30.0
    # A pedestrian/cyclist waiting or walking toward a crosswalk strip must be
    # on that crosswalk (within this edge tolerance) or, for off-crosswalk
    # crossings, within this distance of the conflict strip.  People on the
    # sidewalk far from the crossing are not trying to cross it.
    crosswalk_edge_buffer_m: float = 1.0
    roadway_approach_max_m: float = 5.0
    # Right-turn hook cyclist: same heading as the subject's approach and on
    # its right side (left-positive lateral coordinate below -this value).
    cyclist_same_direction_deg: float = 45.0
    cyclist_right_side_min_m: float = 0.4
    # Group roadway candidates whose crossing regions overlap or are this close.
    same_place_centroid_m: float = 3.0
    same_place_overlap_ratio: float = 0.3
    # A roadway conflict region mostly inside a map crosswalk belongs to that
    # crosswalk's place, not to the off-crosswalk roadway place.
    roadway_crosswalk_overlap_ratio: float = 0.5


DEFAULT_CONFIG = A3Config()


@dataclass
class _Place:
    """One meeting place in a turn: a crosswalk or an off-crosswalk spot."""

    location: ConflictLocation
    polygon: Polygon
    candidates: list[OpponentCandidate]


@dataclass
class _Observed:
    steps: np.ndarray
    xy: np.ndarray
    unit_velocity: np.ndarray  # (T,2), zero where speed is unusable
    speed: np.ndarray  # (T,)
    displacement: float = 0.0
    max_speed: float = 0.0
    minx: float = float("nan")
    maxx: float = float("nan")
    miny: float = float("nan")
    maxy: float = float("nan")


def _polygon(region: np.ndarray) -> Polygon:
    poly = Polygon(np.asarray(region, dtype=np.float64).reshape(-1, 2))
    if not poly.is_valid:
        poly = poly.buffer(0)
    largest = geometry.largest_polygon(poly)
    return largest if largest is not None else poly


def _region_polygon(ctx: ScenarioContext, region: np.ndarray) -> Polygon:
    return ctx.memo(
        ("detectors.a3.region_polygon", region),
        lambda: _polygon(region),
    )


def _region_rings(
    ctx: ScenarioContext, region: np.ndarray
) -> geometry.PolygonRings | None:
    return ctx.memo(
        ("detectors.a3.region_rings", region),
        lambda: geometry.prepare_polygon(_region_polygon(ctx, region)),
    )


def _crosswalk_rings(
    ctx: ScenarioContext, cid: int
) -> geometry.PolygonRings | None:
    return ctx.memo(
        ("detectors.a3.crosswalk_rings", int(cid)),
        lambda: (
            geometry.prepare_polygon(poly)
            if (poly := _crosswalk_polygon(ctx, cid)) is not None
            else None
        ),
    )


def _crosswalk_polygon(ctx: ScenarioContext, cid: int) -> Polygon | None:
    raw = ctx.scenario.map.crosswalks.get(int(cid))
    if raw is None:
        return None
    coords = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
    if coords.shape[0] < 3 or not np.isfinite(coords).all():
        return None
    return ctx.memo(
        ("detectors.a3.crosswalk_polygon", int(cid)),
        lambda: _polygon(coords),
    )


def _map_crosswalk_polygons(ctx: ScenarioContext) -> tuple[Polygon, ...]:
    def build() -> tuple[Polygon, ...]:
        polys: list[Polygon] = []
        crosswalks = getattr(getattr(ctx.scenario, "map", None), "crosswalks", {}) or {}
        for raw in crosswalks.values():
            coords = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
            if coords.shape[0] < 3 or not np.isfinite(coords).all():
                continue
            polys.append(_polygon(coords))
        return tuple(polys)

    return ctx.memo(("detectors.a3.map_crosswalk_polygons",), build)


def _lines_could_overlap(
    ctx: ScenarioContext,
    subject: int,
    subject_pts: np.ndarray,
    other: int,
    other_pts: np.ndarray,
) -> bool:
    """Necessary condition for two body-width route sweeps to overlap."""
    _, ws = geometry.agent_size(ctx.scenario.agents, int(subject))
    _, wo = geometry.agent_size(ctx.scenario.agents, int(other))
    margin = 0.5 * (ws + wo) + 1e-6
    if subject_pts.shape[0] < 2 or other_pts.shape[0] < 2:
        return False
    a = subject_pts[:, 0].min() - margin
    b = subject_pts[:, 0].max() + margin
    c = subject_pts[:, 1].min() - margin
    d = subject_pts[:, 1].max() + margin
    if (
        other_pts[:, 0].max() < a
        or other_pts[:, 0].min() > b
        or other_pts[:, 1].max() < c
        or other_pts[:, 1].min() > d
    ):
        return False
    try:
        return float(LineString(subject_pts).distance(LineString(other_pts))) <= margin
    except (TypeError, ValueError):
        return False


def _observe(ctx: ScenarioContext, agent: int) -> _Observed | None:
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool)
    xy_all = np.asarray(interp.xy[agent], dtype=np.float64)
    finite_xy = np.isfinite(xy_all).all(axis=1)
    steps = np.flatnonzero(valid & finite_xy)
    if steps.size == 0:
        return None
    xy = xy_all[steps]
    vel = np.asarray(interp.vel[agent, steps], dtype=np.float64)
    finite_v = np.isfinite(vel).all(axis=1)
    speed = np.zeros(steps.size, dtype=np.float64)
    speed[finite_v] = np.linalg.norm(vel[finite_v], axis=1)
    unit = np.zeros_like(xy)
    moving = finite_v & (speed > 1e-9)
    unit[moving] = vel[moving] / speed[moving, None]
    displacement = (
        float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
        if steps.size >= 2
        else 0.0
    )
    max_speed = float(np.max(speed)) if speed.size else 0.0
    return _Observed(
        steps,
        xy,
        unit,
        speed,
        displacement,
        max_speed,
        float(xy[:, 0].min()),
        float(xy[:, 0].max()),
        float(xy[:, 1].min()),
        float(xy[:, 1].max()),
    )


def _observed(ctx: ScenarioContext, agent: int) -> _Observed | None:
    idx = int(agent)
    return ctx.memo(("detectors.a3.observed", idx), lambda: _observe(ctx, idx))


def _is_moving(obs: _Observed, cfg: A3Config) -> bool:
    if obs.steps.size < 2:
        return False
    return obs.displacement >= cfg.min_motion_m and obs.max_speed >= cfg.moving_speed_mps


def _motion_direction(obs: _Observed) -> np.ndarray | None:
    """Overall travel direction of an observed pedestrian/cyclist."""
    if obs.steps.size >= 2:
        delta = obs.xy[-1] - obs.xy[0]
        if float(np.linalg.norm(delta)) >= 1e-6:
            return geometry.unit(delta)
    if obs.steps.size:
        nonzero = [u for u, sp in zip(obs.unit_velocity, obs.speed, strict=True) if sp > 1e-9]
        if nonzero:
            return geometry.unit(np.mean(np.asarray(nonzero), axis=0))
    return None


def _subject_tangent(subject_route: np.ndarray, region: Polygon) -> np.ndarray | None:
    centroid = region.centroid
    s, _distance = geometry.polyline_project(
        subject_route, np.array([centroid.x, centroid.y], dtype=np.float64)
    )
    return geometry.polyline_tangent(subject_route, s)


def _direction_at(obs: _Observed, index: int, cfg: A3Config) -> np.ndarray | None:
    """Unit travel direction near an observed step."""
    n = obs.steps.size
    if n == 0:
        return None
    order = sorted(range(n), key=lambda k: (abs(k - index), k))
    for k in order:
        if obs.speed[k] >= cfg.moving_speed_mps:
            return obs.unit_velocity[k]
    if n >= 2:
        lo = max(0, min(n - 2, index))
        direction = geometry.unit(obs.xy[lo + 1] - obs.xy[lo])
        if direction is not None:
            return direction
    return None


def _crosses_direction(
    direction: np.ndarray | None,
    subject_tangent: np.ndarray | None,
    cfg: A3Config,
) -> bool:
    if direction is None:
        return False
    if subject_tangent is None:
        return True
    limit = float(np.cos(np.deg2rad(cfg.min_crossing_angle_deg)))
    return abs(float(np.dot(direction, subject_tangent))) <= limit


def _targets_region_pointwise(
    obs: _Observed,
    region: Polygon,
    subject_tangent: np.ndarray | None,
    cfg: A3Config,
    approach_anchor: Polygon | None,
    max_approach_distance_m: float | None,
) -> bool:
    """Fallback for a region whose rings could not be prepared."""
    for k in range(obs.steps.size):
        if obs.speed[k] < cfg.moving_speed_mps:
            continue
        p = obs.xy[k]
        point = Point(float(p[0]), float(p[1]))
        distance = float(point.distance(region))
        if distance <= 1e-9:
            continue
        if max_approach_distance_m is not None and distance > max_approach_distance_m:
            continue
        if (
            approach_anchor is not None
            and float(point.distance(approach_anchor)) > cfg.crosswalk_edge_buffer_m
        ):
            continue
        toward = nearest_points(point, region)[1]
        vector = np.array([toward.x - float(p[0]), toward.y - float(p[1])], dtype=np.float64)
        direction = geometry.unit(vector)
        if direction is None:
            continue
        if float(np.dot(obs.unit_velocity[k], direction)) < cfg.approach_cos:
            continue
        if not _crosses_direction(obs.unit_velocity[k], subject_tangent, cfg):
            continue
        return True
    return False


def _targets_region(
    obs: _Observed,
    region: Polygon,
    subject_tangent: np.ndarray | None,
    cfg: A3Config,
    *,
    approach_anchor: Polygon | None = None,
    max_approach_distance_m: float | None = None,
    region_rings: geometry.PolygonRings | None = None,
    anchor_rings: geometry.PolygonRings | None = None,
) -> bool:
    """Whether the opponent crosses the region or moves in to cross it."""
    if not _is_moving(obs, cfg):
        return False
    rings = region_rings if region_rings is not None else geometry.prepare_polygon(region)
    bounds = region.bounds
    line_can_hit = not (
        obs.maxx < bounds[0]
        or obs.minx > bounds[2]
        or obs.maxy < bounds[1]
        or obs.miny > bounds[3]
    )
    if approach_anchor is not None:
        anchor_bounds = approach_anchor.bounds
        pad = cfg.crosswalk_edge_buffer_m
        approach_can_hit = not (
            obs.maxx < anchor_bounds[0] - pad
            or obs.minx > anchor_bounds[2] + pad
            or obs.maxy < anchor_bounds[1] - pad
            or obs.miny > anchor_bounds[3] + pad
        )
    elif max_approach_distance_m is not None:
        pad = max_approach_distance_m
        approach_can_hit = not (
            obs.maxx < bounds[0] - pad
            or obs.minx > bounds[2] + pad
            or obs.maxy < bounds[1] - pad
            or obs.miny > bounds[3] + pad
        )
    else:
        approach_can_hit = True
    if not line_can_hit and not approach_can_hit:
        return False
    # 1. The observed path itself enters/crosses the subject-traversed strip.
    if line_can_hit and obs.steps.size >= 2:
        if rings is not None:
            line_hit = geometry.polyline_intersects_polygon(obs.xy, rings)
        else:
            line_hit = LineString(obs.xy).intersects(region)
        if line_hit:
            if rings is not None:
                distances = geometry.points_polygon_distances(rings, obs.xy)
            else:
                distances = np.asarray(
                    shapely.distance(shapely.points(obs.xy), region), dtype=np.float64
                )
            k = int(np.argmin(distances))
            direction = _direction_at(obs, k, cfg)
            if _crosses_direction(direction, subject_tangent, cfg):
                return True
    if rings is None:
        return _targets_region_pointwise(
            obs, region, subject_tangent, cfg, approach_anchor, max_approach_distance_m
        )
    if not approach_can_hit:
        return False
    # 2. Moving toward the strip in the crossing direction (about to cross).
    moving = np.flatnonzero(obs.speed >= cfg.moving_speed_mps)
    if moving.size == 0:
        return False
    pts = obs.xy[moving]
    dist, nearest = geometry.points_polygon_nearest(rings, pts)
    keep = dist > 1e-9
    if max_approach_distance_m is not None:
        keep &= dist <= max_approach_distance_m
    if approach_anchor is not None:
        if anchor_rings is None:
            anchor_rings = geometry.prepare_polygon(approach_anchor)
        if anchor_rings is not None:
            anchor_dist = geometry.points_polygon_distances(anchor_rings, pts)
        else:
            anchor_dist = np.asarray(
                shapely.distance(shapely.points(pts), approach_anchor), dtype=np.float64
            )
        keep &= anchor_dist <= cfg.crosswalk_edge_buffer_m
    if not np.any(keep):
        return False
    idx = np.flatnonzero(keep)
    vector = nearest[idx] - pts[idx]
    norms = np.hypot(vector[:, 0], vector[:, 1])
    ok = norms > 1e-9
    if not np.any(ok):
        return False
    idx = idx[ok]
    vector = vector[ok]
    norms = norms[ok]
    direction = vector / norms[:, None]
    unit_vel = obs.unit_velocity[moving[idx]]
    toward_dot = np.sum(unit_vel * direction, axis=1)
    if subject_tangent is None:
        crosses = np.ones(toward_dot.shape, dtype=bool)
    else:
        limit = float(np.cos(np.deg2rad(cfg.min_crossing_angle_deg)))
        crosses = np.abs(unit_vel @ subject_tangent) <= limit
    return bool(np.any((toward_dot >= cfg.approach_cos) & crosses))


def _route_near_region(
    ctx: ScenarioContext,
    opponent: int,
    region: Polygon,
) -> np.ndarray | None:
    routes = regions.agent_routes(ctx, opponent)
    if not routes:
        return None
    best: tuple[float, int] | None = None
    for idx, route in enumerate(routes):
        points = np.asarray(route.points, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] < 2:
            continue
        line = LineString(points)
        distance = float(line.distance(region))
        if not np.isfinite(distance):
            continue
        if best is None or distance < best[0] - 1e-9:
            best = (distance, idx)
    if best is None:
        return None
    return np.asarray(routes[best[1]].points, dtype=np.float64).reshape(-1, 2)


def _crosswalk_location(ctx: ScenarioContext, turn: Turn, region: Polygon) -> ConflictLocation:
    """Entry vs exit crosswalk from the Turn stop line / turn position."""
    route = np.asarray(turn.route, dtype=np.float64)
    centroid = region.centroid
    s_region, _distance = geometry.polyline_project(
        route, np.array([centroid.x, centroid.y], dtype=np.float64)
    )
    reference: np.ndarray | None = None
    if turn.stop_line_xy is not None:
        reference = np.asarray(turn.stop_line_xy, dtype=np.float64).reshape(2)
    elif turn.t_turn_start is not None:
        interp = ctx.interp
        xy = np.asarray(interp.xy[turn.agent, int(turn.t_turn_start)], dtype=np.float64)
        if np.isfinite(xy).all():
            reference = xy
    elif turn.connector_lanes:
        lane = ctx.scenario.map.lanes.get(int(turn.connector_lanes[0]))
        if lane is not None:
            pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
            if pts.shape[0]:
                reference = pts[0]
    if reference is not None:
        s_reference, _d = geometry.polyline_project(route, reference)
        if s_region <= s_reference + 1e-6:
            return ConflictLocation.ENTRY_CROSSWALK
        return ConflictLocation.EXIT_CROSSWALK
    # Without any reference, the first half of the route is treated as entry.
    total = geometry.polyline_length(route)
    return (
        ConflictLocation.ENTRY_CROSSWALK
        if s_region <= 0.5 * total + 1e-6
        else ConflictLocation.EXIT_CROSSWALK
    )


def _cyclist_motion_context(
    ctx: ScenarioContext, turn: Turn, opponent: int, cfg: A3Config
) -> tuple[bool, bool]:
    """Return (same_direction_as_approach, on_subject_right) for a cyclist."""
    obs = _observed(ctx, opponent)
    if obs is None or not _is_moving(obs, cfg):
        return (False, False)
    heading = _motion_direction(obs)
    if heading is None:
        return (False, False)
    diff = abs(
        float(
            geometry.wrap_angle(
                float(np.arctan2(heading[1], heading[0])) - float(turn.approach_heading)
            )
        )
    )
    if diff > np.deg2rad(cfg.cyclist_same_direction_deg):
        return (False, False)
    lateral: float | None = None
    if turn.approach_lane is not None and int(turn.approach_lane) in ctx.scenario.map.lanes:
        try:
            geom = ctx.lane_graph._get_geom(int(turn.approach_lane))
            _s, offsets, _dist, _heading = ctx.lane_graph._project_subset_to_lane(geom, obs.xy)
            finite = offsets[np.isfinite(offsets)]
            if finite.size:
                lateral = float(np.median(finite))
        except (KeyError, ValueError):
            lateral = None
    if lateral is None:
        if turn.stop_line_xy is not None:
            reference = np.asarray(turn.stop_line_xy, dtype=np.float64).reshape(2)
        else:
            reference = np.asarray(turn.route[0], dtype=np.float64).reshape(2)
        forward = np.array(
            [np.cos(float(turn.approach_heading)), np.sin(float(turn.approach_heading))],
            dtype=np.float64,
        )
        right = np.array([forward[1], -forward[0]], dtype=np.float64)
        offsets = [float((point - reference) @ right) for point in obs.xy]
        lateral = -float(np.median(offsets))  # convert right-positive to left-positive
    on_right = lateral <= -float(cfg.cyclist_right_side_min_m)
    return (True, on_right)


def _is_right_hook_cyclist(ctx: ScenarioContext, turn: Turn, opponent: int, cfg: A3Config) -> bool:
    if int(ctx.scenario.agents.types[opponent]) != int(AgentType.CYCLIST):
        return False
    if turn.direction is not TurnDirection.RIGHT:
        return False
    same_direction, on_right = _cyclist_motion_context(ctx, turn, opponent, cfg)
    return same_direction and on_right


def _crosswalk_places(
    ctx: ScenarioContext,
    subject: int,
    turn: Turn,
    cfg: A3Config,
) -> tuple[list[_Place], set[int]]:
    scenario = ctx.scenario
    agents = scenario.agents
    places: list[_Place] = []
    present: set[int] = set()
    for cid in sorted(scenario.map.crosswalks):
        region = regions.crosswalk_region(ctx, cid, subject, turn.route)
        if region is None:
            continue
        poly = _region_polygon(ctx, region)
        rings = _region_rings(ctx, region)
        tangent = _subject_tangent(np.asarray(turn.route, dtype=np.float64), poly)
        location = _crosswalk_location(ctx, turn, poly)
        crosswalk_poly = _crosswalk_polygon(ctx, cid)
        anchor_rings = _crosswalk_rings(ctx, cid)
        candidates: list[OpponentCandidate] = []
        for opponent in range(len(agents.ids)):
            if opponent == subject:
                continue
            if int(agents.types[opponent]) not in (
                int(AgentType.PEDESTRIAN),
                int(AgentType.CYCLIST),
            ):
                continue
            if _is_right_hook_cyclist(ctx, turn, opponent, cfg):
                continue
            obs = _observed(ctx, opponent)
            if obs is None:
                continue
            if not _targets_region(
                obs,
                poly,
                tangent,
                cfg,
                approach_anchor=crosswalk_poly,
                region_rings=rings,
                anchor_rings=anchor_rings,
            ):
                continue
            route = _route_near_region(ctx, opponent, poly)
            candidates.append(
                OpponentCandidate(
                    agent=opponent,
                    region=np.asarray(region, dtype=np.float64),
                    route=route,
                    location=location,
                )
            )
            present.add(opponent)
        if candidates:
            places.append(_Place(location, poly, candidates))
    return places, present


def _same_place(a: Polygon, b: Polygon, cfg: A3Config) -> bool:
    try:
        if a.centroid.distance(b.centroid) <= cfg.same_place_centroid_m:
            return True
        smaller = min(a.area, b.area)
        if smaller <= 0:
            return False
        return float(a.intersection(b).area) / smaller >= cfg.same_place_overlap_ratio
    except (TypeError, ValueError):
        return False


def _mostly_in_crosswalk(
    crosswalks: tuple[Polygon, ...], poly: Polygon, cfg: A3Config
) -> bool:
    for cw in crosswalks:
        try:
            if poly.intersects(cw):
                overlap = float(poly.intersection(cw).area) / max(poly.area, 1e-9)
                if overlap >= cfg.roadway_crosswalk_overlap_ratio:
                    return True
        except (TypeError, ValueError):
            continue
    return False


def _could_target_region(
    obs: _Observed,
    region: Polygon,
    rings: geometry.PolygonRings | None,
    cfg: A3Config,
    max_approach_distance_m: float,
) -> bool:
    """Necessary condition for :func:`_targets_region` against a larger region."""
    bounds = region.bounds
    pad = max_approach_distance_m
    if (
        obs.maxx < bounds[0] - pad
        or obs.minx > bounds[2] + pad
        or obs.maxy < bounds[1] - pad
        or obs.miny > bounds[3] + pad
    ):
        return False
    box_hits = not (
        obs.maxx < bounds[0]
        or obs.minx > bounds[2]
        or obs.maxy < bounds[1]
        or obs.miny > bounds[3]
    )
    if box_hits and obs.steps.size >= 2:
        if rings is not None:
            if geometry.polyline_intersects_polygon(obs.xy, rings):
                return True
        elif LineString(obs.xy).intersects(region):
            return True
    moving = np.flatnonzero(obs.speed >= cfg.moving_speed_mps)
    if moving.size == 0:
        return False
    if rings is None:
        return True
    distances = geometry.points_polygon_distances(rings, obs.xy[moving])
    return bool(np.any(distances <= max_approach_distance_m))


def _region_before_stop_line(
    turn: Turn, route_s: np.ndarray, poly: Polygon
) -> bool:
    """Whether every part of the region lies at or before the stop line.

    ``turn.stop_line_xy`` is unknown for some inferred turns; then the region
    keeps its previous qualification.  Positions are compared along the
    subject's route, matching the spec's "between the stop line and ...".
    """
    if turn.stop_line_xy is None or route_s.shape[0] < 2:
        return False
    stop_xy = np.asarray(turn.stop_line_xy, dtype=np.float64).reshape(2)
    s_stop, _stop_dist = geometry.polyline_project(route_s, stop_xy)
    if not np.isfinite(s_stop):
        return False
    coords = np.asarray(poly.exterior.coords, dtype=np.float64).reshape(-1, 2)
    if coords.shape[0] == 0:
        return False
    s_coords, _dist = geometry.polyline_arclengths(route_s, coords)
    finite = np.isfinite(s_coords)
    if not np.any(finite):
        return False
    return bool(float(np.max(s_coords[finite])) <= s_stop + 1e-6)


def _roadway_places(
    ctx: ScenarioContext,
    subject: int,
    turn: Turn,
    excluded: set[int],
    cfg: A3Config,
) -> list[_Place]:
    scenario = ctx.scenario
    agents = scenario.agents
    places: list[_Place] = []
    route_s = np.asarray(turn.route, dtype=np.float64)
    del excluded
    map_crosswalks = _map_crosswalk_polygons(ctx)
    subject_sweep: Polygon | None = None
    subject_sweep_rings: geometry.PolygonRings | None = None
    subject_sweep_ready = False
    for opponent in range(len(agents.ids)):
        if opponent == subject:
            continue
        agent_type = int(agents.types[opponent])
        if agent_type not in (int(AgentType.PEDESTRIAN), int(AgentType.CYCLIST)):
            continue
        right_hook = _is_right_hook_cyclist(ctx, turn, opponent, cfg)
        obs = _observed(ctx, opponent)
        if obs is None:
            continue
        if not right_hook and not _is_moving(obs, cfg):
            continue
        if not right_hook:
            if not subject_sweep_ready:
                subject_sweep = regions.route_sweep(ctx, subject, route_s)
                if subject_sweep is not None:
                    subject_sweep_rings = geometry.prepare_polygon(subject_sweep)
                subject_sweep_ready = True
            if subject_sweep is None or not _could_target_region(
                obs,
                subject_sweep,
                subject_sweep_rings,
                cfg,
                cfg.roadway_approach_max_m,
            ):
                continue
        routes = regions.agent_routes(ctx, opponent)
        if not routes:
            continue
        chosen: tuple[np.ndarray, Polygon] | None = None
        for route in routes:
            points = np.asarray(route.points, dtype=np.float64).reshape(-1, 2)
            if points.shape[0] < 2:
                continue
            if not _lines_could_overlap(ctx, subject, route_s, opponent, points):
                continue
            region = regions.crossing_region(ctx, subject, route_s, opponent, points)
            if region is None:
                continue
            poly = _region_polygon(ctx, region)
            rings = _region_rings(ctx, region)
            # A conflict region entirely before the stop line is not between
            # the stop line and the turn; this also applies to right-hook
            # cyclists in the roadway.
            if _region_before_stop_line(turn, route_s, poly):
                continue
            if not right_hook:
                if _mostly_in_crosswalk(map_crosswalks, poly, cfg):
                    continue
                tangent = _subject_tangent(route_s, poly)
                if not _targets_region(
                    obs,
                    poly,
                    tangent,
                    cfg,
                    max_approach_distance_m=cfg.roadway_approach_max_m,
                    region_rings=rings,
                ):
                    continue
            chosen = (points, poly)
            break
        if chosen is None:
            continue
        points, poly = chosen
        location = ConflictLocation.ROADWAY
        region = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
        candidate = OpponentCandidate(
            agent=opponent,
            region=region,
            route=points,
            location=location,
        )
        placed = False
        for place in places:
            if _same_place(place.polygon, poly, cfg):
                place.candidates.append(candidate)
                placed = True
                break
        if not placed:
            places.append(_Place(location, poly, [candidate]))
    return places


def _has_candidates(places: list[_Place]) -> bool:
    return any(place.candidates for place in places)


def _turn_places(
    ctx: ScenarioContext,
    subject: int,
    turn: Turn,
    cfg: A3Config,
) -> list[_Place]:
    types = np.asarray(ctx.scenario.agents.types)
    if not np.any(
        (types == int(AgentType.PEDESTRIAN)) | (types == int(AgentType.CYCLIST))
    ):
        return []
    crosswalk_places, crosswalk_agents = _crosswalk_places(ctx, subject, turn, cfg)
    roadway_places = _roadway_places(ctx, subject, turn, crosswalk_agents, cfg)
    return crosswalk_places + roadway_places


def _subject_turns(ctx: ScenarioContext) -> dict[int, list[Turn]]:
    agents = ctx.scenario.agents
    return {
        subject: (
            find_turns(ctx, subject)
            if int(agents.types[subject]) == int(AgentType.VEHICLE)
            else []
        )
        for subject in ctx.subject_indices()
    }


def _encounters_with_turns(
    ctx: ScenarioContext,
    cfg: A3Config,
) -> list[tuple[Encounter, Turn]]:
    scenario = ctx.scenario
    agents = scenario.agents
    result: list[tuple[Encounter, Turn]] = []
    for subject, turns in _subject_turns(ctx).items():
        if int(agents.types[subject]) != int(AgentType.VEHICLE):
            continue
        for turn in turns:
            if turn.doubts:
                continue
            places = _turn_places(ctx, subject, turn, cfg)
            if not _has_candidates(places):
                continue
            for place in places:
                candidates = tuple(sorted(place.candidates, key=lambda c: c.agent))
                if not candidates:
                    continue
                encounter = Encounter(
                    type=EventType.A3,
                    subject=subject,
                    route=np.asarray(turn.route, dtype=np.float64),
                    candidates=candidates,
                    intent_source=turn.intent_source,
                )
                result.append((encounter, turn))
    return result


def encounters(
    ctx: ScenarioContext, cfg: A3Config = DEFAULT_CONFIG
) -> list[tuple[Encounter, Turn]]:
    """Encounters for every clear left/right turn of a subject vehicle."""
    return _encounters_with_turns(ctx, cfg)


def _dedupe_near_misses(items: list[NearMiss]) -> list[NearMiss]:
    seen: set[tuple] = set()
    out: list[NearMiss] = []
    for item in items:
        key = (
            item.split,
            int(item.shard),
            item.scenario_id,
            item.subject_id,
            item.opponent_id,
            item.type,
            tuple(item.failed_conditions),
            tuple(sorted((k, str(v)) for k, v in item.values.items())),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _condition_near_misses(
    ctx: ScenarioContext,
    cfg: A3Config,
) -> list[NearMiss]:
    """Turn doubts (17-degree boundary / unknown intent) with real opponents."""
    scenario = ctx.scenario
    agents = scenario.agents
    out: list[NearMiss] = []
    for subject, turns in _subject_turns(ctx).items():
        if int(agents.types[subject]) != int(AgentType.VEHICLE):
            continue
        for turn in turns:
            if not turn.doubts:
                continue
            places = _turn_places(ctx, subject, turn, cfg)
            condition = turn.doubts[0] if len(turn.doubts) == 1 else "+".join(turn.doubts)
            values: dict[str, float | int | None] = {
                "observed_length_m": float(turn.observed_length),
                "n_doubts": len(turn.doubts),
            }
            for place in places:
                for candidate in sorted(place.candidates, key=lambda c: c.agent):
                    encounter = Encounter(
                        type=EventType.A3,
                        subject=subject,
                        route=np.asarray(turn.route, dtype=np.float64),
                        candidates=(candidate,),
                        intent_source=turn.intent_source,
                    )
                    out.append(
                        condition_near_miss(
                            ctx,
                            encounter,
                            candidate.agent,
                            condition,
                            values,
                        )
                    )
    return out


def _run(
    ctx: ScenarioContext, cfg: A3Config = DEFAULT_CONFIG
) -> tuple[list[Event], list[NearMiss]]:
    events, near_misses = ctx.memo(
        ("detectors.a3.analysis", cfg), lambda: _compute_run(ctx, cfg)
    )
    return list(events), list(near_misses)


def _compute_run(
    ctx: ScenarioContext, cfg: A3Config
) -> tuple[list[Event], list[NearMiss]]:
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    for encounter, turn in _encounters_with_turns(ctx, cfg):
        assessed = assess(ctx, encounter)
        if assessed.has_evidence:
            summary = assessed.summary
            signal = turn_signal_control(
                ctx,
                turn,
                t_start=int(summary.t_start) if summary.t_start is not None else 0,
            )
            events.append(build_event(ctx, assessed, signal))
        else:
            near_misses.extend(evidence_near_misses(ctx, assessed))
    near_misses.extend(_condition_near_misses(ctx, cfg))
    near_misses = _dedupe_near_misses(near_misses)
    return events, near_misses


def detect(ctx: ScenarioContext) -> list[Event]:
    events, _near = _run(ctx)
    return events


def near_misses(ctx: ScenarioContext) -> list[NearMiss]:
    _events, near = _run(ctx)
    return near
