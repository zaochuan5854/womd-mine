"""Whether one pedestrian or cyclist crosses, or is about to cross, a given place.

This module answers only that question for one vulnerable road user (VRU) and
a place on a vehicle's path: a crosswalk strip or the body-width overlap of
two routes.  It does not decide which crosswalk belongs to a turn, whether a
vehicle is turning, or whether motion changed because of the VRU.  A3 and C2
both build their meeting places through the helpers here so the crossing
conditions are written once.

Thresholds live in :class:`VruPathConfig` with units and rationale.  Results
that are needed repeatedly in one scene are cached in ``ScenarioContext.memo``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

from womdmine import geometry, regions
from womdmine.context import ScenarioContext
from womdmine.events import ConflictLocation
from womdmine.types import AgentType


@dataclass(frozen=True)
class VruPathConfig:
    """Thresholds for deciding whether a VRU crosses or approaches a place.

    Movement and crossing-direction thresholds decide whether a pedestrian or
    cyclist is crossing or trying to cross.  Arrival time, passage order and
    whether a motion change was caused by the VRU are left to ``evidence``.
    Lengths are metres, speeds m/s and angles degrees.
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
    # Group roadway candidates whose crossing regions overlap or are this close.
    same_place_centroid_m: float = 3.0
    same_place_overlap_ratio: float = 0.3
    # A roadway conflict region mostly inside a map crosswalk belongs to that
    # crosswalk's place, not to the off-crosswalk roadway place.
    roadway_crosswalk_overlap_ratio: float = 0.5


DEFAULT_CONFIG = VruPathConfig()


@dataclass
class Observed:
    """Observed motion of one pedestrian or cyclist, cached per scene."""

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


@dataclass
class VruCandidate:
    """One VRU and the area where it meets the subject's path."""

    agent: int
    region: np.ndarray
    route: np.ndarray | None
    location: ConflictLocation


@dataclass
class Place:
    """One meeting place: a crosswalk or an off-crosswalk spot."""

    location: ConflictLocation
    polygon: Polygon
    candidates: list[VruCandidate]


def polygon(region: np.ndarray) -> Polygon:
    poly = Polygon(np.asarray(region, dtype=np.float64).reshape(-1, 2))
    if not poly.is_valid:
        poly = poly.buffer(0)
    largest = geometry.largest_polygon(poly)
    return largest if largest is not None else poly


def region_polygon(ctx: ScenarioContext, region: np.ndarray) -> Polygon:
    return ctx.memo(
        ("vru_paths.region_polygon", region),
        lambda: polygon(region),
    )


def region_rings(
    ctx: ScenarioContext, region: np.ndarray
) -> geometry.PolygonRings | None:
    return ctx.memo(
        ("vru_paths.region_rings", region),
        lambda: geometry.prepare_polygon(region_polygon(ctx, region)),
    )


def crosswalk_polygon(ctx: ScenarioContext, cid: int) -> Polygon | None:
    raw = ctx.scenario.map.crosswalks.get(int(cid))
    if raw is None:
        return None
    coords = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
    if coords.shape[0] < 3 or not np.isfinite(coords).all():
        return None
    return ctx.memo(
        ("vru_paths.crosswalk_polygon", int(cid)),
        lambda: polygon(coords),
    )


def crosswalk_rings(
    ctx: ScenarioContext, cid: int
) -> geometry.PolygonRings | None:
    return ctx.memo(
        ("vru_paths.crosswalk_rings", int(cid)),
        lambda: (
            geometry.prepare_polygon(poly)
            if (poly := crosswalk_polygon(ctx, cid)) is not None
            else None
        ),
    )


def map_crosswalk_polygons(ctx: ScenarioContext) -> tuple[Polygon, ...]:
    def build() -> tuple[Polygon, ...]:
        polys: list[Polygon] = []
        crosswalks = getattr(getattr(ctx.scenario, "map", None), "crosswalks", {}) or {}
        for raw in crosswalks.values():
            coords = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
            if coords.shape[0] < 3 or not np.isfinite(coords).all():
                continue
            polys.append(polygon(coords))
        return tuple(polys)

    return ctx.memo(("vru_paths.map_crosswalk_polygons",), build)


def lines_could_overlap(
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


def observe(ctx: ScenarioContext, agent: int) -> Observed | None:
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
    return Observed(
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


def observed(ctx: ScenarioContext, agent: int) -> Observed | None:
    idx = int(agent)
    return ctx.memo(("vru_paths.observed", idx), lambda: observe(ctx, idx))


def vru_observations(ctx: ScenarioContext) -> tuple[tuple[int, Observed | None], ...]:
    """All VRU observations in one cached lookup."""

    def build() -> tuple[tuple[int, Observed | None], ...]:
        return tuple((agent, observed(ctx, agent)) for agent in vru_indices(ctx))

    return ctx.memo(("vru_paths.vru_observations",), build)


def is_moving(obs: Observed, cfg: VruPathConfig = DEFAULT_CONFIG) -> bool:
    if obs.steps.size < 2:
        return False
    return obs.displacement >= cfg.min_motion_m and obs.max_speed >= cfg.moving_speed_mps


def motion_direction(obs: Observed) -> np.ndarray | None:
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


def subject_tangent(subject_route: np.ndarray, region: Polygon) -> np.ndarray | None:
    centroid = region.centroid
    s, _distance = geometry.polyline_project(
        subject_route, np.array([centroid.x, centroid.y], dtype=np.float64)
    )
    return geometry.polyline_tangent(subject_route, s)


def direction_at(
    obs: Observed, index: int, cfg: VruPathConfig = DEFAULT_CONFIG
) -> np.ndarray | None:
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


def crosses_direction(
    direction: np.ndarray | None,
    subject_tangent: np.ndarray | None,
    cfg: VruPathConfig = DEFAULT_CONFIG,
) -> bool:
    if direction is None:
        return False
    if subject_tangent is None:
        return True
    limit = float(np.cos(np.deg2rad(cfg.min_crossing_angle_deg)))
    return abs(float(np.dot(direction, subject_tangent))) <= limit


def _targets_region_pointwise(
    obs: Observed,
    region: Polygon,
    tangent: np.ndarray | None,
    cfg: VruPathConfig,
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
        if not crosses_direction(obs.unit_velocity[k], tangent, cfg):
            continue
        return True
    return False


def targets_region(
    obs: Observed,
    region: Polygon,
    tangent: np.ndarray | None,
    cfg: VruPathConfig = DEFAULT_CONFIG,
    *,
    approach_anchor: Polygon | None = None,
    max_approach_distance_m: float | None = None,
    region_rings: geometry.PolygonRings | None = None,
    anchor_rings: geometry.PolygonRings | None = None,
) -> bool:
    """Whether the opponent crosses the region or moves in to cross it."""
    if not is_moving(obs, cfg):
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
            direction = direction_at(obs, k, cfg)
            if crosses_direction(direction, tangent, cfg):
                return True
    if rings is None:
        return _targets_region_pointwise(
            obs, region, tangent, cfg, approach_anchor, max_approach_distance_m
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
    if tangent is None:
        crosses = np.ones(toward_dot.shape, dtype=bool)
    else:
        limit = float(np.cos(np.deg2rad(cfg.min_crossing_angle_deg)))
        crosses = np.abs(unit_vel @ tangent) <= limit
    return bool(np.any((toward_dot >= cfg.approach_cos) & crosses))


def route_near_region(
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


def same_place(a: Polygon, b: Polygon, cfg: VruPathConfig = DEFAULT_CONFIG) -> bool:
    try:
        if a.centroid.distance(b.centroid) <= cfg.same_place_centroid_m:
            return True
        smaller = min(a.area, b.area)
        if smaller <= 0:
            return False
        return float(a.intersection(b).area) / smaller >= cfg.same_place_overlap_ratio
    except (TypeError, ValueError):
        return False


def mostly_in_crosswalk(
    crosswalks: tuple[Polygon, ...], poly: Polygon, cfg: VruPathConfig = DEFAULT_CONFIG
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


def region_before_stop_line(
    route: np.ndarray, stop_line_xy: np.ndarray | None, poly: Polygon
) -> bool:
    """Whether every part of the region lies at or before the stop line.

    Positions are compared along the subject's route, matching the spec's
    "between the stop line and ...".  An unknown stop line does not exclude.
    """
    route_pts = np.asarray(route, dtype=np.float64).reshape(-1, 2)
    if stop_line_xy is None or route_pts.shape[0] < 2:
        return False
    stop_xy = np.asarray(stop_line_xy, dtype=np.float64).reshape(2)
    s_stop, _stop_dist = geometry.polyline_project(route_pts, stop_xy)
    if not np.isfinite(s_stop):
        return False
    coords = np.asarray(poly.exterior.coords, dtype=np.float64).reshape(-1, 2)
    if coords.shape[0] == 0:
        return False
    s_coords, _dist = geometry.polyline_arclengths(route_pts, coords)
    finite = np.isfinite(s_coords)
    if not np.any(finite):
        return False
    return bool(float(np.max(s_coords[finite])) <= s_stop + 1e-6)


def vru_indices(ctx: ScenarioContext) -> tuple[int, ...]:
    """Indices of pedestrians and cyclists in this scene (cached)."""

    def build() -> tuple[int, ...]:
        types = np.asarray(ctx.scenario.agents.types)
        return tuple(
            int(i)
            for i in range(len(types))
            if int(types[i]) in (int(AgentType.PEDESTRIAN), int(AgentType.CYCLIST))
        )

    return ctx.memo(("vru_paths.vru_indices",), build)


def crosswalk_places(
    ctx: ScenarioContext,
    subject: int,
    route: np.ndarray,
    cfg: VruPathConfig = DEFAULT_CONFIG,
    *,
    location: Callable[[Polygon], ConflictLocation],
    skip_opponent: Callable[[int], bool] | None = None,
    require_route_overlap: bool = False,
) -> tuple[list[Place], set[int]]:
    """Crosswalk meeting places on ``route`` for every crossing VRU."""
    scenario = ctx.scenario
    agents = scenario.agents
    route_pts = np.asarray(route, dtype=np.float64)
    places: list[Place] = []
    present: set[int] = set()
    vrus = vru_indices(ctx)
    if not vrus:
        return places, present
    observations = vru_observations(ctx)
    length_s, width_s = geometry.agent_size(agents, int(subject))
    route_bounds = _route_bounds(route_pts, 0.5 * (float(length_s) + float(width_s)) + 1e-3)
    pad = cfg.crosswalk_edge_buffer_m
    for cid in sorted(scenario.map.crosswalks):
        raw = scenario.map.crosswalks.get(cid)
        coords = (
            np.asarray(raw, dtype=np.float64).reshape(-1, 2)
            if raw is not None
            else np.zeros((0, 2), dtype=np.float64)
        )
        if coords.shape[0] < 3 or not np.isfinite(coords).all():
            continue
        cw_bounds = (
            float(np.min(coords[:, 0])),
            float(np.min(coords[:, 1])),
            float(np.max(coords[:, 0])),
            float(np.max(coords[:, 1])),
        )
        if route_bounds is not None and not _boxes_overlap(route_bounds, cw_bounds):
            continue
        crosswalk_bounds = (
            cw_bounds[0] - pad,
            cw_bounds[1] - pad,
            cw_bounds[2] + pad,
            cw_bounds[3] + pad,
        )
        near_obs: list[tuple[int, Observed]] = []
        for opponent, obs in observations:
            if opponent == subject or obs is None or not is_moving(obs, cfg):
                continue
            if skip_opponent is not None and skip_opponent(opponent):
                continue
            if (
                obs.maxx < crosswalk_bounds[0]
                or obs.minx > crosswalk_bounds[2]
                or obs.maxy < crosswalk_bounds[1]
                or obs.miny > crosswalk_bounds[3]
            ):
                continue
            near_obs.append((opponent, obs))
        if not near_obs:
            continue
        region = regions.crosswalk_region(ctx, cid, subject, route_pts)
        if region is None:
            continue
        poly = region_polygon(ctx, region)
        rings = region_rings(ctx, region)
        tangent = subject_tangent(route_pts, poly)
        place_location = location(poly)
        crosswalk_poly = crosswalk_polygon(ctx, cid)
        anchor_rings = crosswalk_rings(ctx, cid)
        region_bounds = poly.bounds
        anchor_bounds = crosswalk_poly.bounds if crosswalk_poly is not None else None
        candidates: list[VruCandidate] = []
        for opponent, obs in near_obs:
            line_can = not (
                obs.maxx < region_bounds[0]
                or obs.minx > region_bounds[2]
                or obs.maxy < region_bounds[1]
                or obs.miny > region_bounds[3]
            )
            if anchor_bounds is not None:
                approach_can = not (
                    obs.maxx < anchor_bounds[0] - pad
                    or obs.minx > anchor_bounds[2] + pad
                    or obs.maxy < anchor_bounds[1] - pad
                    or obs.miny > anchor_bounds[3] + pad
                )
            else:
                approach_can = True
            if not line_can and not approach_can:
                continue
            if not targets_region(
                obs,
                poly,
                tangent,
                cfg,
                approach_anchor=crosswalk_poly,
                region_rings=rings,
                anchor_rings=anchor_rings,
            ):
                continue
            opponent_route = route_near_region(ctx, opponent, poly)
            if (
                require_route_overlap
                and (
                    opponent_route is None
                    or not lines_could_overlap(
                        ctx, subject, route_pts, opponent, opponent_route
                    )
                )
            ):
                continue
            candidates.append(
                VruCandidate(
                    agent=opponent,
                    region=np.asarray(region, dtype=np.float64),
                    route=opponent_route,
                    location=place_location,
                )
            )
            present.add(opponent)
        if candidates:
            places.append(Place(place_location, poly, candidates))
    return places, present


def _route_bounds(points: np.ndarray, pad: float) -> tuple[float, float, float, float] | None:
    if points.ndim != 2 or points.shape[0] < 1:
        return None
    return (
        float(np.min(points[:, 0])) - pad,
        float(np.min(points[:, 1])) - pad,
        float(np.max(points[:, 0])) + pad,
        float(np.max(points[:, 1])) + pad,
    )


def _boxes_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _point_box_distance(
    point: np.ndarray, bounds: tuple[float, float, float, float]
) -> float:
    dx = max(bounds[0] - float(point[0]), 0.0, float(point[0]) - bounds[2])
    dy = max(bounds[1] - float(point[1]), 0.0, float(point[1]) - bounds[3])
    return float(np.hypot(dx, dy))


def _obs_near_route(
    obs: Observed,
    route_min: np.ndarray,
    route_max: np.ndarray,
    route_start: np.ndarray,
    route_end: np.ndarray,
    interior_margin: float,
    endpoint_margin: float,
) -> bool:
    """Cheap necessary check before asking for an opponent's full lane route."""
    if not (
        obs.maxx < route_min[0] - interior_margin
        or obs.minx > route_max[0] + interior_margin
        or obs.maxy < route_min[1] - interior_margin
        or obs.miny > route_max[1] + interior_margin
    ):
        return True
    obs_bounds = (obs.minx, obs.miny, obs.maxx, obs.maxy)
    if _point_box_distance(route_start, obs_bounds) <= endpoint_margin:
        return True
    return _point_box_distance(route_end, obs_bounds) <= endpoint_margin


def roadway_places(
    ctx: ScenarioContext,
    subject: int,
    route: np.ndarray,
    cfg: VruPathConfig = DEFAULT_CONFIG,
    *,
    location: ConflictLocation = ConflictLocation.ROADWAY,
    skip_opponent: Callable[[int], bool] | None = None,
    bypass_motion: Callable[[int], bool] | None = None,
    accept_polygon: Callable[[Polygon], bool] | None = None,
) -> list[Place]:
    """Off-crosswalk meeting places on ``route`` for every crossing VRU."""
    scenario = ctx.scenario
    agents = scenario.agents
    places: list[Place] = []
    route_s = np.asarray(route, dtype=np.float64)
    observations = vru_observations(ctx)
    if not observations:
        return places
    map_crosswalks = map_crosswalk_polygons(ctx)
    route_min: np.ndarray | None = None
    route_max: np.ndarray | None = None
    interior_margin = 0.0
    endpoint_margin = 0.0
    route_start: np.ndarray | None = None
    route_end: np.ndarray | None = None
    if route_s.ndim == 2 and route_s.shape[0] >= 1:
        route_min = np.min(route_s, axis=0)
        route_max = np.max(route_s, axis=0)
        route_start = route_s[0]
        route_end = route_s[-1]
        length_s, width_s = geometry.agent_size(agents, int(subject))
        interior_margin = 0.5 * float(width_s) + cfg.roadway_approach_max_m
        endpoint_margin = 0.5 * (float(length_s) + float(width_s)) + cfg.roadway_approach_max_m
    for opponent, obs in observations:
        if opponent == subject or obs is None:
            continue
        if skip_opponent is not None and skip_opponent(opponent):
            continue
        bypass = bypass_motion(opponent) if bypass_motion is not None else False
        if not bypass and not is_moving(obs, cfg):
            continue
        if (
            not bypass
            and route_min is not None
            and route_max is not None
            and route_start is not None
            and route_end is not None
            and not _obs_near_route(
                obs,
                route_min,
                route_max,
                route_start,
                route_end,
                interior_margin,
                endpoint_margin,
            )
        ):
            continue
        routes = regions.agent_routes(ctx, opponent)
        if not routes:
            continue
        chosen: tuple[np.ndarray, Polygon] | None = None
        for opponent_route in routes:
            points = np.asarray(opponent_route.points, dtype=np.float64).reshape(-1, 2)
            if points.shape[0] < 2:
                continue
            if not lines_could_overlap(ctx, subject, route_s, opponent, points):
                continue
            region = regions.crossing_region(ctx, subject, route_s, opponent, points)
            if region is None:
                continue
            poly = region_polygon(ctx, region)
            rings = region_rings(ctx, region)
            if accept_polygon is not None and accept_polygon(poly):
                continue
            if not bypass:
                if mostly_in_crosswalk(map_crosswalks, poly, cfg):
                    continue
                tangent = subject_tangent(route_s, poly)
                if not targets_region(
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
        region = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
        candidate = VruCandidate(
            agent=opponent,
            region=region,
            route=points,
            location=location,
        )
        placed = False
        for place in places:
            if same_place(place.polygon, poly, cfg):
                place.candidates.append(candidate)
                placed = True
                break
        if not placed:
            places.append(Place(location, poly, [candidate]))
    return places


def route_places(
    ctx: ScenarioContext,
    subject: int,
    route: np.ndarray,
    cfg: VruPathConfig = DEFAULT_CONFIG,
    *,
    location_for_crosswalk: Callable[[Polygon], ConflictLocation],
    skip_crosswalk_opponent: Callable[[int], bool] | None = None,
    require_crosswalk_overlap: bool = False,
    skip_roadway_opponent: Callable[[int], bool] | None = None,
    bypass_roadway_motion: Callable[[int], bool] | None = None,
    accept_roadway_polygon: Callable[[Polygon], bool] | None = None,
) -> list[Place]:
    """All meeting places of one subject route: crosswalks first, then roadway."""
    if not vru_indices(ctx):
        return []
    crosswalk, _present = crosswalk_places(
        ctx,
        subject,
        route,
        cfg,
        location=location_for_crosswalk,
        skip_opponent=skip_crosswalk_opponent,
        require_route_overlap=require_crosswalk_overlap,
    )
    roadway = roadway_places(
        ctx,
        subject,
        route,
        cfg,
        skip_opponent=skip_roadway_opponent,
        bypass_motion=bypass_roadway_motion,
        accept_polygon=accept_roadway_polygon,
    )
    return crosswalk + roadway


__all__ = [
    "DEFAULT_CONFIG",
    "Observed",
    "Place",
    "VruCandidate",
    "VruPathConfig",
    "crosses_direction",
    "crosswalk_places",
    "crosswalk_polygon",
    "crosswalk_rings",
    "direction_at",
    "is_moving",
    "lines_could_overlap",
    "map_crosswalk_polygons",
    "motion_direction",
    "mostly_in_crosswalk",
    "observe",
    "observed",
    "polygon",
    "region_before_stop_line",
    "region_polygon",
    "region_rings",
    "roadway_places",
    "route_near_region",
    "route_places",
    "same_place",
    "subject_tangent",
    "targets_region",
    "vru_indices",
    "vru_observations",
]
