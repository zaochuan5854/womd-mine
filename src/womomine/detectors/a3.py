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
    # Bystanders: routes meeting at a shallow angle are same-road traffic
    # (leaders/followers) rather than cross/opposing traffic.
    bystander_min_angle_deg: float = 30.0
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


def _polygon(region: np.ndarray) -> Polygon:
    poly = Polygon(np.asarray(region, dtype=np.float64).reshape(-1, 2))
    if not poly.is_valid:
        poly = poly.buffer(0)
    largest = geometry.largest_polygon(poly)
    return largest if largest is not None else poly


def _cached_routes(
    ctx: ScenarioContext,
    agent: int,
    cache: dict[int, list[regions.AgentRoute]],
) -> list[regions.AgentRoute]:
    if agent not in cache:
        cache[agent] = regions.agent_routes(ctx, agent)
    return cache[agent]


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


def _observed(ctx: ScenarioContext, agent: int) -> _Observed | None:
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
    return _Observed(steps, xy, unit, speed)


def _is_moving(obs: _Observed, cfg: A3Config) -> bool:
    if obs.steps.size < 2:
        return False
    displacement = float(np.sum(np.linalg.norm(np.diff(obs.xy, axis=0), axis=1)))
    max_speed = float(np.max(obs.speed)) if obs.speed.size else 0.0
    return displacement >= cfg.min_motion_m and max_speed >= cfg.moving_speed_mps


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


def _targets_region(
    obs: _Observed,
    region: Polygon,
    subject_tangent: np.ndarray | None,
    cfg: A3Config,
    *,
    approach_anchor: Polygon | None = None,
    max_approach_distance_m: float | None = None,
) -> bool:
    """Whether the opponent crosses the region or moves in to cross it."""
    if not _is_moving(obs, cfg):
        return False
    # 1. The observed path itself enters/crosses the subject-traversed strip.
    if obs.steps.size >= 2:
        line = LineString(obs.xy)
        if line.intersects(region):
            distances = np.asarray(
                shapely.distance(shapely.points(obs.xy), region), dtype=np.float64
            )
            k = int(np.argmin(distances))
            direction = _direction_at(obs, k, cfg)
            if _crosses_direction(direction, subject_tangent, cfg):
                return True
    # 2. Moving toward the strip in the crossing direction (about to cross).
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


def _route_near_region(
    ctx: ScenarioContext,
    opponent: int,
    region: Polygon,
    route_cache: dict[int, list[regions.AgentRoute]],
) -> np.ndarray | None:
    routes = _cached_routes(ctx, opponent, route_cache)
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
            offsets = [
                ctx.lane_graph.project(int(turn.approach_lane), point)[1] for point in obs.xy
            ]
            finite = [v for v in offsets if np.isfinite(v)]
            if finite:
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
    route_cache: dict[int, list[regions.AgentRoute]],
) -> tuple[list[_Place], set[int]]:
    scenario = ctx.scenario
    agents = scenario.agents
    places: list[_Place] = []
    present: set[int] = set()
    for cid in sorted(scenario.map.crosswalks):
        region = regions.crosswalk_region(ctx, cid, subject, turn.route)
        if region is None:
            continue
        poly = _polygon(region)
        tangent = _subject_tangent(np.asarray(turn.route, dtype=np.float64), poly)
        location = _crosswalk_location(ctx, turn, poly)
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
            raw_cw = scenario.map.crosswalks.get(cid)
            crosswalk_poly: Polygon | None = None
            if raw_cw is not None:
                coords = np.asarray(raw_cw, dtype=np.float64).reshape(-1, 2)
                if coords.shape[0] >= 3 and np.isfinite(coords).all():
                    crosswalk_poly = _polygon(coords)
            if not _targets_region(obs, poly, tangent, cfg, approach_anchor=crosswalk_poly):
                continue
            route = _route_near_region(ctx, opponent, poly, route_cache)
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


def _mostly_in_crosswalk(scenario: object, poly: Polygon, cfg: A3Config) -> bool:
    crosswalks = getattr(getattr(scenario, "map", None), "crosswalks", {}) or {}
    for raw in crosswalks.values():
        coords = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
        if coords.shape[0] < 3 or not np.isfinite(coords).all():
            continue
        cw = _polygon(coords)
        try:
            if poly.intersects(cw):
                overlap = float(poly.intersection(cw).area) / max(poly.area, 1e-9)
                if overlap >= cfg.roadway_crosswalk_overlap_ratio:
                    return True
        except (TypeError, ValueError):
            continue
    return False


def _roadway_places(
    ctx: ScenarioContext,
    subject: int,
    turn: Turn,
    excluded: set[int],
    cfg: A3Config,
    route_cache: dict[int, list[regions.AgentRoute]],
) -> list[_Place]:
    scenario = ctx.scenario
    agents = scenario.agents
    places: list[_Place] = []
    route_s = np.asarray(turn.route, dtype=np.float64)
    del excluded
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
        routes = _cached_routes(ctx, opponent, route_cache)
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
            poly = _polygon(region)
            if not right_hook:
                if _mostly_in_crosswalk(scenario, poly, cfg):
                    continue
                tangent = _subject_tangent(route_s, poly)
                if not _targets_region(
                    obs,
                    poly,
                    tangent,
                    cfg,
                    max_approach_distance_m=cfg.roadway_approach_max_m,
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


def _bystanders(
    ctx: ScenarioContext,
    subject: int,
    turn: Turn,
    excluded: set[int],
    cfg: A3Config,
    route_cache: dict[int, list[regions.AgentRoute]],
) -> tuple[OpponentCandidate, ...]:
    scenario = ctx.scenario
    agents = scenario.agents
    route_s = np.asarray(turn.route, dtype=np.float64)
    angle_limit = float(np.cos(np.deg2rad(cfg.bystander_min_angle_deg)))
    found: list[tuple[float, OpponentCandidate]] = []
    for other in range(len(agents.ids)):
        if other == subject or other in excluded:
            continue
        routes = _cached_routes(ctx, other, route_cache)
        if not routes:
            continue
        best: tuple[float, np.ndarray, np.ndarray] | None = None
        for route in routes:
            points = np.asarray(route.points, dtype=np.float64).reshape(-1, 2)
            if points.shape[0] < 2:
                continue
            if not _lines_could_overlap(ctx, subject, route_s, other, points):
                continue
            region = regions.crossing_region(ctx, subject, route_s, other, points)
            if region is None:
                continue
            poly = _polygon(region)
            centroid = poly.centroid
            s_subject, _d = geometry.polyline_project(
                route_s, np.array([centroid.x, centroid.y], dtype=np.float64)
            )
            tangent_subject = geometry.polyline_tangent(route_s, s_subject)
            s_other, _do = geometry.polyline_project(
                points, np.array([centroid.x, centroid.y], dtype=np.float64)
            )
            tangent_other = geometry.polyline_tangent(points, s_other)
            if (
                tangent_subject is not None
                and tangent_other is not None
                and abs(float(np.dot(tangent_subject, tangent_other))) > angle_limit
            ):
                # Same-road traffic runs nearly parallel; ignore leaders/followers.
                continue
            if best is None or s_subject < best[0]:
                best = (s_subject, region, points)
        if best is None:
            continue
        _s, region, points = best
        found.append(
            (
                float(best[0]),
                OpponentCandidate(agent=other, region=region, route=points, location=None),
            )
        )
    found.sort(key=lambda item: (item[0], item[1].agent))
    return tuple(item[1] for item in found)


def _turn_places(
    ctx: ScenarioContext,
    subject: int,
    turn: Turn,
    cfg: A3Config,
    route_cache: dict[int, list[regions.AgentRoute]],
) -> list[_Place]:
    crosswalk_places, crosswalk_agents = _crosswalk_places(ctx, subject, turn, cfg, route_cache)
    roadway_places = _roadway_places(ctx, subject, turn, crosswalk_agents, cfg, route_cache)
    return crosswalk_places + roadway_places


def _subject_turns(
    ctx: ScenarioContext,
    turns_cache: dict[int, list[Turn]] | None = None,
) -> dict[int, list[Turn]]:
    if turns_cache is None:
        turns_cache = {}
    scenario = ctx.scenario
    agents = scenario.agents
    for subject in ctx.subject_indices():
        if subject in turns_cache:
            continue
        if int(agents.types[subject]) != int(AgentType.VEHICLE):
            turns_cache[subject] = []
        else:
            turns_cache[subject] = find_turns(ctx, subject)
    return turns_cache


def _encounters_with_turns(
    ctx: ScenarioContext,
    cfg: A3Config,
    turns_cache: dict[int, list[Turn]],
    route_cache: dict[int, list[regions.AgentRoute]],
) -> list[tuple[Encounter, Turn]]:
    scenario = ctx.scenario
    agents = scenario.agents
    result: list[tuple[Encounter, Turn]] = []
    for subject, turns in _subject_turns(ctx, turns_cache).items():
        if int(agents.types[subject]) != int(AgentType.VEHICLE):
            continue
        for turn in turns:
            if turn.doubts:
                continue
            places = _turn_places(ctx, subject, turn, cfg, route_cache)
            if not _has_candidates(places):
                continue
            all_bystanders = _bystanders(ctx, subject, turn, {subject}, cfg, route_cache)
            for place in places:
                candidates = tuple(sorted(place.candidates, key=lambda c: c.agent))
                if not candidates:
                    continue
                cand_agents = {c.agent for c in candidates}
                bystanders = tuple(b for b in all_bystanders if b.agent not in cand_agents)
                encounter = Encounter(
                    type=EventType.A3,
                    subject=subject,
                    route=np.asarray(turn.route, dtype=np.float64),
                    candidates=candidates,
                    intent_source=turn.intent_source,
                    bystanders=bystanders,
                )
                result.append((encounter, turn))
    return result


def encounters(
    ctx: ScenarioContext, cfg: A3Config = DEFAULT_CONFIG
) -> list[tuple[Encounter, Turn]]:
    """Encounters for every clear left/right turn of a subject vehicle."""
    turns_cache: dict[int, list[Turn]] = {}
    route_cache: dict[int, list[regions.AgentRoute]] = {}
    return _encounters_with_turns(ctx, cfg, turns_cache, route_cache)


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
    turns_cache: dict[int, list[Turn]],
    route_cache: dict[int, list[regions.AgentRoute]],
) -> list[NearMiss]:
    """Turn doubts (17-degree boundary / unknown intent) with real opponents."""
    scenario = ctx.scenario
    agents = scenario.agents
    out: list[NearMiss] = []
    for subject, turns in _subject_turns(ctx, turns_cache).items():
        if int(agents.types[subject]) != int(AgentType.VEHICLE):
            continue
        for turn in turns:
            if not turn.doubts:
                continue
            places = _turn_places(ctx, subject, turn, cfg, route_cache)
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
    cache = getattr(ctx, "_a3_result", None)
    if cache is not None and cache[0] is ctx.scenario:
        return list(cache[1]), list(cache[2])
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    turns_cache: dict[int, list[Turn]] = {}
    route_cache: dict[int, list[regions.AgentRoute]] = {}
    for encounter, turn in _encounters_with_turns(ctx, cfg, turns_cache, route_cache):
        assessed = assess(ctx, encounter)
        if assessed.has_evidence:
            summary = assessed.summary
            signal = turn_signal_control(
                ctx,
                turn,
                t_start=int(summary.t_start) if summary.t_start is not None else 0,
                t_decision=summary.t_decision,
            )
            events.append(build_event(ctx, assessed, signal))
        else:
            near_misses.extend(evidence_near_misses(ctx, assessed))
    near_misses.extend(_condition_near_misses(ctx, cfg, turns_cache, route_cache))
    near_misses = _dedupe_near_misses(near_misses)
    ctx._a3_result = (ctx.scenario, events, near_misses)
    return list(events), list(near_misses)


def detect(ctx: ScenarioContext) -> list[Event]:
    events, _near = _run(ctx)
    return events


def near_misses(ctx: ScenarioContext) -> list[NearMiss]:
    _events, near = _run(ctx)
    return near
