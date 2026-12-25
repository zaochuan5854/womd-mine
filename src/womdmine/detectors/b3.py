"""B3 detector: another vehicle cuts in ahead in the subject's lane.

The detector answers only which vehicles are about to enter (or are entering)
the subject's lane immediately ahead of the subject.  The lane change of the
other vehicle, the lane order, the common area and the evidence that motion
changed come from the shared layers:

1. Candidates are screened before the expensive ``find_lane_changes`` call.
   A vehicle is examined only when it is ahead of the subject's route at
   some observed step and outside the subject's lane (an adjacent lane, or
   off-lane) at some observed step.  The outside test also accepts a
   geometric lateral offset so a lane-matcher miss cannot hide a vehicle.
   An aborted cut-in (moves towards the lane and returns) never changes the
   assigned lane number; it stays outside the subject's lane and passes the
   screen without requiring a lane-id transition.
2. ``maneuvers.lane_changes.find_lane_changes`` is called on the screened
   vehicles.  Changes whose target lane is not the subject's lane (or, when
   the subject is also changing lanes or turning, the subject's destination
   lane) are not B3.  Doubts on the other vehicle's lane change are sorted
   with the same shared rule as B1; excluded changes that were close ahead
   are recorded as condition near-misses.
3. The other vehicle must be immediately ahead of the subject
   (``lane_order.neighbours_in_lane_range``, no vehicle in between) and
   within headway 3 s or 15 m at some step from the start of its lateral
   movement until 1 s after crossing the boundary; an aborted movement is
   checked until it returns.  Where the vehicle has not yet been assigned
   to the target lane, the same order is read on the lane it is leaving, and
   a nearer vehicle in the target lane blocks the candidate.
4. ``regions.joining_region(..., known_join=True)`` gives the common area.
5. ``encounter.assess`` applies the shared evidence rules with
   ``short_pet_s=2.0``; only opponents with evidence become an ``Event``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from womdmine import detector_support, geometry, lane_order, maneuvers
from womdmine.context import ScenarioContext
from womdmine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    condition_near_miss,
    evidence_near_misses,
)
from womdmine.events import Event, EventType, NearMiss
from womdmine.evidence import SAME_DIRECTION_CONFIG, EvidenceConfig
from womdmine.maneuvers.lane_changes import LaneChange
from womdmine.maneuvers.turns import TurnStage
from womdmine.types import AgentType

N_STEPS = 91


@dataclass(frozen=True)
class B3Config:
    """Thresholds for B3 with units and rationale.

    ``max_headway_s=3.0`` and ``max_distance_m=15.0`` are the spec chapter 4
    B3 bound for "immediately ahead" (headway time or bumper-to-bumper gap).
    ``post_cross_s=1.0`` is design 11.7: the cut-in is checked from the start
    of lateral movement until one second after the body crosses the lane
    boundary, so the order after the new lane is entered is included.
    ``in_intersection_max_turn_deg=35.0`` uses the same straight-versus-turn
    separation and rationale as B1 (see ``docs/detectors/b1.md``).
    ``exclude_after_turn`` is ``True``, matching B1.  In development figures
    the after-turn movements were post-turn positioning or following and the
    one event they would add had no subject reaction; see
    ``docs/detectors/b3.md``.

    ``min_lateral_offset_m=1.0`` is B2's limit for one column: a vehicle never
    that far beside the subject's path did not come from another lane.  Lane
    numbers alone switch between the two lanes of a double turn.

    Screening margins only widen the set of vehicles sent to the lane-change
    detector; they never decide an event.  ``screen_ahead_margin_m=1.0``
    absorbs the small difference between projecting onto the subject route
    and onto a lane chain; a vehicle farther behind cannot be reported ahead
    by ``lane_order``.  ``screen_outside_lateral_m=2.0`` is above half a
    lane width (about 1.75 m) and below the 3.5 m lane spacing, so a vehicle
    whose lane assignment says "same lane" but whose lateral offset is that
    large is still examined.  ``screen_near_lateral_margin_m=0.5`` is added
    to the two bodies' half widths: a vehicle that never comes within that
    lateral distance of the subject route cannot have a swept area overlap
    with it, so its lane change cannot make a B3 conflict.  The longitudinal
    screen allows ``screen_headway_s=3.6`` (above the spec's 3 s) times the
    subject speed plus ``screen_gap_margin_m=10`` m (two car lengths), again
    wider than the event bound.  ``subject_maneuver_lateral_m=0.5`` is the
    lane-centre offset at which a subject whose lane has not yet switched is
    examined with the maneuver layer, to include a simultaneous lane change
    or turn without calling that layer for every lane-keeping subject.

    ``evidence`` passes the B1-B3 short-PET limit of 2.0 s to the shared
    evidence layer.
    """

    max_headway_s: float = 3.0
    max_distance_m: float = 15.0
    min_lateral_offset_m: float = 1.0
    post_cross_s: float = 1.0
    screen_ahead_margin_m: float = 1.0
    screen_outside_lateral_m: float = 2.0
    screen_near_lateral_margin_m: float = 0.5
    screen_headway_s: float = 3.6
    screen_gap_margin_m: float = 10.0
    screen_lateral_motion_m: float = 0.7
    subject_maneuver_lateral_m: float = 0.5
    in_intersection_max_turn_deg: float = 35.0
    exclude_after_turn: bool = True
    evidence: EvidenceConfig = SAME_DIRECTION_CONFIG


CONFIG = B3Config()


@dataclass
class _Route:
    points: np.ndarray
    lane_ids: tuple[int, ...]
    prepared: geometry.PreparedPolyline | None
    subject_s: np.ndarray | None


@dataclass
class _SubjectInfo:
    subject: int
    routes: list[_Route]
    track_lanes: set[int]
    lane_ids_by_step: np.ndarray
    valid_steps: np.ndarray
    xy: np.ndarray
    speed: np.ndarray
    lateral_offset_max: float = 0.0
    routes_loaded: bool = False
    extras_loaded: bool = False
    extra_routes: list[_Route] = field(default_factory=list)
    extra_lanes: set[int] = field(default_factory=set)
    has_maneuver: bool = False


@dataclass(frozen=True)
class _CandidatePair:
    opponent: int
    change: LaneChange
    subject_route: np.ndarray
    candidate: OpponentCandidate


@dataclass(frozen=True)
class _ScreenData:
    """Scene-level arrays for the geometric candidate screen."""

    agents: list[int]
    index_by_agent: dict[int, int]
    points: np.ndarray
    owner: np.ndarray
    step: np.ndarray
    widths: np.ndarray


def _make_route(
    points: np.ndarray, lane_ids: tuple[int, ...], subject_xy: np.ndarray, subject_valid: np.ndarray
) -> _Route:
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    prepared = None
    subject_s = None
    if pts.shape[0] >= 2 and np.isfinite(pts).all():
        prepared = geometry.prepare_polyline(pts, need_bounds=False, need_headings=False)
        if prepared.locate_valid and np.any(subject_valid):
            s_arr = np.full(N_STEPS, np.nan, dtype=np.float64)
            steps = np.flatnonzero(subject_valid)
            s_v, _d, _h, ok = geometry.prepared_extended_locate_many(
                prepared, subject_xy[steps]
            )
            s_arr[steps[ok]] = s_v[ok]
            subject_s = s_arr
    return _Route(pts, lane_ids, prepared, subject_s)


def _make_observed_route(
    subject_xy: np.ndarray, subject_valid: np.ndarray
) -> _Route | None:
    steps = np.flatnonzero(subject_valid)
    if steps.size < 2:
        return None
    pts = np.ascontiguousarray(subject_xy[steps], dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    if float(cumulative[-1]) <= 1e-9:
        return None
    prepared = geometry.prepare_polyline(
        pts, need_bounds=False, need_headings=False
    )
    if not prepared.locate_valid:
        return None
    s_arr = np.full(N_STEPS, np.nan, dtype=np.float64)
    s_arr[steps] = cumulative
    return _Route(pts, (), prepared, s_arr)


def _subject_info(ctx: ScenarioContext, subject: int) -> _SubjectInfo:
    interp = ctx.interp
    valid = np.asarray(interp.valid[subject], dtype=bool)
    xy = np.asarray(interp.xy[subject], dtype=np.float64)
    finite = np.isfinite(xy).all(axis=-1)
    subject_valid = valid & finite
    track = ctx.lane_track(subject)
    lane_arr = np.full(N_STEPS, -1, dtype=np.int64)
    raw_lanes = getattr(track, "lane_id", None)
    if raw_lanes is not None:
        n = min(N_STEPS, len(raw_lanes))
        lane_arr[:n] = np.asarray(raw_lanes[:n], dtype=np.int64)
    track_lanes = {int(v) for v in lane_arr[subject_valid].tolist() if int(v) >= 0}
    lateral_offset_max = 0.0
    raw_d = getattr(track, "d", None)
    if raw_d is not None:
        d_arr = np.asarray(raw_d, dtype=np.float64)
        d_sel = d_arr[subject_valid & np.isfinite(d_arr)]
        if d_sel.size:
            lateral_offset_max = float(np.max(np.abs(d_sel)))
    vel = np.asarray(interp.vel[subject], dtype=np.float64)
    speed = np.where(np.isfinite(vel).all(axis=-1), np.hypot(vel[:, 0], vel[:, 1]), 0.0)
    coarse_route = _make_observed_route(xy, subject_valid)
    routes = [coarse_route] if coarse_route is not None else []
    return _SubjectInfo(
        subject=int(subject),
        routes=routes,
        track_lanes=track_lanes,
        lane_ids_by_step=lane_arr,
        valid_steps=np.flatnonzero(subject_valid),
        xy=xy,
        speed=speed,
        lateral_offset_max=lateral_offset_max,
    )


def _load_subject_routes(ctx: ScenarioContext, info: _SubjectInfo) -> None:
    """Replace the coarse observed screening route with full lane routes."""
    if info.routes_loaded:
        return
    info.routes_loaded = True
    subject = info.subject
    options = detector_support.agent_route_options(ctx, subject)
    subject_valid = np.asarray(ctx.interp.valid[subject], dtype=bool) & np.isfinite(
        info.xy
    ).all(axis=-1)
    routes: list[_Route] = []
    for option in options:
        routes.append(_make_route(option.points, option.lane_ids, info.xy, subject_valid))
    if not info.track_lanes:
        for route in routes:
            info.track_lanes.update(int(v) for v in route.lane_ids)
    if routes:
        info.routes = routes
    elif detector_support.observed_points(ctx, subject) is not None:
        pts = detector_support.observed_points(ctx, subject)
        info.routes = [_make_route(pts, (), info.xy, subject_valid)]


def _ensure_subject_extras(ctx: ScenarioContext, info: _SubjectInfo) -> None:
    """Load the subject's own lane changes and turns only when a target lane
    is not already an observed subject lane.  A subject changing lanes or
    turning keeps its destination route and does not drop the cut-in."""
    if info.extras_loaded:
        return
    info.extras_loaded = True
    subject = info.subject
    for change in maneuvers.lane_changes.find_lane_changes(ctx, subject):
        lanes = tuple(dict.fromkeys((int(change.from_lane), int(change.to_lane))))
        info.extra_routes.append(
            _make_route(
                change.route,
                lanes,
                info.xy,
                np.asarray(ctx.interp.valid[subject], dtype=bool)
                & np.isfinite(info.xy).all(axis=-1),
            )
        )
        info.extra_lanes.add(int(change.to_lane))
        info.has_maneuver = True
    for turn in maneuvers.turns.find_turns(ctx, subject):
        if turn.stage is TurnStage.WAITING:
            continue
        lanes: list[int] = []
        if turn.approach_lane is not None:
            lanes.append(int(turn.approach_lane))
        lanes.extend(int(v) for v in turn.connector_lanes)
        if turn.exit_lane is not None:
            lanes.append(int(turn.exit_lane))
        info.extra_routes.append(
            _make_route(
                turn.route,
                tuple(dict.fromkeys(lanes)),
                info.xy,
                np.asarray(ctx.interp.valid[subject], dtype=bool)
                & np.isfinite(info.xy).all(axis=-1),
            )
        )
        info.extra_lanes.update(lanes)
        info.has_maneuver = True


def _routes_for_target(info: _SubjectInfo, target_lane: int) -> list[_Route]:
    matching_extra = [
        route
        for route in info.extra_routes
        if target_lane in route.lane_ids and route.points.shape[0] >= 2
    ]
    matching_base = [
        route
        for route in info.routes
        if target_lane in route.lane_ids and route.points.shape[0] >= 2
    ]
    if matching_extra or matching_base:
        out = matching_extra + matching_base
        # Deduplicate identical point arrays in order.
        seen: set[bytes] = set()
        unique: list[_Route] = []
        for route in out:
            key = route.points.tobytes()
            if key in seen:
                continue
            seen.add(key)
            unique.append(route)
        return unique
    return [route for route in info.routes if route.points.shape[0] >= 2] + [
        route for route in info.extra_routes if route.points.shape[0] >= 2
    ]


def _build_screen_data(ctx: ScenarioContext) -> _ScreenData:
    agents_obj = ctx.scenario.agents
    n_agents = len(agents_obj.ids)
    vehicle_agents = [
        i for i in range(n_agents)
        if int(agents_obj.types[i]) == int(AgentType.VEHICLE)
    ]
    if not vehicle_agents:
        return _ScreenData(
            agents=[],
            index_by_agent={},
            points=np.zeros((0, 2), dtype=np.float64),
            owner=np.zeros(0, dtype=np.int64),
            step=np.zeros(0, dtype=np.int64),
            widths=np.zeros(0, dtype=np.float64),
        )
    interp = ctx.interp
    valid = np.asarray(interp.valid[vehicle_agents], dtype=bool)
    xy = np.asarray(interp.xy[vehicle_agents], dtype=np.float64)
    finite = np.isfinite(xy).all(axis=-1)
    mask = valid & finite
    owner, step = np.nonzero(mask)
    points = xy[mask]
    widths = np.asarray(
        [
            geometry.agent_size(agents_obj, agent)[1]
            for agent in vehicle_agents
        ],
        dtype=np.float64,
    )
    return _ScreenData(
        agents=vehicle_agents,
        index_by_agent={agent: pos for pos, agent in enumerate(vehicle_agents)},
        points=np.ascontiguousarray(points, dtype=np.float64),
        owner=np.ascontiguousarray(owner, dtype=np.int64),
        step=np.ascontiguousarray(step, dtype=np.int64),
        widths=widths,
    )


def _screen_subject_opponents(
    ctx: ScenarioContext,
    info: _SubjectInfo,
    data: _ScreenData,
    config: B3Config,
) -> list[int]:
    """Cheap geometric filter before find_lane_changes.

    A vehicle is kept when, somewhere in the observation, it is ahead of the
    subject's route within a widened headway/gap bound, comes laterally near
    enough for the two body sweeps to overlap, and is outside the subject's
    lane.  The outside test is not solely the lane id: an offset beyond half
    a lane width also counts.  The projections of all agents are computed in
    one batch per subject route.
    """
    n_local = len(data.agents)
    if n_local == 0 or not data.points.size:
        return []
    local_subject = data.index_by_agent.get(info.subject)
    if local_subject is None:
        return []
    _ls, width_s = geometry.agent_size(ctx.scenario.agents, info.subject)
    owner = data.owner
    steps = data.step
    not_subject = owner != int(local_subject)
    ahead_close_any = np.zeros(n_local, dtype=bool)
    near_lateral_any = np.zeros(n_local, dtype=bool)
    lateral_outside_any = np.zeros(n_local, dtype=bool)
    speed_pt = info.speed[steps]
    limit = (
        float(config.screen_headway_s) * np.maximum(speed_pt, 0.0)
        + float(config.screen_gap_margin_m)
    )
    width_pt = data.widths[owner]
    near_limit = (
        0.5 * (float(width_s) + width_pt)
        + float(config.screen_near_lateral_margin_m)
    )
    for route in info.routes:
        if route.prepared is None or route.subject_s is None:
            continue
        s_o, d_o, _h, ok = geometry.prepared_extended_locate_many(
            route.prepared, data.points
        )
        if not np.any(ok):
            continue
        subject_s = route.subject_s[steps]
        common = ok & np.isfinite(subject_s) & not_subject
        separation = s_o - subject_s
        ahead_close = (
            common
            & (separation >= -float(config.screen_ahead_margin_m))
            & (separation <= limit)
        )
        near = ok & not_subject & (np.abs(d_o) <= near_limit)
        lateral_out = (
            ok & not_subject & (np.abs(d_o) > float(config.screen_outside_lateral_m))
        )
        if np.any(ahead_close):
            ids = owner[ahead_close]
            ahead_close_any[np.unique(ids)] = True
        if np.any(near):
            ids = owner[near]
            near_lateral_any[np.unique(ids)] = True
        if np.any(lateral_out):
            ids = owner[lateral_out]
            lateral_outside_any[np.unique(ids)] = True
    candidates = np.flatnonzero(ahead_close_any & near_lateral_any)
    if not candidates.size:
        return []
    kept: list[int] = []
    for local in candidates.tolist():
        if local == local_subject:
            continue
        opponent = int(data.agents[local])
        track = ctx.lane_track(opponent)
        raw_d = getattr(track, "d", None)
        if raw_d is None:
            continue
        d_arr = np.asarray(raw_d, dtype=np.float64)
        valid = np.asarray(ctx.interp.valid[opponent], dtype=bool) & np.isfinite(
            ctx.interp.xy[opponent]
        ).all(axis=-1)
        d_sel = d_arr[valid & np.isfinite(d_arr)] if d_arr.shape[0] >= N_STEPS else d_arr[
            np.isfinite(d_arr)
        ]
        if d_sel.size == 0 or float(np.max(np.abs(d_sel))) < float(
            config.screen_lateral_motion_m
        ):
            continue
        if bool(lateral_outside_any[local]):
            kept.append(opponent)
            continue
        opp_lane = np.full(N_STEPS, -1, dtype=np.int64)
        raw = getattr(track, "lane_id", None)
        if raw is not None:
            n = min(N_STEPS, len(raw))
            opp_lane[:n] = np.asarray(raw[:n], dtype=np.int64)
        compare_steps = np.flatnonzero(valid)
        if compare_steps.size == 0:
            continue
        opp_l = opp_lane[compare_steps]
        subj_l = info.lane_ids_by_step[compare_steps]
        outside_lane = bool(np.any((opp_l < 0) | (subj_l < 0) | (opp_l != subj_l)))
        if outside_lane:
            kept.append(opponent)
    return kept


def _order_matches(
    ctx: ScenarioContext,
    subject: int,
    change: LaneChange,
    steps: list[int],
    route: np.ndarray,
    config: B3Config,
) -> bool:
    """Whether the changing vehicle is immediately ahead within threshold.

    The nearest vehicle ahead is read on the target lane; before the lane
    assignment crosses, the vehicle is still assigned to the lane it leaves,
    so the same order is also read there.  In that case a nearer vehicle in
    the target lane blocks the candidate, because it would lie between the
    subject and the changing vehicle.
    """
    if not steps:
        return False
    opponent = int(change.agent)
    target_lane = int(change.to_lane)
    from_lane = int(change.from_lane)
    target = lane_order.neighbours_in_lane_range(
        ctx, subject, target_lane, steps, route=route
    )
    if from_lane == target_lane:
        from_results = None
    else:
        from_results = lane_order.neighbours_in_lane_range(
            ctx, subject, from_lane, steps, route=route
        )
    for neighbours in target:
        ahead = neighbours.ahead
        if ahead is None or int(ahead.agent) != opponent:
            continue
        if detector_support.within_threshold(
            ahead,
            max_headway_s=config.max_headway_s,
            max_distance_m=config.max_distance_m,
        ):
            return True
    if from_results is None:
        return False
    for idx, neighbours in enumerate(from_results):
        ahead = neighbours.ahead
        if ahead is None or int(ahead.agent) != opponent:
            continue
        if not detector_support.within_threshold(
            ahead,
            max_headway_s=config.max_headway_s,
            max_distance_m=config.max_distance_m,
        ):
            continue
        target_ahead = target[idx].ahead
        if target_ahead is None or float(target_ahead.gap_m) >= float(ahead.gap_m) - 1e-9:
            return True
    return False


def _came_from_beside(
    ctx: ScenarioContext,
    opponent: int,
    change: LaneChange,
    subject_route: np.ndarray,
    config: B3Config,
) -> bool:
    """Whether the vehicle was beside the subject's path before the change ended."""
    until = int(change.t_end if change.t_cross is None else change.t_cross)
    xy = np.asarray(ctx.interp.xy[opponent, : until + 1], dtype=np.float64)
    seen = np.asarray(ctx.interp.valid[opponent, : until + 1], dtype=bool)
    return detector_support.ever_laterally_apart(
        [(xy[seen], subject_route)], config.min_lateral_offset_m
    )


def _change_window(change: LaneChange, config: B3Config) -> list[int]:
    return detector_support.window_steps(
        change,
        post_cross_s=config.post_cross_s,
        aborted_to_return=True,
    )


def _change_exclusions(
    ctx: ScenarioContext,
    opponent: int,
    change: LaneChange,
    config: B3Config,
) -> list[str]:
    return detector_support.excluded_doubts(
        ctx,
        opponent,
        change,
        in_intersection_max_turn_deg=config.in_intersection_max_turn_deg,
        exclude_after_turn=config.exclude_after_turn,
    )


def _neighbour_lanes(ctx: ScenarioContext, lane_ids: set[int]) -> set[int]:
    lanes = ctx.scenario.map.lanes
    out: set[int] = set()
    for lid in lane_ids:
        lane = lanes.get(int(lid))
        if lane is None:
            continue
        for nbr in list(lane.left_neighbors) + list(lane.right_neighbors):
            out.add(int(nbr.lane_id))
    return out


def _relevant_lane(
    ctx: ScenarioContext,
    info: _SubjectInfo,
    target_lane: int,
    config: B3Config,
) -> bool:
    target = int(target_lane)
    if target in info.track_lanes:
        return True
    _load_subject_routes(ctx, info)
    if any(target in route.lane_ids for route in info.routes):
        return True
    if target not in _neighbour_lanes(ctx, info.track_lanes):
        return False
    # The target is beside a lane the subject used.  Only a subject that is
    # actually moving towards another lane can be changing into it; a
    # lane-keeping subject stays near its lane centre (noise < 0.5 m).
    if (
        info.lateral_offset_max < float(config.subject_maneuver_lateral_m)
        and len(info.track_lanes) <= 1
    ):
        return False
    _ensure_subject_extras(ctx, info)
    return target in info.extra_lanes


def _analyze(ctx: ScenarioContext, config: B3Config) -> detector_support.Analysis:
    agents = ctx.scenario.agents
    n_agents = len(agents.ids)
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    lane_change_cache: dict[int, list[LaneChange]] = {}
    screen_data = _build_screen_data(ctx)

    def changes_of(agent: int) -> list[LaneChange]:
        idx = int(agent)
        if idx not in lane_change_cache:
            lane_change_cache[idx] = list(
                maneuvers.lane_changes.find_lane_changes(ctx, idx)
            )
        return lane_change_cache[idx]

    for subject in ctx.subject_indices():
        s_idx = int(subject)
        if s_idx < 0 or s_idx >= n_agents:
            continue
        if int(agents.types[s_idx]) != int(AgentType.VEHICLE):
            continue
        info = _subject_info(ctx, s_idx)
        if not info.routes:
            continue
        screened = _screen_subject_opponents(ctx, info, screen_data, config)
        if not screened:
            continue

        # Group accepted candidates by subject route.
        candidate_groups: dict[bytes, tuple[np.ndarray, list[OpponentCandidate]]] = {}

        for opponent in screened:
            for change in changes_of(opponent):
                target_lane = int(change.to_lane)
                steps = _change_window(change, config)
                if not steps:
                    continue
                if not _relevant_lane(ctx, info, target_lane, config):
                    continue
                _load_subject_routes(ctx, info)
                excluded = _change_exclusions(ctx, opponent, change, config)
                if excluded:
                    # Record a condition near-miss only when this vehicle was
                    # otherwise immediately ahead within the B3 bound.
                    routed = _routes_for_target(info, target_lane)
                    if not any(
                        _order_matches(
                            ctx, s_idx, change, steps, route.points, config
                        )
                        for route in routed
                    ):
                        continue
                    subject_route = routed[0].points
                    encounter: Encounter = detector_support.minimal_encounter(
                        EventType.B3,
                        s_idx,
                        subject_route,
                        config.evidence,
                    )
                    values = detector_support.near_miss_values(change)
                    for reason in excluded:
                        near_misses.append(
                            condition_near_miss(
                                ctx,
                                encounter,
                                opponent,
                                reason,
                                values,
                            )
                        )
                    continue

                opponent_routes = detector_support.agent_route_points(
                    ctx, opponent, target_lane
                )
                matched: _CandidatePair | None = None
                for subject_route in _routes_for_target(info, target_lane):
                    if not _order_matches(
                        ctx,
                        s_idx,
                        change,
                        steps,
                        subject_route.points,
                        config,
                    ):
                        continue
                    candidate = detector_support.candidate_for_opponent(
                        ctx,
                        s_idx,
                        subject_route.points,
                        opponent,
                        opponent_routes,
                    )
                    if candidate is None:
                        continue
                    if not _came_from_beside(
                        ctx, opponent, change, subject_route.points, config
                    ):
                        continue
                    matched = _CandidatePair(
                        opponent=opponent,
                        change=change,
                        subject_route=subject_route.points,
                        candidate=candidate,
                    )
                    break
                if matched is None:
                    continue
                key = matched.subject_route.tobytes()
                group = candidate_groups.get(key)
                if group is None:
                    group = (matched.subject_route, [])
                    candidate_groups[key] = group
                # One candidate per opponent within an encounter.
                if not any(int(c.agent) == matched.opponent for c in group[1]):
                    group[1].append(matched.candidate)

        for subject_route, candidates in candidate_groups.values():
            if not candidates:
                continue
            encounter = detector_support.minimal_encounter(
                EventType.B3,
                s_idx,
                subject_route,
                config.evidence,
                tuple(candidates),
            )
            assessed = assess(ctx, encounter)
            if assessed.has_evidence:
                events.append(build_event(ctx, assessed))
            near_misses.extend(evidence_near_misses(ctx, assessed))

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


def _cached_analysis(ctx: ScenarioContext, config: B3Config) -> detector_support.Analysis:
    return ctx.memo(("detectors.b3.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: B3Config = CONFIG) -> list[Event]:
    return list(_cached_analysis(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: B3Config = CONFIG) -> list[NearMiss]:
    return list(_cached_analysis(ctx, config).near_misses)


__all__ = ["B3Config", "CONFIG", "detect", "near_misses"]
