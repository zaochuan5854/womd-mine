"""A2: right turn merging with traffic entering the right-turn destination.

The detector answers only "which right-turn subjects exist, and which vehicles
can meet them on the road they turn into".  Turn recognition, approaches, exit
lanes, regions, evidence, signal control and event assembly come from the
shared layers.

Selection follows docs/algorithm_design.md 11.7:

* The subject's right turn comes from ``maneuvers.turns.find_turns``; a
  dedicated right-turn lane waiting until the end is included, while a shared
  lane waiting with ``intent_unknown`` is reported as a near miss.
* Potential opponents are vehicles entering the right-turn destination road
  from another approach: straight traffic from the left, an oncoming left-turn
  vehicle, or a vehicle making a U-turn from the right-side approach.  A
  vehicle following the same approach (including a preceding right-turner) and
  a vehicle already driving on the exit road are not opponents.
* Same destination lane -> ``regions.joining_region(..., known_join=True)``;
  only crossing / overlapping in other lanes -> ``regions.crossing_region``.
  An undecided opponent destination keeps any route that can enter the
  destination (recall first) and records the inference as a condition near
  miss.
* Signal control is read at the shared stop-line crossing time.  Only ``red``,
  ``uncontrolled`` and ``ambiguous`` become events; ``permissive`` and
  ``protected`` stay as ``signal_*`` near misses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from womomine import geometry, kinematics, regions, turn_routes
from womomine.context import ScenarioContext
from womomine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    condition_near_miss,
    evidence_near_misses,
)
from womomine.events import Event, EventType, NearMiss
from womomine.evidence import EvidenceConfig
from womomine.maneuvers.turns import (
    Turn,
    TurnDirection,
    find_turns,
)
from womomine.right_of_way import turn_signal_control
from womomine.signals import SignalClassification, SignalControl
from womomine.turn_routes import RouteOption
from womomine.types import AgentType

_EVENT_ALLOWED_SIGNAL = frozenset(
    {
        SignalControl.RED,
        SignalControl.UNCONTROLLED,
        SignalControl.AMBIGUOUS,
    }
)


@dataclass(frozen=True)
class A2Config:
    """Thresholds that belong to the A2 type condition (units and rationale).

    ``same_approach_max_deg``: an opponent whose approach heading is within
    45 deg of the subject's approach is in the same-direction stream (a car
    ahead or behind, including a preceding right-turner), not cross traffic.
    Adjacent approaches are about 90 deg and oncoming about 180 deg apart, so
    45 deg sits halfway and also tolerates skewed junctions.

    ``same_road_max_deg``: after turning, both vehicles must leave along the
    same road direction.  Parallel lanes of one exit road differ by only a
    few degrees, while a cross road (left-cross left turn or right-side
    straight) is about 90 or 180 deg away; 45 deg separates them and keeps
    skewed intersections.

    ``junction_near_m``: the shared conflict region must be within 25 m of the
    subject turn connector, matching A1.  The shared turn route extends 15 m
    past the connector, so 25 m covers the junction and the immediate exit
    where a lane shift after the turn can meet another vehicle.

    ``destination_start_margin_m``: a vehicle whose initial position is at
    least this far past the connector end along the exit direction, and whose
    initial heading follows the exit direction, is already on the destination
    road (ahead of the turn), not entering it.  2 m is about half a vehicle
    length and tolerates a position right at the connector end.

    ``connector_start_near_m``: only a vehicle initially this close to the
    subject's turn connector is checked against the connector's lane id, to
    catch a preceding right-turner already inside the same connector.  The
    lane width plus half a vehicle width is about 4 m.

    ``evidence_config`` keeps the spec 3.3 short-PET limit of 3 s (A2 is not
    one of the same-direction B1-B3 types).
    """

    same_approach_max_deg: float = 45.0
    same_road_max_deg: float = 45.0
    junction_near_m: float = 25.0
    destination_start_margin_m: float = 2.0
    connector_start_near_m: float = 4.0  # lane width + half body width
    # Cheap prefilter before touching turns/lane matching (which build the
    # lane graph for a whole scene).  ``turn_prefilter_deg`` is the observed
    # rightward heading drop that can still be an in-progress turn: the clear
    # turn band starts at 45 deg and turn_angle_small reaches down to 30 deg,
    # so 10 deg is far below it and only skips clearly non-turning subjects
    # while the final speed test keeps waiting subjects.  On the development
    # shard this caught every observed right turn except three straight
    # vehicles whose lane assignment had jumped through a turn connector.
    turn_prefilter_deg: float = 10.0
    waiting_speed_mps: float = 2.0  # matches turns.TurnConfig.wait_speed_mps
    waiting_min_s: float = 0.5  # matches turns.TurnConfig.wait_min_s
    stopped_speed_mps: float = 0.2  # matches turns._waiting_turns full stop
    # An opponent is only sent to shared routes/regions when its observed
    # trajectory comes this close to the subject's connector-and-exit tail.
    # Body-width overlap needs the centre lines within about 2 m; 10 m keeps a
    # vehicle entering the destination lane or crossing the junction while
    # skipping unrelated legs.  A truncated observation may still be
    # approaching; its straight extension up to ``prefilter_extension_m``
    # (60 m, the shared future-path horizon) is checked with a 15 m margin.
    prefilter_observed_near_m: float = 10.0
    prefilter_extension_near_m: float = 15.0
    prefilter_extension_m: float = 60.0
    evidence_config: EvidenceConfig = field(default_factory=lambda: EvidenceConfig())


CONFIG = A2Config()


@dataclass
class _AnalysisResult:
    events: list[Event]
    near_misses: list[NearMiss]


@dataclass
class _Destination:
    lanes: set[int]
    known: bool
    same_lane: bool
    known_heading: bool


@dataclass
class _CoveredOption:
    option: RouteOption
    region: np.ndarray
    destination: _Destination


@dataclass(frozen=True)
class _CheapMotion:
    points: np.ndarray
    initial_xy: np.ndarray
    initial_heading: float | None
    last_xy: np.ndarray
    last_heading: float | None
    last_step: int
    min_xy: np.ndarray
    max_xy: np.ndarray


def _subject_maybe_right_turn(
    ctx: ScenarioContext, subject: int, config: A2Config
) -> bool:
    """Cheap guard before find_turns; avoids building lanes in no-turn scenes."""
    interp = ctx.interp
    valid = np.asarray(interp.valid[subject], dtype=bool)
    xy = np.asarray(interp.xy[subject], dtype=np.float64)
    steps = np.flatnonzero(valid & np.isfinite(xy).all(axis=1))
    if steps.size == 0:
        return False
    heading = np.asarray(interp.heading[subject], dtype=np.float64)[steps]
    finite_h = heading[np.isfinite(heading)]
    if finite_h.size >= 2:
        unwrapped = np.unwrap(finite_h)
        running_max = np.maximum.accumulate(unwrapped)
        drawdown_deg = float(np.degrees(np.max(running_max - unwrapped)))
        if drawdown_deg >= config.turn_prefilter_deg - 1e-9:
            return True
    vel = np.asarray(interp.vel[subject], dtype=np.float64)
    speeds = np.sqrt(vel[:, 0] * vel[:, 0] + vel[:, 1] * vel[:, 1])
    last_idx = int(steps[-1])
    last_speed = float(speeds[last_idx])
    if not np.isfinite(last_speed) or last_speed >= config.waiting_speed_mps:
        return False
    slow_count = 0
    for raw_t in steps[::-1]:
        value = float(speeds[int(raw_t)])
        if np.isfinite(value) and value < config.waiting_speed_mps:
            slow_count += 1
        else:
            break
    duration_s = max(0, slow_count - 1) * kinematics.DT
    return duration_s >= config.waiting_min_s - 1e-9 or last_speed < config.stopped_speed_mps


def _cheap_motion(ctx: ScenarioContext, agent: int) -> _CheapMotion | None:
    idx = int(agent)
    interp = ctx.interp
    valid = np.asarray(interp.valid[idx], dtype=bool)
    xy = np.asarray(interp.xy[idx], dtype=np.float64)
    steps = np.flatnonzero(valid & np.isfinite(xy).all(axis=1))
    if steps.size == 0:
        return None
    points = np.asarray(xy[steps], dtype=np.float64)
    heading = np.asarray(interp.heading[idx], dtype=np.float64)[steps]
    finite = np.isfinite(heading)
    initial_heading: float | None = None
    last_heading: float | None = None
    if np.any(finite):
        finite_h = heading[finite]
        initial_heading = float(finite_h[0])
        last_heading = float(finite_h[-1])
    if initial_heading is None or last_heading is None:
        vel = np.asarray(interp.vel[idx], dtype=np.float64)[steps]
        norms = np.sqrt(vel[:, 0] * vel[:, 0] + vel[:, 1] * vel[:, 1])
        moving = np.isfinite(norms) & (norms > 1e-6)
        if np.any(moving):
            mv = vel[moving]
            headings = np.arctan2(mv[:, 1], mv[:, 0])
            if initial_heading is None:
                initial_heading = float(headings[0])
            if last_heading is None:
                last_heading = float(headings[-1])
    return _CheapMotion(
        points=points,
        initial_xy=np.asarray(points[0], dtype=np.float64),
        initial_heading=initial_heading,
        last_xy=np.asarray(points[-1], dtype=np.float64),
        last_heading=last_heading,
        last_step=int(steps[-1]),
        min_xy=np.min(points, axis=0),
        max_xy=np.max(points, axis=0),
    )


def _route_tail_samples(ctx: ScenarioContext, turn: Turn) -> np.ndarray:
    route = np.asarray(turn.route, dtype=np.float64).reshape(-1, 2)
    if route.shape[0] < 2:
        return route
    connector = turn_routes.turn_connector_points(ctx, turn)
    if connector.shape[0] > 0:
        s0, _ = geometry.polyline_project(route, np.asarray(connector[0], dtype=np.float64))
        if np.isfinite(s0):
            cumulative = geometry.polyline_arclengths(route, route)[0]
            keep = cumulative >= float(s0) - 1e-6
            tail = route[keep]
            if tail.shape[0] >= 2:
                route = tail
    total = geometry.polyline_length(route)
    if total <= 1e-6:
        return route[:1]
    ss = np.arange(0.0, total + 1e-9, 2.0)
    if ss.size == 0 or ss[-1] < total - 1e-9:
        ss = np.r_[ss, total]
    return np.asarray(geometry.polyline_sample_positions(route, ss), dtype=np.float64)


def _could_reach_subject(
    motion: _CheapMotion | None,
    subject_turn: Turn,
    tail: np.ndarray,
    tail_min: np.ndarray,
    tail_max: np.ndarray,
    config: A2Config,
) -> bool:
    if motion is None or tail.shape[0] == 0:
        return False
    if motion.initial_heading is not None and (
        turn_routes.angle_difference_deg(
            motion.initial_heading, subject_turn.approach_heading
        )
        < config.same_approach_max_deg - 1e-9
    ):
        return False
    margin = config.prefilter_observed_near_m
    boxes_close = not (
        motion.max_xy[0] < tail_min[0] - margin
        or motion.min_xy[0] > tail_max[0] + margin
        or motion.max_xy[1] < tail_min[1] - margin
        or motion.min_xy[1] > tail_max[1] + margin
    )
    if boxes_close:
        if tail.shape[0] < 2:
            distance = float(np.linalg.norm(motion.points - tail[0], axis=1).min())
        else:
            distance = float(np.min(geometry.polyline_distances(motion.points, tail)))
        if distance <= margin + 1e-9:
            return True
    if motion.last_step >= kinematics.N_STEPS - 1 or motion.last_heading is None:
        return False
    steps_m = np.arange(0.0, config.prefilter_extension_m + 1e-9, 10.0)
    direction = np.array(
        [math.cos(motion.last_heading), math.sin(motion.last_heading)],
        dtype=np.float64,
    )
    extension = motion.last_xy[None, :] + steps_m[:, None] * direction[None, :]
    if tail.shape[0] < 2:
        ext_distance = float(np.linalg.norm(extension - tail[0], axis=1).min())
    else:
        ext_distance = float(np.min(geometry.polyline_distances(extension, tail)))
    return ext_distance <= config.prefilter_extension_near_m + 1e-9


def _polyline_end_heading(points: np.ndarray) -> float | None:
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    for k in range(len(arr) - 2, -1, -1):
        seg = arr[k + 1] - arr[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def _mean_lane_heading(ctx: ScenarioContext, lane_ids: set[int]) -> float | None:
    vectors: list[np.ndarray] = []
    for raw_lid in sorted(lane_ids):
        h = turn_routes.lane_end_heading(ctx, raw_lid)
        if h is None or not np.isfinite(h):
            h = turn_routes.lane_start_heading(ctx, raw_lid)
        if h is not None and np.isfinite(h):
            vectors.append(np.array([math.cos(h), math.sin(h)], dtype=np.float64))
    if not vectors:
        return None
    mean = np.sum(np.asarray(vectors), axis=0)
    if float(np.linalg.norm(mean)) <= 1e-9:
        return None
    return float(np.arctan2(mean[1], mean[0]))


def _subject_destination(
    ctx: ScenarioContext, turn: Turn
) -> tuple[set[int], float | None, np.ndarray | None]:
    lanes = ctx.scenario.map.lanes
    if turn.exit_lane is not None and int(turn.exit_lane) in lanes:
        exit_lanes = {int(turn.exit_lane)}
    else:
        exit_lanes = turn_routes.turn_exit_lanes(ctx, turn)
    heading = _mean_lane_heading(ctx, exit_lanes)
    if heading is None:
        heading = _polyline_end_heading(turn.route)
    connector = turn_routes.turn_connector_points(ctx, turn)
    connector_end = (
        np.asarray(connector[-1], dtype=np.float64)
        if connector.shape[0] > 0
        else None
    )
    return exit_lanes, heading, connector_end


def _starts_on_destination(
    ctx: ScenarioContext,
    opponent: int,
    motion: _CheapMotion | None,
    subject_turn: Turn,
    exit_heading: float | None,
    connector_end: np.ndarray | None,
    config: A2Config,
) -> bool:
    """Whether the opponent is already driving along the right-turn exit road."""
    if motion is None:
        return False
    xy = motion.initial_xy
    heading = motion.initial_heading
    connector = turn_routes.turn_connector_points(ctx, subject_turn)
    if connector.shape[0] > 0:
        close = float(np.min(np.linalg.norm(connector - xy[None, :], axis=1)))
        if close <= config.connector_start_near_m + 1e-9:
            try:
                lane = int(ctx.lane_track(opponent).lane_id[
                    int(np.flatnonzero(np.asarray(ctx.interp.valid[opponent], dtype=bool))[0])
                ])
            except (AttributeError, IndexError, ValueError):
                lane = -1
            if lane >= 0 and lane in subject_turn.connector_lanes:
                return True
    if exit_heading is None or connector_end is None or heading is None:
        return False
    if (
        turn_routes.angle_difference_deg(heading, exit_heading)
        > config.same_road_max_deg + 1e-9
    ):
        return False
    forward = np.array([math.cos(exit_heading), math.sin(exit_heading)], dtype=np.float64)
    along = float(np.dot(xy - connector_end, forward))
    return along >= -config.destination_start_margin_m - 1e-9


def _observed_lane_ids(ctx: ScenarioContext, opponent: int) -> tuple[int, ...]:
    try:
        track = ctx.lane_track(opponent)
    except (AttributeError, IndexError, ValueError):
        return ()
    lanes = ctx.scenario.map.lanes
    out: list[int] = []
    for raw_lid, _start, _end in getattr(track, "sequence", []) or []:
        lid = int(raw_lid)
        if lid >= 0 and lid in lanes and lid not in out:
            out.append(lid)
    return tuple(out)


def _merge_lane_ids(
    observed: tuple[int, ...], extended: tuple[int, ...]
) -> tuple[int, ...]:
    out: list[int] = []
    for raw_lid in (*observed, *extended):
        lid = int(raw_lid)
        if lid >= 0 and lid not in out:
            out.append(lid)
    return tuple(out)


def _opponent_options(
    ctx: ScenarioContext,
    opponent: int,
) -> list[RouteOption]:
    observed_lanes = _observed_lane_ids(ctx, opponent)
    options: list[RouteOption] = []
    for route in regions.agent_routes(ctx, opponent):
        points = np.asarray(route.points, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] < 2 or not np.isfinite(points).all():
            continue
        lane_ids = _merge_lane_ids(
            observed_lanes,
            tuple(int(v) for v in (route.lane_ids or ())),
        )
        options.append(
            RouteOption(
                points=points,
                observed_length=float(route.observed_length),
                kind=turn_routes.route_kind(ctx, lane_ids),
                lane_ids=lane_ids,
            )
        )
    return options


def _option_destination(
    ctx: ScenarioContext,
    option: RouteOption,
    subject_exit_lanes: set[int],
    subject_exit_heading: float | None,
    config: A2Config,
) -> tuple[_Destination | None, bool]:
    """Return (destination, enters_right_turn_road)."""
    if option.turn is not None:
        lane_map = ctx.scenario.map.lanes
        if option.turn.exit_lane is not None and int(option.turn.exit_lane) in lane_map:
            lanes = {int(option.turn.exit_lane)}
            known = True
        else:
            lanes = turn_routes.turn_exit_lanes(ctx, option.turn)
            known = bool(lanes)
    else:
        lanes, known = turn_routes.route_destination_lanes(ctx, option.lane_ids)
    same_lane = bool(known and subject_exit_lanes and (lanes & subject_exit_lanes))
    if known:
        destination_match = same_lane
        known_heading = False
        if subject_exit_heading is not None:
            for lane in sorted(lanes):
                h = turn_routes.lane_end_heading(ctx, lane)
                if h is None or not np.isfinite(h):
                    h = turn_routes.lane_start_heading(ctx, lane)
                if h is None or not np.isfinite(h):
                    continue
                known_heading = True
                if (
                    turn_routes.angle_difference_deg(h, subject_exit_heading)
                    <= config.same_road_max_deg + 1e-9
                ):
                    destination_match = True
                    break
        if not destination_match:
            return None, False
        return (
            _Destination(
                lanes=set(lanes),
                known=True,
                same_lane=same_lane,
                known_heading=known_heading,
            ),
            True,
        )
    # Destination not decided by lane topology: use the route end direction.
    end_h = _polyline_end_heading(option.points)
    if (
        end_h is None
        or subject_exit_heading is None
        or turn_routes.angle_difference_deg(end_h, subject_exit_heading)
        > config.same_road_max_deg + 1e-9
    ):
        return None, False
    return (
        _Destination(
            lanes=set(),
            known=False,
            same_lane=False,
            known_heading=False,
        ),
        True,
    )


def _region_for_option(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    opponent: int,
    destination: _Destination,
    option: RouteOption,
) -> np.ndarray | None:
    if destination.same_lane:
        return regions.joining_region(
            ctx,
            subject,
            subject_route,
            opponent,
            option.points,
            known_join=True,
        )
    if destination.known:
        # Different lane(s) of the same road: keep only if body-width paths meet.
        return regions.crossing_region(
            ctx, subject, subject_route, opponent, option.points
        )
    # Undecided lane topology: try the join first, then the crossing area.
    region = regions.joining_region(
        ctx, subject, subject_route, opponent, option.points
    )
    if region is not None:
        return region
    return regions.crossing_region(ctx, subject, subject_route, opponent, option.points)


def _before_turn(
    ctx: ScenarioContext, subject_route: np.ndarray, turn: Turn, region: np.ndarray
) -> bool:
    """Whether the paths only meet before the right turn starts.

    A vehicle crossing the subject's path at an earlier side road does not
    enter the road the subject turns into, even when the two roads are parallel.
    """
    connector = turn_routes.turn_connector_points(ctx, turn)
    if connector.shape[0] == 0:
        return False
    corners = np.asarray(region, dtype=np.float64).reshape(-1, 2)
    along = geometry.polyline_arclengths(subject_route, np.vstack([connector[:1], corners]))[0]
    return bool(np.max(along[1:]) < along[0])


def _select_opponent(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    subject_turn: Turn,
    opponent: int,
    motion: _CheapMotion | None,
    subject_exit_lanes: set[int],
    subject_exit_heading: float | None,
    connector_end: np.ndarray | None,
    config: A2Config,
) -> tuple[
    OpponentCandidate | None,
    bool,
    dict[str, float | int | None] | None,
]:
    if _starts_on_destination(
        ctx,
        opponent,
        motion,
        subject_turn,
        subject_exit_heading,
        connector_end,
        config,
    ):
        return None, False, None
    if motion is not None and motion.initial_heading is not None:
        approach: float | None = float(motion.initial_heading)
    else:
        approach = turn_routes.base_approach_heading(ctx, opponent)
    if approach is None:
        return None, False, None
    if (
        turn_routes.angle_difference_deg(subject_turn.approach_heading, approach)
        < config.same_approach_max_deg - 1e-9
    ):
        return None, False, None
    options = _opponent_options(ctx, opponent)
    if not options:
        return None, False, None

    through: list[tuple[RouteOption, _Destination]] = []
    for option in options:
        destination, enters = _option_destination(
            ctx,
            option,
            subject_exit_lanes,
            subject_exit_heading,
            config,
        )
        if enters and destination is not None:
            through.append((option, destination))
    if not through:
        return None, False, None

    covered: list[_CoveredOption] = []
    for option, destination in through:
        region = _region_for_option(
            ctx, subject, subject_route, opponent, destination, option
        )
        if region is None:
            continue
        if not turn_routes.region_near_subject_junction(
            ctx, subject_turn, region, config.junction_near_m
        ) or _before_turn(ctx, subject_route, subject_turn, region):
            continue
        covered.append(
            _CoveredOption(
                option=option,
                region=np.asarray(region, dtype=np.float64),
                destination=destination,
            )
        )
    if not covered:
        return None, False, None

    observed = [
        item
        for item in covered
        if turn_routes.observed_part_reaches_region(ctx, opponent, item.option, item.region)
    ]
    pool = observed if observed else covered
    chosen = min(
        pool,
        key=lambda item: (
            turn_routes.region_progress(ctx, subject_route, item.region),
            0 if item.destination.same_lane else 1,
        ),
    )
    routes_total = len(options)
    routes_through = len(through)
    inferred = routes_total > routes_through or not chosen.destination.known
    values = (
        {
            "routes_total": routes_total,
            "routes_through": routes_through,
            "route_through_ratio": routes_through / float(routes_total),
            "destination_known": 1 if chosen.destination.known else 0,
        }
        if inferred
        else None
    )
    return (
        OpponentCandidate(
            agent=int(opponent),
            region=np.asarray(chosen.region, dtype=np.float64),
            route=np.asarray(chosen.option.points, dtype=np.float64),
        ),
        inferred,
        values,
    )


def _minimal_encounter(subject: int, turn: Turn, config: A2Config) -> Encounter:
    return Encounter(
        type=EventType.A2,
        subject=int(subject),
        route=np.asarray(turn.route, dtype=np.float64),
        candidates=(),
        intent_source=turn.intent_source,
        evidence_config=config.evidence_config,
    )


def _analyze(ctx: ScenarioContext, config: A2Config) -> _AnalysisResult:
    scenario = ctx.scenario
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    agent_count = len(scenario.agents.ids)
    motion_cache: dict[int, _CheapMotion | None] = {}
    for subject in ctx.subject_indices():
        if not _subject_maybe_right_turn(ctx, int(subject), config):
            continue
        turns = [
            t for t in find_turns(ctx, subject) if t.direction is TurnDirection.RIGHT
        ]
        for turn in turns:
            if turn.doubts:
                encounter = _minimal_encounter(int(subject), turn, config)
                condition = (
                    turn.doubts[0] if len(turn.doubts) == 1 else "+".join(turn.doubts)
                )
                near_misses.append(
                    condition_near_miss(
                        ctx,
                        encounter,
                        None,
                        condition,
                        {
                            "t_first": int(turn.t_first),
                            "t_enter": None if turn.t_enter is None else int(turn.t_enter),
                            "observed_length_m": float(turn.observed_length),
                        },
                    )
                )
        clear_turns = [t for t in turns if not t.doubts]
        for turn in clear_turns:
            subject_route = np.asarray(turn.route, dtype=np.float64)
            subject_exit_lanes, subject_exit_heading, connector_end = _subject_destination(
                ctx, turn
            )
            tail = _route_tail_samples(ctx, turn)
            tail_min = np.min(tail, axis=0) if tail.shape[0] else np.zeros(2)
            tail_max = np.max(tail, axis=0) if tail.shape[0] else np.zeros(2)
            candidates: list[OpponentCandidate] = []
            inferred: list[tuple[int, dict[str, float | int | None]]] = []
            for opponent in range(agent_count):
                if opponent == subject:
                    continue
                if int(scenario.agents.types[opponent]) != int(AgentType.VEHICLE):
                    continue
                if opponent not in motion_cache:
                    motion_cache[opponent] = _cheap_motion(ctx, opponent)
                if not _could_reach_subject(
                    motion_cache[opponent], turn, tail, tail_min, tail_max, config
                ):
                    continue
                candidate, was_inferred, values = _select_opponent(
                    ctx,
                    int(subject),
                    subject_route,
                    turn,
                    opponent,
                    motion_cache[opponent],
                    subject_exit_lanes,
                    subject_exit_heading,
                    connector_end,
                    config,
                )
                if candidate is not None:
                    candidates.append(candidate)
                    if was_inferred:
                        inferred.append((int(opponent), values or {}))
            encounter = Encounter(
                type=EventType.A2,
                subject=int(subject),
                route=subject_route,
                candidates=tuple(candidates),
                intent_source=turn.intent_source,
                evidence_config=config.evidence_config,
            )
            for opponent, values in inferred:
                near_misses.append(
                    condition_near_miss(
                        ctx,
                        encounter,
                        opponent,
                        "opponent_destination_inferred",
                        values,
                    )
                )
            if not candidates:
                continue
            assessed = assess(ctx, encounter)
            near_misses.extend(evidence_near_misses(ctx, assessed))
            if not assessed.has_evidence:
                continue
            signal: SignalClassification = turn_signal_control(
                ctx,
                turn,
                t_start=int(assessed.summary.t_start or 0),
            )
            if signal.control not in _EVENT_ALLOWED_SIGNAL:
                for assessment in assessed.summary.assessments:
                    near_misses.append(
                        condition_near_miss(
                            ctx,
                            encounter,
                            assessment.opponent,
                            f"signal_{signal.control.value}",
                            {
                                "t_start": assessed.summary.t_start,
                                "t_decision": assessed.summary.t_decision,
                                "signal_state": (
                                    None if signal.state is None else int(signal.state)
                                ),
                            },
                        )
                    )
                continue
            events.append(build_event(ctx, assessed, signal))
    return _AnalysisResult(events=events, near_misses=near_misses)


def _cached(ctx: ScenarioContext, config: A2Config) -> _AnalysisResult:
    return ctx.memo(("detectors.a2.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: A2Config = CONFIG) -> list[Event]:
    return list(_cached(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: A2Config = CONFIG) -> list[NearMiss]:
    return list(_cached(ctx, config).near_misses)


__all__ = ["A2Config", "CONFIG", "detect", "near_misses"]
