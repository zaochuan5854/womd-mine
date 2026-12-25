"""B4 detector: avoiding an obstacle by leaving the lane into another road user.

``maneuvers.avoidances`` answers which obstacle the subject avoided (or waits
behind), on which side and when.  This detector only decides who is met in the
part of the route that lies outside the original lane:

* vehicles immediately ahead or behind in a same-direction adjacent lane
  (``lane_order``), joined by ``regions.joining_region(..., known_join=True)``;
* oncoming vehicles and cyclists whose route crosses the detour
  (``regions.crossing_region``);
* same-direction cyclists whose route overlaps the detour, also with
  ``joining_region``.

The avoided obstacle itself is never an opponent, and regions outside the
lateral excursion are ignored.  Evidence comes from ``encounter.assess``:
same-direction pairs use ``SAME_DIRECTION_CONFIG`` (B1-B3 short PET, no D1 from
PET); oncoming pairs use ``DEFAULT_CONFIG``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womdmine import agent_facts, detector_support, geometry, lane_order, maneuvers, regions
from womdmine.context import ScenarioContext
from womdmine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    evidence_near_misses,
)
from womdmine.events import Event, EventType, NearMiss
from womdmine.evidence import DEFAULT_CONFIG, SAME_DIRECTION_CONFIG, EvidenceConfig
from womdmine.lane_paths import path_beside
from womdmine.maneuvers.avoidances import Avoidance
from womdmine.types import AgentType

N_STEPS = 91


@dataclass(frozen=True)
class B4Config:
    """Thresholds for B4 with units and rationale.

    ``opposite_min_deg=150.0`` matches A1/C1: a heading difference of 150..180
    degrees is oncoming; up to ``same_direction_max_deg=45.0`` is the same
    direction (a cyclist overtaken in the bump).  Both are measured between the
    routes where they meet; anything between is crossing traffic, which belongs
    to the junction types.  ``region_bump_margin_m=2.0`` allows a region centre
    slightly before or after the constructed lateral ramp while still keeping
    it in the excursion (the ramp is geometry, not a hard event edge).
    ``region_min_lateral_m=0.3`` requires the meeting place to lie on the
    avoidance side of the original lane centre.  ``screen_route_margin_m=25.0``
    and ``bump_screen_margin_m=30.0`` are spatial pre-screens before route
    extension; the exact region checks still decide.
    """

    opposite_min_deg: float = 150.0
    same_direction_max_deg: float = 45.0
    region_bump_margin_m: float = 2.0
    region_min_lateral_m: float = 0.3
    screen_route_margin_m: float = 25.0
    lane_order_chain_m: float = 60.0
    same_direction: EvidenceConfig = SAME_DIRECTION_CONFIG
    opposite: EvidenceConfig = DEFAULT_CONFIG


CONFIG = B4Config()


@dataclass(frozen=True)
class _ClassifiedCandidate:
    agent: int
    region: np.ndarray
    route: np.ndarray
    same_direction: bool


def _trajectory(ctx: ScenarioContext, agent: int) -> np.ndarray:
    return agent_facts.agent_facts(ctx).trajectory(int(agent))


def _region_in_bump(
    ctx: ScenarioContext,
    avoidance: Avoidance,
    region: np.ndarray,
    config: B4Config,
) -> bool:
    arr = np.asarray(region, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] < 3 or not np.isfinite(arr).all():
        return False
    center = np.mean(arr, axis=0)
    prep = avoidance.base_path._prepared()
    loc = geometry.prepared_extended_locate(prep, center)
    if loc is None:
        return False
    s_val, d_val, _h = loc
    if not (
        avoidance.bump_s_from - config.region_bump_margin_m <= s_val
        <= avoidance.bump_s_to + config.region_bump_margin_m
    ):
        return False
    side_sign = 1.0 if avoidance.side == "left" else -1.0
    return side_sign * float(d_val) >= config.region_min_lateral_m - 1e-9


def _direction(
    route: np.ndarray,
    other_route: np.ndarray,
    point: np.ndarray,
    config: B4Config,
) -> str | None:
    """"opposite", "same" or None (crossing) for two routes at ``point``."""
    angle = detector_support.route_heading_difference_deg(route, other_route, point)
    if angle is None:
        return None
    if angle >= config.opposite_min_deg - 1e-9:
        return "opposite"
    if angle <= config.same_direction_max_deg + 1e-9:
        return "same"
    return None


def _bump_bbox(route: np.ndarray, margin: float) -> tuple[float, float, float, float] | None:
    pts = np.asarray(route, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2 or not np.isfinite(pts).all():
        return None
    mins = np.min(pts, axis=0)
    maxs = np.max(pts, axis=0)
    return (
        float(mins[0]) - margin,
        float(mins[1]) - margin,
        float(maxs[0]) + margin,
        float(maxs[1]) + margin,
    )


def _bbox_near(
    ctx: ScenarioContext,
    agent: int,
    box: tuple[float, float, float, float],
) -> bool:
    facts = agent_facts.agent_facts(ctx)
    idx = int(agent)
    if not np.isfinite(facts.minx[idx]):
        return False
    return not (
        facts.maxx[idx] < box[0]
        or facts.minx[idx] > box[2]
        or facts.maxy[idx] < box[1]
        or facts.miny[idx] > box[3]
    )


def _same_direction_lane_neighbours(
    ctx: ScenarioContext,
    subject: int,
    avoidance: Avoidance,
) -> list[int]:
    side = avoidance.side
    follow = _trajectory(ctx, subject)
    try:
        beside = path_beside(
            ctx,
            avoidance.base_path,
            float(avoidance.peak_s),
            side,
            follow=follow if follow.shape[0] >= 2 else None,
        )
    except (ValueError, KeyError):
        beside = None
    if beside is None or not beside.path.lane_ids:
        return []
    prep = avoidance.base_path._prepared()
    px, py = geometry.prepared_sample_position_xy(prep, float(avoidance.peak_s))
    s_b_vals, _ = beside.path.locate(np.asarray([[px, py]], dtype=np.float64))
    if not np.isfinite(s_b_vals[0]):
        lane_id = int(beside.path.lane_ids[0])
    else:
        lane_id = int(beside.path.lane_at(float(s_b_vals[0])))
    if lane_id < 0:
        lane_id = int(beside.path.lane_ids[0])
    steps = [int(t) for t in avoidance.steps]
    if not steps:
        steps = [int(avoidance.t_start)]
    route_box = _bump_bbox(avoidance.route, 20.0)
    if route_box is None:
        return []
    facts = agent_facts.agent_facts(ctx)
    agents = ctx.scenario.agents
    hs = facts.heading[int(subject)]
    step_arr = np.asarray(steps, dtype=np.int64)
    step_arr = step_arr[(step_arr >= 0) & (step_arr < N_STEPS)]
    any_near = False
    for other in range(len(agents.ids)):
        if other in (int(subject), int(avoidance.obstacle)):
            continue
        if int(agents.types[other]) != int(AgentType.VEHICLE):
            continue
        if not np.isfinite(facts.minx[other]):
            continue
        if (
            facts.maxx[other] < route_box[0]
            or facts.minx[other] > route_box[2]
            or facts.maxy[other] < route_box[1]
            or facts.miny[other] > route_box[3]
        ):
            continue
        ho = facts.heading[other]
        if np.isfinite(hs) and np.isfinite(ho):
            diff = abs(
                float(np.degrees(float(geometry.wrap_angle(float(hs) - float(ho)))))
            )
            if diff > 60.0:
                continue
        if step_arr.size:
            valid_here = facts.valid_xy[other, step_arr]
            if not bool(np.any(valid_here)):
                continue
            steps_ok = step_arr[valid_here]
            pts_here = facts.xy[other, steps_ok]
            inside = (
                (pts_here[:, 0] >= route_box[0])
                & (pts_here[:, 0] <= route_box[2])
                & (pts_here[:, 1] >= route_box[1])
                & (pts_here[:, 1] <= route_box[3])
            )
            if not bool(np.any(inside)):
                continue
            subj_pts = facts.xy[int(subject), steps_ok]
            delta = pts_here - subj_pts
            motion = agent_facts.motion_facts(ctx)
            sp = motion.speed[int(subject), steps_ok]
            vel_s = np.asarray(ctx.interp.vel[int(subject)], dtype=np.float64)[
                steps_ok
            ]
            sdir = np.zeros((steps_ok.size, 2), dtype=np.float64)
            dir_ok = np.isfinite(sp) & (sp > 0.1) & np.isfinite(vel_s).all(axis=1)
            sdir[dir_ok, 0] = vel_s[dir_ok, 0] / sp[dir_ok]
            sdir[dir_ok, 1] = vel_s[dir_ok, 1] / sp[dir_ok]
            if not bool(np.any(dir_ok)):
                continue
            delta = delta[dir_ok]
            sdir = sdir[dir_ok]
            pts_here = pts_here[dir_ok]
            lon = delta[:, 0] * sdir[:, 0] + delta[:, 1] * sdir[:, 1]
            lat = delta[:, 0] * sdir[:, 1] - delta[:, 1] * sdir[:, 0]
            beside_here = (
                (np.abs(lon) <= 20.0)
                & (np.abs(lat) >= 1.0)
                & (np.abs(lat) <= 8.0)
            )
            if not bool(np.any(beside_here)):
                continue
            pts_side = pts_here[beside_here]
            _s_side, d_side = beside.path.locate(pts_side)
            if not bool(
                np.any(np.isfinite(d_side) & (np.abs(d_side) <= 4.0))
            ):
                continue
        any_near = True
        break
    if not any_near:
        return []
    found: list[int] = []
    seen: set[int] = {int(subject), int(avoidance.obstacle)}
    order_config = lane_order.LaneOrderConfig(
        chain_max_back_m=10.0,
        chain_max_ahead_m=10.0,
        chain_max_hops=1,
        chain_max_lanes=4,
    )
    for neighbours in lane_order.neighbours_in_lane_range(
        ctx,
        int(subject),
        lane_id,
        steps,
        order_config,
    ):
        for vehicle in (neighbours.ahead, neighbours.behind):
            if vehicle is None:
                continue
            agent = int(vehicle.agent)
            if agent in seen:
                continue
            found.append(agent)
            seen.add(agent)
    return found


def _analyse_avoidance(
    ctx: ScenarioContext,
    subject: int,
    avoidance: Avoidance,
    config: B4Config,
) -> tuple[list[Event], list[NearMiss]]:
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    candidates: dict[int, _ClassifiedCandidate] = {}
    same_direction_agents = _same_direction_lane_neighbours(
        ctx, subject, avoidance
    )
    route_bbox = _bump_bbox(avoidance.route, config.screen_route_margin_m)
    for opponent in same_direction_agents:
        if route_bbox is not None and not _bbox_near(ctx, opponent, route_bbox):
            continue
        routes = [
            option.points
            for option in detector_support.lightweight_route_options(
                ctx, opponent, 45.0
            )
        ]
        for opp_route in routes:
            region = regions.joining_region(
                ctx,
                subject,
                avoidance.route,
                opponent,
                opp_route,
                known_join=True,
            )
            if region is None:
                continue
            if not _region_in_bump(ctx, avoidance, region, config):
                continue
            candidates[opponent] = _ClassifiedCandidate(
                agent=int(opponent),
                region=np.asarray(region, dtype=np.float64),
                route=np.asarray(opp_route, dtype=np.float64),
                same_direction=True,
            )
            break

    box = _bump_bbox(avoidance.route, config.screen_route_margin_m)
    if box is not None:
        agents = ctx.scenario.agents
        facts = agent_facts.agent_facts(ctx)
        types = np.asarray(agents.types, dtype=np.int64)
        near_box = (
            np.isfinite(facts.minx)
            & (facts.maxx >= box[0])
            & (facts.minx <= box[2])
            & (facts.maxy >= box[1])
            & (facts.miny <= box[3])
            & np.isin(
                types,
                [int(AgentType.VEHICLE), int(AgentType.CYCLIST)],
            )
        )
        near_box[int(subject)] = False
        near_box[int(avoidance.obstacle)] = False
        peak = np.asarray(
            geometry.prepared_sample_position_xy(
                avoidance.base_path._prepared(), float(avoidance.peak_s)
            ),
            dtype=np.float64,
        )
        for opponent in np.flatnonzero(near_box).tolist():
            if opponent in candidates:
                continue
            agent_type = int(types[opponent])
            matched: _ClassifiedCandidate | None = None
            for option in detector_support.lightweight_route_options(
                ctx, opponent, 45.0
            ):
                opp_route = option.points
                direction = _direction(avoidance.route, opp_route, peak, config)
                if direction is None:
                    continue
                is_opposite = direction == "opposite"
                if agent_type == int(AgentType.VEHICLE) and not is_opposite:
                    continue
                if is_opposite:
                    region = regions.crossing_region(
                        ctx,
                        subject,
                        avoidance.route,
                        opponent,
                        opp_route,
                    )
                else:
                    region = regions.joining_region(
                        ctx,
                        subject,
                        avoidance.route,
                        opponent,
                        opp_route,
                        known_join=True,
                    )
                if region is None:
                    continue
                if not _region_in_bump(ctx, avoidance, region, config):
                    continue
                centre = np.mean(np.asarray(region, dtype=np.float64), axis=0)
                if _direction(avoidance.route, opp_route, centre, config) != direction:
                    continue
                matched = _ClassifiedCandidate(
                    agent=int(opponent),
                    region=np.asarray(region, dtype=np.float64),
                    route=np.asarray(opp_route, dtype=np.float64),
                    same_direction=not is_opposite,
                )
                break
            if matched is not None:
                candidates[opponent] = matched

    for same, ev_cfg in (
        (True, config.same_direction),
        (False, config.opposite),
    ):
        group = [
            OpponentCandidate(
                agent=c.agent,
                region=c.region,
                route=c.route,
            )
            for c in candidates.values()
            if c.same_direction is same
        ]
        if not group:
            continue
        encounter = Encounter(
            type=EventType.B4,
            subject=int(subject),
            route=np.asarray(avoidance.route, dtype=np.float64),
            candidates=tuple(group),
            intent_source=avoidance.intent_source,
            evidence_config=ev_cfg,
        )
        assessed = assess(ctx, encounter)
        if assessed.has_evidence:
            events.append(build_event(ctx, assessed))
        near_misses.extend(evidence_near_misses(ctx, assessed))
    return events, near_misses


def _opponent_ids(event: Event) -> set[int]:
    return {int(o.id) for o in event.opponents}


def _already_met(
    met: list[tuple[int, int, Event]],
    span: tuple[int, int],
    opponents: set[int],
) -> bool:
    """Whether an event of an overlapping swerve already has these opponents."""
    return any(
        start <= span[1] and span[0] <= end and opponents <= _opponent_ids(event)
        for start, end, event in met
    )


def _analyze(ctx: ScenarioContext, config: B4Config) -> detector_support.Analysis:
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
        # Passing a row of parked cars is one swerve with one avoidance per
        # car; whoever is met in it is reported once.
        met: list[tuple[int, int, Event]] = []
        missed: list[tuple[int, int, NearMiss]] = []
        for avoidance in maneuvers.avoidances.find_avoidances(ctx, idx):
            span = (int(avoidance.t_start), int(avoidance.t_end))
            evs, nms = _analyse_avoidance(ctx, idx, avoidance, config)
            for event in evs:
                if not _already_met(met, span, _opponent_ids(event)):
                    met.append((*span, event))
            missed.extend((*span, nm) for nm in nms)
        events.extend(event for _a, _b, event in met)
        seen: list[tuple[int, int, NearMiss]] = []
        for start, end, near_miss in missed:
            opponent = near_miss.opponent_id
            if opponent is not None:
                if _already_met(met, (start, end), {int(opponent)}):
                    continue
                if any(
                    n.opponent_id == opponent and a <= end and start <= b
                    for a, b, n in seen
                ):
                    continue
            seen.append((start, end, near_miss))
        near_misses.extend(n for _a, _b, n in seen)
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


def _cached_analysis(ctx: ScenarioContext, config: B4Config) -> detector_support.Analysis:
    return ctx.memo(("detectors.b4.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: B4Config = CONFIG) -> list[Event]:
    return list(_cached_analysis(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: B4Config = CONFIG) -> list[NearMiss]:
    return list(_cached_analysis(ctx, config).near_misses)


__all__ = ["B4Config", "CONFIG", "detect", "near_misses"]
