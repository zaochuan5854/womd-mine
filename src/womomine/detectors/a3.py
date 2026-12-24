"""A3: yielding to pedestrians/cyclists when turning at an intersection.

Definition (docs/event_spec.md 4.A3): the subject turns left or right and meets
a pedestrian or cyclist that crosses (or is trying to cross) its path between
the stop line and the crosswalk on the far side of the turn.

This detector only decides *who* meets *where*.  Turn recognition comes from
``maneuvers.turns.find_turns``; conflict regions come from ``regions``; whether
a pedestrian or cyclist crosses a place comes from ``vru_paths``; evidence,
passage order and outcome come from ``encounter`` / ``evidence``; the signal
control recorded on the event comes from ``right_of_way.turn_signal_control``.
It does not decide whether a motion change was caused by an opponent, nor does
it filter on the signal state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from womomine import geometry, vru_paths
from womomine.context import ScenarioContext
from womomine.encounter import (
    Encounter,
    assess,
    build_event,
    condition_near_miss,
    evidence_near_misses,
)
from womomine.events import ConflictLocation, Event, EventType, NearMiss
from womomine.maneuvers.turns import Turn, TurnDirection, find_turns
from womomine.right_of_way import turn_signal_control
from womomine.types import AgentType


@dataclass(frozen=True)
class A3Config(vru_paths.VruPathConfig):
    """Thresholds for the A3-only conditions, with units and rationale.

    Crossing thresholds are inherited from :class:`vru_paths.VruPathConfig`.
    ``cyclist_same_direction_deg`` and ``cyclist_right_side_min_m`` belong to
    the right-turn hook cyclist: same heading as the subject's approach and on
    its right side (left-positive lateral coordinate below the minimum).
    """

    cyclist_same_direction_deg: float = 45.0
    cyclist_right_side_min_m: float = 0.4


DEFAULT_CONFIG = A3Config()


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
    obs = vru_paths.observed(ctx, opponent)
    if obs is None or not vru_paths.is_moving(obs, cfg):
        return (False, False)
    heading = vru_paths.motion_direction(obs)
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
) -> tuple[list[vru_paths.Place], set[int]]:
    route_s = np.asarray(turn.route, dtype=np.float64)
    return vru_paths.crosswalk_places(
        ctx,
        subject,
        route_s,
        cfg,
        location=lambda poly: _crosswalk_location(ctx, turn, poly),
        skip_opponent=lambda opponent: _is_right_hook_cyclist(ctx, turn, opponent, cfg),
    )


def _region_before_stop_line(turn: Turn, route_s: np.ndarray, poly: Polygon) -> bool:
    return vru_paths.region_before_stop_line(route_s, turn.stop_line_xy, poly)


def _roadway_places(
    ctx: ScenarioContext,
    subject: int,
    turn: Turn,
    excluded: set[int],
    cfg: A3Config,
) -> list[vru_paths.Place]:
    del excluded
    route_s = np.asarray(turn.route, dtype=np.float64)
    return vru_paths.roadway_places(
        ctx,
        subject,
        route_s,
        cfg,
        location=ConflictLocation.ROADWAY,
        bypass_motion=lambda opponent: _is_right_hook_cyclist(ctx, turn, opponent, cfg),
        accept_polygon=lambda poly: _region_before_stop_line(turn, route_s, poly),
    )


def _has_candidates(places: list[vru_paths.Place]) -> bool:
    return any(place.candidates for place in places)


def _turn_places(
    ctx: ScenarioContext,
    subject: int,
    turn: Turn,
    cfg: A3Config,
) -> list[vru_paths.Place]:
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
