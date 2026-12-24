"""A1: left turn with an oncoming straight or right-turning vehicle.

The detector answers only "who turns left here, and which oncoming vehicle can
be the opponent (and who else may explain the subject's motion)".  Turns, routes,
regions, evidence, signal control and event assembly come from the shared
layers described in ``docs/architecture.md``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from shapely.geometry import LineString, Polygon

from womomine import geometry, regions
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
from womomine.evidence import DEFAULT_CONFIG as EVIDENCE_CONFIG
from womomine.evidence import EvidenceConfig
from womomine.lanes import TurnType
from womomine.maneuvers.turns import (
    Turn,
    TurnDirection,
    find_turns,
)
from womomine.right_of_way import turn_signal_control
from womomine.signals import SignalClassification, SignalControl
from womomine.types import AgentType

_EVENT_ALLOWED_SIGNAL = frozenset(
    {
        SignalControl.PERMISSIVE,
        SignalControl.UNCONTROLLED,
        SignalControl.AMBIGUOUS,
    }
)


@dataclass(frozen=True)
class A1Config:
    """Thresholds that belong to the A1 type condition (units and rationale).

    ``opposite_min_deg``: an oncoming approach is anti-parallel within 30
    degrees (150..180 degrees).  This matches the opposing-through definition in
    ``right_of_way``; a skewed four-way intersection or a north-leg pair of a
    multi-leg intersection stays inside, while adjacent legs (typically 60..90
    degrees apart in heading difference) stay out.  All approaches within the
    band are considered, so an intersection with several opposite legs works.

    ``junction_near_m``: a conflict region must lie within this distance of the
    subject turn connector.  The shared turn route extends 15 m past the
    connector, so 25 m covers the junction and that exit stretch while keeping
    an unrelated crossing on the approach out.

    ``bystander_min_heading_diff_deg``: vehicles travelling in nearly the same
    direction as the subject are leaders/followers (handled by the shared
    evidence layer), not bystanders; this threshold removes them.
    """

    opposite_min_deg: float = 150.0
    junction_near_m: float = 25.0
    bystander_min_heading_diff_deg: float = 30.0
    evidence_config: EvidenceConfig = EVIDENCE_CONFIG


CONFIG = A1Config()


@dataclass(frozen=True)
class _RouteOption:
    points: np.ndarray
    observed_length: float
    kind: str  # "straight" or "right"
    lane_ids: tuple[int, ...] = ()
    turn: Turn | None = None


def _wrap_angle(value: float | np.ndarray) -> float | np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def _angle_difference_deg(a: float, b: float) -> float:
    return float(abs(np.degrees(_wrap_angle(float(a) - float(b)))))


def _valid_steps(ctx: ScenarioContext, agent: int) -> np.ndarray:
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool)
    finite = np.isfinite(interp.xy[agent]).all(axis=1) & np.isfinite(interp.heading[agent])
    return np.flatnonzero(valid & finite)


def _turns_for(ctx: ScenarioContext, agent: int, cache: dict[int, list[Turn]]) -> list[Turn]:
    hit = cache.get(int(agent))
    if hit is None:
        hit = find_turns(ctx, int(agent))
        cache[int(agent)] = hit
    return hit


def _routes_for(ctx: ScenarioContext, agent: int, cache: dict[int, list[Any]]) -> list[Any]:
    hit = cache.get(int(agent))
    if hit is None:
        hit = regions.agent_routes(ctx, int(agent))
        cache[int(agent)] = hit
    return hit


def _lane_end_heading(ctx: ScenarioContext, lane_id: int) -> float | None:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return None
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    for k in range(len(pts) - 2, -1, -1):
        seg = pts[k + 1] - pts[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def _observed_heading(ctx: ScenarioContext, agent: int) -> float | None:
    interp = ctx.interp
    steps = _valid_steps(ctx, agent)
    if steps.size == 0:
        return None
    vel = np.asarray(interp.vel[agent, steps], dtype=np.float64)
    speeds = np.linalg.norm(vel, axis=1)
    for idx, t in enumerate(steps.tolist()):
        if np.isfinite(speeds[idx]) and speeds[idx] >= 0.3:
            h = float(interp.heading[agent, t])
            if np.isfinite(h):
                return h
    for t in steps.tolist():
        h = float(interp.heading[agent, t])
        if np.isfinite(h):
            return h
    return None


def _approach_heading(
    ctx: ScenarioContext, agent: int, turns: list[Turn] | None = None
) -> float | None:
    """Travel direction before entering the junction.

    A clear turn's own approach heading wins.  Otherwise the first moving
    observed heading is used, unless the first lane in the lane track is
    already an intersection connector: then that heading may already be in
    the turn, so the first non-intersection lane's end heading is used.
    """
    if turns:
        return float(turns[0].approach_heading)
    observed = _observed_heading(ctx, agent)
    track = ctx.lane_track(agent)
    graph = ctx.lane_graph
    sequence = [
        (int(lid), int(start), int(end))
        for lid, start, end in (getattr(track, "sequence", []) or [])
        if int(lid) >= 0 and int(lid) in ctx.scenario.map.lanes
    ]
    starts_in_intersection = False
    if sequence:
        try:
            starts_in_intersection = bool(graph.is_intersection_lane(sequence[0][0]))
        except (KeyError, ValueError):
            starts_in_intersection = False
    if observed is not None and not starts_in_intersection:
        return observed
    for lid, _start, _end in sequence:
        try:
            if graph.is_intersection_lane(lid):
                continue
        except (KeyError, ValueError):
            continue
        h = _lane_end_heading(ctx, lid)
        if h is not None and np.isfinite(h):
            return h
    return observed


def _turn_connector_points(ctx: ScenarioContext, turn: Turn) -> np.ndarray:
    parts: list[np.ndarray] = []
    for raw_lid in turn.connector_lanes:
        lane = ctx.scenario.map.lanes.get(int(raw_lid))
        if lane is None:
            continue
        pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
        if len(pts):
            parts.append(pts)
    if not parts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(parts)


def _region_near_subject_junction(
    ctx: ScenarioContext, turn: Turn, region: np.ndarray, config: A1Config
) -> bool:
    connector = _turn_connector_points(ctx, turn)
    if connector.shape[0] == 0:
        return True
    poly = Polygon(np.asarray(region, dtype=np.float64).reshape(-1, 2))
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return False
    if connector.shape[0] >= 2:
        line = LineString(connector)
    else:
        from shapely.geometry import Point

        line = Point(float(connector[0, 0]), float(connector[0, 1]))
    return float(poly.distance(line)) <= config.junction_near_m + 1e-9


def _turn_exit_lanes(ctx: ScenarioContext, turn: Turn) -> set[int]:
    lanes = ctx.scenario.map.lanes
    out: set[int] = set()
    if turn.exit_lane is not None and int(turn.exit_lane) in lanes:
        out.add(int(turn.exit_lane))
    if turn.connector_lanes:
        last = lanes.get(int(turn.connector_lanes[-1]))
        if last is not None:
            out.update(int(v) for v in last.exit_lanes if int(v) in lanes)
    return out


def _route_kind(ctx: ScenarioContext, lane_ids: tuple[int, ...]) -> str:
    graph = ctx.lane_graph
    has_right = False
    has_left = False
    for raw_lid in lane_ids:
        lid = int(raw_lid)
        if lid < 0 or lid not in ctx.scenario.map.lanes:
            continue
        try:
            if not graph.is_intersection_lane(lid):
                continue
            kind = graph.turn_type(lid)
        except (KeyError, ValueError):
            continue
        if kind is TurnType.LEFT:
            has_left = True
        elif kind is TurnType.RIGHT:
            has_right = True
    if has_left and not has_right:
        return "left"
    if has_right:
        return "right"
    return "straight"


def _same_exit_lane(ctx: ScenarioContext, subject_turn: Turn, option: _RouteOption) -> bool:
    subject_exits = _turn_exit_lanes(ctx, subject_turn)
    if not subject_exits:
        return False
    if option.turn is not None:
        return bool(subject_exits & _turn_exit_lanes(ctx, option.turn))
    return bool(subject_exits & {int(v) for v in option.lane_ids})


def _region_for_option(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    subject_turn: Turn,
    opponent: int,
    option: _RouteOption,
) -> np.ndarray | None:
    if option.kind == "right" and _same_exit_lane(ctx, subject_turn, option):
        # Opposite approaches into one exit lane: a join by construction.
        return regions.joining_region(
            ctx, subject, subject_route, opponent, option.points, known_join=True
        )
    return regions.crossing_region(ctx, subject, subject_route, opponent, option.points)


def _observed_part_reaches_region(
    ctx: ScenarioContext,
    opponent: int,
    option: _RouteOption,
    region: np.ndarray,
) -> bool:
    length = float(np.clip(option.observed_length, 0.0, geometry.polyline_length(option.points)))
    if length <= 1e-6:
        return False
    sample_step = 0.5
    count = max(2, int(np.ceil(length / sample_step)) + 1)
    ss = np.linspace(0.0, length, count)
    sample_points = geometry.polyline_sample_positions(option.points, ss)
    keep = [0]
    for i in range(1, len(sample_points)):
        if float(np.linalg.norm(sample_points[i] - sample_points[keep[-1]])) > 1e-9:
            keep.append(i)
    sample_points = sample_points[keep]
    if sample_points.shape[0] < 2:
        return False
    length_m, width_m = geometry.agent_size(ctx.scenario.agents, int(opponent))
    sweep = geometry.swept_path(sample_points, 0.5 * length_m, 0.5 * width_m)
    if sweep is None:
        return False
    poly = Polygon(np.asarray(region, dtype=np.float64).reshape(-1, 2))
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return False
    return float(sweep.intersection(poly).area) > 1e-3


def _region_progress(subject_route: np.ndarray, region: np.ndarray) -> float:
    pts = np.asarray(region, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return float("inf")
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return float("inf")
    centroid = poly.centroid
    s, _distance = geometry.polyline_project(
        subject_route, np.array([centroid.x, centroid.y], dtype=np.float64)
    )
    return float(s)


def _relevant_clear_turns(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    subject_turn: Turn,
    opponent: int,
    turns: list[Turn],
    config: A1Config,
) -> list[Turn]:
    relevant: list[Turn] = []
    for turn in turns:
        if turn.doubts:
            continue
        region = regions.crossing_region(ctx, subject, subject_route, opponent, turn.route)
        if region is None:
            continue
        if not _region_near_subject_junction(ctx, subject_turn, region, config):
            continue
        relevant.append(turn)
    return relevant


def _opponent_options(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    subject_turn: Turn,
    opponent: int,
    turns: list[Turn],
    routes: list[Any],
    config: A1Config,
) -> tuple[list[_RouteOption] | None, list[Turn]]:
    """Candidate route options for one oncoming vehicle, or ``None`` to exclude."""
    relevant = _relevant_clear_turns(
        ctx, subject, subject_route, subject_turn, opponent, turns, config
    )
    if any(t.direction is TurnDirection.LEFT for t in relevant):
        return None, relevant
    approach = _approach_heading(ctx, opponent, relevant)
    if approach is None:
        return None, relevant
    if _angle_difference_deg(subject_turn.approach_heading, approach) < config.opposite_min_deg:
        return None, relevant
    right_turns = [t for t in relevant if t.direction is TurnDirection.RIGHT]
    if right_turns:
        return [
            _RouteOption(
                points=np.asarray(t.route, dtype=np.float64),
                observed_length=float(t.observed_length),
                kind="right",
                lane_ids=tuple(int(v) for v in (t.connector_lanes or ())),
                turn=t,
            )
            for t in right_turns
        ], relevant
    options: list[_RouteOption] = []
    for route in routes:
        lane_ids = tuple(int(v) for v in (route.lane_ids or ()))
        kind = _route_kind(ctx, lane_ids)
        if kind == "left":
            continue
        options.append(
            _RouteOption(
                points=np.asarray(route.points, dtype=np.float64),
                observed_length=float(route.observed_length),
                kind=kind,
                lane_ids=lane_ids,
            )
        )
    return options, relevant


def _select_opponent_candidate(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    subject_turn: Turn,
    opponent: int,
    turns: list[Turn],
    routes: list[Any],
    config: A1Config,
) -> tuple[OpponentCandidate | None, str | None, dict[str, float | int | None] | None]:
    """Return (candidate, near_miss_condition, values)."""
    options, _relevant = _opponent_options(
        ctx,
        subject,
        subject_route,
        subject_turn,
        opponent,
        turns,
        routes,
        config,
    )
    if not options:
        return None, None, None
    covered: list[tuple[_RouteOption, np.ndarray]] = []
    for option in options:
        region = _region_for_option(ctx, subject, subject_route, subject_turn, opponent, option)
        if region is None:
            continue
        if not _region_near_subject_junction(ctx, subject_turn, region, config):
            continue
        covered.append((option, region))
    if not covered:
        return None, None, None
    observed = [
        (option, region)
        for option, region in covered
        if _observed_part_reaches_region(ctx, opponent, option, region)
    ]
    if observed:
        option, region = min(
            observed,
            key=lambda item: _region_progress(subject_route, item[1]),
        )
    elif len(covered) == len(options):
        option, region = min(
            covered,
            key=lambda item: (
                _region_progress(subject_route, item[1]),
                0 if item[0].kind == "straight" else 1,
            ),
        )
    else:
        values = {
            "routes_total": len(options),
            "routes_through": len(covered),
            "route_through_ratio": len(covered) / float(len(options)),
        }
        return None, "opponent_intent_unknown", values
    return (
        OpponentCandidate(
            agent=int(opponent),
            region=np.asarray(region, dtype=np.float64),
            route=np.asarray(option.points, dtype=np.float64),
        ),
        None,
        None,
    )


def _bystanders(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    subject_turn: Turn,
    excluded: set[int],
    route_cache: dict[int, list[Any]],
    config: A1Config,
) -> tuple[OpponentCandidate, ...]:
    scenario = ctx.scenario
    agents = scenario.agents
    result: list[OpponentCandidate] = []
    for other in range(len(agents.ids)):
        if other == subject or other in excluded:
            continue
        agent_type = int(agents.types[other])
        if agent_type == int(AgentType.VEHICLE):
            heading = _approach_heading(ctx, other)
            if heading is not None and (
                _angle_difference_deg(subject_turn.approach_heading, heading)
                < config.bystander_min_heading_diff_deg
            ):
                continue
        best: tuple[float, OpponentCandidate] | None = None
        for route in _routes_for(ctx, other, route_cache):
            region = regions.crossing_region(ctx, subject, subject_route, other, route.points)
            if region is None:
                continue
            candidate = OpponentCandidate(
                agent=int(other),
                region=np.asarray(region, dtype=np.float64),
                route=np.asarray(route.points, dtype=np.float64),
            )
            progress = _region_progress(subject_route, region)
            if best is None or progress < best[0]:
                best = (progress, candidate)
        if best is not None:
            result.append(best[1])
    return tuple(result)


def _minimal_encounter(subject: int, turn: Turn, config: A1Config) -> Encounter:
    return Encounter(
        type=EventType.A1,
        subject=int(subject),
        route=np.asarray(turn.route, dtype=np.float64),
        candidates=(),
        intent_source=turn.intent_source,
        evidence_config=config.evidence_config,
    )


@dataclass
class _AnalysisResult:
    events: list[Event]
    near_misses: list[NearMiss]


def _analyze(ctx: ScenarioContext, config: A1Config) -> _AnalysisResult:
    scenario = ctx.scenario
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    agent_count = len(scenario.agents.ids)
    turns_cache: dict[int, list[Turn]] = {}
    routes_cache: dict[int, list[Any]] = {}
    for subject in ctx.subject_indices():
        turns = [
            t for t in _turns_for(ctx, subject, turns_cache) if t.direction is TurnDirection.LEFT
        ]
        for turn in turns:
            if turn.doubts:
                encounter = _minimal_encounter(subject, turn, config)
                condition = turn.doubts[0] if len(turn.doubts) == 1 else "+".join(turn.doubts)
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
            candidates: list[OpponentCandidate] = []
            candidate_agents: set[int] = set()
            intent_misses: list[tuple[int, dict[str, float | int | None]]] = []
            for opponent in range(agent_count):
                if opponent == subject:
                    continue
                if int(scenario.agents.types[opponent]) != int(AgentType.VEHICLE):
                    continue
                candidate, condition, values = _select_opponent_candidate(
                    ctx,
                    subject,
                    subject_route,
                    turn,
                    opponent,
                    _turns_for(ctx, opponent, turns_cache),
                    _routes_for(ctx, opponent, routes_cache),
                    config,
                )
                if candidate is not None:
                    candidates.append(candidate)
                    candidate_agents.add(int(opponent))
                elif condition == "opponent_intent_unknown":
                    intent_misses.append((int(opponent), values or {}))
            encounter = Encounter(
                type=EventType.A1,
                subject=int(subject),
                route=subject_route,
                candidates=tuple(candidates),
                intent_source=turn.intent_source,
                bystanders=_bystanders(
                    ctx,
                    subject,
                    subject_route,
                    turn,
                    candidate_agents,
                    routes_cache,
                    config,
                ),
                evidence_config=config.evidence_config,
            )
            for opponent, values in intent_misses:
                near_misses.append(
                    condition_near_miss(
                        ctx,
                        encounter,
                        opponent,
                        "opponent_intent_unknown",
                        values,
                    )
                )
            assessed = assess(ctx, encounter)
            near_misses.extend(evidence_near_misses(ctx, assessed))
            if not assessed.has_evidence:
                continue
            signal: SignalClassification = turn_signal_control(
                ctx,
                turn,
                t_start=int(assessed.summary.t_start or 0),
                t_decision=assessed.summary.t_decision,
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


def _cached(ctx: ScenarioContext, config: A1Config) -> _AnalysisResult:
    cache = getattr(ctx, "_womomine_a1_cache", None)
    if (
        isinstance(cache, dict)
        and cache.get("scenario") is ctx.scenario
        and cache.get("config") == config
    ):
        return cache["result"]
    result = _analyze(ctx, config)
    with contextlib.suppress(Exception):
        ctx._womomine_a1_cache = {
            "scenario": ctx.scenario,
            "config": config,
            "result": result,
        }
    return result


def detect(ctx: ScenarioContext, config: A1Config = CONFIG) -> list[Event]:
    return list(_cached(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: A1Config = CONFIG) -> list[NearMiss]:
    return list(_cached(ctx, config).near_misses)
