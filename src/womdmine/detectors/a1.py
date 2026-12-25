"""A1: left turn with an oncoming straight or right-turning vehicle.

The detector answers only "who turns left here, and which oncoming vehicle can
be the opponent".  Turns, routes,
regions, evidence, signal control and event assembly come from the shared
layers described in ``docs/architecture.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womdmine import regions, turn_routes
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
from womdmine.evidence import DEFAULT_CONFIG as EVIDENCE_CONFIG
from womdmine.evidence import EvidenceConfig
from womdmine.maneuvers.turns import (
    Turn,
    TurnDirection,
    find_turns,
)
from womdmine.right_of_way import turn_signal_control
from womdmine.signals import SignalClassification, SignalControl
from womdmine.turn_routes import RouteOption
from womdmine.types import AgentType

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
    """

    opposite_min_deg: float = 150.0
    junction_near_m: float = 25.0
    evidence_config: EvidenceConfig = EVIDENCE_CONFIG


CONFIG = A1Config()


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
        if not turn_routes.region_near_subject_junction(
            ctx, subject_turn, region, config.junction_near_m
        ):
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
    config: A1Config,
) -> tuple[list[RouteOption] | None, list[Turn]]:
    """Candidate route options for one oncoming vehicle, or ``None`` to exclude."""
    relevant = _relevant_clear_turns(
        ctx, subject, subject_route, subject_turn, opponent, turns, config
    )
    if any(t.direction is TurnDirection.LEFT for t in relevant):
        return None, relevant
    approach = turn_routes.approach_heading(ctx, opponent, relevant)
    if approach is None:
        return None, relevant
    if (
        turn_routes.angle_difference_deg(subject_turn.approach_heading, approach)
        < config.opposite_min_deg
    ):
        return None, relevant
    right_turns = [t for t in relevant if t.direction is TurnDirection.RIGHT]
    if right_turns:
        return [
            RouteOption(
                points=np.asarray(t.route, dtype=np.float64),
                observed_length=float(t.observed_length),
                kind="right",
                lane_ids=tuple(int(v) for v in (t.connector_lanes or ())),
                turn=t,
            )
            for t in right_turns
        ], relevant
    options: list[RouteOption] = []
    for route in regions.agent_routes(ctx, opponent):
        lane_ids = tuple(int(v) for v in (route.lane_ids or ()))
        kind = turn_routes.route_kind(ctx, lane_ids)
        if kind == "left":
            continue
        options.append(
            RouteOption(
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
        config,
    )
    if not options:
        return None, None, None
    covered: list[tuple[RouteOption, np.ndarray]] = []
    for option in options:
        region = turn_routes.region_for_option(
            ctx, subject, subject_route, subject_turn, opponent, option
        )
        if region is None:
            continue
        if not turn_routes.region_near_subject_junction(
            ctx, subject_turn, region, config.junction_near_m
        ):
            continue
        covered.append((option, region))
    if not covered:
        return None, None, None
    observed = [
        (option, region)
        for option, region in covered
        if turn_routes.observed_part_reaches_region(ctx, opponent, option, region)
    ]
    if observed:
        option, region = min(
            observed,
            key=lambda item: turn_routes.region_progress(ctx, subject_route, item[1]),
        )
    elif len(covered) == len(options):
        option, region = min(
            covered,
            key=lambda item: (
                turn_routes.region_progress(ctx, subject_route, item[1]),
                0 if item[0].kind in ("straight", "uturn") else 1,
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
    for subject in ctx.subject_indices():
        turns = [
            t for t in find_turns(ctx, subject) if t.direction is TurnDirection.LEFT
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
                    find_turns(ctx, opponent),
                    config,
                )
                if candidate is not None:
                    candidates.append(candidate)
                elif condition == "opponent_intent_unknown":
                    intent_misses.append((int(opponent), values or {}))
            encounter = Encounter(
                type=EventType.A1,
                subject=int(subject),
                route=subject_route,
                candidates=tuple(candidates),
                intent_source=turn.intent_source,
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


def _cached(ctx: ScenarioContext, config: A1Config) -> _AnalysisResult:
    return ctx.memo(("detectors.a1.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: A1Config = CONFIG) -> list[Event]:
    return list(_cached(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: A1Config = CONFIG) -> list[NearMiss]:
    return list(_cached(ctx, config).near_misses)
