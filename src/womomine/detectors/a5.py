"""A5: crossing or entering at an uncontrolled intersection.

Vehicles from different approaches meet where their routes overlap.  A5 is
the residual intersection event: it does not include subject-left-turn /
oncoming pairs (A1), subject-right-turn / same-exit-lane pairs (A2), or pairs
that meet A4's stop-sign arrival condition.  Either side may be the one that
has to yield.

The detector decides only who meets whom and the signal control category.
Pass facts come from ``maneuvers.junction_passes``; regions from ``regions``;
evidence, outcome and event assembly from ``encounter`` / ``evidence``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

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
from womomine.junction_pairs import (
    approach_angle_deg,
    different_approaches,
    is_stop_sign_order,
    meeting_region,
    same_exit_lane,
)
from womomine.lanes import TurnType
from womomine.maneuvers.junction_passes import DEFAULT_CONFIG as JUNCTION_CONFIG
from womomine.maneuvers.junction_passes import (
    JunctionPass,
    JunctionPassConfig,
    find_junction_passes,
)
from womomine.signals import SignalClassification, SignalControl, SignalSource
from womomine.types import AgentType


@dataclass(frozen=True)
class A5Config:
    """Thresholds for A5 conditions (units and rationale).

    * ``min_approach_angle_deg=45.0``: vehicles from different intersecting
      approaches differ by about 90 degrees (opposite approaches 180); parallel
      lanes on the same road differ by under 15 degrees.
    * ``opposite_min_deg=150.0``: matching A1's oncoming definition; a subject
      left turn with an oncoming vehicle is left to A1.
    * ``arrival_window_s=3.0``: A4's stop-sign arrival window, used only to
      exclude pairs that belong to A4.
    * ``evidence``: shared evidence thresholds (spec 3.3 short PET 3 s).
    """

    min_approach_angle_deg: float = 45.0
    opposite_min_deg: float = 150.0
    arrival_window_s: float = 3.0
    evidence: EvidenceConfig = field(default_factory=lambda: EVIDENCE_CONFIG)
    junction: JunctionPassConfig = JUNCTION_CONFIG


CONFIG = A5Config()


@dataclass
class _Analysis:
    events: list[Event]
    near_misses: list[NearMiss]


def _signal_for(
    subject_pass: JunctionPass, opponent_pass: JunctionPass
) -> SignalClassification:
    if subject_pass.intersection_has_signal or opponent_pass.intersection_has_signal:
        # Neither approach itself has a signal (those pairs are excluded), but
        # another lane of the same intersection group does: partial records
        # make the presence doubtful.
        return SignalClassification(
            control=SignalControl.AMBIGUOUS,
            source=SignalSource.INFERRED,
            state=None,
        )
    return SignalClassification(
        control=SignalControl.UNCONTROLLED,
        source=SignalSource.INFERRED,
        state=None,
    )


def _is_a5_pair(
    subject_pass: JunctionPass, opponent_pass: JunctionPass, config: A5Config
) -> bool:
    """Different approaches without signals that belong to neither A1, A2 nor A4."""
    if subject_pass.has_signal or opponent_pass.has_signal:
        return False
    if not different_approaches(
        subject_pass, opponent_pass, config.min_approach_angle_deg
    ):
        return False
    angle = approach_angle_deg(subject_pass, opponent_pass)
    if (
        subject_pass.direction is TurnType.LEFT
        and angle is not None
        and angle >= config.opposite_min_deg
    ):
        return False
    if subject_pass.direction is TurnType.RIGHT and same_exit_lane(
        subject_pass, opponent_pass
    ):
        return False
    return not is_stop_sign_order(subject_pass, opponent_pass, config.arrival_window_s)


def _analyze(ctx: ScenarioContext, config: A5Config) -> _Analysis:
    scenario = ctx.scenario
    agents = scenario.agents
    n_agents = len(agents.ids)
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    all_passes: dict[int, list[JunctionPass]] = {}

    def passes_for(agent: int) -> list[JunctionPass]:
        if agent not in all_passes:
            all_passes[agent] = find_junction_passes(ctx, agent, config.junction)
        return all_passes[agent]

    for subject in ctx.subject_indices():
        subject = int(subject)
        if subject < 0 or subject >= n_agents:
            continue
        if int(agents.types[subject]) != int(AgentType.VEHICLE):
            continue
        for subject_pass in passes_for(subject):
            if subject_pass.intersection is None:
                continue
            if subject_pass.has_signal:
                # Clearly signal-controlled approach: not an uncontrolled A5.
                continue
            candidates: list[OpponentCandidate] = []
            signal_control: SignalClassification | None = None
            for opponent in range(n_agents):
                if opponent == subject or opponent < 0:
                    continue
                if int(agents.types[opponent]) != int(AgentType.VEHICLE):
                    continue
                for opponent_pass in passes_for(opponent):
                    if not _is_a5_pair(subject_pass, opponent_pass, config):
                        continue
                    region = meeting_region(ctx, subject_pass, opponent_pass)
                    if region is None:
                        continue
                    candidates.append(
                        OpponentCandidate(
                            agent=int(opponent),
                            region=np.asarray(region, dtype=np.float64),
                            route=np.asarray(opponent_pass.route, dtype=np.float64),
                        )
                    )
                    signal_control = _signal_for(subject_pass, opponent_pass)
                    break
            if not candidates:
                continue
            encounter = Encounter(
                type=EventType.A5,
                subject=subject,
                route=np.asarray(subject_pass.route, dtype=np.float64),
                candidates=tuple(candidates),
                intent_source=subject_pass.intent_source,
                evidence_config=config.evidence,
            )
            for doubt in subject_pass.doubts:
                near_misses.append(
                    condition_near_miss(
                        ctx,
                        encounter,
                        None,
                        doubt,
                        {"intersection": subject_pass.intersection},
                    )
                )
            assessed = assess(ctx, encounter)
            if assessed.has_evidence:
                events.append(
                    build_event(
                        ctx,
                        assessed,
                        signal_control
                        or SignalClassification(
                            control=SignalControl.UNCONTROLLED,
                            source=SignalSource.INFERRED,
                            state=None,
                        ),
                    )
                )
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
    return _Analysis(events=events, near_misses=near_misses)


def _cached(ctx: ScenarioContext, config: A5Config) -> _Analysis:
    return ctx.memo(("detectors.a5.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: A5Config = CONFIG) -> list[Event]:
    return list(_cached(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: A5Config = CONFIG) -> list[NearMiss]:
    return list(_cached(ctx, config).near_misses)


__all__ = ["A5Config", "CONFIG", "detect", "near_misses"]
