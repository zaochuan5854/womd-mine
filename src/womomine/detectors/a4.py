"""A4: ordering at a stop-sign intersection.

Both approaches of the pair carry a stop sign, the intersection has no
signal, and the vehicles come from different approaches whose routes overlap.
The pair qualifies when their stop-line arrival times differ by at most three
seconds, or when the later vehicle arrives while the earlier one is still
waiting at its stop line.

This detector decides only who meets whom.  Pass facts (approach, route,
control, stop-line times) come from ``maneuvers.junction_passes``; regions come
from ``regions``; evidence, outcome and event assembly come from
``encounter`` / ``evidence``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from womomine import regions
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
from womomine.maneuvers.junction_passes import DEFAULT_CONFIG as JUNCTION_CONFIG
from womomine.maneuvers.junction_passes import (
    JunctionPass,
    JunctionPassConfig,
    find_junction_passes,
)
from womomine.signals import SignalClassification, SignalControl, SignalSource
from womomine.types import AgentType

STEPS_PER_SECOND = 10.0


@dataclass(frozen=True)
class A4Config:
    """Thresholds for A4 conditions (units and rationale).

    * ``arrival_window_s=3.0``: spec 4 A4 allows an arrival difference up to
      three seconds at the stop line.
    * ``min_approach_angle_deg=45.0``: two vehicles are from different
      approaches when their approach travel directions differ by at least 45
      degrees.  A cross intersection is around 90 degrees, opposite legs 180;
      parallel lanes on the same approach are under 15 degrees.
    * ``evidence``: shared evidence thresholds (default spec 3.3 short PET
      limit 3 s).
    """

    arrival_window_s: float = 3.0
    min_approach_angle_deg: float = 45.0
    evidence: EvidenceConfig = field(default_factory=lambda: EVIDENCE_CONFIG)
    junction: JunctionPassConfig = JUNCTION_CONFIG


CONFIG = A4Config()


@dataclass
class _Analysis:
    events: list[Event]
    near_misses: list[NearMiss]


def _angle_diff_deg(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    diff = (float(a) - float(b) + np.pi) % (2.0 * np.pi) - np.pi
    return float(abs(np.degrees(diff)))


def _same_exit_lane(a: JunctionPass, b: JunctionPass) -> bool:
    if a.exit_lane is None or b.exit_lane is None:
        return False
    return int(a.exit_lane) == int(b.exit_lane)


def _pair_region(
    ctx: ScenarioContext,
    subject: int,
    subject_pass: JunctionPass,
    opponent: int,
    opponent_pass: JunctionPass,
) -> np.ndarray | None:
    if _same_exit_lane(subject_pass, opponent_pass):
        return regions.joining_region(
            ctx,
            subject,
            subject_pass.route,
            opponent,
            opponent_pass.route,
            known_join=True,
        )
    return regions.crossing_region(
        ctx,
        subject,
        subject_pass.route,
        opponent,
        opponent_pass.route,
    )


def _arrival_gap_s(subject_pass: JunctionPass, opponent_pass: JunctionPass) -> float | None:
    if subject_pass.t_arrive is None or opponent_pass.t_arrive is None:
        return None
    return abs(int(subject_pass.t_arrive) - int(opponent_pass.t_arrive)) / STEPS_PER_SECOND


def _waiting_at(earlier: JunctionPass, later_arrival: int) -> bool:
    if earlier.t_arrive is None:
        return False
    if earlier.t_depart is not None and int(earlier.t_depart) < int(later_arrival):
        return False
    if earlier.t_exit is not None and int(earlier.t_exit) <= int(later_arrival):
        return False
    if earlier.arrived_by_stop:
        return True
    return not (earlier.t_enter is not None and int(earlier.t_enter) <= int(later_arrival))


def _arrival_condition_met(
    subject_pass: JunctionPass, opponent_pass: JunctionPass, config: A4Config
) -> bool:
    if subject_pass.t_arrive is not None and opponent_pass.t_arrive is not None:
        diff_s = _arrival_gap_s(subject_pass, opponent_pass)
        if diff_s is not None and diff_s <= config.arrival_window_s + 1e-9:
            return True
        earlier, later = (
            (subject_pass, opponent_pass)
            if int(subject_pass.t_arrive) <= int(opponent_pass.t_arrive)
            else (opponent_pass, subject_pass)
        )
        return _waiting_at(earlier, int(later.t_arrive))
    return False


def _no_signal(p: JunctionPass) -> bool:
    return not p.has_signal and not p.intersection_has_signal


def _uncontrolled_signal() -> SignalClassification:
    return SignalClassification(
        control=SignalControl.UNCONTROLLED,
        source=SignalSource.INFERRED,
        state=None,
    )


def _timing_values(a: JunctionPass, b: JunctionPass) -> dict[str, float | int | None]:
    diff_s = _arrival_gap_s(a, b)
    return {
        "subject_arrive": a.t_arrive,
        "opponent_arrive": b.t_arrive,
        "arrival_diff_s": diff_s,
        "subject_depart": a.t_depart,
        "opponent_depart": b.t_depart,
    }


def _analyze(ctx: ScenarioContext, config: A4Config) -> _Analysis:
    scenario = ctx.scenario
    agents = scenario.agents
    n_agents = len(agents.ids)
    events: list[Event] = []
    near_misses: list[NearMiss] = []

    # Passes are cached per agent by junction_passes; asking for the same
    # agent from several subjects reuses the memoized result.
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
            if not subject_pass.has_stop_sign or not _no_signal(subject_pass):
                continue
            if subject_pass.intersection is None:
                continue
            candidates: list[OpponentCandidate] = []
            timing_misses: list[tuple[int, dict[str, float | int | None]]] = []
            for opponent in range(n_agents):
                if opponent == subject or opponent < 0:
                    continue
                if int(agents.types[opponent]) != int(AgentType.VEHICLE):
                    continue
                found = False
                first_miss: dict[str, float | int | None] | None = None
                for opponent_pass in passes_for(opponent):
                    if not opponent_pass.has_stop_sign or not _no_signal(opponent_pass):
                        continue
                    if opponent_pass.intersection != subject_pass.intersection:
                        continue
                    angle = _angle_diff_deg(
                        subject_pass.approach_heading, opponent_pass.approach_heading
                    )
                    if angle is None or angle < config.min_approach_angle_deg:
                        continue
                    if (
                        subject_pass.approach_lane is not None
                        and opponent_pass.approach_lane is not None
                        and int(subject_pass.approach_lane) == int(opponent_pass.approach_lane)
                    ):
                        continue
                    region = _pair_region(
                        ctx, subject, subject_pass, opponent, opponent_pass
                    )
                    if region is None:
                        continue
                    if _arrival_condition_met(subject_pass, opponent_pass, config):
                        candidates.append(
                            OpponentCandidate(
                                agent=int(opponent),
                                region=np.asarray(region, dtype=np.float64),
                                route=np.asarray(opponent_pass.route, dtype=np.float64),
                            )
                        )
                        found = True
                        break
                    if first_miss is None:
                        first_miss = _timing_values(subject_pass, opponent_pass)
                if not found and first_miss is not None:
                    timing_misses.append((int(opponent), first_miss))
            encounter = Encounter(
                type=EventType.A4,
                subject=subject,
                route=np.asarray(subject_pass.route, dtype=np.float64),
                candidates=tuple(candidates),
                intent_source=subject_pass.intent_source,
                evidence_config=config.evidence,
            )
            for opponent, values in timing_misses:
                near_misses.append(
                    condition_near_miss(
                        ctx,
                        encounter,
                        opponent,
                        "arrival_gap",
                        values,
                    )
                )
            for doubt in subject_pass.doubts:
                near_misses.append(
                    condition_near_miss(
                        ctx,
                        encounter,
                        None,
                        doubt,
                        {
                            "intersection": subject_pass.intersection,
                        },
                    )
                )
            if not candidates:
                continue
            assessed = assess(ctx, encounter)
            if assessed.has_evidence:
                events.append(build_event(ctx, assessed, _uncontrolled_signal()))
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


def _cached(ctx: ScenarioContext, config: A4Config) -> _Analysis:
    return ctx.memo(("detectors.a4.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: A4Config = CONFIG) -> list[Event]:
    return list(_cached(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: A4Config = CONFIG) -> list[NearMiss]:
    return list(_cached(ctx, config).near_misses)


__all__ = ["A4Config", "CONFIG", "detect", "near_misses"]
