"""Test-only detector module used by registry and runner tests."""

from __future__ import annotations

from womdmine.events import Event, EventType, NearMiss, Opponent, Outcome, YieldEvidence
from womdmine.signals import SignalControl, SignalSource
from womdmine.types import subject_indices


def detect(ctx):
    scenario = ctx.scenario
    if scenario.scenario_id == "boom":
        raise RuntimeError("boom detect")
    ttp = set(scenario.ttp_indices)
    events = []
    for idx in subject_indices(scenario):
        is_sdc = idx == scenario.sdc_index
        is_ttp = idx in ttp
        events.append(
            Event(
                split=scenario.split,
                shard=scenario.shard,
                scenario_id=scenario.scenario_id,
                type=EventType.A1,
                subject_id=int(scenario.agents.ids[idx]),
                is_sdc=is_sdc,
                is_ttp=is_ttp,
                opponents=[
                    Opponent(
                        id=999,
                        object_type="vehicle",
                        pet=1.5,
                        min_ttc=2.0,
                    )
                ],
                t_start=10,
                t_decision=20,
                t_conflict=30,
                t_end=50,
                outcome=Outcome.YIELDED if is_sdc else Outcome.WENT_FIRST,
                yield_evidence=YieldEvidence.STRONG if is_sdc else YieldEvidence.NONE,
                min_pet=1.5,
                min_ttc=2.0,
                num_opponents=1,
                signal_control=SignalControl.PERMISSIVE,
                signal_source=SignalSource.RECORDED,
                signal_state=6,
                intent_source="observed",
            )
        )
    return events


def near_misses(ctx):
    scenario = ctx.scenario
    if scenario.scenario_id == "boom_near":
        raise RuntimeError("boom near_misses")
    return [
        NearMiss(
            split=scenario.split,
            shard=scenario.shard,
            scenario_id=scenario.scenario_id,
            subject_id=int(scenario.agents.ids[0]),
            opponent_id=int(scenario.agents.ids[1]) if len(scenario.agents.ids) > 1 else None,
            type=EventType.A1,
            failed_conditions=["pet<3"],
            values={"pet": 3.5},
        )
    ]
