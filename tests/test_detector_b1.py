"""Synthetic checks for the B1 lane-change detector (detectors.b1)."""

from __future__ import annotations

import numpy as np

from womdmine import synth
from womdmine.context import ScenarioContext
from womdmine.detectors import available_detectors, b1, get_detector
from womdmine.events import (
    Event,
    EventType,
    Evidence,
    Opponent,
    Outcome,
    deduplicate_events,
)
from womdmine.maneuvers.lane_changes import LaneChangeStage, find_lane_changes

OFFSET = synth.OFFSET
LEFT_LANE = np.array([[-30.0, OFFSET], [30.0, OFFSET]])


def _ctx(scenario) -> ScenarioContext:
    return ScenarioContext(scenario, load_signals=False)


def test_b1_is_registered_for_run():
    assert "b1" in available_detectors()
    spec = get_detector("b1")
    assert spec.name == "b1"
    assert spec.detect is b1.detect
    assert spec.near_misses is b1.near_misses


def _scenario(agents, *, scenario_id: str = "lane_change"):
    builder = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id=scenario_id)
    for path, plan, s0, valid in agents:
        kwargs = {} if valid is None else {"valid": valid}
        builder.add_agent(path, plan, s0, **kwargs)
    return builder.build(sdc_index=0, ttp_indices=[0])


def _run(agents):
    scenario = _scenario(agents)
    ctx = _ctx(scenario)
    return b1.detect(ctx), b1.near_misses(ctx)


def _slow_lane_change_route() -> np.ndarray:
    """Lane change over x in [-15, 15] so a faster car can pass first."""
    xs = np.linspace(-15.0, 15.0, 41)
    t = (xs + 15.0) / 30.0
    ys = -OFFSET + 2.0 * OFFSET * (t * t * (3.0 - 2.0 * t))
    points = np.vstack(
        [
            np.array([[-30.0, -OFFSET], [-15.0, -OFFSET]]),
            np.stack([xs, ys], axis=1),
            np.array([[15.0, OFFSET], [30.0, OFFSET]]),
        ]
    )
    return synth._dedupe_points(points)


def _aborted_route() -> np.ndarray:
    """Move 1.65 m toward the left lane then return to the right lane."""
    xs1 = np.linspace(-30.0, -12.0, 15)
    xs2 = np.linspace(-12.0, -4.0, 11)
    t2 = (xs2 + 12.0) / 8.0
    ys2 = -OFFSET + 1.65 * (t2 * t2 * (3.0 - 2.0 * t2))
    xs3 = np.linspace(-4.0, 8.0, 15)
    t3 = (xs3 + 4.0) / 12.0
    ys3 = -OFFSET + 1.65 * (1.0 - (t3 * t3 * (3.0 - 2.0 * t3)))
    points = np.vstack(
        [
            np.column_stack([xs1, np.full_like(xs1, -OFFSET)]),
            np.column_stack([xs2, ys2]),
            np.column_stack([xs3, ys3]),
            np.array([[30.0, -OFFSET]]),
        ]
    )
    return synth._dedupe_points(points)


def test_trailing_vehicle_brakes_to_yield():
    events, near = _run(
        [
            (synth.lane_change_route(), synth.constant_speed(8.0), 15.0, None),
            (
                LEFT_LANE,
                synth.SpeedPlan(10.0, [synth.Phase(2.0, -3.0)]),
                10.0,
                None,
            ),
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B1
    assert event.subject_id == 100
    assert event.outcome is Outcome.WENT_FIRST
    assert len(event.opponents) == 1
    opponent = event.opponents[0]
    assert opponent.id == 101
    assert opponent.passed_before_subject is False
    assert Evidence.OPPONENT_DECEL in opponent.evidence
    assert near == []


def test_fast_car_behind_passes_before_subject_crosses():
    events, _ = _run(
        [
            (_slow_lane_change_route(), synth.constant_speed(5.0), 8.0, None),
            (LEFT_LANE, synth.constant_speed(10.0), 0.0, None),
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B1
    assert event.outcome is Outcome.YIELDED
    assert [o.id for o in event.opponents] == [101]
    # The fast car was behind the subject when the lateral movement started,
    # passed before the subject crossed the boundary, and is still the opponent.
    assert event.opponents[0].passed_before_subject is True
    assert event.min_pet is not None and event.min_pet < 2.0


def test_only_vehicle_ahead_in_target_lane_is_close():
    events, near = _run(
        [
            (synth.lane_change_route(), synth.constant_speed(8.0), 15.0, None),
            (LEFT_LANE, synth.constant_speed(5.0), 20.0, None),
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B1
    assert [o.id for o in event.opponents] == [101]
    assert event.opponents[0].passed_before_subject is True
    assert near == []


def test_lane_change_without_opponent_is_not_an_event():
    events, near = _run(
        [(synth.lane_change_route(), synth.constant_speed(8.0), 15.0, None)]
    )
    assert events == []
    assert near == []


def test_vehicle_with_another_between_is_not_an_opponent():
    events, _ = _run(
        [
            (synth.lane_change_route(), synth.constant_speed(8.0), 15.0, None),
            (LEFT_LANE, synth.constant_speed(8.0), 28.0, None),  # immediately ahead
            (LEFT_LANE, synth.constant_speed(8.0), 40.0, None),  # behind 101 in order
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B1
    assert [o.id for o in event.opponents] == [101]
    assert 102 not in {o.id for o in event.opponents}


def test_observation_ending_during_lane_change_keeps_in_progress_event():
    valid = np.zeros(91, dtype=bool)
    valid[:26] = True
    scenario = _scenario(
        [
            (synth.lane_change_route(), synth.constant_speed(8.0), 15.0, valid),
            (LEFT_LANE, synth.constant_speed(6.0), 20.0, None),
        ]
    )
    ctx = _ctx(scenario)
    changes = find_lane_changes(ctx, 0)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.IN_PROGRESS
    events = b1.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B1
    assert [o.id for o in event.opponents] == [101]
    assert event.t_end is not None


def test_aborted_lane_change_still_finds_opponent_in_target_lane():
    scenario = _scenario(
        [
            (_aborted_route(), synth.constant_speed(8.0), 8.0, None),
            (LEFT_LANE, synth.constant_speed(8.0), 8.0, None),
        ]
    )
    ctx = _ctx(scenario)
    changes = find_lane_changes(ctx, 0)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.ABORTED
    events = b1.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B1
    assert [o.id for o in event.opponents] == [101]


def test_also_matches_keeps_higher_priority_type_and_records_b1():
    region = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    common = dict(
        split="training",
        shard=1,
        scenario_id="dup",
        subject_id=100,
        is_sdc=True,
        is_ttp=False,
        t_start=10,
        t_end=20,
        outcome=Outcome.WENT_FIRST,
        region=region,
    )
    b2_event = Event(
        type=EventType.B2,
        opponents=[Opponent(id=200, evidence=[Evidence.SHORT_PET], pet=1.0)],
        **common,
    )
    b1_event = Event(
        type=EventType.B1,
        opponents=[Opponent(id=200, evidence=[Evidence.SHORT_PET], pet=1.0)],
        **common,
    )
    merged = deduplicate_events([b1_event, b2_event])
    assert len(merged) == 1
    assert merged[0].type is EventType.B2
    assert merged[0].also_matches == [EventType.B1]
    assert [o.id for o in merged[0].opponents] == [200]

    # Two B1 events at the same place with different opponents become one event.
    first = Event(
        type=EventType.B1,
        opponents=[Opponent(id=201, evidence=[Evidence.SHORT_PET], pet=1.0)],
        **common,
    )
    second = Event(
        type=EventType.B1,
        opponents=[Opponent(id=202, evidence=[Evidence.SUBJECT_DECEL])],
        **common,
    )
    same = deduplicate_events([first, second])
    assert len(same) == 1
    assert same[0].type is EventType.B1
    assert {o.id for o in same[0].opponents} == {201, 202}
    assert same[0].also_matches == []
