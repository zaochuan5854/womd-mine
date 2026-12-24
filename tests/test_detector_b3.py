"""Synthetic checks for the B3 cut-in detector (detectors.b3)."""

from __future__ import annotations

import numpy as np

from womomine import synth
from womomine.context import ScenarioContext
from womomine.detectors import available_detectors, b3, get_detector
from womomine.events import EventType, Evidence, Outcome
from womomine.maneuvers.lane_changes import LaneChangeStage, find_lane_changes
from womomine.types import Lane, LaneNeighbor, LaneType, MapData

OFFSET = synth.OFFSET
LEFT_LANE = np.array([[-30.0, OFFSET], [30.0, OFFSET]], dtype=np.float64)


def _ctx(scenario) -> ScenarioContext:
    return ScenarioContext(scenario, load_signals=False)


def _scenario(agents, *, valids=None, scenario_id="cut_in"):
    builder = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id=scenario_id)
    for i, (path, plan, s0) in enumerate(agents):
        kwargs = {}
        if valids is not None and i in valids:
            kwargs["valid"] = valids[i]
        builder.add_agent(path, plan, s0, **kwargs)
    return builder.build(sdc_index=0, ttp_indices=[0])


def _run(agents, *, valids=None):
    scenario = _scenario(agents, valids=valids)
    ctx = _ctx(scenario)
    return b3.detect(ctx), b3.near_misses(ctx)


def _aborted_right_to_left_route() -> np.ndarray:
    """Move from the right lane towards the left lane, then return."""
    xs1 = np.linspace(-30.0, -12.0, 15)
    xs2 = np.linspace(-12.0, -2.0, 21)
    t2 = (xs2 + 12.0) / 10.0
    ys2 = -OFFSET + 1.65 * (t2 * t2 * (3.0 - 2.0 * t2))
    xs3 = np.linspace(-2.0, 10.0, 21)
    t3 = (xs3 + 2.0) / 12.0
    ys3 = -OFFSET + 1.65 * (1.0 - (t3 * t3 * (3.0 - 2.0 * t3)))
    xs4 = np.linspace(10.0, 30.0, 15)
    points = np.vstack(
        [
            np.column_stack([xs1, np.full_like(xs1, -OFFSET)]),
            np.column_stack([xs2, ys2]),
            np.column_stack([xs3, ys3]),
            np.column_stack([xs4, np.full_like(xs4, -OFFSET)]),
        ]
    )
    return synth._dedupe_points(points)


def _three_lane_map() -> MapData:
    def lane(lid: int, y: float, left: int | None, right: int | None) -> Lane:
        p_last = 1
        return Lane(
            id=lid,
            type=LaneType.SURFACE_STREET,
            speed_limit_mps=11.0,
            interpolating=False,
            centerline=np.array([[-30.0, y], [30.0, y]], dtype=np.float32),
            entry_lanes=[],
            exit_lanes=[],
            left_neighbors=[LaneNeighbor(left, 0, p_last, 0, p_last)] if left else [],
            right_neighbors=[LaneNeighbor(right, 0, p_last, 0, p_last)] if right else [],
        )

    lanes = {
        1: lane(1, 3.5, None, 2),
        2: lane(2, 0.0, 1, 3),
        3: lane(3, -3.5, 2, None),
    }
    edges = [
        np.array([[-30.0, 5.25], [30.0, 5.25]], dtype=np.float32),
        np.array([[-30.0, -5.25], [30.0, -5.25]], dtype=np.float32),
    ]
    return MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=edges,
        road_lines=[],
    )


def _lane_change_route(y_from: float, y_to: float) -> np.ndarray:
    xs = np.linspace(-5.0, 5.0, 41)
    t = (xs + 5.0) / 10.0
    ys = y_from + (y_to - y_from) * (t * t * (3.0 - 2.0 * t))
    points = np.vstack(
        [
            np.array([[-30.0, y_from], [-5.0, y_from]]),
            np.stack([xs, ys], axis=1),
            np.array([[5.0, y_to], [30.0, y_to]]),
        ]
    )
    return synth._dedupe_points(points)


def test_b3_is_registered_for_run():
    assert "b3" in available_detectors()
    spec = get_detector("b3")
    assert spec.name == "b3"
    assert spec.detect is b3.detect
    assert spec.near_misses is b3.near_misses


def test_cut_in_with_subject_braking():
    brake = synth.SpeedPlan(8.0, [synth.Phase(2.0, 0.0), synth.Phase(1.0, -3.0)])
    events, _near = _run(
        [
            (LEFT_LANE, brake, 15.0),
            (synth.lane_change_route(), synth.constant_speed(10.0), 10.0),
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B3
    assert event.subject_id == 100
    assert [o.id for o in event.opponents] == [101]
    assert Evidence.SUBJECT_DECEL in event.opponents[0].evidence


def test_cut_in_shortens_gap_without_braking():
    events, _near = _run(
        [
            (LEFT_LANE, synth.constant_speed(8.0), 15.0),
            (synth.lane_change_route(), synth.constant_speed(10.0), 10.0),
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B3
    assert [o.id for o in event.opponents] == [101]
    assert Evidence.SHORT_PET in event.opponents[0].evidence
    assert event.outcome is Outcome.WENT_FIRST


def test_aborted_cut_in_returns_is_still_detected():
    scenario = _scenario(
        [
            (LEFT_LANE, synth.constant_speed(8.0), 15.0),
            (_aborted_right_to_left_route(), synth.constant_speed(10.0), 10.0),
        ]
    )
    ctx = _ctx(scenario)
    changes = find_lane_changes(ctx, 1)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.ABORTED
    # The car approaches the subject's lane and returns without ever being
    # assigned to it; the lane-number screen must not drop it.
    assert 1 not in set(int(v) for v in ctx.lane_track(1).lane_id[:91])
    events = b3.detect(ctx)
    assert len(events) == 1
    assert events[0].type is EventType.B3
    assert [o.id for o in events[0].opponents] == [101]


def test_distant_entry_is_not_an_event():
    events, near = _run(
        [
            (LEFT_LANE, synth.constant_speed(6.0), 0.0),
            (synth.lane_change_route(), synth.constant_speed(6.0), 35.0),
        ]
    )
    assert events == []
    assert near == []


def test_vehicle_between_is_not_an_opponent():
    events, near = _run(
        [
            (LEFT_LANE, synth.constant_speed(8.0), 5.0),
            (synth.lane_change_route(), synth.constant_speed(10.0), 10.0),
            (LEFT_LANE, synth.constant_speed(8.0), 10.0),
        ]
    )
    assert events == []
    assert near == []


def test_entering_behind_subject_is_not_an_event():
    events, near = _run(
        [
            (LEFT_LANE, synth.constant_speed(8.0), 25.0),
            (synth.lane_change_route(), synth.constant_speed(6.0), 3.0),
        ]
    )
    assert events == []
    assert near == []


def test_subject_also_changing_lane_is_included():
    builder = synth.SceneBuilder(_three_lane_map(), scenario_id="both_change")
    builder.add_agent(
        _lane_change_route(3.5, 0.0), synth.constant_speed(8.0), 5.0
    )
    builder.add_agent(
        _lane_change_route(-3.5, 0.0), synth.constant_speed(8.0), 18.0
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    # The subject's destination lane is the middle lane (lane 2); the other
    # car changes into that same lane ahead of it.
    events = b3.detect(ctx)
    assert len(events) == 1
    assert events[0].type is EventType.B3
    assert [o.id for o in events[0].opponents] == [101]


def test_observation_ending_during_cut_in_keeps_event():
    valid = np.ones(91, dtype=bool)
    valid[20:] = False
    brake = synth.SpeedPlan(10.0, [synth.Phase(1.5, 0.0), synth.Phase(1.0, -2.0)])
    scenario = _scenario(
        [
            (LEFT_LANE, brake, 0.0),
            (synth.lane_change_route(), synth.constant_speed(8.0), 20.0),
        ],
        valids={1: valid},
    )
    ctx = _ctx(scenario)
    changes = find_lane_changes(ctx, 1)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.IN_PROGRESS
    events = b3.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B3
    assert [o.id for o in event.opponents] == [101]
    assert event.t_end is not None


def test_car_already_ahead_in_same_lane_is_not_an_event():
    events, near = _run(
        [
            (LEFT_LANE, synth.constant_speed(8.0), 10.0),
            (LEFT_LANE, synth.constant_speed(8.0), 30.0),
        ]
    )
    assert events == []
    assert near == []


def test_d1_ignores_pet_between_vehicles_moving_the_same_way() -> None:
    from types import SimpleNamespace

    from womomine.encounter import _d1_tag
    from womomine.evidence import DEFAULT_CONFIG, SAME_DIRECTION_CONFIG

    summary = SimpleNamespace(opponents=[1], min_pet=0.5, min_ttc=None, assessments=[])
    assert _d1_tag(summary, DEFAULT_CONFIG)
    assert not _d1_tag(summary, SAME_DIRECTION_CONFIG)
    summary.min_ttc = 1.0
    assert _d1_tag(summary, SAME_DIRECTION_CONFIG)


def test_vehicle_never_beside_the_route_is_one_column() -> None:
    from womomine.detector_support import ever_laterally_apart

    route = np.array([[0.0, 0.0], [50.0, 0.0]])
    along = np.column_stack([np.linspace(5.0, 30.0, 20), np.full(20, 0.4)])
    entering = np.column_stack([np.linspace(5.0, 30.0, 20), np.linspace(3.5, 0.0, 20)])
    assert not ever_laterally_apart([(along, route)], 1.0)
    assert ever_laterally_apart([(entering, route)], 1.0)
    assert ever_laterally_apart([(np.zeros((0, 2)), route)], 1.0)
