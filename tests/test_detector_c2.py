"""Synthetic scenes for the C2 pedestrian/cyclist yielding detector."""

from __future__ import annotations

import numpy as np

from womomine import synth
from womomine.context import ScenarioContext
from womomine.detectors import a3, c2
from womomine.events import ConflictLocation, EventType, Outcome
from womomine.types import AgentType

PED = dict(agent_type=AgentType.PEDESTRIAN, length=0.6, width=0.6)
CYC = dict(agent_type=AgentType.CYCLIST, length=1.8, width=0.6)


def _ctx(scn) -> ScenarioContext:
    return ScenarioContext(scn, load_signals=False)


def _run(scn):
    ctx = _ctx(scn)
    return c2.detect(ctx), c2.near_misses(ctx)


def _straight_map():
    return synth.build_cross_intersection_map(with_stop_signs=False)


def _east_crosswalk_ped(x: float = 7.0, y0: float = -3.5, y1: float = 3.5):
    return np.array([[x, y0], [x, y1]], dtype=np.float64)


def test_straight_subject_stops_for_crosswalk_pedestrian():
    b = synth.SceneBuilder(_straight_map(), scenario_id="straight_yield")
    b.add_agent(
        synth.route(0, "straight"),
        synth.stop_then_go(6.0, 2.0, 2.5, 2.0, 6.0),
        23.0,
    )
    b.add_agent(_east_crosswalk_ped(), synth.constant_speed(1.2), 0.0, **PED)
    events, near = _run(b.build())
    assert len(events) == 1 and near == []
    event = events[0]
    assert event.type is EventType.C2
    assert event.subject_id == 100
    assert event.outcome is Outcome.YIELDED
    assert event.opponents[0].id == 101
    assert event.opponents[0].object_type is AgentType.PEDESTRIAN
    assert event.opponents[0].location is ConflictLocation.CROSSWALK
    assert event.opponents[0].passed_before_subject is True
    assert "subject_stopped" in [e.value for e in event.opponents[0].evidence]
    assert event.yield_evidence.value == "strong"


def _wait_for_east_crosswalk_ped(start_m):
    b = synth.SceneBuilder(_straight_map(), scenario_id="straight_wait")
    b.add_agent(synth.route(0, "straight"), synth.stop_and_wait(6.0, 2.0), start_m)
    b.add_agent(_east_crosswalk_ped(), synth.constant_speed(1.2), 0.0, **PED)
    return _run(b.build())[0]


def test_wait_counts_only_near_the_crossing_place():
    assert len(_wait_for_east_crosswalk_ped(23.0)) == 1
    assert _wait_for_east_crosswalk_ped(8.0) == []


def test_pedestrian_waits_and_lets_subject_pass_first():
    b = synth.SceneBuilder(_straight_map(), scenario_id="ped_waits")
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(6.0), 25.0)
    b.add_agent(
        _east_crosswalk_ped(),
        synth.accelerate_from_rest(1.0, 1.2, delay=1.0),
        0.0,
        **PED,
    )
    events, _near = _run(b.build())
    assert len(events) == 1
    event = events[0]
    assert event.outcome is Outcome.WENT_FIRST
    assert event.opponents[0].passed_before_subject is False
    assert event.opponents[0].location is ConflictLocation.CROSSWALK


def test_off_crosswalk_crossing_is_roadway():
    b = synth.SceneBuilder(_straight_map(), scenario_id="off_crosswalk")
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(6.0), 10.0)
    b.add_agent(
        np.array([[-10.0, -5.0], [-10.0, 5.0]], dtype=np.float64),
        synth.constant_speed(1.2),
        2.0,
        **PED,
    )
    events, _near = _run(b.build())
    assert len(events) == 1
    assert events[0].opponents[0].location is ConflictLocation.ROADWAY


def test_parking_lot_crossing_is_detected():
    b = synth.SceneBuilder(synth.build_open_area_map(), scenario_id="parking_lot")
    b.add_agent(
        np.array([[-20.0, 0.0], [20.0, 0.0]], dtype=np.float64),
        synth.stop_then_go(4.0, 1.5, 2.0, 1.5, 4.0),
        9.667,
    )
    b.add_agent(
        np.array([[-2.0, -5.0], [-2.0, 5.0]], dtype=np.float64),
        synth.constant_speed(1.2),
        0.0,
        **PED,
    )
    events, _near = _run(b.build())
    assert len(events) == 1
    event = events[0]
    assert event.outcome is Outcome.YIELDED
    assert event.opponents[0].location is ConflictLocation.ROADWAY


def test_crossing_cyclist_on_straight_path_is_detected():
    b = synth.SceneBuilder(_straight_map(), scenario_id="crossing_cyclist")
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(6.0), 15.0)
    b.add_agent(
        np.array([[5.0, -5.0], [5.0, 5.0]], dtype=np.float64),
        synth.constant_speed(4.0),
        2.0,
        **CYC,
    )
    events, _near = _run(b.build())
    assert len(events) == 1
    event = events[0]
    assert event.opponents[0].object_type is AgentType.CYCLIST
    assert event.opponents[0].location is ConflictLocation.ROADWAY


def test_parallel_sidewalk_pedestrian_is_not_detected():
    b = synth.SceneBuilder(_straight_map(), scenario_id="parallel_ped")
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(6.0), 0.0)
    b.add_agent(
        np.array([[-20.0, 5.0], [20.0, 5.0]], dtype=np.float64),
        synth.constant_speed(1.2),
        0.0,
        **PED,
    )
    events, near = _run(b.build())
    assert events == []
    assert near == []


def test_same_direction_road_edge_cyclist_is_not_detected():
    b = synth.SceneBuilder(_straight_map(), scenario_id="same_direction_cyclist")
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(6.0), 0.0)
    b.add_agent(
        np.array([[-20.0, -3.5], [20.0, -3.5]], dtype=np.float64),
        synth.constant_speed(4.0),
        10.0,
        **CYC,
    )
    events, near = _run(b.build())
    assert events == []
    assert near == []


def test_red_signal_stop_with_crossing_pedestrian_is_not_detected():
    b = synth.SceneBuilder(_straight_map(), scenario_id="red_signal_stop")
    b.add_agent(synth.route(0, "straight"), synth.stop_and_wait(5.0, 2.0), 15.75)
    b.set_signal(1, np.full(91, 4, dtype=np.int8), stop_point=(-5.0, -synth.OFFSET))
    b.add_agent(_east_crosswalk_ped(), synth.constant_speed(1.2), 0.0, **PED)
    events, near = _run(b.build())
    assert events == []
    assert near == []


def test_right_left_turn_crosswalk_pair_stays_a3_only():
    b = synth.SceneBuilder(_straight_map(), scenario_id="turn_pair_a3")
    b.add_agent(synth.route(0, "left"), synth.constant_speed(6.0), 8.0)
    b.add_agent(
        np.array([[-3.5, 7.0], [3.5, 7.0]], dtype=np.float64),
        synth.constant_speed(1.2),
        0.0,
        **PED,
    )
    scn = b.build()
    ctx = _ctx(scn)
    assert c2.detect(ctx) == []
    assert len(a3.detect(ctx)) == 1


def test_pedestrian_waiting_at_crosswalk_edge_then_crossing():
    b = synth.SceneBuilder(_straight_map(), scenario_id="wait_at_edge")
    b.add_agent(
        synth.route(0, "straight"),
        synth.stop_then_go(6.0, 2.0, 3.0, 2.0, 6.0),
        23.0,
    )
    b.add_agent(
        _east_crosswalk_ped(),
        synth.accelerate_from_rest(1.0, 1.2, delay=1.0),
        0.0,
        **PED,
    )
    events, _near = _run(b.build())
    assert len(events) == 1
    assert events[0].opponents[0].location is ConflictLocation.CROSSWALK
    assert events[0].opponents[0].passed_before_subject is True


def test_group_at_crosswalk_is_one_event_with_multiple_opponents():
    b = synth.SceneBuilder(_straight_map(), scenario_id="group_crosswalk")
    b.add_agent(
        synth.route(0, "straight"),
        synth.stop_then_go(6.0, 2.0, 2.5, 2.0, 6.0),
        23.0,
    )
    b.add_agent(_east_crosswalk_ped(x=7.0), synth.constant_speed(1.2), 0.0, **PED)
    b.add_agent(_east_crosswalk_ped(x=7.5), synth.constant_speed(1.2), 0.0, **PED)
    events, _near = _run(b.build())
    assert len(events) == 1
    event = events[0]
    assert event.num_opponents == 2
    assert [o.id for o in event.opponents] == [101, 102]
    assert all(o.location is ConflictLocation.CROSSWALK for o in event.opponents)
