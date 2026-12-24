"""Synthetic checks for the B4 obstacle-avoidance detector."""

from __future__ import annotations

import numpy as np

from womomine import synth
from womomine.context import ScenarioContext
from womomine.detectors import available_detectors, b4, get_detector
from womomine.events import EventType, Evidence, IntentSource, Outcome
from womomine.maneuvers.avoidances import AvoidanceStage, find_avoidances
from womomine.types import AgentType, StopSign

H = synth.OFFSET


def _ctx(scenario) -> ScenarioContext:
    return ScenarioContext(scenario, load_signals=False)


def _two_way():
    return synth.build_two_way_road_map(lane_offset=H, road_half_width=2.0 * H)


def test_b4_is_registered_for_run():
    assert "b4" in available_detectors()
    spec = get_detector("b4")
    assert spec.name == "b4"
    assert spec.detect is b4.detect
    assert spec.near_misses is b4.near_misses


def test_avoids_stopped_car_into_oncoming_lane_and_yields():
    builder = synth.SceneBuilder(_two_way(), scenario_id="b4_yield")
    plan = synth.SpeedPlan(8.0, [synth.Phase(1.0, 0.0), synth.Phase(2.5, -2.0)])
    builder.add_agent(synth.swerve_route(shift=2.6, half_span=10.0), plan, 0.0)
    builder.add_agent(
        np.array([[-1.5, -H], [1.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=101,
    )
    builder.add_agent(
        np.array([[30.0, H], [-30.0, H]]),
        synth.constant_speed(8.0),
        5.0,
        track_id=102,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    avoidances = find_avoidances(ctx, 0)
    assert len(avoidances) == 1
    avoidance = avoidances[0]
    assert avoidance.stage is AvoidanceStage.AVOIDED
    assert avoidance.obstacle == 1
    assert avoidance.side == "left"
    assert avoidance.max_offset_m >= 1.0
    assert avoidance.t_return is not None
    assert avoidance.doubts == ()

    events = b4.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B4
    assert event.intent_source is IntentSource.OBSERVED
    assert event.outcome is Outcome.YIELDED
    ids = [o.id for o in event.opponents]
    assert ids == [102]
    assert 101 not in ids  # the avoided obstacle itself is not an opponent


def test_trailing_vehicle_in_adjacent_lane_brakes():
    builder = synth.SceneBuilder(
        synth.build_two_lane_road_map(), scenario_id="b4_trailing"
    )
    builder.add_agent(
        synth.swerve_route(shift=2.8, half_span=10.0),
        synth.constant_speed(6.0),
        0.0,
    )
    builder.add_agent(
        np.array([[-1.5, -H], [1.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
    )
    trailing_plan = synth.SpeedPlan(
        8.0, [synth.Phase(0.5, 0.0), synth.Phase(2.0, -2.0)]
    )
    builder.add_agent(
        np.array([[-30.0, H], [30.0, H]]),
        trailing_plan,
        -4.0,
        track_id=102,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    events = b4.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B4
    assert [o.id for o in event.opponents] == [102]
    assert Evidence.OPPONENT_DECEL in event.opponents[0].evidence


def test_overtaking_slow_cyclist_meets_oncoming_cyclist():
    builder = synth.SceneBuilder(_two_way(), scenario_id="b4_cyclist")
    builder.add_agent(
        synth.swerve_route(shift=2.6, half_span=10.0),
        synth.constant_speed(7.0),
        0.0,
    )
    builder.add_agent(
        np.array([[-30.0, -H], [30.0, -H]]),
        synth.constant_speed(3.0),
        25.0,
        agent_type=AgentType.CYCLIST,
        length=1.8,
        width=0.8,
        track_id=101,
    )
    builder.add_agent(
        np.array([[30.0, H], [-30.0, H]]),
        synth.constant_speed(4.0),
        15.0,
        agent_type=AgentType.CYCLIST,
        length=1.8,
        width=0.8,
        track_id=102,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    avoidances = find_avoidances(ctx, 0)
    assert len(avoidances) == 1
    assert avoidances[0].obstacle == 1
    events = b4.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B4
    assert [o.id for o in event.opponents] == [102]
    assert event.opponents[0].object_type is AgentType.CYCLIST


def test_avoidance_without_other_road_user_is_not_an_event():
    builder = synth.SceneBuilder(_two_way(), scenario_id="b4_no_opponent")
    builder.add_agent(
        synth.swerve_route(shift=2.6, half_span=10.0),
        synth.constant_speed(7.0),
        0.0,
    )
    builder.add_agent(
        np.array([[-1.5, -H], [1.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert len(find_avoidances(ctx, 0)) == 1
    assert b4.detect(ctx) == []
    assert b4.near_misses(ctx) == []


def test_queue_before_stop_sign_is_not_an_obstacle():
    road = _two_way()
    road.stop_signs = [
        StopSign(lane_ids=[1], position=np.array([0.0, -H], dtype=np.float32))
    ]
    builder = synth.SceneBuilder(road, scenario_id="b4_queue")
    builder.add_agent(
        np.array([[-30.0, -H], [30.0, -H]]),
        synth.stop_and_wait(6.0, 2.0, wait_s=1e6),
        5.0,
    )
    builder.add_agent(
        np.array([[-4.5, -H], [-1.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=101,
    )
    builder.add_agent(
        np.array([[30.0, H], [-30.0, H]]),
        synth.constant_speed(7.0),
        10.0,
        track_id=102,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert find_avoidances(ctx, 0) == []
    assert b4.detect(ctx) == []


def test_waiting_behind_stationary_obstacle_has_inferred_intent():
    builder = synth.SceneBuilder(_two_way(), scenario_id="b4_wait")
    builder.add_agent(
        np.array([[-30.0, -H], [30.0, -H]]),
        synth.stop_and_wait(6.0, 2.0, wait_s=1e6),
        5.0,
    )
    builder.add_agent(
        np.array([[-1.5, -H], [1.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=101,
    )
    builder.add_agent(
        np.array([[30.0, H], [-30.0, H]]),
        synth.constant_speed(7.0),
        10.0,
        track_id=102,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    avoidances = find_avoidances(ctx, 0)
    assert len(avoidances) == 1
    avoidance = avoidances[0]
    assert avoidance.stage is AvoidanceStage.WAITING
    assert avoidance.intent_source is IntentSource.INFERRED
    assert avoidance.obstacle == 1
    assert avoidance.t_return is None
    assert avoidance.max_offset_m < 1.0

    events = b4.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B4
    assert event.intent_source is IntentSource.INFERRED
    assert [o.id for o in event.opponents] == [102]
    assert event.outcome is Outcome.UNRESOLVED


def test_queue_before_red_signal_is_not_an_obstacle():
    road = _two_way()
    builder = synth.SceneBuilder(road, scenario_id="b4_signal_queue")
    builder.add_agent(
        np.array([[-30.0, -H], [30.0, -H]]),
        synth.stop_and_wait(6.0, 2.0, wait_s=1e6),
        5.0,
    )
    builder.add_agent(
        np.array([[-4.5, -H], [-1.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=101,
    )
    builder.add_agent(
        np.array([[30.0, H], [-30.0, H]]),
        synth.constant_speed(7.0),
        10.0,
        track_id=102,
    )
    builder.set_signal(
        1,
        np.full(91, 4, dtype=np.int8),
        stop_point=[0.0, -H],
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert find_avoidances(ctx, 0) == []
    assert b4.detect(ctx) == []
