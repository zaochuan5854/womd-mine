"""Synthetic checks for the B4 obstacle-avoidance detector."""

from __future__ import annotations

import numpy as np

from womomine import synth
from womomine.context import ScenarioContext
from womomine.detectors import available_detectors, b4, get_detector
from womomine.events import EventType, Evidence, IntentSource, Outcome
from womomine.maneuvers.avoidances import (
    WAITING_QUEUE_CONFIG,
    AvoidanceStage,
    find_avoidances,
)
from womomine.stationary import is_in_queue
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
        17.0,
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


def test_avoids_stationary_pedestrian():
    builder = synth.SceneBuilder(_two_way(), scenario_id="b4_pedestrian")
    builder.add_agent(
        synth.swerve_route(shift=2.6, half_span=10.0),
        synth.constant_speed(7.0),
        0.0,
    )
    builder.add_agent(
        np.array([[-0.5, -H], [0.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
        agent_type=AgentType.PEDESTRIAN,
        length=0.6,
        width=0.6,
        track_id=101,
    )
    builder.add_agent(
        np.array([[30.0, H], [-30.0, H]]),
        synth.constant_speed(4.0),
        15.0,
        track_id=102,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    avoidances = find_avoidances(ctx, 0)
    assert len(avoidances) == 1
    assert avoidances[0].obstacle == 1
    assert avoidances[0].stage is AvoidanceStage.AVOIDED
    events = b4.detect(ctx)
    assert len(events) == 1
    assert [o.id for o in events[0].opponents] == [102]


def test_ordinary_lane_change_behind_slow_vehicle_is_not_avoidance():
    builder = synth.SceneBuilder(
        synth.build_two_lane_road_map(), scenario_id="b4_lane_change"
    )
    builder.add_agent(
        synth.lane_change_route(), synth.constant_speed(6.0), 0.0
    )
    builder.add_agent(
        np.array([[-30.0, -H], [30.0, -H]]),
        synth.constant_speed(0.5),
        35.0,
        track_id=101,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert find_avoidances(ctx, 0) == []
    assert b4.detect(ctx) == []


def test_moving_beside_signal_queue_is_not_avoidance():
    road = synth.build_two_lane_road_map()
    road.stop_signs = [
        StopSign(lane_ids=[2], position=np.array([2.0, -H], dtype=np.float32))
    ]
    builder = synth.SceneBuilder(road, scenario_id="b4_queue_side")
    builder.add_agent(
        synth.swerve_route(shift=2.6, half_span=10.0),
        synth.constant_speed(6.0),
        0.0,
    )
    builder.add_agent(
        np.array([[-6.5, -H], [-2.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=101,
    )
    builder.add_agent(
        np.array([[-0.5, -H], [3.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=102,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert find_avoidances(ctx, 0) == []
    assert b4.detect(ctx) == []


def test_shoulder_parked_car_near_intersection_is_avoided():
    road = synth.build_shoulder_road_map()
    road.stop_signs = [
        StopSign(lane_ids=[2], position=np.array([0.0, -H], dtype=np.float32))
    ]
    builder = synth.SceneBuilder(road, scenario_id="b4_shoulder")
    builder.add_agent(
        synth.swerve_route(
            y0=-H, x_peak=-10.0, shift=2.6, half_span=10.0
        ),
        synth.constant_speed(7.0),
        0.0,
    )
    builder.add_agent(
        np.array([[-12.25, -3.5], [-7.75, -3.5]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=101,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    avoidances = find_avoidances(ctx, 0)
    assert len(avoidances) == 1
    assert avoidances[0].stage is AvoidanceStage.AVOIDED
    assert avoidances[0].obstacle == 1


def test_returning_from_lane_edge_to_centre_is_not_avoidance():
    xs = np.linspace(-30.0, 30.0, 61)
    ys = np.full_like(xs, -H + 1.4)
    for i, x in enumerate(xs):
        if -10.0 < x < 5.0:
            u = (x + 10.0) / 15.0
            s = u * u * (3.0 - 2.0 * u)
            ys[i] = -H + 1.4 * (1.0 - s)
        elif x >= 5.0:
            ys[i] = -H
    builder = synth.SceneBuilder(_two_way(), scenario_id="b4_edge_to_centre")
    builder.add_agent(
        np.column_stack([xs, ys]), synth.constant_speed(6.0), 0.0
    )
    builder.add_agent(
        np.array([[-0.5, -H], [0.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=101,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert find_avoidances(ctx, 0) == []


def test_in_progress_avoidance_before_pass_has_end_not_observed():
    valid = np.arange(91) <= 70
    builder = synth.SceneBuilder(_two_way(), scenario_id="b4_in_progress")
    builder.add_agent(
        synth.swerve_route(shift=2.6, half_span=10.0),
        synth.constant_speed(4.0),
        0.0,
        valid=valid,
    )
    builder.add_agent(
        np.array([[-0.5, -H], [0.5, -H]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=101,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    avoidances = find_avoidances(ctx, 0)
    assert len(avoidances) == 1
    avoidance = avoidances[0]
    assert avoidance.stage is AvoidanceStage.IN_PROGRESS
    assert avoidance.t_pass is None
    assert avoidance.doubts == ("end_not_observed",)
    assert avoidance.max_offset_m >= 1.0


def _road_into_junction(length_before: float):
    """Two-way road whose eastbound lane ends at a junction at x = 0."""
    lanes = {
        1: synth._make_lane(
            1, np.array([[-60.0, -H], [length_before, -H]]), exit_lanes=[10, 11]
        ),
        2: synth._make_lane(2, np.array([[0.0, H], [-60.0, H]])),
        10: synth._make_lane(
            10, np.array([[length_before, -H], [length_before + 20.0, -H]]), entry_lanes=[1]
        ),
        11: synth._make_lane(
            11,
            np.array(
                [[length_before, -H], [length_before + 8.0, 0.0], [length_before + 10.0, 15.0]]
            ),
            entry_lanes=[1],
        ),
    }
    road = _two_way()
    road.lanes = lanes
    return road


def _waiting_scene(road, scenario_id: str):
    builder = synth.SceneBuilder(road, scenario_id=scenario_id)
    builder.add_agent(
        np.array([[-30.0, -H], [30.0, -H]]),
        synth.stop_and_wait(6.0, 2.0, wait_s=1e6),
        5.0,
    )
    builder.add_agent(
        np.array([[-1.5, -H], [1.5, -H]]), synth.constant_speed(0.0), 0.0, track_id=101
    )
    builder.add_agent(
        np.array([[30.0, H], [-30.0, H]]), synth.constant_speed(7.0), 10.0, track_id=102
    )
    return _ctx(builder.build(sdc_index=0, ttp_indices=[0]))


def test_head_of_queue_at_junction_without_stop_record_is_not_an_obstacle():
    ctx = _waiting_scene(_road_into_junction(4.0), "b4_junction_head")
    assert ctx.lane_graph.is_intersection_lane(10)
    assert is_in_queue(ctx, 1, config=WAITING_QUEUE_CONFIG)
    # Parked cars next to small junctions stay possible walls for C1.
    assert not is_in_queue(ctx, 1)
    assert find_avoidances(ctx, 0) == []


def test_car_stopped_well_before_junction_is_an_obstacle():
    ctx = _waiting_scene(_road_into_junction(30.0), "b4_mid_block")
    assert not is_in_queue(ctx, 1, config=WAITING_QUEUE_CONFIG)
    assert [a.obstacle for a in find_avoidances(ctx, 0)] == [1]


def _swerve(parked_x: list[float], other_path, scenario_id: str, **other_kwargs):
    builder = synth.SceneBuilder(_two_way(), scenario_id=scenario_id)
    builder.add_agent(
        np.array(
            [[-40.0, -H], [-20.0, -H], [-10.0, 1.2], [20.0, 1.2], [30.0, -H], [50.0, -H]]
        ),
        synth.constant_speed(8.0),
        5.0,
    )
    for k, x in enumerate(parked_x):
        builder.add_agent(
            np.array([[x - 1.5, -H - 0.9], [x + 1.5, -H - 0.9]]),
            synth.constant_speed(0.0),
            0.0,
            track_id=101 + k,
        )
    builder.add_agent(
        np.asarray(other_path), synth.constant_speed(7.0), 10.0, track_id=300, **other_kwargs
    )
    return _ctx(builder.build(sdc_index=0, ttp_indices=[0]))


def test_row_of_parked_cars_gives_one_event_per_opponent():
    ctx = _swerve([-6.0, 14.0], [[60.0, H], [-60.0, H]], "b4_row")
    avoidances = find_avoidances(ctx, 0)
    assert len(avoidances) == 2
    events = b4.detect(ctx)
    assert [[o.id for o in e.opponents] for e in events] == [[300]]


def test_crossing_cyclist_is_not_met_in_the_bump():
    ctx = _swerve(
        [-6.0, 14.0],
        [[5.0, 30.0], [5.0, -30.0]],
        "b4_crossing_cyclist",
        agent_type=AgentType.CYCLIST,
        length=1.8,
        width=0.7,
    )
    assert find_avoidances(ctx, 0)
    assert b4.detect(ctx) == []
    assert b4.near_misses(ctx) == []


def test_waiting_detour_goes_to_the_open_side_not_across_the_median():
    road = _two_way()
    # A median right of the oncoming lane; no road edge on the open right side.
    road.road_edges = [np.array([[-60.0, 0.0], [60.0, 0.0]], dtype=np.float32)]
    ctx = _waiting_scene(road, "b4_median")
    (avoidance,) = find_avoidances(ctx, 0)
    assert avoidance.side == "right"
    assert b4.detect(ctx) == []


def test_no_waiting_to_go_around_without_room():
    road = _two_way()
    road.road_edges = [
        np.array([[-60.0, y], [60.0, y]], dtype=np.float32) for y in (-H - 2.0, -H + 2.0)
    ]
    ctx = _waiting_scene(road, "b4_no_room")
    assert find_avoidances(ctx, 0) == []
