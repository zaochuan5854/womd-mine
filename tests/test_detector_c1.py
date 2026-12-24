"""Synthetic checks for the C1 narrow-road passing detector."""

from __future__ import annotations

import numpy as np
import pytest

from womomine import narrow_sections, stationary, synth
from womomine.context import ScenarioContext
from womomine.detectors import available_detectors, c1, get_detector
from womomine.events import EventType, Evidence, Outcome


def _ctx(scenario) -> ScenarioContext:
    return ScenarioContext(scenario, load_signals=False)


def _narrow_map():
    return synth.build_two_way_road_map(lane_offset=0.9, road_half_width=4.5)


def _add_parked(builder, x: float, side: float, *, width: float = 2.2, track_id: int):
    y = side * 3.6
    builder.add_agent(
        np.array([[x - 4.0, y], [x + 4.0, y]]),
        synth.constant_speed(0.0),
        0.0,
        length=8.0,
        width=width,
        track_id=track_id,
    )


def test_c1_is_registered_for_run():
    assert "c1" in available_detectors()
    spec = get_detector("c1")
    assert spec.name == "c1"
    assert spec.detect is c1.detect
    assert spec.near_misses is c1.near_misses


def test_parked_cars_both_sides_one_waits_before_section():
    builder = synth.SceneBuilder(_narrow_map(), scenario_id="c1_wait")
    builder.add_agent(
        np.array([[-30.0, -0.9], [30.0, -0.9]]),
        synth.stop_and_wait(5.0, 2.5, wait_s=1e6),
        8.0,
        length=4.5,
        width=1.9,
    )
    _add_parked(builder, 0.0, +1.0, track_id=201)
    _add_parked(builder, 0.0, -1.0, track_id=202)
    builder.add_agent(
        np.array([[30.0, 0.9], [-30.0, 0.9]]),
        synth.constant_speed(3.0),
        18.0,
        length=4.5,
        width=1.9,
        track_id=103,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    events = c1.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.C1
    assert [o.id for o in event.opponents] == [103]
    assert Evidence.SUBJECT_STOPPED in event.opponents[0].evidence
    assert event.outcome is Outcome.UNRESOLVED


def test_slow_opposite_pass_is_an_event():
    builder = synth.SceneBuilder(_narrow_map(), scenario_id="c1_pass")
    builder.add_agent(
        np.array([[-30.0, -0.9], [30.0, -0.9]]),
        synth.constant_speed(3.0),
        10.0,
        length=4.5,
        width=1.9,
    )
    _add_parked(builder, 0.0, +1.0, track_id=201)
    _add_parked(builder, 0.0, -1.0, track_id=202)
    builder.add_agent(
        np.array([[30.0, 0.9], [-30.0, 0.9]]),
        synth.constant_speed(3.0),
        10.0,
        length=4.5,
        width=1.9,
        track_id=103,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    events = c1.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.C1
    assert [o.id for o in event.opponents] == [103]
    assert Evidence.SHORT_PET in event.opponents[0].evidence


def test_wide_road_has_no_c1_event():
    builder = synth.SceneBuilder(
        synth.build_two_way_road_map(lane_offset=1.75, road_half_width=4.5),
        scenario_id="c1_wide",
    )
    builder.add_agent(
        np.array([[-30.0, -1.75], [30.0, -1.75]]),
        synth.constant_speed(4.0),
        10.0,
    )
    builder.add_agent(
        np.array([[30.0, 1.75], [-30.0, 1.75]]),
        synth.constant_speed(4.0),
        10.0,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert c1.detect(ctx) == []
    assert c1.near_misses(ctx) == []


def test_oncoming_car_beyond_median_is_not_in_the_corridor():
    road = synth.build_two_way_road_map(
        lane_offset=1.75, road_half_width=3.0
    )
    # Add a median barrier at y in [-0.5, 0.5] as two road edges.
    median = [
        np.array([[-30.0, -0.5], [30.0, -0.5]], dtype=np.float32),
        np.array([[-30.0, 0.5], [30.0, 0.5]], dtype=np.float32),
    ]
    road.road_edges = list(road.road_edges) + median
    builder = synth.SceneBuilder(road, scenario_id="c1_median")
    builder.add_agent(
        np.array([[-30.0, -1.75], [30.0, -1.75]]),
        synth.constant_speed(3.0),
        10.0,
    )
    builder.add_agent(
        np.array([[30.0, 1.75], [-30.0, 1.75]]),
        synth.constant_speed(3.0),
        10.0,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert c1.detect(ctx) == []
    assert c1.near_misses(ctx) == []


def test_parked_car_that_starts_moving_is_not_stationary():
    builder = synth.SceneBuilder(_narrow_map(), scenario_id="c1_moving")
    builder.add_agent(
        np.array([[-30.0, -0.9], [30.0, -0.9]]),
        synth.constant_speed(3.0),
        10.0,
        length=4.5,
        width=1.9,
    )
    builder.add_agent(
        np.array([[0.0, 3.6], [20.0, 3.6]]),
        synth.accelerate_from_rest(2.0, 5.0, delay=5.0),
        0.0,
        length=8.0,
        width=2.2,
        track_id=201,
    )
    _add_parked(builder, 0.0, -1.0, track_id=202)
    builder.add_agent(
        np.array([[30.0, 0.9], [-30.0, 0.9]]),
        synth.constant_speed(3.0),
        10.0,
        length=4.5,
        width=1.9,
        track_id=103,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    mask = stationary.stationary_mask(ctx)
    assert not bool(mask[1])
    assert bool(mask[2])
    assert c1.detect(ctx) == []


def test_margin_just_above_threshold_is_a_near_miss():
    builder = synth.SceneBuilder(
        synth.build_two_way_road_map(lane_offset=0.9, road_half_width=2.75),
        scenario_id="c1_near_miss",
    )
    builder.add_agent(
        np.array([[-30.0, -0.9], [30.0, -0.9]]),
        synth.constant_speed(3.0),
        10.0,
    )
    builder.add_agent(
        np.array([[30.0, 0.9], [-30.0, 0.9]]),
        synth.constant_speed(3.0),
        10.0,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert c1.detect(ctx) == []
    near = c1.near_misses(ctx)
    assert len(near) == 1
    assert near[0].failed_conditions == ["margin_m"]
    assert 1.5 <= near[0].values["margin_m"] < 2.0
    assert near[0].values["width_m"] > near[0].values["vehicle_width_sum_m"]


def test_narrow_section_width_and_boundaries_from_profile():
    builder = synth.SceneBuilder(_narrow_map(), scenario_id="narrow_profile")
    builder.add_agent(
        np.array([[-30.0, -0.9], [30.0, -0.9]]),
        synth.constant_speed(3.0),
        10.0,
        length=4.5,
        width=1.9,
    )
    _add_parked(builder, 0.0, +1.0, track_id=201)
    _add_parked(builder, 0.0, -1.0, track_id=202)
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    from womomine import detector_support

    route = detector_support.agent_route_options(ctx, 0)[0].points
    profile = narrow_sections.width_profile(ctx, route, exclude_agent=0)
    sections = narrow_sections.narrow_sections(profile, 5.2)
    assert len(sections) == 1
    section = sections[0]
    assert section.min_width_m == pytest.approx(5.0, abs=0.05)
    assert section.left_boundary.shape == section.right_boundary.shape
    # Both boundaries are on opposite sides of the route centreline.
    mid_left = np.mean(section.left_boundary, axis=0)
    mid_right = np.mean(section.right_boundary, axis=0)
    assert abs(mid_left[1] - mid_right[1]) == pytest.approx(5.0, abs=0.1)
    assert section.s_to > section.s_from


def test_stationary_tolerates_tracking_jitter_but_not_motion():
    builder = synth.SceneBuilder(_narrow_map(), scenario_id="jitter")
    builder.add_agent(
        np.array([[-30.0, -0.9], [30.0, -0.9]]),
        synth.constant_speed(3.0),
        10.0,
        track_id=100,
    )
    builder.add_agent(
        np.array([[0.0, 3.6], [1.0, 3.6]]),
        synth.constant_speed(0.0),
        0.0,
        track_id=101,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    agents = scenario.agents
    jitter = [0.0, 0.3, -0.2, 0.1, -0.3, 0.2, 0.0]
    jx = np.asarray(jitter, dtype=np.float32)
    base = np.array([0.0, 3.6], dtype=np.float32)
    for t in range(91):
        agents.xy[1, t] = base + np.array([jx[t % jx.shape[0]], 0.0])
    agents.vel[1] = 0.0
    agents.heading[1] = 0.0
    ctx = _ctx(scenario)
    assert bool(stationary.stationary_mask(ctx)[1])

    # The same vehicle creeping at 0.3 m/s is not stationary.
    for t in range(91):
        agents.xy[1, t] = base + np.array([0.3 * t * 0.1, 0.0], dtype=np.float32)
    ctx2 = _ctx(scenario)
    assert not bool(stationary.stationary_mask(ctx2)[1])


def test_stopped_queue_cars_are_not_narrow_walls():
    from womomine.stationary import is_in_queue
    from womomine.types import StopSign

    road = synth.build_two_way_road_map(lane_offset=0.9, road_half_width=4.5)
    road.stop_signs = [
        StopSign(lane_ids=[2], position=np.array([-25.0, 0.9], dtype=np.float32))
    ]
    builder = synth.SceneBuilder(road, scenario_id="c1_queue")
    builder.add_agent(
        np.array([[-30.0, -0.9], [30.0, -0.9]]),
        synth.constant_speed(3.0),
        10.0,
        length=4.5,
        width=1.9,
    )
    builder.add_agent(
        np.array([[-20.0, 0.9], [-30.0, 0.9]]),
        synth.constant_speed(0.0),
        0.0,
        length=4.5,
        width=1.9,
        track_id=201,
    )
    builder.add_agent(
        np.array([[30.0, 0.9], [-30.0, 0.9]]),
        synth.constant_speed(3.0),
        10.0,
        length=4.5,
        width=1.9,
        track_id=103,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert is_in_queue(ctx, 1)
    assert c1.detect(ctx) == []
    assert c1.near_misses(ctx) == []


def _narrow_intersection_map(*, intersection: bool):
    from womomine.types import MapData

    h = 0.9
    lanes = {
        1: synth._make_lane(
            1,
            np.array([[-30.0, -h], [-5.0, -h]]),
            exit_lanes=[10, 20] if intersection else [10],
        ),
        10: synth._make_lane(
            10,
            np.array([[-5.0, -h], [5.0, -h]]),
            entry_lanes=[1],
            exit_lanes=[11],
        ),
        11: synth._make_lane(
            11,
            np.array([[5.0, -h], [30.0, -h]]),
            entry_lanes=[10],
        ),
        2: synth._make_lane(
            2,
            np.array([[30.0, h], [-30.0, h]]),
        ),
    }
    if intersection:
        lanes[20] = synth._make_lane(
            20,
            np.array([[-5.0, -h], [0.0, 5.0]]),
            entry_lanes=[1],
        )
    # Narrow only inside the intersection (x in [-5, 5]); approaches are open.
    edges = [
        np.array([[-5.0, 2.5], [5.0, 2.5]], dtype=np.float32),
        np.array([[-5.0, -2.5], [5.0, -2.5]], dtype=np.float32),
    ]
    return MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=edges,
        road_lines=[],
    )


def test_opposite_vehicle_inside_intersection_is_excluded():
    # Without the intersection lane topology the same pair is a C1 event;
    # marking the connector lane as an intersection lane excludes it.
    for intersection, expected in ((False, 1), (True, 0)):
        builder = synth.SceneBuilder(
            _narrow_intersection_map(intersection=intersection),
            scenario_id=f"c1_intersection_{intersection}",
        )
        builder.add_agent(
            np.array([[-30.0, -0.9], [30.0, -0.9]]),
            synth.constant_speed(3.0),
            10.0,
            length=4.5,
            width=1.9,
        )
        builder.add_agent(
            np.array([[30.0, 0.9], [-30.0, 0.9]]),
            synth.constant_speed(3.0),
            10.0,
            length=4.5,
            width=1.9,
            track_id=103,
        )
        scenario = builder.build(sdc_index=0, ttp_indices=[0])
        ctx = _ctx(scenario)
        assert len(c1.detect(ctx)) == expected


def test_turning_car_in_intersection_is_not_an_oncoming_vehicle():
    # A car turning through the intersection has a different direction at
    # the meeting place (and the meeting place is inside intersection lanes).
    builder = synth.SceneBuilder(
        _narrow_intersection_map(intersection=True),
        scenario_id="c1_turn",
    )
    builder.add_agent(
        np.array([[-30.0, -0.9], [30.0, -0.9]]),
        synth.constant_speed(3.0),
        10.0,
        length=4.5,
        width=1.9,
    )
    turn = np.array(
        [
            [30.0, 0.9],
            [5.0, 0.9],
            [2.0, 0.0],
            [1.0, -1.0],
            [-2.0, -2.0],
        ]
    )
    builder.add_agent(
        turn,
        synth.constant_speed(3.0),
        10.0,
        length=4.5,
        width=1.9,
        track_id=103,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert c1.detect(ctx) == []


def test_multiple_narrow_sections_give_one_event_per_pair():
    road = synth.build_two_way_road_map(lane_offset=0.9, road_half_width=4.5)
    builder = synth.SceneBuilder(road, scenario_id="c1_two_sections")
    builder.add_agent(
        np.array([[-30.0, -0.9], [30.0, -0.9]]),
        synth.constant_speed(5.0),
        10.0,
        length=4.5,
        width=1.9,
    )
    for xc, tid in ((-5.0, 201), (5.0, 202)):
        for j, y in enumerate((3.6, -3.6)):
            builder.add_agent(
                np.array([[xc - 2.0, y], [xc + 2.0, y]]),
                synth.constant_speed(0.0),
                0.0,
                length=4.0,
                width=2.2,
                track_id=tid + j * 10,
            )
    builder.add_agent(
        np.array([[30.0, 0.9], [-30.0, 0.9]]),
        synth.constant_speed(5.0),
        10.0,
        length=4.5,
        width=1.9,
        track_id=103,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    events = c1.detect(ctx)
    assert len(events) == 1
    assert [o.id for o in events[0].opponents] == [103]
