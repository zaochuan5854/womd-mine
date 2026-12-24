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
    from womomine import agent_facts

    route = agent_facts.extended_route(ctx, 0)[0]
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
