"""Synthetic scenes for the A3 turn-crosswalk interaction detector."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from womomine import geometry, synth
from womomine.context import ScenarioContext
from womomine.detectors import a3
from womomine.events import ConflictLocation, EventType, Outcome
from womomine.maneuvers.turns import TurnDirection
from womomine.types import AgentType

PED = dict(agent_type=AgentType.PEDESTRIAN, length=0.6, width=0.6)
CYC = dict(agent_type=AgentType.CYCLIST, length=1.8, width=0.6)


def _ctx(scn) -> ScenarioContext:
    return ScenarioContext(scn, load_signals=False)


def _run(scn):
    ctx = _ctx(scn)
    return a3.detect(ctx), a3.near_misses(ctx)


def _north_ped(x0: float = -3.5, x1: float = 3.5, y: float = 7.0):
    return np.array([[x0, y], [x1, y]], dtype=np.float64)


def _left_stop_before_exit_crosswalk(wait_s: float = 2.0):
    route = synth.route(0, "left")
    s_stop = geometry.polyline_project(route, np.array([synth.OFFSET, 2.5], dtype=np.float64))[0]
    # stop_then_go at 5 m/s and 2 m/s^2 stops in 6.25 m.
    return route, s_stop - 6.25, wait_s


def test_yields_to_pedestrian_on_exit_crosswalk():
    route, s0, wait_s = _left_stop_before_exit_crosswalk(2.0)
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="exit_yield",
    )
    b.add_agent(route, synth.stop_then_go(5.0, 2.0, wait_s, 2.0, 5.0), s0)
    b.add_agent(_north_ped(), synth.constant_speed(1.2), 0.0, **PED)
    events, near = _run(b.build())
    assert len(events) == 1 and near == []
    event = events[0]
    assert event.type is EventType.A3
    assert event.subject_id == 100 and event.is_sdc and event.is_ttp
    assert event.outcome is Outcome.YIELDED
    assert event.num_opponents == 1
    opponent = event.opponents[0]
    assert opponent.id == 101
    assert opponent.object_type is AgentType.PEDESTRIAN
    assert opponent.location is ConflictLocation.EXIT_CROSSWALK
    assert opponent.passed_before_subject is True
    assert "subject_stopped" in [e.value for e in opponent.evidence]
    assert event.yield_evidence.value == "strong"
    assert event.t_start is not None and event.t_decision is not None
    assert event.t_conflict is not None and event.t_end is not None


def test_goes_first_before_pedestrian():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="go_first",
    )
    b.add_agent(synth.route(0, "left"), synth.constant_speed(7.0), 25.0)
    b.add_agent(_north_ped(), synth.constant_speed(1.2), -1.0, **PED)
    events, _near = _run(b.build())
    assert len(events) == 1
    event = events[0]
    assert event.outcome is Outcome.WENT_FIRST
    assert event.opponents[0].location is ConflictLocation.EXIT_CROSSWALK
    assert event.opponents[0].passed_before_subject is False
    assert event.min_pet is not None and 0.0 < event.min_pet < 3.0
    assert [e.value for e in event.opponents[0].evidence] == ["short_pet"]


def _dedicated_left_turn_waiting_from(start_m):
    route, _s0, _wait = _left_stop_before_exit_crosswalk()
    map_data = synth.build_cross_intersection_map(with_stop_signs=False)
    map_data.lanes[1].exit_lanes = [9]  # dedicated left turn
    b = synth.SceneBuilder(map_data, scenario_id="wait_exit")
    b.add_agent(route, synth.stop_and_wait(6.0, 2.0), start_m)
    b.add_agent(_north_ped(), synth.constant_speed(1.2), 0.0, **PED)
    return _run(b.build())[0]


def test_waiting_dedicated_left_turn_until_end_is_unresolved():
    events = _dedicated_left_turn_waiting_from(16.0)
    assert len(events) == 1
    event = events[0]
    assert event.outcome is Outcome.UNRESOLVED
    assert event.opponents[0].location is ConflictLocation.EXIT_CROSSWALK
    assert event.t_decision is None and event.t_conflict is None
    assert event.t_end == 90


def test_waiting_before_the_junction_is_not_for_the_far_crosswalk():
    # Same wait, but still on the approach lane: the exit crosswalk is across
    # the junction and does not keep a driver there.
    assert _dedicated_left_turn_waiting_from(10.0) == []


def test_in_progress_turn_waiting_is_unresolved():
    # Right turn East->South; the vehicle stops mid-connector before the south
    # crosswalk because a pedestrian is crossing it.
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="in_progress_wait",
    )
    b.add_agent(synth.route(0, "right"), synth.stop_and_wait(5.0, 2.0), 21.0)
    b.add_agent(
        np.array([[-3.5, -7.0], [3.5, -7.0]], dtype=np.float64),
        synth.constant_speed(1.2),
        0.0,
        **PED,
    )
    events, _near = _run(b.build())
    assert len(events) == 1
    assert events[0].outcome is Outcome.UNRESOLVED
    assert events[0].opponents[0].location is ConflictLocation.EXIT_CROSSWALK


def test_entry_crosswalk_green_wait_yields():
    route = synth.route(0, "left")
    s_stop = geometry.polyline_project(route, np.array([-11.5, -1.75], dtype=np.float64))[0]
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="entry_green",
    )
    b.add_agent(route, synth.stop_then_go(5.0, 2.0, 2.0, 2.0, 5.0), s_stop - 6.25)
    b.set_signal(1, np.full(91, 6, dtype=np.int8))  # recorded green
    b.add_agent(
        np.array([[-7.0, -3.5], [-7.0, 3.5]], dtype=np.float64),
        synth.constant_speed(1.0),
        0.0,
        **PED,
    )
    events, _near = _run(b.build())
    assert len(events) == 1
    event = events[0]
    assert event.outcome is Outcome.YIELDED
    assert event.opponents[0].location is ConflictLocation.ENTRY_CROSSWALK
    assert event.signal_control.value == "permissive"
    assert event.t_start is not None and event.t_decision is not None


def test_red_signal_wait_at_entry_crosswalk_is_not_detected():
    route = synth.route(0, "left")
    s_stop = geometry.polyline_project(route, np.array([-11.5, -1.75], dtype=np.float64))[0]
    map_data = synth.build_cross_intersection_map(with_stop_signs=False)
    map_data.lanes[1].exit_lanes = [9]  # dedicated left so the turn is not doubted
    b = synth.SceneBuilder(map_data, scenario_id="entry_red")
    b.add_agent(route, synth.stop_and_wait(5.0, 2.0), s_stop - 6.25)
    b.set_signal(1, np.full(91, 4, dtype=np.int8))  # recorded red
    b.add_agent(
        np.array([[-7.0, -3.5], [-7.0, 3.5]], dtype=np.float64),
        synth.constant_speed(1.0),
        0.0,
        **PED,
    )
    events, near = _run(b.build())
    assert events == []
    assert near == []


def test_right_turn_cyclist_on_right_is_roadway():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="right_hook",
    )
    b.add_agent(synth.route(0, "right"), synth.constant_speed(4.0), 20.0)
    b.add_agent(
        np.array([[-30.0, -3.5], [30.0, -3.5]], dtype=np.float64),
        synth.constant_speed(4.0),
        22.0,
        **CYC,
    )
    events, _near = _run(b.build())
    assert len(events) == 1
    event = events[0]
    assert event.opponents[0].object_type is AgentType.CYCLIST
    assert event.opponents[0].location is ConflictLocation.ROADWAY


def test_oncoming_car_and_pedestrian_both_count_for_the_stop():
    # Another causal opponent (the oncoming car) no longer removes evidence for
    # the pedestrian when the subject's stop also conflicts with the pedestrian.
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="oncoming_only",
    )
    b.add_agent(synth.route(0, "left"), synth.stop_then_go(6.0, 2.0, 1.5, 2.0, 6.0), 16.0)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0)
    b.add_agent(_north_ped(-8.0, 8.0), synth.constant_speed(1.2), 0.0, **PED)
    events, _near = _run(b.build())
    assert len(events) == 1
    assert events[0].type is EventType.A3
    assert events[0].opponents[0].id == 102


def test_standing_pedestrian_on_crosswalk_is_not_detected():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="standing",
    )
    b.add_agent(synth.route(0, "left"), synth.constant_speed(5.0), 15.0)
    b.add_agent(
        np.array([[1.0, 7.0], [1.01, 7.0]], dtype=np.float64),
        synth.constant_speed(0.0),
        0.0,
        **PED,
    )
    events, near = _run(b.build())
    assert events == []
    assert near == []


def test_group_of_pedestrians_is_one_event_with_multiple_opponents():
    route, s0, wait_s = _left_stop_before_exit_crosswalk(2.0)
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="group",
    )
    b.add_agent(route, synth.stop_then_go(5.0, 2.0, wait_s, 2.0, 5.0), s0)
    b.add_agent(_north_ped(y=7.0), synth.constant_speed(1.2), 0.0, **PED)
    b.add_agent(_north_ped(y=7.7), synth.constant_speed(1.2), 0.0, **PED)
    events, _near = _run(b.build())
    assert len(events) == 1
    event = events[0]
    assert event.num_opponents == 2
    assert [o.id for o in event.opponents] == [101, 102]
    assert all(o.location is ConflictLocation.EXIT_CROSSWALK for o in event.opponents)


def test_parallel_sidewalk_pedestrian_not_detected():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="parallel",
    )
    b.add_agent(synth.route(0, "left"), synth.constant_speed(5.0), 15.0)
    b.add_agent(
        np.array([[4.2, 2.0], [4.2, 12.0]], dtype=np.float64),
        synth.constant_speed(1.2),
        0.0,
        **PED,
    )
    events, _near = _run(b.build())
    assert events == []


def test_pedestrian_walking_away_from_route_not_detected():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="away",
    )
    b.add_agent(synth.route(0, "left"), synth.constant_speed(5.0), 15.0)
    # On the north crosswalk but moving away from the subject's northbound strip.
    b.add_agent(_north_ped(1.2, -4.0), synth.constant_speed(1.2), 0.0, **PED)
    events, _near = _run(b.build())
    assert events == []


def test_waiting_at_crosswalk_edge_then_crossing_is_candidate():
    route, s0, _wait = _left_stop_before_exit_crosswalk()
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="wait_then_cross",
    )
    b.add_agent(route, synth.stop_then_go(5.0, 2.0, 3.0, 2.0, 5.0), s0)
    b.add_agent(
        np.array([[-1.0, 7.0], [4.0, 7.0]], dtype=np.float64),
        synth.accelerate_from_rest(2.0, 1.2, delay=1.0),
        0.0,
        **PED,
    )
    events, _near = _run(b.build())
    assert len(events) == 1
    assert events[0].opponents[0].location is ConflictLocation.EXIT_CROSSWALK


def test_opposite_side_walker_away_not_candidate_but_approaching_is():
    route = synth.route(0, "left")
    s_stop = geometry.polyline_project(route, np.array([synth.OFFSET, 2.5], dtype=np.float64))[0]

    def candidates(path: np.ndarray):
        b = synth.SceneBuilder(
            synth.build_cross_intersection_map(with_stop_signs=False),
            scenario_id="opposite",
        )
        b.add_agent(route, synth.stop_then_go(5.0, 2.0, 3.0, 2.0, 5.0), s_stop - 6.25)
        b.add_agent(path, synth.constant_speed(0.8), 0.0, **PED)
        ctx = _ctx(b.build())
        return [c.agent for encounter, _turn in a3.encounters(ctx) for c in encounter.candidates]

    assert candidates(np.array([[-4.0, 7.0], [-9.0, 7.0]])) == []
    assert candidates(np.array([[-9.0, 7.0], [-4.0, 7.0]])) == [1]


def test_doubtful_turn_is_reported_as_condition_near_miss():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="doubt_near_miss",
    )
    b.add_agent(synth.route(0, "left"), synth.stop_and_wait(6.0, 2.0), 16.0)
    b.add_agent(_north_ped(), synth.constant_speed(1.2), 0.0, **PED)
    events, near = _run(b.build())
    assert events == []
    assert any(m.type is EventType.A3 and m.failed_conditions == ["intent_unknown"] for m in near)


def test_far_right_hook_cyclist_is_still_a_roadway_candidate():
    # The detector keeps the right-turn cyclist as a roadway candidate; whether
    # a cyclist already far away is explained is the evidence layer's decision.
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="right_hook_far",
    )
    b.add_agent(synth.route(0, "right"), synth.accelerate_from_rest(2.0, 5.0, delay=3.0), 12.0)
    b.add_agent(
        np.array([[-30.0, -3.5], [60.0, -3.5]], dtype=np.float64),
        synth.constant_speed(8.0),
        20.0,
        **CYC,
    )
    ctx = _ctx(b.build())
    found = [(c, enc) for enc, _turn in a3.encounters(ctx) for c in enc.candidates if c.agent == 1]
    assert len(found) == 1
    candidate, _encounter = found[0]
    assert candidate.location is ConflictLocation.ROADWAY
    assert candidate.route is not None


def _ped_before_left_stop_scene(ped_raw_x: float):
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="pre_stop_roadway",
    )
    b.add_agent(synth.route(0, "left"), synth.constant_speed(4.0), 16.0)
    b.add_agent(
        np.array([[ped_raw_x, -6.0], [ped_raw_x, 6.0]], dtype=np.float64),
        synth.constant_speed(1.2),
        0.0,
        **PED,
    )
    return b.build()


def test_roadway_region_before_stop_line_is_not_opponent():
    # Off-crosswalk crossing in front of the approach but before the stop line.
    before = _ped_before_left_stop_scene(-9.5)
    ctx_before = _ctx(before)
    assert a3.encounters(ctx_before) == []

    # Without a known stop line the same geometry stays a roadway candidate.
    turn = a3._subject_turns(ctx_before)[0][0]
    assert turn.stop_line_xy is not None
    places = a3._turn_places(ctx_before, 0, replace(turn, stop_line_xy=None), a3.DEFAULT_CONFIG)
    assert [(p.location, len(p.candidates)) for p in places] == [(ConflictLocation.ROADWAY, 1)]

    # The same sort of crossing just past the stop line still qualifies.
    after = _ped_before_left_stop_scene(-4.0)
    ctx_after = _ctx(after)
    locations = [
        c.location
        for enc, _turn in a3.encounters(ctx_after)
        for c in enc.candidates
        if c.agent == 1
    ]
    assert ConflictLocation.ROADWAY in locations

    # A region straddling the stop line is not wholly before it.
    straddle = _ped_before_left_stop_scene(-5.0)
    ctx_straddle = _ctx(straddle)
    straddle_locations = [
        c.location
        for enc, _turn in a3.encounters(ctx_straddle)
        for c in enc.candidates
        if c.agent == 1
    ]
    assert ConflictLocation.ROADWAY in straddle_locations


def test_right_hook_cyclist_region_before_stop_line_is_excluded():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="right_hook_stop_line",
    )
    b.add_agent(synth.route(0, "right"), synth.constant_speed(4.0), 20.0)
    b.add_agent(
        np.array([[-30.0, -3.5], [30.0, -3.5]], dtype=np.float64),
        synth.constant_speed(4.0),
        22.0,
        **CYC,
    )
    scn = b.build()
    ctx = _ctx(scn)
    turns = a3._subject_turns(ctx)[0]
    assert turns
    turn = turns[0]
    assert turn.direction is TurnDirection.RIGHT
    assert a3._is_right_hook_cyclist(ctx, turn, 1, a3.DEFAULT_CONFIG)
    before = a3._turn_places(ctx, 0, turn, a3.DEFAULT_CONFIG)
    candidate = next(
        c for p in before for c in p.candidates if c.agent == 1
    )
    region = candidate.region.reshape(-1, 2)
    s_region, _d = geometry.polyline_arclengths(turn.route, region)
    s_max = float(np.max(s_region[np.isfinite(s_region)]))
    # Put the stop line at/after every point of the region: it is now wholly
    # before the stop line and must be dropped on the right-hook path too.
    stop_at_region = geometry.polyline_sample_positions(turn.route, np.array([s_max]))
    shifted = replace(turn, stop_line_xy=stop_at_region[0])
    after = a3._roadway_places(ctx, 0, shifted, set(), a3.DEFAULT_CONFIG)
    assert all(c.agent != 1 for p in after for c in p.candidates)
