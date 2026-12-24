from __future__ import annotations

import numpy as np
import pytest

from womomine import synth
from womomine.context import ScenarioContext
from womomine.detectors import a2
from womomine.events import EventType, Evidence, IntentSource, Outcome
from womomine.maneuvers.turns import TurnDirection, find_turns
from womomine.signals import SignalControl
from womomine.types import SignalState


def _ctx(scn):
    return ScenarioContext(scn, load_signals=False)


def _no_stop_cross():
    return synth.build_cross_intersection_map(with_stop_signs=False)


def _states(value: int) -> np.ndarray:
    return np.full(91, int(value), dtype=np.int8)


def _dedicated_right_map():
    m = _no_stop_cross()
    m.lanes[1].exit_lanes = [13]
    return m


def _separate_exit_map():
    """Cross map with a second southbound exit lane at x=+1.75.

    The oncoming left-turn connector (lane 11) is redirected to the second
    exit lane, so a right turn into lane 20 and this left turn into lane 21
    stay 3.5 m apart and their body-width sweeps do not overlap.
    """
    m = _no_stop_cross()
    start = np.array([5.0, 1.75], dtype=np.float64)
    radius = 3.25
    center = np.array([5.0, -1.5], dtype=np.float64)
    angles = np.linspace(np.pi / 2.0, np.pi, 24)
    arc = center + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    arc[0] = start
    arc[-1] = np.array([1.75, -1.5])
    connector = np.vstack([arc, np.array([[1.75, -1.5], [1.75, -5.0]])])
    m.lanes[11].centerline = connector.astype(np.float32)
    m.lanes[11].exit_lanes = [21]
    m.lanes[20].entry_lanes = [v for v in m.lanes[20].entry_lanes if v != 11]
    m.lanes[21] = synth._make_lane(
        21,
        np.array([[1.75, -5.0], [1.75, -30.0]]),
        entry_lanes=[11],
    )
    left_route = synth._dedupe_points(
        np.vstack(
            [
                m.lanes[3].centerline.astype(np.float64),
                connector,
                m.lanes[21].centerline.astype(np.float64),
            ]
        )
    )
    return m, left_route


def _shift_after_right_route():
    """Right turn into lane 20, then shift to lane 21 right after the turn."""
    right = synth.route(0, "right")
    before = [p for p in right if p[1] > -5.0001]
    ys = np.linspace(-5.0, -15.0, 21)
    xs = -1.75 + 3.5 * synth._smoothstep((ys + 5.0) / -10.0)
    shift = np.stack([xs, ys], axis=1)
    shift[0] = np.array([-1.75, -5.0])
    shift[-1] = np.array([1.75, -15.0])
    tail = np.array([[1.75, -15.0], [1.75, -30.0]])
    return synth._dedupe_points(np.vstack([np.asarray(before), shift, tail]))


def _slip_lane_map():
    """Approach lane splitting before the stop line into a right slip lane."""
    m = _no_stop_cross()
    m.lanes[1].centerline = np.array(
        [[-30.0, -1.75], [-12.0, -1.75]], dtype=np.float32
    )
    m.lanes[61] = synth._make_lane(
        61,
        np.array([[-12.0, -1.75], [-5.0, -1.75]]),
        entry_lanes=[1],
        exit_lanes=[5, 9, 13],
    )
    start = np.array([-12.0, -1.75], dtype=np.float64)
    radius = 10.25
    center = np.array([-12.0, -12.0], dtype=np.float64)
    angles = np.linspace(np.pi / 2.0, 0.0, 40)
    arc = center + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    arc[0] = start
    arc[-1] = center + radius * np.array([1.0, 0.0])
    m.lanes[60] = synth._make_lane(60, arc, entry_lanes=[1], exit_lanes=[20])
    m.lanes[1].exit_lanes = [60, 61]
    route = synth._dedupe_points(
        np.vstack(
            [
                m.lanes[1].centerline.astype(np.float64),
                arc,
                np.array([[-1.75, -12.0], [-1.75, -30.0]]),
            ]
        )
    )
    return m, route


def _right_scene(
    *,
    map_data=None,
    opponent_route=None,
    opponent_plan=None,
    opponent_s0: float = 0.0,
    opponent_valid=None,
    subject_route=None,
    subject_plan=None,
    subject_s0: float = 16.0,
    signal_lane: int | None = None,
    signal_state: int | None = None,
    scenario_id: str = "a2_synthetic",
):
    if map_data is None:
        map_data = _no_stop_cross()
    if opponent_route is None:
        opponent_route = synth.route(3, "straight")
    if opponent_plan is None:
        opponent_plan = synth.constant_speed(8.0)
    if subject_route is None:
        subject_route = synth.route(0, "right")
    if subject_plan is None:
        subject_plan = synth.stop_then_go(6.0, 2.0, 0.5, 2.0, 6.0)
    b = synth.SceneBuilder(map_data, scenario_id=scenario_id)
    b.add_agent(subject_route, subject_plan, subject_s0, track_id=100)
    b.add_agent(
        opponent_route,
        opponent_plan,
        opponent_s0,
        track_id=200,
        valid=opponent_valid,
    )
    if signal_lane is not None and signal_state is not None:
        b.set_signal(int(signal_lane), _states(signal_state))
    return b.build(sdc_index=0, ttp_indices=[0])


def test_red_light_right_turn_enters_before_left_straight():
    scn = _right_scene(
        opponent_route=synth.route(3, "straight"),
        opponent_s0=-20.0,
        subject_plan=synth.stop_then_go(6.0, 2.0, 0.5, 2.0, 6.0),
        signal_lane=1,
        signal_state=SignalState.STOP,
        scenario_id="a2_red_left_straight",
    )
    ctx = _ctx(scn)
    events = a2.detect(ctx)
    assert len(events) == 1
    ev = events[0]
    assert ev.type is EventType.A2
    assert ev.signal_control is SignalControl.RED
    assert ev.outcome is Outcome.WENT_FIRST
    assert [o.id for o in ev.opponents] == [200]
    assert ev.opponents[0].passed_before_subject is False
    assert Evidence.SHORT_PET in ev.opponents[0].evidence
    assert ev.t_conflict is not None and ev.t_start is not None
    assert a2.near_misses(ctx) == []


def test_left_straight_passing_first_gives_yielded():
    scn = _right_scene(
        opponent_route=synth.route(3, "straight"),
        opponent_s0=0.0,
        subject_plan=synth.stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0),
        scenario_id="a2_yield_left_straight",
    )
    ctx = _ctx(scn)
    events = a2.detect(ctx)
    assert len(events) == 1
    ev = events[0]
    assert ev.type is EventType.A2
    assert ev.signal_control is SignalControl.UNCONTROLLED
    assert ev.outcome is Outcome.YIELDED
    assert [o.id for o in ev.opponents] == [200]
    assert ev.opponents[0].passed_before_subject is True
    assert Evidence.SUBJECT_STOPPED in ev.opponents[0].evidence


def test_oncoming_left_turn_into_same_lane_is_opponent():
    scn = _right_scene(
        opponent_route=synth.route(2, "left"),
        opponent_plan=synth.constant_speed(6.0),
        opponent_s0=0.0,
        subject_plan=synth.stop_then_go(6.0, 2.0, 1.5, 2.0, 6.0),
        scenario_id="a2_oncoming_left",
    )
    ctx = _ctx(scn)
    events = a2.detect(ctx)
    assert len(events) == 1
    ev = events[0]
    assert ev.type is EventType.A2
    assert [o.id for o in ev.opponents] == [200]
    assert a2.near_misses(ctx) == []


def test_other_exit_lane_without_body_overlap_is_not_opponent():
    map_data, left_route = _separate_exit_map()
    scn = _right_scene(
        map_data=map_data,
        opponent_route=left_route,
        opponent_plan=synth.constant_speed(6.0),
        opponent_s0=0.0,
        subject_plan=synth.stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0),
        scenario_id="a2_separate_lanes",
    )
    ctx = _ctx(scn)
    assert a2.detect(ctx) == []
    assert a2.near_misses(ctx) == []


def test_shift_to_adjacent_lane_after_turn_keeps_overlapping_opponent():
    map_data, left_route = _separate_exit_map()
    scn = _right_scene(
        map_data=map_data,
        subject_route=_shift_after_right_route(),
        opponent_route=left_route,
        opponent_plan=synth.constant_speed(6.0),
        opponent_s0=0.0,
        subject_plan=synth.stop_then_go(6.0, 2.0, 1.5, 2.0, 6.0),
        scenario_id="a2_lane_shift_after_turn",
    )
    ctx = _ctx(scn)
    events = a2.detect(ctx)
    assert len(events) == 1
    assert [o.id for o in events[0].opponents] == [200]


def test_slip_lane_right_turn_keeps_merge_opponent():
    map_data, slip_route = _slip_lane_map()
    scn = _right_scene(
        map_data=map_data,
        subject_route=slip_route,
        subject_plan=synth.stop_then_go(8.0, 2.0, 0.5, 2.0, 6.0),
        subject_s0=0.0,
        opponent_route=synth.route(3, "straight"),
        opponent_plan=synth.constant_speed(8.0),
        opponent_s0=-10.0,
        scenario_id="a2_slip_lane",
    )
    ctx = _ctx(scn)
    turns = [
        t
        for t in find_turns(ctx, 0)
        if t.direction is TurnDirection.RIGHT and not t.doubts
    ]
    assert len(turns) == 1
    events = a2.detect(ctx)
    assert len(events) == 1
    assert [o.id for o in events[0].opponents] == [200]


def test_permissive_and_protected_right_turns_are_signal_near_misses():
    for state, condition in (
        (SignalState.GO, "signal_permissive"),
        (SignalState.ARROW_GO, "signal_protected"),
    ):
        scn = _right_scene(
            opponent_route=synth.route(3, "straight"),
            opponent_s0=-20.0,
            signal_lane=1,
            signal_state=state,
            scenario_id=f"a2_signal_{condition}",
        )
        ctx = _ctx(scn)
        assert a2.detect(ctx) == []
        misses = a2.near_misses(ctx)
        assert any(condition in m.failed_conditions for m in misses)


@pytest.mark.parametrize("preceding_s0", [20.0, 25.0, 40.0])
def test_preceding_right_turner_and_cars_on_approach_or_exit_are_not_opponents(
    preceding_s0: float,
):
    scn = _right_scene(
        opponent_route=synth.route(0, "right"),
        opponent_plan=synth.constant_speed(6.0),
        opponent_s0=preceding_s0,
        scenario_id="a2_preceding_right",
    )
    ctx = _ctx(scn)
    assert a2.detect(ctx) == []
    assert a2.near_misses(ctx) == []


def test_dedicated_right_lane_waiting_until_end_is_unresolved():
    scn = _right_scene(
        map_data=_dedicated_right_map(),
        subject_plan=synth.stop_and_wait(6.0, 2.0),
        subject_s0=16.0,
        opponent_route=synth.route(3, "straight"),
        opponent_plan=synth.constant_speed(8.0),
        opponent_s0=0.0,
        scenario_id="a2_dedicated_wait",
    )
    ctx = _ctx(scn)
    events = a2.detect(ctx)
    assert len(events) == 1
    ev = events[0]
    assert ev.outcome is Outcome.UNRESOLVED
    assert ev.t_decision is None
    assert ev.t_conflict is None
    assert ev.intent_source is IntentSource.DEDICATED_LANE
    assert ev.signal_control is SignalControl.UNCONTROLLED
    assert [o.id for o in ev.opponents] == [200]
    assert ev.opponents[0].evidence


def test_shared_lane_waiting_right_is_intent_unknown_near_miss():
    scn = _right_scene(
        subject_plan=synth.stop_and_wait(6.0, 2.0),
        subject_s0=16.0,
        scenario_id="a2_shared_wait",
    )
    ctx = _ctx(scn)
    assert a2.detect(ctx) == []
    misses = a2.near_misses(ctx)
    assert len(misses) == 1
    assert misses[0].type is EventType.A2
    assert "intent_unknown" in misses[0].failed_conditions
    assert misses[0].opponent_id is None


def test_undecided_opponent_destination_keeps_possible_route_and_records_inference():
    valid = np.zeros(91, dtype=bool)
    valid[:41] = True  # observation ends before the junction: 3 route branches
    scn = _right_scene(
        opponent_route=synth.route(3, "straight"),
        opponent_plan=synth.constant_speed(5.0),
        opponent_s0=0.0,
        opponent_valid=valid,
        subject_plan=synth.stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0),
        scenario_id="a2_destination_unknown",
    )
    ctx = _ctx(scn)
    events = a2.detect(ctx)
    assert len(events) == 1
    assert [o.id for o in events[0].opponents] == [200]
    misses = a2.near_misses(ctx)
    inferred = [
        m for m in misses if m.failed_conditions == ["opponent_destination_inferred"]
    ]
    assert len(inferred) == 1
    assert inferred[0].opponent_id == 200
    assert inferred[0].values["routes_total"] == 3
    assert inferred[0].values["routes_through"] == 1


def test_detect_and_near_misses_are_cached_and_stable():
    scn = _right_scene()
    ctx = _ctx(scn)
    first = a2.detect(ctx)
    second = a2.detect(ctx)
    assert [e.event_id for e in first] == [e.event_id for e in second]
    assert a2.near_misses(ctx) == a2.near_misses(ctx)
    assert a2.CONFIG.same_approach_max_deg == 45.0
    assert a2.CONFIG.same_road_max_deg == 45.0
    assert a2.CONFIG.junction_near_m == 25.0
