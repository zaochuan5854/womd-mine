from __future__ import annotations

import numpy as np
import pytest

from womomine import synth
from womomine.context import ScenarioContext
from womomine.detectors import a1
from womomine.events import EventType, Evidence, IntentSource, Outcome
from womomine.signals import SignalControl
from womomine.types import AgentType, SignalState


def _ctx(scn):
    return ScenarioContext(scn, load_signals=False)


def _no_stop_cross():
    return synth.build_cross_intersection_map(with_stop_signs=False)


def _dedicated_left_map():
    m = _no_stop_cross()
    m.lanes[1].exit_lanes = [9]
    return m


def _left_scene(
    *,
    map_data=None,
    subject_plan=None,
    subject_s0: float = 16.0,
    opponent_route=None,
    opponent_plan=None,
    opponent_s0: float = 0.0,
    opponent_valid=None,
    scenario_id: str = "a1_synthetic",
    signal_states: dict[int, np.ndarray] | None = None,
):
    if map_data is None:
        map_data = _no_stop_cross()
    if subject_plan is None:
        subject_plan = synth.stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0)
    if opponent_route is None:
        opponent_route = synth.route(2, "straight")
    if opponent_plan is None:
        opponent_plan = synth.constant_speed(8.0)
    b = synth.SceneBuilder(map_data, scenario_id=scenario_id)
    b.add_agent(synth.route(0, "left"), subject_plan, subject_s0, track_id=100)
    b.add_agent(
        opponent_route,
        opponent_plan,
        opponent_s0,
        track_id=200,
        valid=opponent_valid,
    )
    for lane_id, states in (signal_states or {}).items():
        b.set_signal(int(lane_id), states)
    return b.build(sdc_index=0, ttp_indices=[0])


def _states(value: int) -> np.ndarray:
    return np.full(91, int(value), dtype=np.int8)


def test_yields_to_oncoming_straight():
    scn = _left_scene()
    ctx = _ctx(scn)
    events = a1.detect(ctx)
    assert len(events) == 1
    ev = events[0]
    assert ev.type is EventType.A1
    assert ev.outcome is Outcome.YIELDED
    assert ev.intent_source is IntentSource.OBSERVED
    assert ev.signal_control in {
        SignalControl.PERMISSIVE,
        SignalControl.UNCONTROLLED,
        SignalControl.AMBIGUOUS,
    }
    assert len(ev.opponents) == 1
    opp = ev.opponents[0]
    assert opp.id == 200
    assert opp.passed_before_subject is True
    assert Evidence.SUBJECT_STOPPED in opp.evidence
    assert ev.num_opponents == 1
    assert ev.t_conflict is not None and ev.t_start is not None
    assert ev.t_end >= ev.t_conflict
    assert ev.min_pet is not None and ev.min_pet < 3.0
    assert a1.near_misses(ctx) == []


def test_goes_first_before_oncoming_straight():
    scn = _left_scene(
        subject_plan=synth.constant_speed(7.0),
        subject_s0=14.0,
        opponent_plan=synth.constant_speed(7.0),
        opponent_s0=0.0,
    )
    events = a1.detect(_ctx(scn))
    assert len(events) == 1
    ev = events[0]
    assert ev.outcome is Outcome.WENT_FIRST
    assert ev.opponents[0].passed_before_subject is False
    assert ev.opponents[0].evidence == [Evidence.SHORT_PET]
    assert ev.min_pet is not None and ev.min_pet < 3.0
    assert ev.d1_tag is True


def test_waiting_until_end_in_dedicated_left_lane_is_unresolved():
    scn = _left_scene(
        map_data=_dedicated_left_map(),
        subject_plan=synth.stop_and_wait(6.0, 2.0),
        subject_s0=16.0,
        scenario_id="a1_dedicated_wait",
    )
    events = a1.detect(_ctx(scn))
    assert len(events) == 1
    ev = events[0]
    assert ev.outcome is Outcome.UNRESOLVED
    assert ev.t_decision is None
    assert ev.t_conflict is None
    assert ev.intent_source is IntentSource.DEDICATED_LANE
    assert ev.signal_control is SignalControl.AMBIGUOUS
    assert ev.opponents[0].passed_before_subject is True
    assert ev.opponents[0].evidence


def test_waiting_until_end_in_shared_lane_is_intent_unknown_near_miss():
    scn = _left_scene(
        subject_plan=synth.stop_and_wait(6.0, 2.0),
        subject_s0=16.0,
        scenario_id="a1_shared_wait",
    )
    ctx = _ctx(scn)
    assert a1.detect(ctx) == []
    misses = a1.near_misses(ctx)
    assert len(misses) == 1
    assert misses[0].type is EventType.A1
    assert "intent_unknown" in misses[0].failed_conditions
    assert misses[0].opponent_id is None


def _right_turn_map(*, separate_lane: bool):
    m = _no_stop_cross()
    if not separate_lane:
        return m, synth.route(2, "right")
    radius = 4.0  # a car cannot follow a much tighter lane, it would swing wide
    start = np.array([9.5, 1.75], dtype=np.float64)
    center = start + np.array([0.0, radius])
    angles = np.linspace(-np.pi / 2.0, -np.pi, 16)
    arc = center + np.array([np.cos(angles), np.sin(angles)]).T * radius
    lane60 = synth._make_lane(
        60,
        np.array([[5.5, 5.75], [5.5, 30.0]]),
        entry_lanes=[15],
    )
    m.lanes[60] = lane60
    m.lanes[3].centerline = np.array([[30.0, 1.75], start], dtype=np.float32)
    m.lanes[15].centerline = arc.astype(np.float32)
    m.lanes[15].exit_lanes = [60]
    path = np.vstack([m.lanes[3].centerline, arc, m.lanes[60].centerline])
    keep = [0]
    for i in range(1, len(path)):
        if float(np.linalg.norm(path[i] - path[keep[-1]])) > 1e-6:
            keep.append(i)
    return m, path[keep]


def test_opposing_right_turner_entering_same_lane_is_opponent():
    scn = _left_scene(
        opponent_route=synth.route(2, "right"),
        opponent_plan=synth.constant_speed(6.0),
        scenario_id="a1_opp_right_same_lane",
    )
    events = a1.detect(_ctx(scn))
    assert len(events) == 1
    ev = events[0]
    assert [o.id for o in ev.opponents] == [200]
    assert ev.outcome is Outcome.YIELDED


def test_opposing_right_turner_entering_another_lane_is_not_opponent():
    map_data, right_path = _right_turn_map(separate_lane=True)
    scn = _left_scene(
        map_data=map_data,
        opponent_route=right_path,
        opponent_plan=synth.constant_speed(6.0),
        scenario_id="a1_opp_right_other_lane",
    )
    ctx = _ctx(scn)
    assert a1.detect(ctx) == []
    assert a1.near_misses(ctx) == []


def test_opposing_left_turner_and_cross_traffic_are_not_opponents():
    for name, route, plan in [
        ("left", synth.route(2, "left"), synth.constant_speed(6.0)),
        ("cross", synth.route(1, "straight"), synth.constant_speed(7.0)),
    ]:
        scn = _left_scene(
            opponent_route=route,
            opponent_plan=plan,
            scenario_id=f"a1_excluded_{name}",
        )
        assert a1.detect(_ctx(scn)) == []


def test_pedestrian_bystander_explains_stop_meant_for_oncoming_car():
    def build(with_pedestrian: bool):
        m = _no_stop_cross()
        b = synth.SceneBuilder(m, scenario_id=f"a1_ped_{with_pedestrian}")
        b.add_agent(
            synth.route(0, "left"),
            synth.stop_then_go(6.0, 2.0, 2.5, 2.0, 6.0),
            16.0,
            track_id=100,
        )
        b.add_agent(
            synth.route(2, "straight"),
            synth.constant_speed(8.0),
            -60.0,
            track_id=200,
        )
        if with_pedestrian:
            b.add_agent(
                np.array([[-2.5, 6.5], [2.5, 6.5]]),
                synth.constant_speed(0.8),
                0.0,
                agent_type=AgentType.PEDESTRIAN,
                length=0.6,
                width=0.6,
                track_id=300,
            )
        return b.build(sdc_index=0, ttp_indices=[0])

    # Without the pedestrian the stop is evidence for the oncoming car.
    without = a1.detect(_ctx(build(False)))
    assert len(without) == 1 and Evidence.SUBJECT_STOPPED in without[0].opponents[0].evidence
    # With the crossing pedestrian the same stop is explained by the bystander.
    assert a1.detect(_ctx(build(True))) == []


def test_opposing_recorded_red_is_protected_and_not_an_event():
    scn = _left_scene(
        scenario_id="a1_opposing_red",
        signal_states={1: _states(SignalState.GO), 3: _states(SignalState.STOP)},
    )
    ctx = _ctx(scn)
    assert a1.detect(ctx) == []
    misses = a1.near_misses(ctx)
    assert any("signal_protected" in m.failed_conditions for m in misses)


def test_subject_red_signal_is_excluded_by_evidence_and_signal_layers():
    scn = _left_scene(
        scenario_id="a1_subject_red_wait",
        subject_plan=synth.stop_and_wait(6.0, 2.0),
        subject_s0=16.0,
        signal_states={1: _states(SignalState.STOP)},
    )
    ctx = _ctx(scn)
    assert a1.detect(ctx) == []
    assert [m for m in a1.near_misses(ctx) if "signal_red" in m.failed_conditions] == []

    # A subject that runs the red with short PET is stopped by the signal condition.
    running = _left_scene(
        scenario_id="a1_subject_runs_red",
        subject_plan=synth.constant_speed(7.0),
        subject_s0=14.0,
        opponent_plan=synth.constant_speed(7.0),
        opponent_s0=0.0,
        signal_states={1: _states(SignalState.STOP)},
    )
    ctx_run = _ctx(running)
    assert a1.detect(ctx_run) == []
    assert any("signal_red" in m.failed_conditions for m in a1.near_misses(ctx_run))


def test_protected_left_arrow_is_not_an_event():
    scn = _left_scene(
        scenario_id="a1_protected_arrow",
        signal_states={1: _states(SignalState.ARROW_GO)},
    )
    ctx = _ctx(scn)
    assert a1.detect(ctx) == []
    assert any("signal_protected" in m.failed_conditions for m in a1.near_misses(ctx))


def test_opponent_intent_unknown_when_only_some_routes_conflict():
    map_data, _ = _right_turn_map(separate_lane=True)
    valid = np.zeros(91, dtype=bool)
    valid[:41] = True  # observation ends before the intersection
    scn = _left_scene(
        map_data=map_data,
        opponent_plan=synth.constant_speed(5.0),
        opponent_s0=0.0,
        opponent_valid=valid,
        scenario_id="a1_intent_unknown",
    )
    ctx = _ctx(scn)
    assert a1.detect(ctx) == []
    misses = a1.near_misses(ctx)
    assert len(misses) == 1
    assert misses[0].failed_conditions == ["opponent_intent_unknown"]
    assert misses[0].opponent_id == 200
    assert misses[0].values["routes_total"] == 2
    assert misses[0].values["routes_through"] == 1


def test_evidence_near_miss_for_pet_just_above_threshold():
    scn = _left_scene(
        subject_plan=synth.constant_speed(7.0),
        subject_s0=14.0,
        opponent_plan=synth.constant_speed(7.0),
        opponent_s0=-18.0,
        scenario_id="a1_near_pet",
    )
    ctx = _ctx(scn)
    assert a1.detect(ctx) == []
    misses = a1.near_misses(ctx)
    assert len(misses) == 1
    assert misses[0].failed_conditions == ["short_pet_s"]
    assert misses[0].opponent_id == 200
    assert misses[0].values["pet"] == pytest.approx(3.1, abs=0.1)


def test_detect_and_near_misses_are_cached_and_stable():
    scn = _left_scene()
    ctx = _ctx(scn)
    first = a1.detect(ctx)
    second = a1.detect(ctx)
    assert [e.event_id for e in first] == [e.event_id for e in second]
    assert a1.near_misses(ctx) == a1.near_misses(ctx)
    assert a1.CONFIG.opposite_min_deg == 150.0
    assert a1.CONFIG.junction_near_m == 25.0
