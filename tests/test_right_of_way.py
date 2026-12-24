"""Signal-control inputs for a turning vehicle (spec 3.6) on synthetic scenes."""

from __future__ import annotations

import numpy as np
import pytest

from womomine import synth
from womomine.context import ScenarioContext
from womomine.maneuvers.turns import find_turns
from womomine.right_of_way import turn_signal_control
from womomine.signals import (
    ImputedScenario,
    ImputedSignals,
    SignalControl,
    SignalSource,
    SignalState,
    classify_signal_control,
)


def _imputed(scenario_id: str, lanes: dict[int, int | np.ndarray]) -> ImputedSignals:
    arrays = {}
    for lid, value in lanes.items():
        if isinstance(value, np.ndarray):
            arrays[int(lid)] = value.astype(np.int8)
        else:
            arrays[int(lid)] = np.full(91, int(value), dtype=np.int8)
    return ImputedSignals(
        split="synthetic",
        shard=0,
        scenarios={scenario_id: ImputedScenario(scenario_id=scenario_id, lanes=arrays)},
    )


def _left_scene(
    scenario_id: str,
    *,
    signal_lanes: dict[int, int | np.ndarray] | None = None,
    with_oncoming: bool = False,
    stop_at_line: bool = False,
):
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id=scenario_id)
    plan = synth.stop_and_wait(6.0, 2.0) if stop_at_line else synth.constant_speed(7.0)
    s0 = 16.0 if stop_at_line else 14.0
    b.add_agent(synth.route(0, "left"), plan, s0)
    if with_oncoming:
        b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0)
    for lid, spec in (signal_lanes or {}).items():
        arr = (
            np.full(91, int(spec), dtype=np.int8)
            if not isinstance(spec, np.ndarray)
            else spec.astype(np.int8)
        )
        b.set_signal(int(lid), arr)
    return b.build()


def test_signal_is_decision_at_stop_line_crossing_not_overwritten_later():
    scn = _left_scene("decision_base", signal_lanes={1: int(SignalState.GO)})
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    assert turn.t_enter is not None
    cross = int(turn.t_enter)

    # Red that starts after the front has crossed does not overwrite the
    # green in force when it crossed.
    green_then_red = np.full(91, int(SignalState.GO), dtype=np.int8)
    green_then_red[cross + 1 :] = int(SignalState.STOP)
    scn_later = _left_scene("decision_later", signal_lanes={1: green_then_red})
    ctx_later = ScenarioContext(scn_later, load_signals=False)
    turn_later = find_turns(ctx_later, 0)[0]
    assert turn_later.t_enter == cross
    later = turn_signal_control(ctx_later, turn_later, t_start=0)
    assert later.control is SignalControl.PERMISSIVE
    assert later.source is SignalSource.RECORDED

    # The state at the crossing step itself is decisive.
    red_at_cross = np.full(91, int(SignalState.GO), dtype=np.int8)
    red_at_cross[cross:] = int(SignalState.STOP)
    scn_red = _left_scene("decision_red", signal_lanes={1: red_at_cross})
    ctx_red = ScenarioContext(scn_red, load_signals=False)
    turn_red = find_turns(ctx_red, 0)[0]
    assert turn_red.t_enter == cross
    red = turn_signal_control(ctx_red, turn_red, t_start=0)
    assert red.control is SignalControl.RED
    assert red.state is SignalState.STOP

    # Red that ended before crossing also does not count; the state at the
    # crossing step is green.
    red_then_green = np.full(91, int(SignalState.STOP), dtype=np.int8)
    red_then_green[cross:] = int(SignalState.GO)
    scn_early_red = _left_scene("decision_early_red", signal_lanes={1: red_then_green})
    ctx_early_red = ScenarioContext(scn_early_red, load_signals=False)
    turn_early_red = find_turns(ctx_early_red, 0)[0]
    assert turn_early_red.t_enter == cross
    early_red = turn_signal_control(ctx_early_red, turn_early_red, t_start=0)
    assert early_red.control is SignalControl.PERMISSIVE


def test_signal_uses_first_step_when_stop_line_is_at_route_start():
    def build(states):
        b = synth.SceneBuilder(
            synth.build_cross_intersection_map(with_stop_signs=False),
            scenario_id="already_crossed",
        )
        # Start with the body front already at the stop line (route start).
        b.add_agent(synth.route(0, "left"), synth.constant_speed(7.0), 25.0)
        b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0)
        b.set_signal(1, states)
        return b.build()

    green_then_red = np.full(91, int(SignalState.GO), dtype=np.int8)
    green_then_red[5:] = int(SignalState.STOP)
    ctx = ScenarioContext(build(green_then_red), load_signals=False)
    turn = find_turns(ctx, 0)[0]
    assert turn.t_enter is None and turn.t_first == 0
    assert turn.stop_line_xy is not None
    from womomine import geometry

    assert geometry.polyline_project(turn.route, turn.stop_line_xy)[0] <= 1e-6
    res = turn_signal_control(ctx, turn, t_start=0)
    assert res.control is SignalControl.PERMISSIVE

    # A red already in force at the first observed step is the crossing color.
    red_at_first = np.full(91, int(SignalState.STOP), dtype=np.int8)
    red_at_first[5:] = int(SignalState.GO)
    ctx_red = ScenarioContext(build(red_at_first), load_signals=False)
    turn_red = find_turns(ctx_red, 0)[0]
    res_red = turn_signal_control(ctx_red, turn_red, t_start=0)
    assert res_red.control is SignalControl.RED


def test_waiting_without_crossing_uses_signal_during_wait():
    # Not crossing the stop line at all: the latest known state while waiting
    # decides, so a change from green to red during the wait yields red.
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id="wait_signal",
    )
    # Stop 5 m before the line (s=25) and never move again.
    plan = synth.stop_and_wait(6.0, 2.0)
    b.add_agent(synth.route(0, "left"), plan, 11.0)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0)
    states = np.full(91, int(SignalState.GO), dtype=np.int8)
    states[30:] = int(SignalState.STOP)
    b.set_signal(1, states)
    ctx = ScenarioContext(b.build(), load_signals=False)
    left_turns = [t for t in find_turns(ctx, 0) if t.direction.value == "left"]
    assert len(left_turns) == 1
    turn = left_turns[0]
    assert turn.t_enter is None
    res = turn_signal_control(ctx, turn, t_start=0)
    assert res.control is SignalControl.RED


def test_recorded_signal_beats_imputed_for_subject_lane():
    scn = _left_scene("recorded_wins", signal_lanes={1: int(SignalState.STOP)})
    imputed = _imputed("recorded_wins", {1: int(SignalState.GO)})
    ctx = ScenarioContext(scn, load_signals=False, imputed_signals=imputed)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0)
    assert res.control is SignalControl.RED
    assert res.source is SignalSource.RECORDED


def test_opposing_through_recorded_red_makes_left_turn_protected():
    scn = _left_scene(
        "opp_red",
        signal_lanes={3: int(SignalState.STOP)},
        with_oncoming=True,
    )
    imputed = _imputed("opp_red", {1: int(SignalState.GO)})
    ctx = ScenarioContext(scn, load_signals=False, imputed_signals=imputed)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0)
    assert res.control is SignalControl.PROTECTED
    assert res.source is SignalSource.IMPUTED
    assert res.state is SignalState.GO


def test_opposing_through_recorded_green_keeps_imputed_green_permissive():
    scn = _left_scene(
        "opp_green",
        signal_lanes={3: int(SignalState.GO)},
        with_oncoming=True,
    )
    imputed = _imputed("opp_green", {1: int(SignalState.GO)})
    ctx = ScenarioContext(scn, load_signals=False, imputed_signals=imputed)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0)
    assert res.control is SignalControl.PERMISSIVE
    assert res.source is SignalSource.IMPUTED


def test_opposing_through_state_is_read_at_stop_line_crossing():
    base = _left_scene(
        "opp_time_base",
        signal_lanes={1: int(SignalState.GO), 3: int(SignalState.GO)},
        with_oncoming=True,
    )
    ctx_base = ScenarioContext(base, load_signals=False)
    turn_base = find_turns(ctx_base, 0)[0]
    assert turn_base.t_enter is not None
    cross = int(turn_base.t_enter)
    imputed = _imputed("opp_time", {1: int(SignalState.GO)})

    # Opposing recorded red in force at the crossing step -> protected.
    red_at_cross = np.full(91, int(SignalState.GO), dtype=np.int8)
    red_at_cross[cross:] = int(SignalState.STOP)
    scn_red = _left_scene(
        "opp_time",
        signal_lanes={3: red_at_cross},
        with_oncoming=True,
    )
    ctx_red = ScenarioContext(scn_red, load_signals=False, imputed_signals=imputed)
    res_red = turn_signal_control(ctx_red, find_turns(ctx_red, 0)[0], t_start=0)
    assert res_red.control is SignalControl.PROTECTED

    # Opposing recorded green at the crossing step but red later -> permissive;
    # the later red does not overwrite the state at the crossing.
    green_at_cross = np.full(91, int(SignalState.STOP), dtype=np.int8)
    green_at_cross[cross:] = int(SignalState.GO)
    scn_green = _left_scene(
        "opp_time_green",
        signal_lanes={3: green_at_cross},
        with_oncoming=True,
    )
    ctx_green = ScenarioContext(scn_green, load_signals=False, imputed_signals=imputed)
    res_green = turn_signal_control(ctx_green, find_turns(ctx_green, 0)[0], t_start=0)
    assert res_green.control is SignalControl.PERMISSIVE


def test_recorded_green_subject_with_recorded_red_opposing_is_protected():
    scn = _left_scene(
        "rec_go_opp_red",
        signal_lanes={1: int(SignalState.GO), 3: int(SignalState.STOP)},
    )
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0)
    assert res.control is SignalControl.PROTECTED


def test_waiting_at_stop_line_without_signal_is_ambiguous():
    scn = synth.waits_until_end()
    ctx = ScenarioContext(scn, load_signals=False)
    left_turns = [t for t in find_turns(ctx, 0) if t.direction.value == "left"]
    assert len(left_turns) == 1
    res = turn_signal_control(ctx, left_turns[0], t_start=0)
    assert res.control is SignalControl.AMBIGUOUS
    assert res.source is SignalSource.INFERRED


def test_waiting_beyond_stop_line_without_signal_is_permissive():
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="beyond")
    # Stops 4 m into the connector after crossing the stop line.
    b.add_agent(synth.route(0, "left"), synth.stop_and_wait(6.0, 2.0), 20.0)
    scn = b.build()
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0)
    assert res.control is SignalControl.PERMISSIVE
    assert res.source is SignalSource.INFERRED


def test_accepted_oncoming_gap_without_signal_is_permissive():
    scn = _left_scene("gap", with_oncoming=True)
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0)
    assert res.control is SignalControl.PERMISSIVE
    assert res.source is SignalSource.INFERRED


def test_unknown_signal_without_wait_or_traffic_is_uncontrolled():
    scn = _left_scene("uncontrolled")
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0)
    assert res.control is SignalControl.UNCONTROLLED
    assert res.source is SignalSource.INFERRED


@pytest.mark.parametrize(
    ("recorded", "expected"), [(True, SignalControl.PROTECTED), (False, SignalControl.PERMISSIVE)]
)
def test_only_a_recorded_opposing_red_overrides_a_recorded_round_green(recorded, expected):
    result = classify_signal_control(
        [int(SignalState.GO)] * 91,
        t_decision=20,
        is_left_turn=True,
        opposing_through_go=False,
        opposing_recorded=recorded,
    )
    assert result.control is expected


def test_left_turn_against_recorded_opposing_red_without_own_signal_is_protected():
    result = classify_signal_control(
        None, is_left_turn=True, opposing_through_go=False, opposing_recorded=True
    )
    assert result.control is SignalControl.PROTECTED
    assert result.source is SignalSource.INFERRED
