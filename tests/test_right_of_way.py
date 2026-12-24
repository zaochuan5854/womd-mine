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


def test_signal_is_decided_at_t_decision_not_overwritten_later():
    states = np.full(91, int(SignalState.GO), dtype=np.int8)
    states[40:] = int(SignalState.STOP)
    scn = _left_scene("decision", signal_lanes={1: states})
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    early = turn_signal_control(ctx, turn, t_start=0, t_decision=20)
    assert early.control is SignalControl.PERMISSIVE
    assert early.source is SignalSource.RECORDED
    late = turn_signal_control(ctx, turn, t_start=0, t_decision=50)
    assert late.control is SignalControl.RED
    assert late.state is SignalState.STOP


def test_recorded_signal_beats_imputed_for_subject_lane():
    scn = _left_scene("recorded_wins", signal_lanes={1: int(SignalState.STOP)})
    imputed = _imputed("recorded_wins", {1: int(SignalState.GO)})
    ctx = ScenarioContext(scn, load_signals=False, imputed_signals=imputed)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0, t_decision=20)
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
    res = turn_signal_control(ctx, turn, t_start=0, t_decision=20)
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
    res = turn_signal_control(ctx, turn, t_start=0, t_decision=20)
    assert res.control is SignalControl.PERMISSIVE
    assert res.source is SignalSource.IMPUTED


def test_recorded_green_subject_with_recorded_red_opposing_is_protected():
    scn = _left_scene(
        "rec_go_opp_red",
        signal_lanes={1: int(SignalState.GO), 3: int(SignalState.STOP)},
    )
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0, t_decision=20)
    assert res.control is SignalControl.PROTECTED


def test_waiting_at_stop_line_without_signal_is_ambiguous():
    scn = synth.waits_until_end()
    ctx = ScenarioContext(scn, load_signals=False)
    left_turns = [t for t in find_turns(ctx, 0) if t.direction.value == "left"]
    assert len(left_turns) == 1
    res = turn_signal_control(ctx, left_turns[0], t_start=0, t_decision=None)
    assert res.control is SignalControl.AMBIGUOUS
    assert res.source is SignalSource.INFERRED


def test_waiting_beyond_stop_line_without_signal_is_permissive():
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="beyond")
    # Stops 4 m into the connector after crossing the stop line.
    b.add_agent(synth.route(0, "left"), synth.stop_and_wait(6.0, 2.0), 20.0)
    scn = b.build()
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0, t_decision=None)
    assert res.control is SignalControl.PERMISSIVE
    assert res.source is SignalSource.INFERRED


def test_accepted_oncoming_gap_without_signal_is_permissive():
    scn = _left_scene("gap", with_oncoming=True)
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0, t_decision=20)
    assert res.control is SignalControl.PERMISSIVE
    assert res.source is SignalSource.INFERRED


def test_unknown_signal_without_wait_or_traffic_is_uncontrolled():
    scn = _left_scene("uncontrolled")
    ctx = ScenarioContext(scn, load_signals=False)
    turn = find_turns(ctx, 0)[0]
    res = turn_signal_control(ctx, turn, t_start=0, t_decision=20)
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
