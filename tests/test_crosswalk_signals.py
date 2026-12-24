from __future__ import annotations

import numpy as np
import pytest

from womomine import synth
from womomine.context import ScenarioContext
from womomine.crosswalk_signals import WalkState, walk_series
from womomine.signals import SignalView
from womomine.types import AgentType, SignalState

N_STEPS = 91


def _states(value: int, **overrides: int) -> np.ndarray:
    arr = np.full(N_STEPS, int(value), dtype=np.int8)
    for key, val in overrides.items():
        arr[int(key.lstrip("t"))] = val
    return arr


def _build_scene(
    signals: dict[int, int | np.ndarray] | None = None,
    *,
    imputed: dict[int, int | np.ndarray] | None = None,
    crosswalks: bool = True,
) -> tuple[ScenarioContext, int]:
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(with_crosswalks=crosswalks),
        scenario_id="crosswalk-test",
    )
    b.add_agent([[0.0, 0.0], [1.0, 0.0]], 1.0)
    b.add_agent(
        [[0.0, 0.0], [0.0, 1.0]],
        0.0,
        agent_type=AgentType.PEDESTRIAN,
    )
    for lane_id, state in (signals or {}).items():
        arr = (
            np.full(N_STEPS, int(state), dtype=np.int8)
            if np.isscalar(state)
            else np.asarray(state, dtype=np.int8)
        )
        b.set_signal(int(lane_id), arr)
    scn = b.build()
    imp = None
    if imputed:
        imp = {
            scn.scenario_id: {
                int(lid): (
                    np.full(N_STEPS, int(state), dtype=np.int8)
                    if np.isscalar(state)
                    else np.asarray(state, dtype=np.int8)
                )
                for lid, state in imputed.items()
            }
        }
    view = SignalView(scn, imp)
    ctx = ScenarioContext(scn, signal_view=view, load_signals=False)
    return ctx, scn.current_time_index


def _unique(states: np.ndarray) -> set[int]:
    return {int(v) for v in states}


def test_straight_green_holds_crosswalk_100():
    # Lane 5 is the East-West straight connector: its movement crosses the
    # East-arm crosswalk 100 (via the outgoing lane).
    ctx, _ = _build_scene({5: SignalState.GO})
    states = walk_series(ctx, 100)
    assert states.shape == (N_STEPS,)
    assert _unique(states) == {int(WalkState.HELD)}


def test_straight_green_on_incoming_lane_holds_crosswalk_100():
    ctx, _ = _build_scene({1: SignalState.GO})
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.HELD)}


def test_along_traffic_green_frees_crosswalk_100():
    # Vehicle lanes 6/8 run North-South, parallel to crosswalk 100's long axis.
    ctx, _ = _build_scene({6: SignalState.GO})
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.FREE)}


def test_left_arrow_green_across_crosswalk_101_holds():
    # Left-turn connector 9 exits north across crosswalk 101.
    ctx, _ = _build_scene({9: SignalState.ARROW_GO})
    assert _unique(walk_series(ctx, 101)) == {int(WalkState.HELD)}


def test_round_green_turn_does_not_hold_crosswalk_101():
    ctx, _ = _build_scene({9: SignalState.GO})
    assert _unique(walk_series(ctx, 101)) == {int(WalkState.UNKNOWN)}
    # With along traffic green, the same round-green turn leaves it FREE.
    ctx2, _ = _build_scene({9: SignalState.GO, 5: SignalState.GO})
    assert _unique(walk_series(ctx2, 101)) == {int(WalkState.FREE)}


def test_right_round_green_turn_does_not_hold_crosswalk_103():
    # Right-turn connector 13 exits south across crosswalk 103.
    ctx, _ = _build_scene({13: SignalState.GO})
    assert int(WalkState.HELD) not in _unique(walk_series(ctx, 103))
    ctx2, _ = _build_scene({13: SignalState.GO, 5: SignalState.GO})
    assert _unique(walk_series(ctx2, 103)) == {int(WalkState.FREE)}


def test_both_crossing_and_along_red_holds():
    ctx, _ = _build_scene(
        {
            5: SignalState.STOP,
            7: SignalState.STOP,
            6: SignalState.STOP,
            8: SignalState.STOP,
        }
    )
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.HELD)}


def test_one_group_red_and_other_unknown_is_unknown():
    # Crossing lanes are red but along traffic has no signal at all.
    ctx, _ = _build_scene({5: SignalState.STOP, 7: SignalState.STOP})
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.UNKNOWN)}
    # Along lanes red but crossing lanes unknown.
    ctx2, _ = _build_scene({6: SignalState.STOP, 8: SignalState.STOP})
    assert _unique(walk_series(ctx2, 100)) == {int(WalkState.UNKNOWN)}


def test_crossing_red_and_along_green_frees():
    ctx, _ = _build_scene({5: SignalState.STOP, 7: SignalState.STOP, 6: SignalState.GO})
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.FREE)}


def test_no_signals_is_unknown():
    ctx, _ = _build_scene({})
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.UNKNOWN)}
    assert _unique(walk_series(ctx, 101)) == {int(WalkState.UNKNOWN)}


def test_missing_crosswalk_id_is_unknown():
    ctx, _ = _build_scene({5: SignalState.GO})
    assert _unique(walk_series(ctx, 999999)) == {int(WalkState.UNKNOWN)}


def test_mid_record_change_and_yellow_resolution():
    crossing = np.full(N_STEPS, int(SignalState.GO), dtype=np.int8)
    crossing[30:35] = int(SignalState.CAUTION)
    crossing[35:] = int(SignalState.STOP)
    along = np.full(N_STEPS, int(SignalState.STOP), dtype=np.int8)
    along[35:] = int(SignalState.GO)
    ctx, _ = _build_scene({5: crossing, 6: along})
    states = walk_series(ctx, 100)
    # Crossing green and yellow (inherits preceding green) hold.
    assert np.all(states[:35] == int(WalkState.HELD))
    # After the crossing turns red and along turns green, people are free.
    assert np.all(states[35:] == int(WalkState.FREE))

    # Before the change: crossing red + along red => HELD.
    along2 = np.full(N_STEPS, int(SignalState.STOP), dtype=np.int8)
    ctx2, _ = _build_scene({5: SignalState.STOP, 6: along2})
    assert _unique(walk_series(ctx2, 100)) == {int(WalkState.HELD)}


def test_imputed_color_used_but_imputed_arrow_is_not_protected():
    # Imputed green on a straight crossing lane identifies the colour.
    ctx, _ = _build_scene({}, imputed={5: SignalState.GO})
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.HELD)}

    # Imputed green on a turning lane cannot distinguish arrow from round.
    ctx2, _ = _build_scene({}, imputed={9: SignalState.ARROW_GO})
    assert _unique(walk_series(ctx2, 101)) == {int(WalkState.UNKNOWN)}

    # Recorded round green wins over an imputed arrow.
    ctx3, _ = _build_scene({9: SignalState.GO}, imputed={9: SignalState.ARROW_GO})
    assert _unique(walk_series(ctx3, 101)) == {int(WalkState.UNKNOWN)}


def test_recorded_arrow_green_wins_and_imputed_round_does_not_override():
    ctx, _ = _build_scene({9: SignalState.ARROW_GO}, imputed={9: SignalState.GO})
    assert _unique(walk_series(ctx, 101)) == {int(WalkState.HELD)}


def test_imputed_green_conflicting_with_red_crossing_lane_is_not_held():
    # Recorded red on one crossing lane contradicts an imputed green on
    # another lane of the same movement; do not hold pedestrians on that
    # unconfirmed imputed green.
    ctx, _ = _build_scene({7: SignalState.STOP}, imputed={5: SignalState.GO, 6: SignalState.STOP})
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.UNKNOWN)}

    # A recorded along green still frees: the conflict only discards the
    # unconfirmed imputed crossing green, not recorded evidence.
    ctx2, _ = _build_scene(
        {7: SignalState.STOP, 6: SignalState.GO},
        imputed={5: SignalState.GO},
    )
    assert _unique(walk_series(ctx2, 100)) == {int(WalkState.FREE)}

    # Imputed along green alone cannot free when the crossing movement had
    # an ignored imputed-green conflict.
    ctx3, _ = _build_scene(
        {7: SignalState.STOP},
        imputed={5: SignalState.GO, 6: SignalState.GO},
    )
    assert _unique(walk_series(ctx3, 100)) == {int(WalkState.UNKNOWN)}


def test_imputed_red_in_both_groups_holds():
    # No recorded signals; imputed says both crossing and along are red.
    ctx, _ = _build_scene(
        {},
        imputed={
            5: SignalState.STOP,
            7: SignalState.STOP,
            6: SignalState.STOP,
            8: SignalState.STOP,
        },
    )
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.HELD)}


def test_non_intersection_crosswalk_without_signals_is_unknown():
    m = synth.build_cross_intersection_map(with_crosswalks=False)
    # Add a mid-block crosswalk across the East arm far from any connector.
    m.crosswalks[500] = np.array(
        [[20.0, -3.5], [22.0, -3.5], [22.0, 3.5], [20.0, 3.5]],
        dtype=np.float32,
    )
    b = synth.SceneBuilder(m, scenario_id="midblock")
    b.add_agent([[0.0, 0.0], [1.0, 0.0]], 1.0)
    b.add_agent([[0.0, 0.0], [0.0, 1.0]], 0.0, agent_type=AgentType.PEDESTRIAN)
    scn = b.build()
    ctx = ScenarioContext(scn, signal_view=SignalView(scn, None), load_signals=False)
    assert _unique(walk_series(ctx, 500)) == {int(WalkState.UNKNOWN)}


def test_diagonal_crosswalk_crossing_green_holds_and_missing_along_unknown():
    m = synth.build_cross_intersection_map(with_crosswalks=False)
    # A diagonal crosswalk through the intersection box.
    m.crosswalks[600] = np.array(
        [[-4.0, -4.0], [-2.5, -4.0], [4.0, 2.5], [2.5, 4.0]],
        dtype=np.float32,
    )
    b = synth.SceneBuilder(m, scenario_id="diagonal")
    b.add_agent([[0.0, 0.0], [1.0, 0.0]], 1.0)
    b.add_agent([[0.0, 0.0], [0.0, 1.0]], 0.0, agent_type=AgentType.PEDESTRIAN)
    b.set_signal(5, np.full(N_STEPS, int(SignalState.GO), dtype=np.int8))
    scn = b.build()
    ctx = ScenarioContext(scn, signal_view=SignalView(scn, None), load_signals=False)
    states = walk_series(ctx, 600)
    # The E-W straight connector crosses the diagonal crosswalk; no signal
    # runs parallel to the diagonal, so red cannot be inferred as FREE.
    assert _unique(states) == {int(WalkState.HELD)}

    b2 = synth.SceneBuilder(m, scenario_id="diagonal-red")
    b2.add_agent([[0.0, 0.0], [1.0, 0.0]], 1.0)
    b2.add_agent([[0.0, 0.0], [0.0, 1.0]], 0.0, agent_type=AgentType.PEDESTRIAN)
    b2.set_signal(5, np.full(N_STEPS, int(SignalState.STOP), dtype=np.int8))
    scn2 = b2.build()
    ctx2 = ScenarioContext(scn2, signal_view=SignalView(scn2, None), load_signals=False)
    assert _unique(walk_series(ctx2, 600)) == {int(WalkState.UNKNOWN)}


@pytest.mark.parametrize("bad_state", [SignalState.FLASHING_STOP, SignalState.FLASHING_CAUTION])
def test_flashing_signal_is_unknown(bad_state):
    ctx, _ = _build_scene(
        {
            5: bad_state,
            7: SignalState.STOP,
            6: SignalState.STOP,
            8: SignalState.STOP,
        }
    )
    assert _unique(walk_series(ctx, 100)) == {int(WalkState.UNKNOWN)}
