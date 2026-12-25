from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import write_tfrecord
from womdmine import synth
from womdmine.io.cache import load_scenario, write_cache
from womdmine.paths import data_root
from womdmine.protos.waymo_open_dataset.protos import scenario_pb2
from womdmine.signals import (
    SIGNAL_CACHE_SUFFIX,
    SignalControl,
    SignalSource,
    SignalView,
    build_signal_caches,
    classify_signal_control,
    classify_signal_control_from_view,
    load_imputed_signals,
    signal_cache_path,
    signal_zip_path,
)
from womdmine.types import SignalState

N_STEPS = 91


def _make_scenario(scenario_id: str, *, split: str = "training", shard: int = 0, index: int = 0):
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id=scenario_id, split=split, shard=shard, index=index)
    b.add_agent([[-30, 0], [30, 0]], synth.constant_speed(5.0), 0.0)
    return b.build()


def _make_signal_proto(scenario_id: str, lanes: dict[int, np.ndarray]) -> bytes:
    proto = scenario_pb2.Scenario()
    proto.scenario_id = scenario_id
    lane_ids = sorted(lanes)
    for t in range(N_STEPS):
        dms = proto.dynamic_map_states.add()
        for lid in lane_ids:
            state = int(lanes[lid][t])
            if state < 0:
                continue
            ls = dms.lane_states.add()
            ls.lane = lid
            ls.state = state
    return proto.SerializeToString()


def _write_signal_zip_simple(
    path: Path, members: dict[str, list[tuple[str, dict[int, np.ndarray]]]]
) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for member, records in members.items():
            fd, tmp_name = tempfile.mkstemp(suffix=".tfrec")
            os.close(fd)
            tmp = Path(tmp_name)
            try:
                write_tfrecord(tmp, [_make_signal_proto(sid, lanes) for sid, lanes in records])
                data = tmp.read_bytes()
            finally:
                tmp.unlink(missing_ok=True)
            zf.writestr(member, data)


def _states(value: int, **overrides: int) -> np.ndarray:
    arr = np.full(N_STEPS, value, dtype=np.int8)
    for k, v in overrides.items():
        arr[int(k.lstrip("t"))] = v
    return arr


def test_build_signal_cache_from_shuffled_zip_and_skip(tmp_path):
    root = tmp_path
    cache_file = root / "cache" / "training" / "00000.wmc"
    write_cache([_make_scenario("s1", index=0), _make_scenario("s2", index=1)], cache_file)
    lane10_s1 = _states(SignalState.GO)
    lane20_s1 = _states(SignalState.STOP)
    lane10_s2 = _states(SignalState.ARROW_GO)
    _write_signal_zip_simple(
        signal_zip_path("training", root),
        {
            "training/training.tfrecord-00000-of-01000-new": [
                ("s2", {10: lane10_s2}),
                ("other", {10: _states(SignalState.STOP)}),
            ],
            "training/training.tfrecord-00001-of-01000-new": [
                ("s1", {10: lane10_s1, 20: lane20_s1}),
            ],
            "__MACOSX/training/._training.tfrecord-00000-of-01000-new": [
                ("s1", {10: _states(SignalState.STOP)}),
            ],
        },
    )
    results = build_signal_caches("training", [0], root)
    assert len(results) == 1
    res = results[0]
    assert res.status == "built" and res.scenes == 2 and res.requested == 2 and res.missing == 0
    cache_path_ = signal_cache_path("training", 0, root)
    assert cache_path_.exists() and cache_path_.name == f"00000{SIGNAL_CACHE_SUFFIX}"
    assert res.size_bytes == cache_path_.stat().st_size
    imputed = load_imputed_signals("training", 0, root)
    assert imputed is not None and len(imputed) == 2
    assert "s1" in imputed and "s2" in imputed and "other" not in imputed
    assert imputed.get_scenario("s1").lanes[10].tolist() == lane10_s1.tolist()
    assert imputed.get_scenario("s1").lanes[20].tolist() == lane20_s1.tolist()
    assert imputed.get_scenario("s2").lanes[10].tolist() == lane10_s2.tolist()
    # Second call skips existing healthy cache.
    again = build_signal_caches("training", [0], root)
    assert again[0].status == "skipped" and again[0].scenes == 2
    # Missing zip returns None when not building; validation_interactive always None.
    assert load_imputed_signals("validation_interactive", 0, root) is None
    assert load_imputed_signals("validation", 0, root) is None


def test_signal_view_prefers_recorded_and_handles_missing(tmp_path):
    raw = _make_scenario("s1")
    raw.signals = type(raw.signals)(
        lane_ids=np.array([10], dtype=np.int64),
        state=np.array(
            [[6, 0, -1, 4] + [6] * (N_STEPS - 4)], dtype=np.int8
        ),
        stop_point=np.array([[0.0, 0.0]], dtype=np.float32),
    )
    imported = {
        "s1": type("ImpScn", (), {"lanes": {10: _states(SignalState.STOP), 20: _states(SignalState.GO)}})(),
        "other": type("ImpScn", (), {"lanes": {10: _states(SignalState.STOP)}})(),
    }

    class FakeImputed:
        def __init__(self, scenarios):
            self.scenarios = scenarios

        def get_scenario(self, sid):
            return self.scenarios.get(sid)

    view = SignalView(raw, FakeImputed(imported))
    assert view.get(10, 0) == (SignalState.GO, SignalSource.RECORDED)
    assert view.get(10, 1) == (SignalState.STOP, SignalSource.IMPUTED)  # recorded UNKNOWN
    assert view.get(10, 2) == (SignalState.STOP, SignalSource.IMPUTED)  # no record (-1)
    assert view.get(10, 3) == (SignalState.STOP, SignalSource.RECORDED)
    assert view.get(20, 0) == (SignalState.GO, SignalSource.IMPUTED)
    assert view.get(30, 0) == (SignalState.UNKNOWN, None)
    assert view.state(10, 0) == SignalState.GO
    assert view.source(10, 1) == SignalSource.IMPUTED
    series, sources = view.series(10, 0, 3)
    assert series.tolist() == [6, 4, 4, 4]
    assert sources == [SignalSource.RECORDED, SignalSource.IMPUTED, SignalSource.IMPUTED, SignalSource.RECORDED]
    assert view.has_recorded_lane(10) and not view.has_recorded_lane(20)
    assert view.has_imputed_lane(20) and view.has_lane(20)
    assert view.has_other_lane_records(10) is True  # imputed lane 20 has a state
    assert view.has_other_lane_records(20) is True  # lane 10 has states
    with pytest.raises(ValueError):
        view.get(10, N_STEPS)
    with pytest.raises(ValueError):
        view.get(10, -1)

    # Missing scenario or validation_interactive -> recorded only.
    missing = SignalView(_make_scenario("not-in-imputed"), FakeImputed(imported))
    assert missing.get(10, 0) == (SignalState.UNKNOWN, None)
    raw_inter = _make_scenario("s1", split="validation_interactive")
    raw_inter.signals = raw.signals
    view_inter = SignalView(raw_inter, FakeImputed(imported))
    assert view_inter.get(10, 0) == (SignalState.GO, SignalSource.RECORDED)
    assert view_inter.get(10, 1) == (SignalState.UNKNOWN, None)
    assert view_inter.imputed_scenario is None


def test_classify_recorded_states_and_sources():
    go = _states(SignalState.GO)
    res = classify_signal_control(go, 0, 90)
    assert res.control == SignalControl.PERMISSIVE
    assert res.source == SignalSource.RECORDED
    assert res.state == SignalState.GO

    arrow = _states(SignalState.ARROW_GO)
    assert classify_signal_control(arrow, 0, 90).control == SignalControl.PROTECTED
    stop = _states(SignalState.STOP)
    assert classify_signal_control(stop, 0, 90).control == SignalControl.RED
    assert classify_signal_control(_states(SignalState.ARROW_STOP), 0, 90).control == SignalControl.RED
    assert classify_signal_control(_states(SignalState.FLASHING_CAUTION), 0, 90).control == SignalControl.AMBIGUOUS
    assert classify_signal_control(_states(SignalState.FLASHING_STOP), 0, 90).control == SignalControl.AMBIGUOUS
    srcs = [SignalSource.IMPUTED] * N_STEPS
    res = classify_signal_control(go, 0, 90, sources=srcs)
    assert res.source == SignalSource.IMPUTED and res.control == SignalControl.PERMISSIVE


def test_classify_yellow_and_transitions():
    # Yellow follows previous state (GO -> permissive, ARROW_GO -> protected).
    states = np.full(N_STEPS, SignalState.GO, dtype=np.int8)
    states[5:] = SignalState.CAUTION
    res = classify_signal_control(states, 5, 6)
    assert res.control == SignalControl.PERMISSIVE
    states2 = np.full(N_STEPS, SignalState.ARROW_GO, dtype=np.int8)
    states2[5:] = SignalState.ARROW_CAUTION
    assert classify_signal_control(states2, 5, 6).control == SignalControl.PROTECTED

    # GO -> CAUTION -> STOP: t_decision selects the state at that step.
    seq = np.full(N_STEPS, SignalState.GO, dtype=np.int8)
    seq[4:7] = SignalState.CAUTION
    seq[7:] = SignalState.STOP
    assert classify_signal_control(seq, 0, 10, t_decision=2).control == SignalControl.PERMISSIVE
    assert classify_signal_control(seq, 0, 10, t_decision=5).control == SignalControl.PERMISSIVE
    assert classify_signal_control(seq, 0, 10, t_decision=8).control == SignalControl.RED
    assert classify_signal_control(seq, 0, 10).control == SignalControl.RED  # latest known
    # Range ending before red still sees GO/CAUTION.
    assert classify_signal_control(seq, 0, 6).control == SignalControl.PERMISSIVE

    # Arrow green switching to round green becomes permissive at decision time.
    seq3 = np.full(N_STEPS, SignalState.ARROW_GO, dtype=np.int8)
    seq3[10:] = SignalState.GO
    assert classify_signal_control(seq3, 0, 20, t_decision=3).control == SignalControl.PROTECTED
    assert classify_signal_control(seq3, 0, 20, t_decision=15).control == SignalControl.PERMISSIVE
    assert classify_signal_control(seq3, 0, 20).control == SignalControl.PERMISSIVE

    # Yellow at the start uses the next known non-yellow state.
    seq4 = np.full(N_STEPS, SignalState.CAUTION, dtype=np.int8)
    seq4[3:] = SignalState.STOP
    assert classify_signal_control(seq4, 0, 2).control == SignalControl.RED
    # Yellow with no anchor is ambiguous.
    only_yellow = np.full(N_STEPS, SignalState.CAUTION, dtype=np.int8)
    res_y = classify_signal_control(only_yellow, 0, 10)
    assert res_y.control == SignalControl.AMBIGUOUS
    # Yellow inherits source of the previous state (imputed).
    srcs = [SignalSource.IMPUTED] * N_STEPS
    res_i = classify_signal_control(states, 5, 6, sources=srcs)
    assert res_i.source == SignalSource.IMPUTED and res_i.control == SignalControl.PERMISSIVE


def test_classify_inferred_rules():
    none = np.zeros(N_STEPS, dtype=np.int8)
    # Left turn waiting before the stop line is ambiguous even with a gap.
    res = classify_signal_control(
        none, 0, 90, is_left_turn=True, waited_before_stop_line=True, accepted_oncoming_gap=True
    )
    assert res.control == SignalControl.AMBIGUOUS and res.source == SignalSource.INFERRED
    res = classify_signal_control(none, 0, 90, is_left_turn=True, accepted_oncoming_gap=True)
    assert res.control == SignalControl.PERMISSIVE and res.source == SignalSource.INFERRED
    res = classify_signal_control(none, 0, 90, is_left_turn=True, waited_beyond_stop_line=True)
    assert res.control == SignalControl.PERMISSIVE and res.source == SignalSource.INFERRED
    res = classify_signal_control(none, 0, 90, is_left_turn=True)
    assert res.control == SignalControl.UNCONTROLLED and res.source == SignalSource.INFERRED
    res = classify_signal_control(none, 0, 90, is_left_turn=True, other_lane_has_signal=True)
    assert res.control == SignalControl.AMBIGUOUS and res.source == SignalSource.INFERRED
    # Non-left turn.
    res = classify_signal_control(none, 0, 90, waited_beyond_stop_line=True)
    assert res.control == SignalControl.PERMISSIVE and res.source == SignalSource.INFERRED
    res = classify_signal_control(none, 0, 90, waited_before_stop_line=True)
    assert res.control == SignalControl.UNCONTROLLED
    res = classify_signal_control(none, 0, 90, other_lane_has_signal=True)
    assert res.control == SignalControl.AMBIGUOUS
    # states=None follows the same inference.
    res = classify_signal_control(None, 0, 90, other_lane_has_signal=False)
    assert res.control == SignalControl.UNCONTROLLED and res.source == SignalSource.INFERRED
    # Invalid range.
    with pytest.raises(ValueError):
        classify_signal_control(none, 5, 3)


def test_classify_from_view_uses_recorded_imputed_and_other_lane(tmp_path):
    raw = _make_scenario("s1")
    raw.signals = type(raw.signals)(
        lane_ids=np.array([10, 20], dtype=np.int64),
        state=np.array(
            [
                [0] * N_STEPS,
                [int(SignalState.GO)] * N_STEPS,
            ],
            dtype=np.int8,
        ),
        stop_point=np.zeros((2, 2), dtype=np.float32),
    )
    imp = type("Imp", (), {"lanes": {10: _states(SignalState.STOP)}})()
    fake = type("Fake", (), {"get_scenario": lambda self, sid: imp if sid == "s1" else None})()
    view = SignalView(raw, fake)
    # Recorded lane 10 is UNKNOWN, imputed STOP wins for signal state.
    res = classify_signal_control_from_view(view, 10, 0, 90)
    assert res.control == SignalControl.RED and res.source == SignalSource.IMPUTED
    # No state on lane 30 (not in imputed); other lanes have signal -> ambiguous inferred.
    res2 = classify_signal_control_from_view(view, 30, 0, 10, other_lane_has_signal=False)
    assert res2.control == SignalControl.UNCONTROLLED
    res3 = classify_signal_control_from_view(view, 30, 0, 10)
    assert res3.control == SignalControl.AMBIGUOUS


@pytest.mark.data
def test_real_validation_00060_signal_reading():
    try:
        root = data_root()
    except ValueError:
        pytest.skip("WOMDMINE_DATA is not set")
    zip_path = signal_zip_path("validation", root)
    cache_wmc = root / "cache" / "validation" / "00060.wmc"
    if not zip_path.exists() or not cache_wmc.exists():
        pytest.skip("validation signal archive or cache not available")
    if not signal_cache_path("validation", 60, root).exists():
        build_signal_caches("validation", [60], root)
    imputed = load_imputed_signals("validation", 60, root)
    assert imputed is not None and len(imputed) > 0
    scn = load_scenario("validation", 60, 0, root=root)
    view = SignalView(scn, imputed)
    # Scenario 0's recorded lanes should be resolvable through the view.
    known = 0
    for lid in scn.signals.lane_ids[:5]:
        for t in range(N_STEPS):
            state, source = view.get(int(lid), t)
            if source is not None:
                known += 1
    assert known > 0


@pytest.mark.data
def test_real_training_00000_signal_cache_if_present():
    try:
        root = data_root()
    except ValueError:
        pytest.skip("WOMDMINE_DATA is not set")
    if not signal_cache_path("training", 0, root).exists():
        pytest.skip("training 00000 signal cache not built")
    imputed = load_imputed_signals("training", 0, root)
    assert imputed is not None and len(imputed) > 0
    scn = load_scenario("training", 0, 0, root=root)
    view = SignalView(scn, imputed)
    # Should not crash and should return a valid pair.
    state, source = view.get(next(iter(view.recorded_lanes), -1), 0)
    assert isinstance(state, SignalState)
    assert source in (SignalSource.RECORDED, SignalSource.IMPUTED, None)


def test_imputed_green_left_turn_needs_opposing_evidence():
    from womdmine.signals import classify_signal_control

    for green in (3, 6):  # ARROW_GO and GO are not distinguishable when imputed
        states = [green] * 91
        imputed = ["imputed"] * 91

        def control(states=states, imputed=imputed, **kwargs):
            return classify_signal_control(
                states, sources=imputed, is_left_turn=True, **kwargs
            ).control

        assert control() == "ambiguous"
        assert control(opposing_through_go=True) == "permissive"
        assert control(opposing_through_go=False) == "protected"
        assert control(waited_beyond_stop_line=True) == "permissive"
    recorded = classify_signal_control([3] * 91, is_left_turn=True, opposing_through_go=True)
    assert recorded.control == "protected"
