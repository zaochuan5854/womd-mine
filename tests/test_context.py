from __future__ import annotations

import types

import numpy as np

from womomine import kinematics, synth
from womomine.context import ScenarioContext
from womomine.signals import SignalSource, SignalView
from womomine.types import Signals, SignalState


def _with_signals(scenario, lane_id=10):
    scenario.signals = Signals(
        lane_ids=np.array([lane_id], dtype=np.int64),
        state=np.full((1, 91), int(SignalState.GO), dtype=np.int8),
        stop_point=np.zeros((1, 2), dtype=np.float32),
    )
    return scenario


def test_context_lazy_caching_and_injection():
    scenario = synth.crossing_two_vehicles()
    calls = {"graph": 0, "match": 0, "conflict": 0}
    fake_graph = object()

    def graph_factory(map_data):
        calls["graph"] += 1
        assert map_data is scenario.map
        return fake_graph

    def match_fn(scn, idx):
        calls["match"] += 1
        assert scn is scenario
        return f"track-{idx}"

    def conflict_fn(scn, subject, **kwargs):
        calls["conflict"] += 1
        return [{"subject": subject, "kwargs": kwargs}]

    ctx = ScenarioContext(
        scenario,
        lane_graph_factory=graph_factory,
        match_lanes_fn=match_fn,
        find_conflicts_fn=conflict_fn,
        load_signals=False,
    )
    assert calls == {"graph": 0, "match": 0, "conflict": 0}
    # Interpolation is lazy and cached.
    first = ctx.interp
    assert first is ctx.interp and first is ctx.interpolated
    assert isinstance(first, kinematics.InterpolationResult)
    assert np.array_equal(first.valid, scenario.agents.valid)
    # Lane graph lazy and cached.
    assert ctx.lane_graph is fake_graph
    assert ctx.lane_graph is fake_graph
    assert calls["graph"] == 1
    # Lane assignment cached per agent.
    assert ctx.lane_track(0) == "track-0"
    assert ctx.lane_track(0) == "track-0"
    assert ctx.track(1) == "track-1"
    assert ctx.match_lanes(1) == "track-1"
    assert calls["match"] == 2
    assert ctx.lane_tracks == {0: "track-0", 1: "track-1"}
    assert calls["match"] == 2
    # Conflicts cached for default calls; explicit kwargs bypass the cache.
    c1 = ctx.conflicts(0)
    assert len(c1) == 1 and c1[0]["subject"] == 0
    kw = c1[0]["kwargs"]
    assert kw["lane_tracks"] == ctx.lane_track and kw["graph"] is fake_graph
    assert "paths" not in kw and "config" not in kw
    assert ctx.conflicts(0) is c1
    assert ctx.find_conflicts(0) is c1
    assert calls["conflict"] == 1
    paths = ["p"]
    config = {"k": 1}
    ctx.conflicts(0, paths=paths, config=config)
    assert calls["conflict"] == 2
    ctx.conflicts(0, config=config)
    ctx.conflicts(0, paths=paths)
    assert calls["conflict"] == 4
    # Subjects cached via types.subject_indices.
    assert ctx.subjects == [0, 1]
    assert ctx.subjects == [0, 1]


def test_context_property_setters_override_and_clear_tracks():
    scenario = synth.crossing_two_vehicles()
    ctx = ScenarioContext(
        scenario, match_lanes_fn=lambda scn, idx: f"a{idx}", load_signals=False
    )
    ctx.lane_track(0)
    new_graph = object()
    ctx.lane_graph = new_graph
    assert ctx.lane_graph is new_graph
    # Clearing tracks is safe; next call recomputes with same fake.
    assert ctx.lane_track(0) == "a0"


def test_context_default_modules_find_potential_conflict():
    ctx = ScenarioContext(synth.waits_until_end(), load_signals=False)
    assert ctx.lane_track(0).sequence
    conflicts = ctx.conflicts(0)
    assert [(c.opponent, str(c.kind), c.realized) for c in conflicts] == [(1, "CROSSING", False)]
    assert ctx.conflicts(0) is conflicts


def test_context_signal_view_injection_and_validation_interactive():
    scenario = _with_signals(synth.crossing_two_vehicles())
    imp = types.SimpleNamespace(
        get_scenario=lambda sid: types.SimpleNamespace(
            lanes={10: np.full(91, int(SignalState.STOP), dtype=np.int8)}
        )
    )
    ctx = ScenarioContext(scenario, imputed_signals=imp, load_signals=False)
    view = ctx.signal_view
    assert isinstance(view, SignalView)
    assert view is ctx.signal_view
    # Recorded GO wins over imputed STOP.
    assert view.get(10, 0) == (SignalState.GO, SignalSource.RECORDED)

    scenario_i = _with_signals(synth.crossing_two_vehicles())
    scenario_i.split = "validation_interactive"
    ctx_i = ScenarioContext(scenario_i, imputed_signals=imp, load_signals=False)
    assert ctx_i.signal_view.get(10, 0) == (SignalState.GO, SignalSource.RECORDED)

    # Setter replaces the view.
    new_view = SignalView(scenario, None)
    ctx.signal_view = new_view
    assert ctx.signal_view is new_view


def test_memo_key_content_config_readonly_and_invalidation():
    import dataclasses

    import pytest

    from womomine.maneuvers.turns import TurnConfig

    scenario = synth.crossing_two_vehicles()
    ctx = ScenarioContext(scenario, load_signals=False)
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"arr": np.array([1.0, 2.0]), "nested": [np.array([3.0])]}

    a = np.array([1.0, 2.0])
    b = np.array([1.0, 2.0])
    r1 = ctx.memo(("fact", a), compute)
    r2 = ctx.memo(("fact", b), compute)
    assert r1 is r2 and calls["n"] == 1
    assert not r1["arr"].flags.writeable
    assert not r1["nested"][0].flags.writeable
    with pytest.raises(ValueError):
        r1["arr"][0] = 9.0

    changed = np.array([1.0, 3.0])
    assert ctx.memo(("fact", changed), compute) is not r1
    assert calls["n"] == 2

    cfg1 = TurnConfig()
    cfg2 = dataclasses.replace(cfg1, min_turn_deg=50.0)
    ctx.memo(("fact", cfg1), lambda: "a")
    assert ctx.memo(("fact", cfg2), lambda: "b") == "b"

    # Setters that replace data used by facts clear memoised answers.
    count_before = calls["n"]
    ctx.interp = ctx.interp
    ctx.memo(("fact", a), compute)
    assert calls["n"] == count_before + 1
    count_before = calls["n"]
    ctx.lane_graph = object()
    ctx.memo(("fact", a), compute)
    assert calls["n"] == count_before + 1


def test_memo_array_key_never_aliases_changed_or_reused_arrays():
    import gc

    from womomine import context as context_module

    scenario = synth.crossing_two_vehicles()
    ctx = ScenarioContext(scenario, load_signals=False)
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return np.array([float(calls["n"])])

    a = np.array([1.0, 2.0])
    r1 = ctx.memo(("array_key", a), compute)
    assert ctx.memo(("array_key", a), compute) is r1
    assert calls["n"] == 1
    # Mutating the same array object must produce a different key.
    a[0] = 9.0
    r2 = ctx.memo(("array_key", a), compute)
    assert r2 is not r1 and calls["n"] == 2
    a[0] = 1.0
    assert ctx.memo(("array_key", a), compute) is r1

    # Equal content with different dtype/shape/identity: same only when equal.
    b = np.array([1.0, 2.0])
    assert ctx.memo(("array_key", b), compute) is r1
    c = np.array([1.0, 2.0], dtype=np.float32)
    r3 = ctx.memo(("array_key", c), compute)
    assert r3 is not r1 and calls["n"] == 3
    d = np.array([1.0, 2.0, 0.0])
    r4 = ctx.memo(("array_key", d), compute)
    assert r4 is not r1 and calls["n"] == 4

    # Tuple/list/dict nested array keys also use content, not identity.
    t1 = np.array([3.0, 4.0])
    r5 = ctx.memo(("nested_key", {"x": [t1]}), compute)
    assert ctx.memo(("nested_key", {"x": [np.array([3.0, 4.0])]}), compute) is r5
    t1[1] = 7.0
    assert ctx.memo(("nested_key", {"x": [t1]}), compute) is not r5

    # The id-keyed cache holds only a weak reference; dropping an array
    # removes its entry so a later object reusing the address cannot hit it.
    e = np.array([5.0, 6.0])
    e_id = id(e)
    _ = ctx.memo(("life_key", e), compute)
    assert e_id in context_module._ARRAY_KEY_CACHE
    del e
    gc.collect()
    assert e_id not in context_module._ARRAY_KEY_CACHE


def test_memo_key_sees_every_array_element_inside_containers():
    import dataclasses
    from typing import NamedTuple

    from womomine.context import _memo_key

    class Pair(NamedTuple):
        points: np.ndarray

    @dataclasses.dataclass(frozen=True)
    class Holder:
        points: np.ndarray

    a = np.zeros(5000)
    b = a.copy()
    b[2500] = 1.0  # hidden by numpy's shortened repr
    for make in (Pair, Holder, lambda x: {"p": x}, lambda x: [x]):
        assert _memo_key(("k", make(a))) == _memo_key(("k", make(a.copy())))
        assert _memo_key(("k", make(a))) != _memo_key(("k", make(b)))
