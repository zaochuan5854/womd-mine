from __future__ import annotations

import numpy as np

from womdmine import synth
from womdmine.context import ScenarioContext
from womdmine.detectors import a4, a5
from womdmine.events import EventType, IntentSource, Outcome
from womdmine.maneuvers.junction_passes import find_junction_passes
from womdmine.signals import SignalControl


def _states(value: int) -> np.ndarray:
    return np.full(91, int(value), dtype=np.int8)


def _stop_at(v: float = 6.0, decel: float = 2.0, wait: float = 1.0, gap: float = 0.0):
    plan = synth.stop_then_go(v, decel, wait, 2.0, 6.0)
    s0 = 25.0 - gap - v * v / (2.0 * decel)
    return plan, s0


def _map(sign_dirs=(), *, with_stop_signs=None):
    map_data = synth.build_cross_intersection_map(
        with_stop_signs=bool(sign_dirs) if with_stop_signs is None else bool(with_stop_signs)
    )
    if sign_dirs:
        wanted_incoming = {1 + d for d in sign_dirs}
        map_data.stop_signs = [
            ss for ss in map_data.stop_signs if set(ss.lane_ids) & wanted_incoming
        ]
    return map_data


def _scene(specs, *, map_data=None, signals=None, scenario_id="a5_synth"):
    builder = synth.SceneBuilder(
        map_data
        if map_data is not None
        else synth.build_cross_intersection_map(with_stop_signs=False),
        scenario_id=scenario_id,
    )
    for spec in specs:
        path = spec.get("path")
        if path is None:
            path = synth.route(spec.get("dir", 0), spec.get("turn", "straight"))
        builder.add_agent(
            path,
            spec["plan"],
            spec.get("s0", 0.0),
            track_id=spec.get("tid"),
        )
    for lane_id, states in (signals or {}).items():
        builder.set_signal(int(lane_id), states)
    return builder.build(sdc_index=0, ttp_indices=list(range(len(specs))))


def _ctx(scenario):
    return ScenarioContext(scenario, load_signals=False)


def test_a5_is_available_detector():
    from womdmine.detectors import available_detectors

    assert "a5" in available_detectors()


def test_uncontrolled_crossing_is_a5():
    scn = _scene(
        [
            {"dir": 0, "plan": synth.constant_speed(8.0), "s0": 0.0, "tid": 100},
            {"dir": 1, "plan": synth.constant_speed(9.0), "s0": 0.0, "tid": 200},
        ]
    )
    events = a5.detect(_ctx(scn))
    assert len(events) == 2
    by_subject = {ev.subject_id: ev for ev in events}
    assert by_subject[100].type is EventType.A5
    assert by_subject[100].signal_control is SignalControl.UNCONTROLLED
    assert by_subject[100].outcome is Outcome.YIELDED
    assert by_subject[200].outcome is Outcome.WENT_FIRST
    assert a4.detect(_ctx(scn)) == []


def test_two_way_stop_subject_waits_is_a5():
    wait_plan, s0 = _stop_at(wait=2.5)
    scn = _scene(
        [
            {"dir": 0, "plan": synth.constant_speed(8.0), "s0": 0.0, "tid": 100},
            {"dir": 1, "plan": wait_plan, "s0": s0, "tid": 200},
        ],
        map_data=_map(sign_dirs=(1,)),
    )
    ctx = _ctx(scn)
    events = a5.detect(ctx)
    by_subject = {ev.subject_id: ev for ev in events}
    assert by_subject[200].type is EventType.A5
    assert by_subject[200].outcome is Outcome.YIELDED
    assert by_subject[200].signal_control is SignalControl.UNCONTROLLED
    assert by_subject[100].outcome is Outcome.WENT_FIRST
    assert a4.detect(ctx) == []
    passes = find_junction_passes(ctx, 1)
    assert passes[0].has_stop_sign is True
    assert find_junction_passes(ctx, 0)[0].has_stop_sign is False


def test_two_way_stop_priority_subject_opponent_pulls_out():
    scn = _scene(
        [
            {"dir": 0, "plan": synth.constant_speed(8.0), "s0": 0.0, "tid": 100},
            {"dir": 1, "plan": synth.constant_speed(6.0), "s0": 5.0, "tid": 200},
        ],
        map_data=_map(sign_dirs=(1,)),
    )
    ctx = _ctx(scn)
    events = a5.detect(ctx)
    by_subject = {ev.subject_id: ev for ev in events}
    assert by_subject[100].type is EventType.A5
    assert by_subject[100].outcome is Outcome.YIELDED
    assert by_subject[200].outcome is Outcome.WENT_FIRST
    assert by_subject[100].signal_control is SignalControl.UNCONTROLLED
    assert a4.detect(ctx) == []


def test_signalized_intersection_has_no_a5():
    scn = _scene(
        [
            {"dir": 0, "plan": synth.constant_speed(8.0), "s0": 0.0, "tid": 100},
            {"dir": 1, "plan": synth.constant_speed(9.0), "s0": 0.0, "tid": 200},
        ],
        signals={lane: _states(6) for lane in (1, 2, 3, 4)},
    )
    assert a5.detect(_ctx(scn)) == []


def test_partial_signal_is_kept_as_ambiguous():
    scn = _scene(
        [
            {"dir": 0, "plan": synth.constant_speed(8.0), "s0": 0.0, "tid": 100},
            {"dir": 1, "plan": synth.constant_speed(9.0), "s0": 0.0, "tid": 200},
        ],
        signals={3: _states(6)},  # signal only on the West approach
    )
    ctx = _ctx(scn)
    p = find_junction_passes(ctx, 0)[0]
    assert p.has_signal is False
    assert p.intersection_has_signal is True
    events = a5.detect(ctx)
    assert len(events) == 2
    assert all(ev.signal_control is SignalControl.AMBIGUOUS for ev in events)

    # Signal on the subject's own approach excludes the pair from A5.
    scn_own = _scene(
        [
            {"dir": 0, "plan": synth.constant_speed(8.0), "s0": 0.0, "tid": 100},
            {"dir": 1, "plan": synth.constant_speed(9.0), "s0": 0.0, "tid": 200},
        ],
        signals={1: _states(6)},
    )
    assert a5.detect(_ctx(scn_own)) == []


def test_left_turn_vs_oncoming_excluded_from_a5_for_left_subject():
    scn = _scene(
        [
            {
                "dir": 0,
                "turn": "left",
                "plan": synth.constant_speed(7.0),
                "s0": 14.0,
                "tid": 100,
            },
            {
                "dir": 2,
                "turn": "straight",
                "plan": synth.constant_speed(7.0),
                "s0": 0.0,
                "tid": 200,
            },
        ]
    )
    events = a5.detect(_ctx(scn))
    assert not any(ev.subject_id == 100 for ev in events)


def test_left_turn_vs_perpendicular_is_a5():
    scn = _scene(
        [
            {
                "dir": 0,
                "turn": "left",
                "plan": synth.constant_speed(7.0),
                "s0": 14.0,
                "tid": 100,
            },
            {
                "dir": 1,
                "turn": "straight",
                "plan": synth.constant_speed(7.0),
                "s0": 0.0,
                "tid": 200,
            },
        ]
    )
    events = a5.detect(_ctx(scn))
    by_subject = {ev.subject_id: ev for ev in events}
    assert by_subject[100].type is EventType.A5
    assert by_subject[100].outcome is Outcome.WENT_FIRST
    assert by_subject[200].outcome is Outcome.YIELDED


def test_right_turn_same_exit_lane_excluded_from_a5_for_right_subject():
    scn = _scene(
        [
            {
                "dir": 0,
                "turn": "right",
                "plan": synth.constant_speed(7.0),
                "s0": 14.0,
                "tid": 100,
            },
            {
                "dir": 3,
                "turn": "straight",
                "plan": synth.constant_speed(7.0),
                "s0": 0.0,
                "tid": 200,
            },
        ]
    )
    ctx = _ctx(scn)
    events = a5.detect(ctx)
    assert not any(ev.subject_id == 100 for ev in events)
    p_right = find_junction_passes(ctx, 0)[0]
    p_south = find_junction_passes(ctx, 1)[0]
    assert p_right.exit_lane == p_south.exit_lane


def test_a4_pair_is_not_also_a5():
    plan_e, s_e = _stop_at(6.0, 2.0, wait=2.0)
    plan_n, s_n = _stop_at(6.0, 2.0, wait=0.5)
    scn = _scene(
        [
            {"dir": 0, "plan": plan_e, "s0": s_e, "tid": 100},
            {"dir": 1, "plan": plan_n, "s0": s_n, "tid": 200},
        ],
        map_data=_map(sign_dirs=(0, 1)),
    )
    ctx = _ctx(scn)
    assert len(a4.detect(ctx)) == 2
    assert a5.detect(ctx) == []


def test_waiting_shared_lane_in_a5_is_unresolved_with_doubt():
    wait_plan, s0 = _stop_at(wait=100.0)
    scn = _scene(
        [
            {"dir": 0, "plan": wait_plan, "s0": s0, "tid": 100},
            {"dir": 1, "plan": synth.constant_speed(8.0), "s0": 0.0, "tid": 200},
        ]
    )
    ctx = _ctx(scn)
    passes = find_junction_passes(ctx, 0)
    assert len(passes) == 3
    assert all("intent_unknown" in p.doubts for p in passes)
    events = a5.detect(ctx)
    waiting_events = [ev for ev in events if ev.subject_id == 100]
    assert waiting_events
    assert all(ev.type is EventType.A5 for ev in waiting_events)
    assert all(ev.intent_source is IntentSource.INFERRED for ev in waiting_events)
    assert all(ev.outcome is Outcome.UNRESOLVED for ev in waiting_events)
    near = a5.near_misses(ctx)
    assert any(n.failed_conditions == ["intent_unknown"] for n in near)


def test_same_approach_vehicles_are_not_a4_or_a5():
    scn = _scene(
        [
            {
                "dir": 0,
                "plan": synth.constant_speed(8.0),
                "s0": 0.0,
                "tid": 100,
            },
            {
                "dir": 0,
                "plan": synth.constant_speed(7.0),
                "s0": 15.0,
                "tid": 200,
            },
        ]
    )
    ctx = _ctx(scn)
    assert a4.detect(ctx) == []
    assert a5.detect(ctx) == []
