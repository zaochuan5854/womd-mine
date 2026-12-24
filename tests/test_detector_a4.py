from __future__ import annotations

import numpy as np

from womomine import synth
from womomine.context import ScenarioContext
from womomine.detectors import a4
from womomine.events import EventType, Outcome
from womomine.maneuvers.junction_passes import find_junction_passes
from womomine.signals import SignalControl


def _states(value: int) -> np.ndarray:
    return np.full(91, int(value), dtype=np.int8)


def _stop_at(v: float = 6.0, decel: float = 2.0, wait: float = 1.0, gap: float = 0.0):
    plan = synth.stop_then_go(v, decel, wait, 2.0, 6.0)
    s0 = 25.0 - gap - v * v / (2.0 * decel)
    return plan, s0


def _scene(specs, *, map_data=None, signals=None, scenario_id="a4_synth"):
    builder = synth.SceneBuilder(
        map_data if map_data is not None else synth.build_cross_intersection_map(),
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


def _events_by_subject(events):
    out = {}
    for ev in events:
        out.setdefault(ev.subject_id, []).append(ev)
    return out


def test_a4_is_available_detector():
    from womomine.detectors import available_detectors

    assert "a4" in available_detectors()


def test_all_way_earlier_arrival_goes_first():
    east_plan, east_s0 = _stop_at(6.0, 2.0, wait=1.0)
    north_plan, north_s0 = _stop_at(8.0, 2.0, wait=2.0)
    scn = _scene(
        [
            {"dir": 0, "plan": east_plan, "s0": east_s0, "tid": 100},
            {"dir": 1, "plan": north_plan, "s0": north_s0, "tid": 200},
        ]
    )
    ctx = _ctx(scn)
    events = a4.detect(ctx)
    by_subject = _events_by_subject(events)
    assert 100 in by_subject and 200 in by_subject
    east = by_subject[100][0]
    north = by_subject[200][0]
    assert east.type is EventType.A4
    assert east.signal_control is SignalControl.UNCONTROLLED
    assert east.outcome is Outcome.WENT_FIRST
    assert north.outcome is Outcome.YIELDED
    assert {o.id for o in east.opponents} == {200}
    assert {o.id for o in north.opponents} == {100}
    passes = {int(scn.agents.ids[i]): find_junction_passes(ctx, i) for i in (0, 1)}
    assert passes[100][0].t_arrive < passes[200][0].t_arrive


def test_all_way_later_arrival_goes_first():
    east_plan, east_s0 = _stop_at(6.0, 2.0, wait=3.0)
    north_plan, north_s0 = _stop_at(8.0, 2.0, wait=0.2)
    scn = _scene(
        [
            {"dir": 0, "plan": east_plan, "s0": east_s0, "tid": 100},
            {"dir": 1, "plan": north_plan, "s0": north_s0, "tid": 200},
        ]
    )
    events = a4.detect(_ctx(scn))
    by_subject = _events_by_subject(events)
    assert by_subject[200][0].outcome is Outcome.WENT_FIRST
    assert by_subject[100][0].outcome is Outcome.YIELDED


def test_all_way_simultaneous_arrival_qualifies():
    plan_e, s_e = _stop_at(6.0, 2.0, wait=1.0)
    plan_n, s_n = _stop_at(6.0, 2.0, wait=2.0)
    scn = _scene(
        [
            {"dir": 0, "plan": plan_e, "s0": s_e, "tid": 100},
            {"dir": 1, "plan": plan_n, "s0": s_n, "tid": 200},
        ]
    )
    ctx = _ctx(scn)
    pa = find_junction_passes(ctx, 0)[0]
    pb = find_junction_passes(ctx, 1)[0]
    assert pa.t_arrive == pb.t_arrive
    events = a4.detect(ctx)
    assert len(events) == 2
    assert all(ev.type is EventType.A4 for ev in events)


def test_rolling_pass_records_slowest_point_and_still_meets_a4():
    rolling = synth.SpeedPlan(6.0, [synth.Phase(2.5, -2.0), synth.Phase(2.5, 2.0)])
    plan_n, s_n = _stop_at(6.0, 2.0, wait=1.0)
    scn = _scene(
        [
            {"dir": 0, "plan": rolling, "s0": 16.25, "tid": 100},
            {"dir": 1, "plan": plan_n, "s0": s_n, "tid": 200},
        ]
    )
    ctx = _ctx(scn)
    p = find_junction_passes(ctx, 0)[0]
    assert p.t_arrive == 25
    assert p.t_arrive != p.t_enter
    events = a4.detect(ctx)
    assert len(events) >= 1
    assert any(ev.subject_id == 100 for ev in events)


def test_queue_second_vehicle_arrives_after_becoming_head():
    first_plan, first_s0 = _stop_at(6.0, 2.0, wait=1.5, gap=0.0)
    second_plan, second_s0 = _stop_at(6.0, 2.0, wait=2.5, gap=7.0)
    scn = _scene(
        [
            {"dir": 0, "path": synth.route(0, "straight"), "plan": first_plan, "s0": first_s0, "tid": 100},
            {"dir": 0, "path": synth.route(0, "straight"), "plan": second_plan, "s0": second_s0, "tid": 200},
        ]
    )
    ctx = _ctx(scn)
    p1 = find_junction_passes(ctx, 0)[0]
    p2 = find_junction_passes(ctx, 1)[0]
    assert p1.t_arrive is not None and p1.t_depart is not None
    assert p2.t_arrive is not None
    assert p2.t_arrive > p1.t_depart
    # Same approach pairs are never A4 opponents.
    assert a4.detect(ctx) == []


def test_earlier_vehicle_still_waiting_extends_arrival_condition():
    wait_forever, s_e = _stop_at(6.0, 2.0, wait=10.0)
    plan_n, s_n = _stop_at(6.0, 0.8, wait=0.5)
    scn = _scene(
        [
            {"dir": 0, "plan": wait_forever, "s0": s_e, "tid": 100},
            {"dir": 1, "plan": plan_n, "s0": s_n, "tid": 200},
        ]
    )
    ctx = _ctx(scn)
    subject_passes = find_junction_passes(ctx, 0)
    assert {p.direction.value for p in subject_passes} == {"LEFT", "STRAIGHT", "RIGHT"}
    assert all("intent_unknown" in p.doubts for p in subject_passes)
    assert all(p.t_depart is None for p in subject_passes)
    events = a4.detect(ctx)
    assert events
    assert all(ev.subject_id == 100 for ev in events)
    assert any(ev.outcome is Outcome.UNRESOLVED for ev in events)
    # Without the waiting rule the 4.1 s arrival gap would not qualify; the
    # earlier pass has no departure at the later vehicle's arrival time.
    assert any(p.t_arrive == 28 for p in subject_passes)


def test_connector_target_stop_signs_qualify_for_a4():
    map_data = synth.build_cross_intersection_map()
    for sign, d in zip(map_data.stop_signs, range(4), strict=False):
        sign.lane_ids = [5 + d]
    plan_e, s_e = _stop_at(6.0, 2.0, wait=2.0)
    plan_n, s_n = _stop_at(6.0, 2.0, wait=0.5)
    scn = _scene(
        [
            {"dir": 0, "plan": plan_e, "s0": s_e, "tid": 100},
            {"dir": 1, "plan": plan_n, "s0": s_n, "tid": 200},
        ],
        map_data=map_data,
    )
    assert a4.detect(_ctx(scn))


def test_signalized_intersection_has_no_a4():
    plan_e, s_e = _stop_at(6.0, 2.0, wait=2.0)
    plan_n, s_n = _stop_at(6.0, 2.0, wait=0.5)
    signals = {lane: _states(6) for lane in (1, 2, 3, 4)}
    scn = _scene(
        [
            {"dir": 0, "plan": plan_e, "s0": s_e, "tid": 100},
            {"dir": 1, "plan": plan_n, "s0": s_n, "tid": 200},
        ],
        signals=signals,
    )
    assert a4.detect(_ctx(scn)) == []


def test_a4_requires_stop_signs_on_both_approaches():
    map_data = synth.build_cross_intersection_map()
    map_data.stop_signs = [ss for ss in map_data.stop_signs if 2 in ss.lane_ids]
    plan_e, s_e = _stop_at(6.0, 2.0, wait=2.0)
    plan_n, s_n = _stop_at(6.0, 2.0, wait=0.5)
    scn = _scene(
        [
            {"dir": 0, "plan": plan_e, "s0": s_e, "tid": 100},
            {"dir": 1, "plan": plan_n, "s0": s_n, "tid": 200},
        ],
        map_data=map_data,
    )
    assert a4.detect(_ctx(scn)) == []
