from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

from womomine import behavior, conflict, evidence, kinematics, synth
from womomine.context import ScenarioContext
from womomine.events import Evidence, Outcome
from womomine.types import AgentType, StopSign

REGION = np.array([[8.5, -1.5], [11.5, -1.5], [11.5, 1.5], [8.5, 1.5]], dtype=np.float64)


def _map(with_stop_signs: bool = False):
    return synth.build_cross_intersection_map(with_stop_signs=with_stop_signs)


def _ctx(scn) -> ScenarioContext:
    return ScenarioContext(scn, load_signals=False)


def _region_at(scn, raw_point, half: float = 2.0) -> np.ndarray:
    c = synth.raw_to_local(scn, raw_point)
    return np.array(
        [
            [c[0] - half, c[1] - half],
            [c[0] + half, c[1] - half],
            [c[0] + half, c[1] + half],
            [c[0] - half, c[1] + half],
        ],
        dtype=np.float64,
    )


def _cross_scene(
    subj_plan,
    opp_plan,
    *,
    oy: float = -25.0,
    opp_type: AgentType = AgentType.VEHICLE,
    subj_len: float = 4.5,
    subj_w: float = 1.9,
    opp_len: float = 4.5,
    opp_w: float = 1.9,
):
    # Subject starts at local origin (0, 0), region is 10 m ahead on +x;
    # opponent travels north along x = 10.
    b = synth.SceneBuilder(_map())
    b.add_agent(
        np.array([[0.0, 0.0], [55.0, 0.0]]),
        subj_plan,
        0.0,
        length=subj_len,
        width=subj_w,
    )
    b.add_agent(
        np.array([[10.0, oy], [10.0, 60.0]]),
        opp_plan,
        0.0,
        agent_type=opp_type,
        length=opp_len,
        width=opp_w,
    )
    return b.build()


def _assess(scn, **kw):
    ctx = _ctx(scn)
    subject = kw.pop("subject", 0)
    opponent = kw.pop("opponent", 1)
    region = kw.pop("region", REGION)
    return ctx, evidence.assess_opponent(ctx, subject, opponent, region, **kw)


def test_evidence_limited_to_conflict_window():
    # Subject brakes/stops before the region while opponent approaches.
    scn = _cross_scene(synth.stop_and_wait(5.0, 2.0), synth.constant_speed(8.0), oy=-15.0)
    _, a = _assess(scn)
    assert a.conflict_runs and a.t_start is not None
    assert Evidence.SUBJECT_STOPPED in a.evidence

    # Opponent clears early; subject stops much later -> not this opponent's evidence.
    late_stop = synth.SpeedPlan(
        2.0, [synth.Phase(2.0, 0.0), synth.Phase(1.0, -2.0), synth.Phase(1e6, 0.0)]
    )
    scn2 = _cross_scene(late_stop, synth.constant_speed(12.0), oy=-8.0)
    _, a2 = _assess(scn2)
    assert a2.conflict_runs
    assert a2.evidence == []
    assert (
        a2.rejected[Evidence.SUBJECT_STOPPED] is evidence.RejectionReason.OPPONENT_ALREADY_CLEARED
    )


def test_launching_slow_is_not_waiting_and_waiting_is_evidence():
    # Normal acceleration from rest: slow is launch phase -> rejected.
    scn = _cross_scene(synth.accelerate_from_rest(1.5, 6.0), synth.constant_speed(8.0), oy=-8.0)
    _, a = _assess(scn)
    assert a.conflict_runs
    assert Evidence.SUBJECT_STOPPED not in a.evidence
    assert a.rejected[Evidence.SUBJECT_STOPPED] is evidence.RejectionReason.LAUNCHING

    # Waiting at a free green (3 s) then launching: stationary slow counts.
    scn2 = _cross_scene(
        synth.accelerate_from_rest(1.5, 6.0, delay=3.0),
        synth.constant_speed(8.0),
        oy=-8.0,
    )
    _, a2 = _assess(scn2)
    assert Evidence.SUBJECT_STOPPED in a2.evidence
    assert a2.wait_time is not None and a2.wait_time > 0.5

    # Accelerates, stops accelerating and waits: the stalled part counts.
    plan = synth.SpeedPlan(
        0.0,
        [
            synth.Phase(1.0, 1.0),
            synth.Phase(0.5, -2.0),
            synth.Phase(1.5, 0.0),
            synth.Phase(2.0, 1.5),
        ],
    )
    scn3 = _cross_scene(plan, synth.constant_speed(8.0), oy=-8.0)
    _, a3 = _assess(scn3)
    assert Evidence.SUBJECT_STOPPED in a3.evidence


def test_red_signal_and_stop_sign_exclusions():
    # Red signal stop is excluded.
    b = synth.SceneBuilder(_map())
    b.add_agent(synth.route(0, "left"), synth.stop_then_go(6.0, 2.0, 4.0, 2.0, 6.0), 16.0)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0)
    b.set_signal(synth.cross_lane_ids(0)["incoming"], np.full(91, 4, dtype=np.int8))
    scn = b.build()
    ctx = _ctx(scn)
    cs = conflict.find_conflicts(scn, 0, paths=ctx.future_paths)
    a = evidence.assess_opponent(ctx, 0, cs[0].opponent, cs[0].region)
    assert Evidence.SUBJECT_STOPPED not in a.evidence
    assert a.rejected[Evidence.SUBJECT_STOPPED] is evidence.RejectionReason.RED_SIGNAL

    # Red ends at 4.0 s; waiting longer than the release grace is evidence.
    b2 = synth.SceneBuilder(_map())
    b2.add_agent(synth.route(0, "left"), synth.stop_then_go(6.0, 2.0, 4.0, 2.0, 6.0), 16.0)
    b2.add_agent(synth.route(2, "straight"), synth.constant_speed(4.0), 0.0)
    states = np.full(91, 4, dtype=np.int8)
    states[40:] = 6
    b2.set_signal(synth.cross_lane_ids(0)["incoming"], states)
    scn2 = b2.build()
    ctx2 = _ctx(scn2)
    cs2 = conflict.find_conflicts(scn2, 0, paths=ctx2.future_paths)
    a2 = evidence.assess_opponent(ctx2, 0, cs2[0].opponent, cs2[0].region)
    assert Evidence.SUBJECT_STOPPED in a2.evidence

    # Stop sign: a normal short stop is excluded; a much longer wait is evidence.
    def stop_sign_scene(wait_s: float):
        map_data = replace(
            _map(),
            stop_signs=[
                StopSign(lane_ids=[1], position=np.array([-8.75, -1.75], dtype=np.float32))
            ],
        )
        bb = synth.SceneBuilder(map_data)
        bb.add_agent(
            synth.route(0, "straight"), synth.stop_then_go(5.0, 2.0, wait_s, 2.0, 5.0), 15.0
        )
        bb.add_agent(synth.route(1, "straight"), synth.constant_speed(8.0), 0.0)
        scn_s = bb.build()
        return scn_s, _region_at(scn_s, synth.crossing_conflict_point())

    for wait_s, expect in ((0.8, False), (4.0, True)):
        s, reg = stop_sign_scene(wait_s)
        _, a3 = _assess(s, region=reg)
        assert (Evidence.SUBJECT_STOPPED in a3.evidence) is expect
        if not expect:
            assert a3.rejected.get(Evidence.SUBJECT_STOPPED) in (
                evidence.RejectionReason.STOP_SIGN,
                evidence.RejectionReason.LAUNCHING,
            )


def test_leader_exclusion_and_after_leader_gone():
    r = synth.route(0, "straight")
    # Subject follows a stopping leader; subject slow is leader-explained.
    b = synth.SceneBuilder(_map())
    b.add_agent(r, synth.stop_and_wait(8.0, 2.0), 0.0)
    b.add_agent(r, synth.stop_and_wait(8.0, 2.0), 12.0)
    b.add_agent(synth.route(1, "straight"), synth.constant_speed(8.0), 0.0)
    scn = b.build()
    reg = _region_at(scn, synth.crossing_conflict_point())
    _, a = _assess(scn, subject=0, opponent=2, region=reg)
    assert Evidence.SUBJECT_STOPPED not in a.evidence
    assert a.rejected.get(Evidence.SUBJECT_STOPPED) is evidence.RejectionReason.LEADER

    # Leader's observations end at 4.0 s; later waiting counts as evidence.
    valid = np.ones(91, dtype=bool)
    valid[41:] = False
    b2 = synth.SceneBuilder(_map())
    b2.add_agent(r, synth.stop_and_wait(8.0, 2.0), 0.0)
    b2.add_agent(r, synth.stop_and_wait(8.0, 2.0), 12.0, valid=valid)
    # Opponent approaches late so the conflict window extends past 5 s.
    b2.add_agent(np.array([[1.75, -70.0], [1.75, 60.0]]), synth.constant_speed(8.0), 0.0)
    scn2 = b2.build()
    # Local region is at the crossing ahead of the original origin; compute it.
    raw_cp = synth.crossing_conflict_point()
    c = raw_cp - scn2.origin[:2]
    reg2 = np.array(
        [[c[0] - 2, c[1] - 2], [c[0] + 2, c[1] - 2], [c[0] + 2, c[1] + 2], [c[0] - 2, c[1] + 2]]
    )
    _, a2 = _assess(scn2, subject=0, opponent=2, region=reg2)
    assert Evidence.SUBJECT_STOPPED in a2.evidence


def test_other_opponent_explanation():
    # Subject brakes briefly; nearby opponent A (index 2) is the urgent one
    # and B (assessed, index 1) is still far away.
    b = synth.SceneBuilder(_map())
    b.add_agent(
        np.array([[0.0, 0.0], [55.0, 0.0]]),
        synth.stop_then_go(4.0, 2.0, 0.05, 2.0, 4.0),
        0.0,
    )
    b.add_agent(np.array([[10.0, -46.0], [10.0, 60.0]]), synth.constant_speed(8.0), 0.0)
    b.add_agent(np.array([[10.0, -14.0], [10.0, 60.0]]), synth.constant_speed(8.0), 0.0)
    scn = b.build()
    ctx = _ctx(scn)
    a = evidence.assess_opponent(ctx, 0, 1, REGION, context_opponents=[2])
    assert Evidence.SUBJECT_STOPPED not in a.evidence
    assert a.rejected.get(Evidence.SUBJECT_STOPPED) is evidence.RejectionReason.OTHER_OPPONENT
    a_alone = evidence.assess_opponent(ctx, 0, 1, REGION)
    assert Evidence.SUBJECT_STOPPED in a_alone.evidence


def test_opponent_held_at_red_is_not_conflict():
    # Opponent stops at its red and does not move until after subject clears.
    b = synth.SceneBuilder(_map())
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(8.0), 0.0)
    b.add_agent(synth.route(1, "straight"), synth.stop_and_wait(5.0, 2.0), 0.0)
    b.set_signal(synth.cross_lane_ids(1)["incoming"], np.full(91, 4, dtype=np.int8))
    scn = b.build()
    reg = _region_at(scn, synth.crossing_conflict_point())
    _, a = _assess(scn, region=reg)
    assert a.eligibility_rejection is evidence.RejectionReason.OPPONENT_HELD_BY_SIGNAL
    assert a.conflict_runs == [] and a.evidence == []

    # Opponent moves before the subject clears -> conflict can exist.
    b2 = synth.SceneBuilder(_map())
    b2.add_agent(synth.route(0, "left"), synth.stop_and_wait(6.0, 2.0), 16.0)
    b2.add_agent(synth.route(2, "straight"), synth.accelerate_from_rest(2.0, 8.0, delay=2.5), 0.0)
    red = np.full(91, 4, dtype=np.int8)
    red[30:] = 6
    b2.set_signal(synth.cross_lane_ids(2)["incoming"], red)
    scn2 = b2.build()
    reg2 = _region_at(scn2, synth.left_turn_conflict_point())
    _, a2 = _assess(scn2, region=reg2)
    assert a2.eligibility_rejection is None
    assert a2.conflict_runs
    assert Evidence.SUBJECT_STOPPED in a2.evidence


def test_path_overlap_required():
    scn = _cross_scene(synth.constant_speed(8.0), synth.constant_speed(8.0), oy=-25.0)
    ctx = _ctx(scn)
    sub_route = np.array([[0.0, 0.0], [50.0, 0.0]])
    opp_route = np.array([[0.0, 3.5], [50.0, 3.5]])
    a = evidence.assess_opponent(
        ctx, 0, 1, REGION, subject_route=sub_route, opponent_route=opp_route
    )
    assert a.eligibility_rejection is evidence.RejectionReason.NO_PATH_OVERLAP
    assert a.conflict_runs == [] and a.evidence == []
    assert all(r is evidence.RejectionReason.NO_PATH_OVERLAP for r in a.rejected.values())

    cross_route = np.array([[10.0, -25.0], [10.0, 25.0]])
    a2 = evidence.assess_opponent(
        ctx, 0, 1, REGION, subject_route=sub_route, opponent_route=cross_route
    )
    assert a2.eligibility_rejection is None


def test_short_pet_only_and_signal_delayed_arrival():
    # PET < 3 s and no behavioural change -> short_pet only.
    scn = _cross_scene(synth.constant_speed(5.0), synth.constant_speed(8.0), oy=-31.0)
    _, a = _assess(scn)
    assert a.pet is not None and 0 < a.pet < 3.0
    assert a.evidence == [Evidence.SHORT_PET]

    # PET >= 3 s -> no evidence.
    scn2 = _cross_scene(synth.constant_speed(5.0), synth.constant_speed(8.0), oy=-55.0)
    _, a2 = _assess(scn2)
    assert a2.evidence == []

    # Opponent stopped on red then launched before subject cleared:
    # conflict still valid but its arrival was signal-determined -> reject short_pet.
    b = synth.SceneBuilder(_map())
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(8.0), 0.0)
    b.add_agent(synth.route(1, "straight"), synth.accelerate_from_rest(2.0, 8.0, delay=0.5), -12.0)
    red = np.full(91, 4, dtype=np.int8)
    red[20:] = 6
    b.set_signal(synth.cross_lane_ids(1)["incoming"], red)
    scn3 = b.build()
    reg = _region_at(scn3, synth.crossing_conflict_point())
    _, a3 = _assess(scn3, region=reg)
    assert a3.eligibility_rejection is None
    assert Evidence.SHORT_PET not in a3.evidence
    assert a3.rejected.get(Evidence.SHORT_PET) is evidence.RejectionReason.RED_SIGNAL


def test_passed_before_and_outcome_use_actual_passage():
    # Opponent brakes to a stop before the region; never actually enters it.
    scn = _cross_scene(synth.constant_speed(8.0), synth.stop_and_wait(4.0, 1.5), oy=-12.0)
    ctx = _ctx(scn)
    opp_route = np.array([[10.0, -12.0], [10.0, 50.0]])
    a = evidence.assess_opponent(ctx, 0, 1, REGION, opponent_route=opp_route)
    assert a.opponent_interval is not None
    assert a.opponent_interval.actual is False
    assert a.opponent_interval.start_basis == "inferred"
    assert a.passed_before_subject is False
    assert Evidence.OPPONENT_DECEL in a.evidence
    s = evidence.summarize([a])
    assert s.t_conflict is not None
    assert s.outcome is Outcome.WENT_FIRST
    assert all(o.passed_before_subject is not True for o in s.opponents)

    # Realized passage: opponent actually passes first -> True / yielded.
    scn2 = synth.PREBUILT["left_turn_waits_for_oncoming"]()
    scn2 = replace(scn2, map=replace(scn2.map, stop_signs=[]))
    ctx2 = _ctx(scn2)
    cs2 = conflict.find_conflicts(scn2, 0, paths=ctx2.future_paths)
    a2 = evidence.assess_opponent(ctx2, 0, cs2[0].opponent, cs2[0].region)
    assert a2.passed_before_subject is True
    assert evidence.summarize([a2]).outcome is Outcome.YIELDED


def test_turning_leader_is_not_missed():
    path = synth.Path(synth.route(0, "left"))
    b = synth.SceneBuilder(_map())
    b.add_agent(path, synth.constant_speed(1.5), 25.0)
    b.add_agent(path, synth.constant_speed(1.5), 32.0)
    scn = b.build()
    slow = behavior.slow_intervals(scn, 0)
    assert slow
    start, end, _ = slow[0]
    interp = kinematics.interpolate(scn)
    hs = float(interp.heading[0, 5])
    hl = float(interp.heading[1, 5])
    diff = abs((hl - hs + np.pi) % (2 * np.pi) - np.pi)
    assert np.degrees(diff) > 30.0
    assert behavior.explained_by_leader(scn, 0, (start, min(end, start + 20))) is True

    # Evidence with the same turning leader ahead is leader-explained.
    b2 = synth.SceneBuilder(_map())
    b2.add_agent(path, synth.constant_speed(1.5), 25.0)
    b2.add_agent(path, synth.constant_speed(1.5), 32.0)
    b2.add_agent(synth.route(1, "straight"), synth.constant_speed(8.0), 0.0)
    scn2 = b2.build()
    reg = _region_at(scn2, synth.left_turn_conflict_point(), 2.5)
    _, a2 = _assess(scn2, subject=0, opponent=2, region=reg)
    assert Evidence.SUBJECT_STOPPED not in a2.evidence
    assert a2.rejected.get(Evidence.SUBJECT_STOPPED) is evidence.RejectionReason.LEADER


def _transform_scenario(scn, mat: np.ndarray):
    s = copy.deepcopy(scn)
    a = s.agents
    valid = np.asarray(a.valid, dtype=bool)
    xy = np.asarray(a.xy, dtype=np.float64)
    xy[valid] = xy[valid] @ mat.T
    a.xy = xy.astype(np.float32)
    vel = np.asarray(a.vel, dtype=np.float64)
    vel[valid] = vel[valid] @ mat.T
    a.vel = vel.astype(np.float32)
    heading = np.asarray(a.heading, dtype=np.float64)
    dirs = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
    dirs[valid] = dirs[valid] @ mat.T
    heading = np.arctan2(dirs[..., 1], dirs[..., 0])
    a.heading = heading.astype(np.float32)
    for lane in s.map.lanes.values():
        lane.centerline = (np.asarray(lane.centerline, dtype=np.float64) @ mat.T).astype(np.float32)
    for sign in s.map.stop_signs:
        sign.position = (np.asarray(sign.position, dtype=np.float64) @ mat.T).astype(np.float32)
    for key, pts in list(s.map.crosswalks.items()):
        s.map.crosswalks[key] = (np.asarray(pts, dtype=np.float64) @ mat.T).astype(np.float32)
    for key, pts in list(s.map.driveways.items()):
        s.map.driveways[key] = (np.asarray(pts, dtype=np.float64) @ mat.T).astype(np.float32)
    s.map.road_edges = [
        (np.asarray(e, dtype=np.float64) @ mat.T).astype(np.float32) for e in s.map.road_edges
    ]
    for line in s.map.road_lines:
        line.polyline = (np.asarray(line.polyline, dtype=np.float64) @ mat.T).astype(np.float32)
    if len(s.signals.lane_ids):
        s.signals.stop_point = (np.asarray(s.signals.stop_point, dtype=np.float64) @ mat.T).astype(
            np.float32
        )
    return s


def test_reflection_and_rotation_invariance():
    base = synth.PREBUILT["left_turn_waits_for_oncoming"]()
    scn = replace(base, map=replace(base.map, stop_signs=[]))
    ctx = _ctx(scn)
    cs = conflict.find_conflicts(scn, 0, paths=ctx.future_paths)
    reg = cs[0].region
    a = evidence.assess_opponent(ctx, 0, cs[0].opponent, reg)
    s = evidence.summarize([a])

    theta = np.deg2rad(73.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    refl = np.array([[1.0, 0.0], [0.0, -1.0]])
    for mat in (rot, refl, refl @ rot):
        scn2 = _transform_scenario(scn, mat)
        ctx2 = _ctx(scn2)
        reg2 = np.asarray(reg, dtype=np.float64) @ mat.T
        a2 = evidence.assess_opponent(ctx2, 0, cs[0].opponent, reg2)
        s2 = evidence.summarize([a2])
        assert a2.evidence == a.evidence
        assert a2.rejected == a.rejected
        assert a2.conflict_runs == a.conflict_runs
        assert a2.passed_before_subject == a.passed_before_subject
        if a.pet is not None:
            assert a2.pet == pytest.approx(a.pet, abs=1e-3)
        assert s2.outcome is s.outcome
        assert s2.yield_evidence is s.yield_evidence
        assert s2.t_start == s.t_start
        assert s2.t_decision == s.t_decision
        assert s2.t_conflict == s.t_conflict


def test_summary_gap_metrics_only_bracketing_opponents():
    from womomine.events import Evidence
    from womomine.evidence import OpponentAssessment, PassageInterval
    from womomine.types import AgentType

    def mk(opp_id, enter, exit_, evidence=True):
        return OpponentAssessment(
            subject=0,
            opponent=1,
            opponent_id=opp_id,
            subject_id=100,
            object_type=AgentType.VEHICLE,
            region=np.zeros((4, 2)),
            evidence=[Evidence.SHORT_PET] if evidence else [],
            opponent_interval=PassageInterval(enter, exit_, "observed", "observed", True),
        )

    subj = PassageInterval(30.0, 45.0, "observed", "observed", True)
    a_prev = mk(1, 5.0, 20.0)
    a_next = mk(2, 60.0, 70.0)
    a_later = mk(3, 80.0, 90.0)
    for a in (a_prev, a_next, a_later):
        a.subject_interval = subj
    summary = evidence.summarize([a_prev, a_next, a_later])
    assert [o.id for o in summary.opponents] == [1, 2, 3]
    assert summary.t_start is None or 0 <= summary.t_start <= 90
    assert summary.rejected_gaps == 1
    assert summary.accepted_gap == pytest.approx((60.0 - 20.0) * 0.1)
    # Only the previous opponent (no next) -> accepted_gap stays None.
    a_next.evidence = []
    a_later.evidence = []
    s2 = evidence.summarize([a_prev])
    assert [o.id for o in s2.opponents] == [1]
    assert s2.accepted_gap is None
    assert s2.rejected_gaps == 1


# ---------------------------------------------------------------------------
# Standalone tests of the per-question rules and pair timing on artificial arrays


def _zero_causes():
    from womomine.evidence.types import N_STEPS, RejectionReason

    return {
        reason: np.zeros(N_STEPS, dtype=bool)
        for reason in (
            RejectionReason.RED_SIGNAL,
            RejectionReason.STOP_SIGN,
            RejectionReason.LAUNCHING,
            RejectionReason.LEADER,
        )
    }


def _artificial_motion(agent: int = 0, *, slow_steps=(), brake_steps=(), accel=-2.0):
    from womomine.evidence.motion import AgentMotion
    from womomine.evidence.types import N_STEPS

    valid = np.ones(N_STEPS, dtype=bool)
    speed = np.full(N_STEPS, 8.0, dtype=np.float64)
    accel_arr = np.zeros(N_STEPS, dtype=np.float64)
    slow = np.zeros(N_STEPS, dtype=bool)
    braking = np.zeros(N_STEPS, dtype=bool)
    for a, b in slow_steps:
        slow[a : b + 1] = True
        speed[a : b + 1] = 1.0
    for a, b in brake_steps:
        braking[a : b + 1] = True
        accel_arr[a : b + 1] = accel
    return AgentMotion(
        agent=agent,
        valid=valid,
        speed=speed,
        accel=accel_arr,
        slow=slow,
        braking=braking,
        causes=_zero_causes(),
        raw_red=np.zeros(N_STEPS, dtype=bool),
    )


def _artificial_timing(*, winner_step=20, gave_up_step=None, pet=1.0):
    from womomine.evidence.timing import PairTiming
    from womomine.evidence.types import N_STEPS, PassageInterval

    subject = PassageInterval(
        float(winner_step + 10), float(winner_step + 20), "observed", "observed", True
    )
    opponent = PassageInterval(
        float(winner_step), float(winner_step + 5), "observed", "observed", True
    )
    runs = ((10, 35),)
    window = np.zeros(N_STEPS, dtype=bool)
    window[10:46] = True
    return PairTiming(
        subject=subject,
        opponent=opponent,
        conflict_runs=runs,
        window=window,
        opponent_first=True,
        pet=pet,
        gave_up_step=gave_up_step,
        rejection=None,
        subject_agent=0,
        opponent_agent=1,
    )


def test_rules_slowed_or_stopped_and_braked_on_artificial_arrays():
    from womomine.evidence.rules import braked, slowed_or_stopped
    from womomine.evidence.types import RejectionReason

    cfg = evidence.EvidenceConfig()
    timing = _artificial_timing()
    others = np.zeros_like(timing.window)
    motion = _artificial_motion(0, slow_steps=[(15, 30)], brake_steps=[(18, 22)], accel=-2.5)

    wait = slowed_or_stopped(motion, timing, others, cfg)
    assert wait.accepted and wait.runs == ((15, 29),)
    assert wait.value == pytest.approx(1.4)

    brake = braked(motion, timing, others, cfg)
    assert brake.accepted and brake.runs == ((18, 22),)
    assert brake.value == pytest.approx(2.5)

    # A cause that covers the whole candidate rejects with that reason.
    timed_out = _artificial_motion(0, slow_steps=[(15, 30)])
    timed_out.causes[RejectionReason.RED_SIGNAL][15:31] = True
    rejected = slowed_or_stopped(timed_out, timing, others, cfg)
    assert not rejected.accepted
    assert rejected.rejection is RejectionReason.RED_SIGNAL

    # Opponent role uses the opponent passage's actual enter as the base.
    opp_motion = _artificial_motion(1, slow_steps=[(25, 40)])
    assert not slowed_or_stopped(opp_motion, timing, others, cfg).accepted

    # Steps marked by a more urgent third opponent are explained away too.
    other = np.zeros_like(timing.window)
    other[18:23] = True
    assert braked(motion, timing, other, cfg).rejection is RejectionReason.OTHER_OPPONENT


def test_rules_short_pet_and_aborted_on_artificial_arrays():
    from womomine.evidence.rules import aborted, short_pet
    from womomine.evidence.types import RejectionReason

    cfg = evidence.EvidenceConfig()
    timing = _artificial_timing(gave_up_step=25, pet=1.0)
    subject = _artificial_motion(0)
    opponent = _artificial_motion(1)

    sp = short_pet(subject, opponent, timing, cfg)
    assert sp.accepted and sp.value == pytest.approx(1.0)

    # A slow subject whose pre-entry slowness is entirely signal-caused is rejected.
    from womomine.evidence.types import PassageInterval

    timed = _artificial_timing(pet=1.0)
    timed = replace(
        timed,
        subject=PassageInterval(25.0, 35.0, "observed", "observed", True),
    )
    red_subject = _artificial_motion(0, slow_steps=[(10, 20)])
    red_subject.causes[RejectionReason.RED_SIGNAL][10:21] = True
    rejected = short_pet(red_subject, opponent, timed, cfg)
    assert not rejected.accepted
    assert rejected.rejection is RejectionReason.RED_SIGNAL

    ab = aborted(subject, timing, cfg)
    assert ab.accepted and ab.value == pytest.approx(25.0)
    late = _artificial_timing(gave_up_step=80)
    rejected_ab = aborted(subject, late, cfg)
    assert not rejected_ab.accepted
    assert rejected_ab.rejection is RejectionReason.OUTSIDE_CONFLICT


def test_pair_timing_on_artificial_trajectories():
    from womomine.evidence.timing import pair_timing
    from womomine.evidence.types import N_STEPS, RejectionReason
    from womomine.kinematics import InterpolationResult
    from womomine.types import Agents

    t = np.arange(N_STEPS, dtype=np.float64)
    valid = np.ones((2, N_STEPS), dtype=bool)
    xy = np.zeros((2, N_STEPS, 2), dtype=np.float64)
    vel = np.zeros((2, N_STEPS, 2), dtype=np.float64)
    heading = np.zeros((2, N_STEPS), dtype=np.float64)
    # Subject vehicle drives +x through the region at y=0.
    xy[0, :, 0] = 0.5 * t
    xy[0, :, 1] = 0.0
    vel[0, :, 0] = 5.0
    # Pedestrian crosses at x=20 along +y.
    xy[1, :, 0] = 20.0
    xy[1, :, 1] = -20.0 + (40.0 / 90.0) * t
    vel[1, :, 1] = 40.0 / 90.0
    heading[1, :] = np.pi / 2.0
    agents = Agents(
        ids=np.array([100, 101], dtype=np.int64),
        types=np.array([AgentType.VEHICLE, AgentType.PEDESTRIAN], dtype=np.int8),
        valid=valid,
        xy=xy.astype(np.float32),
        heading=heading.astype(np.float32),
        vel=vel.astype(np.float32),
        size=np.array([[4.5, 1.9], [0.6, 0.6]], dtype=np.float32),
    )
    interp = InterpolationResult(
        valid=valid,
        observed=valid.copy(),
        interpolated=np.zeros_like(valid),
        xy=xy.astype(np.float32),
        heading=heading.astype(np.float32),
        vel=vel.astype(np.float32),
    )
    region = np.array([[18.0, -2.0], [22.0, -2.0], [22.0, 2.0], [18.0, 2.0]])
    ctx = type("FakeCtx", (), {})()
    ctx.scenario = type("FakeScenario", (), {"agents": agents})()
    ctx.interp = interp
    cfg = evidence.EvidenceConfig()

    timing = pair_timing(ctx, 0, 1, region, None, None, cfg)
    assert timing.rejection is None
    assert timing.conflict_runs
    assert timing.window.any()
    assert timing.subject is not None and timing.subject.actual_enter is not None
    assert timing.opponent is not None
    assert timing.subject_agent == 0 and timing.opponent_agent == 1
    assert timing.gave_up_step is None

    subject_route = np.array([[0.0, 0.0], [45.0, 0.0]])
    far_route = np.array([[-10.0, -20.0], [-10.0, 20.0]])
    disjoint = pair_timing(ctx, 0, 1, region, subject_route, far_route, cfg)
    assert disjoint.rejection is RejectionReason.NO_PATH_OVERLAP
    assert disjoint.conflict_runs == ()
