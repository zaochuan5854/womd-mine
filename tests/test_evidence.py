from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

from womomine import conflict, evidence, synth
from womomine.context import ScenarioContext
from womomine.events import Evidence, Outcome
from womomine.signals import SignalState, SignalView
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
    map_data=None,
):
    # Subject starts at local origin (0, 0), region is 10 m ahead on +x;
    # opponent travels north along x = 10.
    b = synth.SceneBuilder(map_data or _map())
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
    ctx = kw.pop("ctx", None) or _ctx(scn)
    subject = kw.pop("subject", 0)
    opponent = kw.pop("opponent", 1)
    region = kw.pop("region", REGION)
    return ctx, evidence.assess_opponent(ctx, subject, opponent, region, **kw)


def _decel_evidence(a, ev):
    return a.findings.get(ev)


def test_deceleration_moves_arrival_margin_after_opponent():
    # Opponent crosses the region near the subject's free-flow arrival; the
    # subject brakes to 3 m/s and arrives after the opponent has cleared it.
    plan = synth.SpeedPlan(8.0, [synth.Phase(1.0, -5.0), synth.Phase(1e6, 0.0)])
    scn = _cross_scene(plan, synth.constant_speed(8.0), oy=-7.0)
    _, a = _assess(scn)
    assert Evidence.SUBJECT_DECEL in a.evidence
    finding = _decel_evidence(a, Evidence.SUBJECT_DECEL)
    assert finding is not None and finding.accepted
    accepted = [d for d in finding.details if d.accepted]
    assert accepted
    assert accepted[0].e_before is not None and accepted[0].e_after is not None
    assert accepted[0].e_before <= 0.0 < accepted[0].e_after
    assert accepted[0].exit_basis == "observed"
    assert accepted[0].speed_drop_mps >= 1.5


def test_deceleration_that_still_goes_first_is_not_evidence():
    # Braking a bit shortens speed but the subject still reaches the region
    # while the opponent is still there / before it, so it is not yielding.
    plan = synth.SpeedPlan(8.0, [synth.Phase(0.6, -4.0), synth.Phase(1e6, 0.0)])
    scn = _cross_scene(plan, synth.constant_speed(8.0), oy=-25.0)
    _, a = _assess(scn)
    assert Evidence.SUBJECT_DECEL not in a.evidence
    finding = _decel_evidence(a, Evidence.SUBJECT_DECEL)
    assert finding is not None
    assert finding.rejection in (
        evidence.RejectionReason.STILL_FIRST,
        evidence.RejectionReason.NOT_NEAR,
        evidence.RejectionReason.ALREADY_AFTER,
    )
    assert not finding.accepted


def test_curve_only_deceleration_is_explained_by_free_motion():
    # A left-turn slowdown no greater than free_motion requires for the bend.
    b = synth.SceneBuilder(_map())
    plan = synth.SpeedPlan(9.0, [synth.Phase(0.5, -6.0), synth.Phase(1e6, 0.0)])
    b.add_agent(synth.route(0, "left"), plan, 20.0)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0)
    scn = b.build()
    region = _region_at(scn, synth.left_turn_conflict_point(), 2.5)
    route = np.asarray(synth.route(0, "left"), dtype=np.float64) - scn.origin[:2]
    opp_route = np.asarray(synth.route(2, "straight"), dtype=np.float64) - scn.origin[:2]
    _, a = _assess(scn, region=region, subject_route=route, opponent_route=opp_route)
    finding = _decel_evidence(a, Evidence.SUBJECT_DECEL)
    assert finding is not None
    if finding.details:
        assert all(
            (not d.accepted) or d.reason is None for d in finding.details
        )
    assert Evidence.SUBJECT_DECEL not in a.evidence
    assert finding.rejection is not None
    assert any(
        d.reason is evidence.RejectionReason.CURVE for d in finding.details
    ) or finding.rejection is evidence.RejectionReason.CURVE


def test_red_signal_explains_only_before_stop_line():
    # Recorded red while waiting before the stop line -> signal explanation.
    b = synth.SceneBuilder(_map())
    b.add_agent(synth.route(0, "left"), synth.stop_then_go(6.0, 2.0, 4.0, 2.0, 6.0), 16.0)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0)
    b.set_signal(synth.cross_lane_ids(0)["incoming"], np.full(91, 4, dtype=np.int8))
    scn = b.build()
    ctx = _ctx(scn)
    cs = conflict.find_conflicts(scn, 0, paths=ctx.future_paths)
    a = evidence.assess_opponent(ctx, 0, cs[0].opponent, cs[0].region)
    assert Evidence.SUBJECT_STOPPED not in a.evidence
    assert a.rejected[Evidence.SUBJECT_STOPPED] is evidence.RejectionReason.SIGNAL

    # Stopping after the stop line is not explained by the same recorded red.
    b2 = synth.SceneBuilder(_map())
    b2.add_agent(
        synth.route(0, "straight"),
        synth.SpeedPlan(5.0, [synth.Phase(1.0, 0.0), synth.Phase(1.25, -4.0), synth.Phase(1e6, 0.0)]),
        21.0,
    )
    b2.add_agent(synth.route(1, "straight"), synth.constant_speed(4.0), 10.0)
    b2.set_signal(synth.cross_lane_ids(0)["incoming"], np.full(91, 4, dtype=np.int8))
    scn2 = b2.build()
    reg2 = _region_at(scn2, np.array([1.75, -1.75]), 2.0)
    ctx2 = _ctx(scn2)
    a2 = evidence.assess_opponent(
        ctx2,
        0,
        1,
        reg2,
        subject_route=np.asarray(synth.route(0, "straight"), float) - scn2.origin[:2],
        opponent_route=np.asarray(synth.route(1, "straight"), float) - scn2.origin[:2],
    )
    finding = a2.findings.get(Evidence.SUBJECT_STOPPED)
    assert finding is not None
    assert finding.accepted
    assert finding.rejection is not evidence.RejectionReason.SIGNAL
    assert "signal" not in finding.explanations

    # Imputed red alone never explains a stop away.
    from womomine.types import Signals

    scn_nosig = replace(
        scn,
        signals=Signals(
            lane_ids=np.zeros(0, dtype=np.int64),
            state=np.zeros((0, 91), dtype=np.int8),
            stop_point=np.zeros((0, 2), dtype=np.float32),
        ),
    )
    ctx_imp = ScenarioContext(
        scn_nosig,
        signal_view=SignalView(
            scn_nosig,
            {
                scn_nosig.scenario_id: {
                    synth.cross_lane_ids(0)["incoming"]: np.full(91, 4, np.int8)
                }
            },
        ),
        load_signals=False,
    )
    a3 = evidence.assess_opponent(ctx_imp, 0, cs[0].opponent, cs[0].region)
    finding3 = a3.findings.get(Evidence.SUBJECT_STOPPED)
    assert finding3 is not None
    assert "signal" not in finding3.explanations


def test_creeping_and_late_start_count_as_waiting_but_launching_does_not():
    # Constant slow creep for the whole observation while an opponent crosses.
    scn = _cross_scene(synth.constant_speed(1.0), synth.constant_speed(4.0), oy=-20.0)
    _, a = _assess(scn)
    assert Evidence.SUBJECT_STOPPED in a.evidence
    f = a.findings[Evidence.SUBJECT_STOPPED]
    assert f.accepted and f.kind in ("creep_wait", "stop_wait", "launch_delay")
    assert any(d.kind == "creep_wait" for d in f.details if d.accepted)
    assert f.wait_for_opponent_s is not None and f.wait_for_opponent_s >= 1.0

    # Normal launch from rest is not waiting.
    scn2 = _cross_scene(
        synth.accelerate_from_rest(1.8, 7.0), synth.constant_speed(6.0), oy=-16.0
    )
    _, a2 = _assess(scn2)
    assert Evidence.SUBJECT_STOPPED not in a2.evidence

    # A delayed launch: stopped for two seconds, then normal acceleration.
    scn3 = _cross_scene(
        synth.accelerate_from_rest(1.5, 6.0, delay=2.0),
        synth.constant_speed(4.0),
        oy=-20.0,
    )
    _, a3 = _assess(scn3)
    assert Evidence.SUBJECT_STOPPED in a3.evidence
    f3 = a3.findings[Evidence.SUBJECT_STOPPED]
    assert f3.accepted
    assert any(d.kind in ("launch_delay", "stop_wait") for d in f3.details if d.accepted)


def test_two_pedestrians_waiting_together_are_both_evidence():
    # The subject waits while two pedestrians cross at different times.  Both
    # must get evidence (no most-urgent-only exclusion).
    b = synth.SceneBuilder(_map())
    b.add_agent(
        np.array([[0.0, 0.0], [55.0, 0.0]]),
        synth.stop_then_go(5.0, 2.0, 3.0, 2.0, 5.0),
        0.0,
    )
    b.add_agent(np.array([[10.0, -20.0], [10.0, 20.0]]), synth.constant_speed(3.0), 0.0)
    b.add_agent(np.array([[10.0, -24.0], [10.0, 20.0]]), synth.constant_speed(3.0), 0.0)
    scn = b.build()
    ctx = _ctx(scn)
    a_near = evidence.assess_opponent(ctx, 0, 1, REGION, context_opponents=[2])
    a_far = evidence.assess_opponent(ctx, 0, 2, REGION, context_opponents=[1])
    assert Evidence.SUBJECT_STOPPED in a_near.evidence
    assert Evidence.SUBJECT_STOPPED in a_far.evidence


def test_wait_until_observation_end_remains_evidence():
    base = synth.PREBUILT["waits_until_end"]()
    scn = replace(base, map=replace(base.map, stop_signs=[]))
    ctx = _ctx(scn)
    cs = conflict.find_conflicts(scn, 0, paths=ctx.future_paths)
    a = evidence.assess_opponent(ctx, 0, cs[0].opponent, cs[0].region)
    assert Evidence.SUBJECT_STOPPED in a.evidence
    assert evidence.summarize([a]).outcome is Outcome.UNRESOLVED


def test_tracking_jump_does_not_create_evidence():
    scn = _cross_scene(synth.constant_speed(8.0), synth.constant_speed(8.0), oy=-55.0)
    scn = copy.deepcopy(scn)
    scn.agents.xy[0, 40, 0] += np.float32(4.0)
    scn.agents.xy[0, 41, 0] += np.float32(4.0)
    _, a = _assess(scn)
    assert Evidence.SUBJECT_DECEL not in a.evidence
    assert Evidence.SUBJECT_STOPPED not in a.evidence


def test_stop_sign_uses_only_the_matching_entry_lane():
    # A sign on a different lane must not explain the subject's normal stop.
    map_data = replace(
        _map(),
        stop_signs=[StopSign(lane_ids=[3], position=np.array([-8.75, -1.75], dtype=np.float32))],
    )
    b = synth.SceneBuilder(map_data)
    b.add_agent(synth.route(0, "straight"), synth.stop_then_go(5.0, 2.0, 4.0, 2.0, 5.0), 15.0)
    b.add_agent(synth.route(1, "straight"), synth.constant_speed(8.0), 0.0)
    scn = b.build()
    reg = _region_at(scn, synth.crossing_conflict_point())
    _, a = _assess(scn, region=reg)
    assert Evidence.SUBJECT_STOPPED in a.evidence

    # The sign on the subject's own lane explains a normal short stop, but the
    # excess waiting after the normal wait is evidence.
    def own_sign(wait_s: float):
        md = replace(
            _map(),
            stop_signs=[StopSign(lane_ids=[1], position=np.array([-8.75, -1.75], dtype=np.float32))],
        )
        bb = synth.SceneBuilder(md)
        bb.add_agent(
            synth.route(0, "straight"), synth.stop_then_go(5.0, 2.0, wait_s, 2.0, 5.0), 15.0
        )
        bb.add_agent(synth.route(1, "straight"), synth.constant_speed(4.0), 0.0)
        s = bb.build()
        return s, _region_at(s, synth.crossing_conflict_point())

    s_short, reg_s = own_sign(0.8)
    _, a_short = _assess(s_short, region=reg_s)
    assert Evidence.SUBJECT_STOPPED not in a_short.evidence
    assert a_short.rejected.get(Evidence.SUBJECT_STOPPED) in (
        evidence.RejectionReason.STOP_SIGN,
        evidence.RejectionReason.LAUNCHING,
        evidence.RejectionReason.WAIT_TOO_SHORT,
    )
    s_long, reg_l = own_sign(4.0)
    _, a_long = _assess(s_long, region=reg_l)
    assert Evidence.SUBJECT_STOPPED in a_long.evidence


def test_leader_only_while_following_and_later_wait_counts():
    r = synth.route(0, "straight")
    b = synth.SceneBuilder(_map())
    b.add_agent(r, synth.stop_and_wait(8.0, 2.0), 0.0)
    b.add_agent(r, synth.stop_and_wait(8.0, 2.0), 12.0)
    b.add_agent(synth.route(1, "straight"), synth.constant_speed(8.0), 0.0)
    scn = b.build()
    reg = _region_at(scn, synth.crossing_conflict_point())
    _, a = _assess(scn, subject=0, opponent=2, region=reg)
    assert Evidence.SUBJECT_STOPPED not in a.evidence
    assert a.rejected.get(Evidence.SUBJECT_STOPPED) is evidence.RejectionReason.LEADER
    # Once the leader's observations end, waiting continues as evidence.
    valid = np.ones(91, dtype=bool)
    valid[41:] = False
    b2 = synth.SceneBuilder(_map())
    b2.add_agent(r, synth.stop_and_wait(8.0, 2.0), 0.0)
    b2.add_agent(r, synth.stop_and_wait(8.0, 2.0), 12.0, valid=valid)
    b2.add_agent(np.array([[1.75, -70.0], [1.75, 60.0]]), synth.constant_speed(8.0), 0.0)
    scn2 = b2.build()
    reg2 = _region_at(scn2, synth.crossing_conflict_point())
    _, a2 = _assess(scn2, subject=0, opponent=2, region=reg2)
    assert Evidence.SUBJECT_STOPPED in a2.evidence
    # Evidence and details carry the interval and explanations.
    f = a2.findings[Evidence.SUBJECT_STOPPED]
    assert f.details and any(d.accepted for d in f.details)


def test_opponent_as_same_lane_leader_does_not_count():
    # Subject follows the conflict opponent in the same lane and slows with it.
    r = synth.route(0, "straight")
    b = synth.SceneBuilder(_map())
    b.add_agent(r, synth.stop_then_go(6.0, 2.0, 0.5, 2.0, 6.0), 14.0)
    b.add_agent(r, synth.stop_then_go(6.0, 2.0, 0.5, 2.0, 6.0), 22.0)
    scn = b.build()
    reg = _region_at(scn, np.array([10.0, -1.75]), 2.0)
    ctx = _ctx(scn)
    route = np.asarray(r, dtype=np.float64) - scn.origin[:2]
    a = evidence.assess_opponent(ctx, 0, 1, reg, subject_route=route, opponent_route=route)
    assert Evidence.SUBJECT_DECEL not in a.evidence
    assert Evidence.SUBJECT_STOPPED not in a.evidence


def test_pedestrian_waits_for_car_but_signal_wait_is_explained():
    def build(with_signal: bool):
        b = synth.SceneBuilder(_map())
        b.add_agent(
            synth.route(0, "straight"),
            synth.constant_speed(6.0),
            20.0,
            track_id=100,
        )
        b.add_agent(
            np.array([[7.0, -6.0], [7.0, 5.0]]),
            synth.accelerate_from_rest(1.0, 1.2, delay=2.5),
            0.0,
            agent_type=AgentType.PEDESTRIAN,
            length=0.6,
            width=0.6,
            track_id=200,
        )
        if with_signal:
            b.set_signal(
                synth.cross_lane_ids(0)["incoming"],
                np.full(91, int(SignalState.GO), dtype=np.int8),
            )
        return b.build()

    scn = build(False)
    region = _region_at(scn, np.array([7.0, -1.75]), 1.0)
    ctx = _ctx(scn)
    a = evidence.assess_opponent(ctx, 0, 1, region)
    assert Evidence.OPPONENT_STOPPED in a.evidence
    f = a.findings[Evidence.OPPONENT_STOPPED]
    assert f.accepted and f.wait_for_opponent_s is not None

    scn_sig = build(True)
    region_sig = _region_at(scn_sig, np.array([7.0, -1.75]), 1.0)
    ctx_sig = _ctx(scn_sig)
    a_sig = evidence.assess_opponent(ctx_sig, 0, 1, region_sig)
    assert Evidence.OPPONENT_STOPPED not in a_sig.evidence
    assert (
        a_sig.rejected.get(Evidence.OPPONENT_STOPPED)
        is evidence.RejectionReason.PEDESTRIAN_SIGNAL
    )


def _signal_short_pet_scene(*, red_until: int, delay: float = 3.0, opp_s0: float = 18.0):
    b = synth.SceneBuilder(_map())
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(8.0), 0.0)
    b.add_agent(
        synth.route(1, "straight"),
        synth.accelerate_from_rest(2.0, 8.0, delay=delay),
        opp_s0,
    )
    red = np.full(91, 4, dtype=np.int8)
    red[red_until:] = 6
    b.set_signal(synth.cross_lane_ids(1)["incoming"], red)
    scn = b.build()
    except_reg = _region_at(scn, synth.crossing_conflict_point())
    return scn, except_reg


def test_short_pet_requires_actual_passage_and_is_not_signal_timed():
    # PET < 3 s and no behavioural change -> short_pet only.
    scn = _cross_scene(synth.constant_speed(5.0), synth.constant_speed(8.0), oy=-31.0)
    _, a = _assess(scn)
    assert a.pet is not None and 0 < a.pet < 3.0
    assert a.evidence == [Evidence.SHORT_PET]

    # PET >= 3 s -> no evidence.
    scn2 = _cross_scene(synth.constant_speed(5.0), synth.constant_speed(8.0), oy=-55.0)
    _, a2 = _assess(scn2)
    assert a2.evidence == []

    # Opponent never actually enters the region -> no same-place PET.
    scn4 = _cross_scene(synth.constant_speed(5.0), synth.stop_and_wait(4.0, 1.5), oy=-12.0)
    ctx4 = _ctx(scn4)
    a4 = evidence.assess_opponent(
        ctx4, 0, 1, REGION, opponent_route=np.array([[10.0, -12.0], [10.0, 50.0]])
    )
    assert a4.opponent_interval is not None
    assert a4.opponent_interval.actual is False
    assert a4.opponent_interval.start_basis == "predicted"
    assert Evidence.SHORT_PET not in a4.evidence
    assert a4.rejected.get(Evidence.SHORT_PET) is evidence.RejectionReason.INFERRED_ONLY


def test_short_pet_is_signal_timed_only_when_later_side_held_until_exit():
    # Subject passes first (exit step ~45); opponent is held by recorded red
    # until step 40 (within 0.5 s of the subject's exit) and then enters.
    scn, reg = _signal_short_pet_scene(red_until=35)
    _, a = _assess(scn, region=reg)
    assert a.pet is not None and 0.0 < a.pet < 3.0
    assert Evidence.SHORT_PET not in a.evidence
    assert a.rejected.get(Evidence.SHORT_PET) is evidence.RejectionReason.SIGNAL

    # The 0.5 s margin is a threshold: a slightly shorter margin no longer
    # explains the same PET because the red stopped/deceleration ended before
    # the first side's exit minus the margin.
    cfg = evidence.EvidenceConfig(short_pet_signal_margin_s=0.45)
    _, a_short = _assess(scn, region=reg, config=cfg)
    assert Evidence.SHORT_PET in a_short.evidence


def test_short_pet_not_signal_timed_by_early_red_first_side_red_or_stop_sign():
    # Existing case: opponent launched while red was still recorded, but its
    # red-caused stop/deceleration ended at step ~15, long before the subject
    # left the region (~step 45).  The gap is not signal-timed.
    b = synth.SceneBuilder(_map())
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(8.0), 0.0)
    b.add_agent(synth.route(1, "straight"), synth.accelerate_from_rest(2.0, 8.0, delay=0.5), -12.0)
    red = np.full(91, 4, dtype=np.int8)
    red[20:] = 6
    b.set_signal(synth.cross_lane_ids(1)["incoming"], red)
    scn = b.build()
    reg = _region_at(scn, synth.crossing_conflict_point())
    _, a = _assess(scn, region=reg)
    assert a.eligibility_rejection is None
    assert Evidence.SHORT_PET in a.evidence
    assert a.rejected.get(Evidence.SHORT_PET) is None

    # Red on the side that passed first does not explain the PET.
    b2 = synth.SceneBuilder(_map())
    b2.add_agent(
        synth.route(0, "straight"),
        synth.stop_then_go(6.0, 2.0, 0.5, 2.0, 6.0),
        14.0,
    )
    b2.add_agent(synth.route(1, "straight"), synth.constant_speed(7.0), -30.0)
    red2 = np.full(91, 4, dtype=np.int8)
    red2[30:] = 6
    b2.set_signal(synth.cross_lane_ids(0)["incoming"], red2)
    scn2 = b2.build()
    reg2 = _region_at(scn2, synth.crossing_conflict_point())
    a2 = evidence.assess_opponent(
        _ctx(scn2),
        0,
        1,
        reg2,
        subject_route=np.asarray(synth.route(0, "straight"), dtype=np.float64)
        - scn2.origin[:2],
        opponent_route=np.asarray(synth.route(1, "straight"), dtype=np.float64)
        - scn2.origin[:2],
    )
    assert a2.pet is not None and 0.0 < a2.pet < 3.0
    assert Evidence.SHORT_PET in a2.evidence
    assert a2.rejected.get(Evidence.SHORT_PET) is None

    # A stop sign on the later side does not explain a short PET either.
    b3 = synth.SceneBuilder(_map(with_stop_signs=True))
    b3.add_agent(synth.route(0, "straight"), synth.constant_speed(8.0), 0.0)
    b3.add_agent(synth.route(1, "straight"), synth.accelerate_from_rest(2.0, 8.0, delay=3.0), 18.0)
    scn3 = b3.build()
    reg3 = _region_at(scn3, synth.crossing_conflict_point())
    _, a3 = _assess(scn3, region=reg3)
    assert a3.pet is not None and 0.0 < a3.pet < 3.0
    assert Evidence.SHORT_PET in a3.evidence
    assert a3.rejected.get(Evidence.SHORT_PET) is not evidence.RejectionReason.STOP_SIGN


def test_passed_before_and_outcome_use_actual_passage():
    scn2 = synth.PREBUILT["left_turn_waits_for_oncoming"]()
    scn2 = replace(scn2, map=replace(scn2.map, stop_signs=[]))
    ctx2 = _ctx(scn2)
    cs2 = conflict.find_conflicts(scn2, 0, paths=ctx2.future_paths)
    a2 = evidence.assess_opponent(ctx2, 0, cs2[0].opponent, cs2[0].region)
    assert a2.passed_before_subject is True
    assert evidence.summarize([a2]).outcome is Outcome.YIELDED


def test_opponent_held_at_red_is_not_conflict():
    b = synth.SceneBuilder(_map())
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(8.0), 0.0)
    b.add_agent(synth.route(1, "straight"), synth.stop_and_wait(5.0, 2.0), 0.0)
    b.set_signal(synth.cross_lane_ids(1)["incoming"], np.full(91, 4, dtype=np.int8))
    scn = b.build()
    reg = _region_at(scn, synth.crossing_conflict_point())
    _, a = _assess(scn, region=reg)
    assert a.eligibility_rejection is evidence.RejectionReason.OPPONENT_HELD_BY_SIGNAL
    assert a.conflict_runs == [] and a.evidence == []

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
    from womomine.evidence import OpponentAssessment, PassageInterval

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
    a_next.evidence = []
    a_later.evidence = []
    s2 = evidence.summarize([a_prev])
    assert [o.id for o in s2.opponents] == [1]
    assert s2.accepted_gap is None
    assert s2.rejected_gaps == 1
