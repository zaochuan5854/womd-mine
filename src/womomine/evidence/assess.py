"""Per-opponent evidence assessment (spec 3.2-3.6)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from womomine import behavior, kinematics
from womomine.events import Evidence, YieldEvidence
from womomine.geometry import true_runs
from womomine.types import AgentType, Scenario

from .causes import (
    evaluate,
    launch_mask,
    other_opponent_mask,
    signal_explained_mask,
    signal_masks,
    stop_sign_mask,
)
from .difficulty import max_decel_value, min_ttc, required_decel, virtual_arrival
from .passage import (
    aborted_state,
    agent_geometry,
    condition_mask,
    extract_points,
    order_and_pet,
    passage_interval,
    paths_overlap,
    region_polygon,
)
from .types import (
    DEFAULT_CONFIG,
    N_STEPS,
    EvidenceConfig,
    OpponentAssessment,
    RejectionReason,
    _bcfg,
)


def assess_opponent(
    ctx: Any,
    subject: int,
    opponent: int,
    region: Any,
    *,
    subject_route: Any = None,
    opponent_route: Any = None,
    context_opponents: Sequence[Any] = (),
    config: EvidenceConfig = DEFAULT_CONFIG,
) -> OpponentAssessment:
    """Assess evidence for one opponent in one conflict region (spec 3.2-3.6)."""
    cfg = config
    scenario: Scenario = ctx.scenario
    agents = scenario.agents
    interp = ctx.interp
    region_poly = region_polygon(region)
    subject = int(subject)
    opponent = int(opponent)
    subject_route_pts = extract_points(subject_route)
    opponent_route_pts = extract_points(opponent_route)
    region_arr = np.asarray(region_poly.exterior.coords[:-1], dtype=np.float64)
    result = OpponentAssessment(
        subject=subject,
        opponent=opponent,
        opponent_id=int(agents.ids[opponent]),
        subject_id=int(agents.ids[subject]),
        object_type=AgentType(int(agents.types[opponent])),
        region=region_arr,
    )
    speed_s = np.asarray(
        kinematics.speed(interp.vel[subject], interp.valid[subject]), dtype=np.float64
    )
    speed_o = np.asarray(
        kinematics.speed(interp.vel[opponent], interp.valid[opponent]), dtype=np.float64
    )
    accel_all = np.asarray(
        kinematics.longitudinal_acceleration(interp, window_s=cfg.decel_window_s, dt=cfg.dt),
        dtype=np.float64,
    )
    accel_s = accel_all[subject] if accel_all.ndim == 2 else accel_all
    accel_o = accel_all[opponent] if accel_all.ndim == 2 else accel_all
    valid_s = np.asarray(interp.valid[subject], dtype=bool)
    valid_o = np.asarray(interp.valid[opponent], dtype=bool)
    result.subject_slow_intervals = behavior.slow_intervals(interp, subject, _bcfg(cfg))
    result.subject_decel_intervals = behavior.decel_intervals(interp, subject, _bcfg(cfg))
    result.subject_stop_intervals = true_runs(
        valid_s & np.isfinite(speed_s) & (speed_s < cfg.stop_speed_mps)
    )
    result.opponent_slow_intervals = behavior.slow_intervals(interp, opponent, _bcfg(cfg))
    result.opponent_decel_intervals = behavior.decel_intervals(interp, opponent, _bcfg(cfg))
    result.subject_max_decel = max_decel_value(accel_s, valid_s)
    result.max_decel = max_decel_value(accel_o, valid_o)
    inside_s, dist_s = agent_geometry(interp, agents, subject, region_poly, cfg)
    inside_o, dist_o = agent_geometry(interp, agents, opponent, region_poly, cfg)
    subj_pass = passage_interval(
        interp, agents, subject, region_poly, inside_s, subject_route_pts, cfg
    )
    opp_pass = passage_interval(
        interp, agents, opponent, region_poly, inside_o, opponent_route_pts, cfg
    )
    result.subject_interval = subj_pass
    result.opponent_interval = opp_pass
    overlap = paths_overlap(agents, subject, opponent, subject_route_pts, opponent_route_pts, cfg)
    if overlap is False:
        result.eligibility_rejection = RejectionReason.NO_PATH_OVERLAP
        for ev in Evidence:
            result.rejected[ev] = RejectionReason.NO_PATH_OVERLAP
        return result
    cond_s = condition_mask(
        interp, subject, inside_s, dist_s, subj_pass, region_poly, cfg, is_subject=True
    )
    cond_o = condition_mask(
        interp, opponent, inside_o, dist_o, opp_pass, region_poly, cfg, is_subject=False
    )
    both = cond_s & cond_o & valid_s & valid_o
    need = int(np.ceil(cfg.min_conflict_s / cfg.dt - 1e-09))
    runs = [(a, b) for a, b in true_runs(both) if b - a + 1 >= max(1, need)]
    result.conflict_runs = runs
    result.t_start = float(runs[0][0]) if runs else None
    red_s, _green_s = signal_masks(ctx, subject)
    red_o, _green_o = (
        signal_masks(ctx, opponent)
        if int(agents.types[opponent]) == int(AgentType.VEHICLE)
        else (np.zeros(N_STEPS, dtype=bool), np.zeros(N_STEPS, dtype=bool))
    )
    red_explained_s = signal_explained_mask(red_s, cfg)
    red_explained_o = signal_explained_mask(red_o, cfg)
    subject_clear = (
        subj_pass.actual_exit
        if subj_pass is not None and subj_pass.actual_exit is not None
        else float(N_STEPS - 1)
    )
    opp_red_stopped = (
        red_o & valid_o & np.isfinite(speed_o) & (speed_o < cfg.stop_speed_mps)
        if int(agents.types[opponent]) == int(AgentType.VEHICLE)
        else np.zeros(N_STEPS, dtype=bool)
    )
    held = False
    if np.any(opp_red_stopped):
        for a, b in true_runs(opp_red_stopped):
            if (
                a <= subject_clear + 1e-09
                and b >= subject_clear - 1e-09
                and (b - a) * cfg.dt >= cfg.min_conflict_s - 1e-09
            ):
                held = True
                break
    if held:
        result.eligibility_rejection = RejectionReason.OPPONENT_HELD_BY_SIGNAL
        result.conflict_runs = []
        result.t_start = None
        for ev in Evidence:
            result.rejected[ev] = RejectionReason.OPPONENT_HELD_BY_SIGNAL
        return result
    if not runs:
        result.eligibility_rejection = RejectionReason.NO_CONFLICT
        reason = RejectionReason.NO_CONFLICT
        if (
            opp_pass is not None
            and opp_pass.end_basis == "observed"
            and (opp_pass.end is not None)
            and (subj_pass is None or subj_pass.actual_enter is None)
        ):
            reason = RejectionReason.OPPONENT_ALREADY_CLEARED
        for ev in Evidence:
            result.rejected[ev] = reason
        return result
    grace_steps = int(round(cfg.reaction_grace_s / cfg.dt))
    window = np.zeros(N_STEPS, dtype=bool)
    for a, b in runs:
        window[a : min(N_STEPS - 1, b + grace_steps) + 1] = True
    last_window = max(np.flatnonzero(window).tolist()) if np.any(window) else -1
    passed, pet = order_and_pet(subj_pass, opp_pass, cfg.dt)
    result.passed_before_subject = passed
    result.pet = pet
    s_enter = subj_pass.actual_enter if subj_pass is not None else None
    o_enter = opp_pass.actual_enter if opp_pass is not None else None
    o_exit = opp_pass.actual_exit if opp_pass is not None else None
    launch_s = launch_mask(speed_s, valid_s, cfg)
    launch_o = launch_mask(speed_o, valid_o, cfg)
    stop_s = stop_sign_mask(ctx, subject, interp, cfg)
    stop_o = stop_sign_mask(ctx, opponent, interp, cfg)
    leader_s = behavior.leader_explained_mask(
        scenario, subject, config=_bcfg(cfg), route=subject_route
    )
    leader_o = behavior.leader_explained_mask(
        scenario, opponent, config=_bcfg(cfg), route=opponent_route
    )
    other_s = other_opponent_mask(
        ctx, subject, opponent, region_poly, opp_pass, context_opponents, cfg
    )
    slow_mask_s = valid_s & np.isfinite(speed_s) & (speed_s < cfg.slow_speed_mps)
    decel_mask_s = valid_s & np.isfinite(accel_s) & (accel_s <= -cfg.decel_mps2)
    opp_slow_thr = (
        cfg.slow_speed_mps
        if int(agents.types[opponent]) == int(AgentType.VEHICLE)
        else cfg.stop_speed_mps
    )
    slow_mask_o = valid_o & np.isfinite(speed_o) & (speed_o < opp_slow_thr)
    decel_mask_o = valid_o & np.isfinite(accel_o) & (accel_o <= -cfg.decel_mps2)
    t_steps = np.arange(N_STEPS, dtype=np.float64)
    base_s_slow = valid_s & (t_steps < s_enter - 1e-09 if s_enter is not None else True)
    base_o_slow = valid_o & (t_steps < o_enter - 1e-09 if o_enter is not None else True)

    def _outside(raw_mask: np.ndarray, base: np.ndarray, opp_exit: float | None) -> RejectionReason:
        raw = raw_mask & base
        if not np.any(raw):
            return RejectionReason.OUTSIDE_CONFLICT
        steps = np.flatnonzero(raw)
        if opp_exit is not None and int(steps.min()) > opp_exit + 1e-09:
            return RejectionReason.OPPONENT_ALREADY_CLEARED
        if int(steps.min()) > last_window:
            return RejectionReason.OUTSIDE_CONFLICT
        return RejectionReason.OUTSIDE_CONFLICT

    slow_s_base = base_s_slow
    subj_slow_eval = evaluate(
        slow_mask_s,
        slow_s_base,
        window,
        [
            (RejectionReason.RED_SIGNAL, red_explained_s),
            (RejectionReason.STOP_SIGN, stop_s),
            (RejectionReason.LAUNCHING, launch_s),
            (RejectionReason.LEADER, leader_s),
            (RejectionReason.OTHER_OPPONENT, other_s),
        ],
        cfg.slow_min_s,
        cfg,
        _outside(slow_mask_s, slow_s_base, o_exit),
    )
    if subj_slow_eval is not None:
        ok, accepted_runs, reason = subj_slow_eval
        if ok:
            result.evidence.append(Evidence.SUBJECT_STOPPED)
            wait_steps = sum((b - a + 1 for a, b in accepted_runs))
            result.wait_time = float(max(0.0, wait_steps * cfg.dt))
            for a, _b in accepted_runs:
                result.t_decision_candidates.append(int(a))
                for t in range(a, N_STEPS):
                    if (
                        valid_s[t]
                        and np.isfinite(speed_s[t])
                        and (speed_s[t] >= cfg.slow_speed_mps)
                    ):
                        result.t_decision_candidates.append(int(t))
                        break
        elif reason is not None:
            result.rejected[Evidence.SUBJECT_STOPPED] = reason
    subj_decel_eval = evaluate(
        decel_mask_s,
        valid_s,
        window,
        [
            (RejectionReason.RED_SIGNAL, red_explained_s),
            (RejectionReason.STOP_SIGN, stop_s),
            (RejectionReason.LEADER, leader_s),
            (RejectionReason.OTHER_OPPONENT, other_s),
        ],
        0.0,
        cfg,
        _outside(decel_mask_s, valid_s, o_exit),
    )
    if subj_decel_eval is not None:
        ok, accepted_runs, reason = subj_decel_eval
        if ok:
            result.evidence.append(Evidence.SUBJECT_DECEL)
            for a, _b in accepted_runs:
                result.t_decision_candidates.append(int(a))
        elif reason is not None:
            result.rejected[Evidence.SUBJECT_DECEL] = reason
    opp_slow_eval = evaluate(
        slow_mask_o,
        base_o_slow,
        window,
        [
            (RejectionReason.RED_SIGNAL, red_explained_o),
            (RejectionReason.STOP_SIGN, stop_o),
            (RejectionReason.LAUNCHING, launch_o),
            (RejectionReason.LEADER, leader_o),
        ],
        cfg.slow_min_s,
        cfg,
        _outside(slow_mask_o, base_o_slow, o_exit),
    )
    if opp_slow_eval is not None:
        ok, _runs_o, reason = opp_slow_eval
        if ok:
            result.evidence.append(Evidence.OPPONENT_STOPPED)
        elif reason is not None:
            result.rejected[Evidence.OPPONENT_STOPPED] = reason
    opp_decel_eval = evaluate(
        decel_mask_o,
        valid_o,
        window,
        [
            (RejectionReason.RED_SIGNAL, red_explained_o),
            (RejectionReason.STOP_SIGN, stop_o),
            (RejectionReason.LEADER, leader_o),
        ],
        0.0,
        cfg,
        _outside(decel_mask_o, valid_o, o_exit),
    )
    if opp_decel_eval is not None:
        ok, _runs_o, reason = opp_decel_eval
        if ok:
            result.evidence.append(Evidence.OPPONENT_DECEL)
        elif reason is not None:
            result.rejected[Evidence.OPPONENT_DECEL] = reason
    if pet is not None and pet < cfg.short_pet_s - 1e-09:
        opp_arrival_delayed_by_signal = False
        if o_enter is not None:
            lo = max(0, int(np.floor(o_enter)) - int(round(3.0 / cfg.dt)))
            hi = min(N_STEPS - 1, int(np.ceil(o_enter)))
            if np.any(red_o[lo : hi + 1] & (speed_o[lo : hi + 1] < cfg.slow_speed_mps)):
                opp_arrival_delayed_by_signal = True
            if np.any(stop_o[lo : hi + 1] & (speed_o[lo : hi + 1] < cfg.slow_speed_mps)):
                result.rejected[Evidence.SHORT_PET] = RejectionReason.STOP_SIGN
                opp_arrival_delayed_by_signal = True
        subject_signal_delay: RejectionReason | None = None
        if s_enter is not None:
            pre_hi = min(N_STEPS - 1, int(np.floor(s_enter)))
            pre = np.arange(0, pre_hi + 1)
            slow_pre = slow_mask_s[pre]
            if np.any(slow_pre):
                if np.all(red_explained_s[pre][slow_pre]):
                    subject_signal_delay = RejectionReason.RED_SIGNAL
                elif np.all(stop_s[pre][slow_pre]):
                    subject_signal_delay = RejectionReason.STOP_SIGN
        for ev_op in (Evidence.OPPONENT_STOPPED, Evidence.OPPONENT_DECEL):
            rr = result.rejected.get(ev_op)
            if rr in (RejectionReason.RED_SIGNAL, RejectionReason.STOP_SIGN):
                opp_arrival_delayed_by_signal = True
                if Evidence.SHORT_PET not in result.rejected:
                    result.rejected[Evidence.SHORT_PET] = rr
        if opp_arrival_delayed_by_signal:
            if Evidence.SHORT_PET not in result.rejected:
                result.rejected[Evidence.SHORT_PET] = RejectionReason.RED_SIGNAL
        elif subject_signal_delay is not None:
            result.rejected[Evidence.SHORT_PET] = subject_signal_delay
        elif (
            subj_pass is not None
            and opp_pass is not None
            and (subj_pass.start_basis != "observed" or opp_pass.start_basis != "observed")
        ):
            result.rejected[Evidence.SHORT_PET] = RejectionReason.INFERRED_ONLY
        else:
            result.evidence.append(Evidence.SHORT_PET)
    else:
        reason_sp = None
        if pet is None and subj_pass is not None and (opp_pass is not None):
            reason_sp = RejectionReason.INFERRED_ONLY
        elif pet is not None and pet >= cfg.short_pet_s - 1e-09 and not np.any(window):
            reason_sp = RejectionReason.OUTSIDE_CONFLICT
        if reason_sp is not None:
            result.rejected[Evidence.SHORT_PET] = reason_sp
    aborted, abort_step = aborted_state(interp, subject, subj_pass, subject_route_pts, cfg)
    if aborted:
        result.aborted = True
        in_window = abort_step is not None and (
            int(abort_step) <= last_window
            and any((a <= int(abort_step) <= b + grace_steps for a, b in runs))
        )
        if not in_window and abort_step is not None:
            result.rejected[Evidence.ABORTED] = RejectionReason.OUTSIDE_CONFLICT
        else:
            result.evidence.append(Evidence.ABORTED)
    found = set(result.evidence)
    result.evidence = [ev for ev in Evidence if ev in found]
    result.rejected = {ev: reason for ev, reason in result.rejected.items() if ev not in found}
    if passed is True and (Evidence.SUBJECT_STOPPED in found or Evidence.SUBJECT_DECEL in found):
        opp_target = opp_pass.start if opp_pass is not None and opp_pass.start is not None else None
        virtual = virtual_arrival(
            ctx, subject, float(runs[0][0]), region_poly, subject_route_pts, cfg
        )
        if virtual is None or opp_target is None:
            result.yield_evidence = YieldEvidence.WEAK
        elif virtual <= float(opp_target) + cfg.yield_overlap_s / cfg.dt + 1e-06:
            result.yield_evidence = YieldEvidence.STRONG
        else:
            result.yield_evidence = YieldEvidence.WEAK
    target = None
    if o_exit is not None:
        target = o_exit
    elif o_enter is not None:
        target = o_enter
    result.required_decel = required_decel(
        ctx, subject, region_poly, float(runs[0][0]), target, subject_route_pts, cfg
    )
    lo_ttc = max(0, int(runs[0][0]) - 10)
    hi_ttc = min(N_STEPS - 1, int(runs[-1][1]) + 15)
    result.min_ttc = min_ttc(interp, agents, subject, opponent, lo_ttc, hi_ttc, cfg)
    if s_enter is not None:
        result.t_decision_candidates.append(int(round(s_enter)))
    result.t_decision_candidates = sorted(
        {int(t) for t in result.t_decision_candidates if 0 <= int(t) < N_STEPS}
    )
    if result.wait_time is None:
        result.wait_time = 0.0
    return result
