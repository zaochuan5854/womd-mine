"""Per-opponent evidence assessment (spec 3.2-3.6): assemble motion, timing and rules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from womomine.events import Evidence, YieldEvidence
from womomine.geometry import true_runs
from womomine.speed_phases import PhaseKind
from womomine.types import AgentType, Scenario

from .difficulty import max_decel_value, min_ttc, required_decel, virtual_arrival
from .motion import agent_motion, pair_leader_mask
from .passage import extract_points, region_polygon
from .rules import aborted, braked, short_pet, side_facts, waited
from .timing import pair_timing, passage_usage
from .types import (
    DEFAULT_CONFIG,
    N_STEPS,
    EvidenceConfig,
    OpponentAssessment,
    RejectionReason,
)


def _phase_intervals(
    ctx: Any, agent: int, motion: Any, low: bool = True
) -> list[tuple[int, int, float]]:
    threshold = 2.0
    if not low:
        mask = motion.braking
        intervals: list[tuple[int, int, float]] = []
        for phase in motion.phases:
            if phase.kind != PhaseKind.SLOWING:
                continue
            a = max(0, int(phase.t_start))
            b = min(N_STEPS - 1, int(phase.t_end))
            if b >= a:
                intervals.append((a, b, float(phase.accel)))
        return intervals
    mask = motion.valid & np.isfinite(motion.speed) & (motion.speed < threshold)
    out: list[tuple[int, int, float]] = []
    for a, b in true_runs(mask):
        if (b - a) * 0.1 < 1.0 - 1e-9:
            continue
        vals = motion.speed[a : b + 1]
        vals = vals[np.isfinite(vals)]
        out.append((int(a), int(b), float(np.min(vals)) if vals.size else 0.0))
    return out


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
    motion_s = agent_motion(ctx, subject, subject_route_pts, cfg)
    motion_o = agent_motion(ctx, opponent, opponent_route_pts, cfg)

    result.subject_slow_intervals = _phase_intervals(ctx, subject, motion_s, low=True)
    result.subject_decel_intervals = _phase_intervals(ctx, subject, motion_s, low=False)
    result.subject_stop_intervals = true_runs(
        motion_s.valid & np.isfinite(motion_s.speed) & (motion_s.speed < cfg.stop_speed_mps)
    )
    result.opponent_slow_intervals = _phase_intervals(ctx, opponent, motion_o, low=True)
    result.opponent_decel_intervals = _phase_intervals(ctx, opponent, motion_o, low=False)

    timing = pair_timing(
        ctx,
        subject,
        opponent,
        region_arr,
        subject_route_pts,
        opponent_route_pts,
        cfg,
    )
    result.subject_interval = timing.subject
    result.opponent_interval = timing.opponent
    result.subject_max_decel = max_decel_value(
        motion_s.accel, motion_s.valid & timing.window
    )
    result.max_decel = max_decel_value(motion_o.accel, motion_o.valid & timing.window)
    result.exit_basis = passage_usage(timing, "opponent").exit_basis
    if timing.rejection == RejectionReason.NO_PATH_OVERLAP:
        result.eligibility_rejection = RejectionReason.NO_PATH_OVERLAP
        for ev in Evidence:
            result.rejected[ev] = RejectionReason.NO_PATH_OVERLAP
        return result
    if timing.rejection == RejectionReason.OPPONENT_HELD_BY_SIGNAL:
        result.eligibility_rejection = RejectionReason.OPPONENT_HELD_BY_SIGNAL
        result.conflict_runs = []
        result.t_start = None
        for ev in Evidence:
            result.rejected[ev] = RejectionReason.OPPONENT_HELD_BY_SIGNAL
        return result
    runs = list(timing.conflict_runs)
    if (
        timing.rejection
        in (
            RejectionReason.NO_CONFLICT,
            RejectionReason.OPPONENT_ALREADY_CLEARED,
        )
        or not runs
    ):
        result.eligibility_rejection = RejectionReason.NO_CONFLICT
        reason = (
            timing.rejection
            if timing.rejection == RejectionReason.OPPONENT_ALREADY_CLEARED
            else RejectionReason.NO_CONFLICT
        )
        for ev in Evidence:
            result.rejected[ev] = reason
        return result
    result.conflict_runs = runs
    result.t_start = float(runs[0][0])
    result.passed_before_subject = timing.opponent_first
    result.pet = timing.pet

    leader_s_mask = pair_leader_mask(motion_s, opponent)
    leader_o_mask = pair_leader_mask(motion_o, subject)
    subject_side = side_facts(
        ctx,
        subject,
        motion_s,
        timing,
        is_opponent=False,
        leader_mask=leader_s_mask,
        config=cfg,
    )
    opponent_side = side_facts(
        ctx,
        opponent,
        motion_o,
        timing,
        is_opponent=True,
        leader_mask=leader_o_mask,
        config=cfg,
    )

    findings: dict[Evidence, Any] = {}
    accepted: list[Evidence] = []

    finding = waited(subject_side)
    findings[Evidence.SUBJECT_STOPPED] = finding
    if finding.accepted:
        accepted.append(Evidence.SUBJECT_STOPPED)
        result.wait_time = float(finding.wait_for_opponent_s or 0.0)
        for a, b in finding.runs:
            result.t_decision_candidates.append(int(a))
            for t in range(int(b) + 1, N_STEPS):
                if motion_s.valid[t] and np.isfinite(motion_s.speed[t]) and (
                    motion_s.speed[t] >= min(cfg.slow_speed_mps, cfg.walk_stopped_mps + 0.5)
                ):
                    result.t_decision_candidates.append(int(t))
                    break
    elif finding.rejection is not None:
        result.rejected[Evidence.SUBJECT_STOPPED] = finding.rejection

    finding = braked(subject_side)
    findings[Evidence.SUBJECT_DECEL] = finding
    if finding.accepted:
        accepted.append(Evidence.SUBJECT_DECEL)
        best_accel = min(
            (
                d.accel_mps2
                for d in finding.details
                if d.accepted and d.accel_mps2 is not None
            ),
            default=None,
        )
        if best_accel is not None:
            result.subject_evidence_max_decel = float(best_accel)
        for a, _b in finding.runs:
            result.t_decision_candidates.append(int(a))
    elif finding.rejection is not None:
        result.rejected[Evidence.SUBJECT_DECEL] = finding.rejection

    finding = waited(opponent_side)
    findings[Evidence.OPPONENT_STOPPED] = finding
    if finding.accepted:
        accepted.append(Evidence.OPPONENT_STOPPED)
        if result.wait_time is None:
            result.wait_time = float(finding.wait_for_opponent_s or 0.0)
        for a, _b in finding.runs:
            result.t_decision_candidates.append(int(a))
    elif finding.rejection is not None:
        result.rejected[Evidence.OPPONENT_STOPPED] = finding.rejection

    finding = braked(opponent_side)
    findings[Evidence.OPPONENT_DECEL] = finding
    if finding.accepted:
        accepted.append(Evidence.OPPONENT_DECEL)
        best_accel = min(
            (
                d.accel_mps2
                for d in finding.details
                if d.accepted and d.accel_mps2 is not None
            ),
            default=None,
        )
        if best_accel is not None:
            result.opponent_evidence_max_decel = float(best_accel)
    elif finding.rejection is not None:
        result.rejected[Evidence.OPPONENT_DECEL] = finding.rejection

    finding = short_pet(subject_side, motion_o)
    findings[Evidence.SHORT_PET] = finding
    if finding.accepted:
        accepted.append(Evidence.SHORT_PET)
    elif finding.rejection is not None:
        result.rejected[Evidence.SHORT_PET] = finding.rejection

    result.aborted = timing.gave_up_step is not None
    finding = aborted(subject_side)
    findings[Evidence.ABORTED] = finding
    if finding.accepted:
        accepted.append(Evidence.ABORTED)
    elif finding.rejection is not None:
        result.rejected[Evidence.ABORTED] = finding.rejection

    result.findings = findings
    result.evidence = [ev for ev in Evidence if ev in set(accepted)]
    result.rejected = {
        ev: reason for ev, reason in result.rejected.items() if ev not in accepted
    }

    found = set(result.evidence)
    if timing.opponent_first is True and (
        Evidence.SUBJECT_STOPPED in found or Evidence.SUBJECT_DECEL in found
    ):
        opp_usage = passage_usage(timing, "opponent")
        opp_target = (
            timing.opponent.start
            if timing.opponent is not None and timing.opponent.start is not None
            else opp_usage.enter
        )
        virtual = virtual_arrival(
            ctx, subject, float(runs[0][0]), region_poly, subject_route_pts, cfg
        )
        if virtual is None or opp_target is None:
            result.yield_evidence = YieldEvidence.WEAK
        elif virtual <= float(opp_target) + cfg.yield_overlap_s / cfg.dt + 1e-06:
            result.yield_evidence = YieldEvidence.STRONG
        else:
            result.yield_evidence = YieldEvidence.WEAK

    opp_usage = passage_usage(timing, "opponent")
    target = opp_usage.exit
    if target is None and timing.opponent is not None:
        target = (
            timing.opponent.actual_exit
            if timing.opponent.actual_exit is not None
            else timing.opponent.end
        )
    result.required_decel = required_decel(
        ctx,
        subject,
        region_poly,
        float(runs[0][0]),
        target,
        subject_route_pts,
        cfg,
    )
    lo_ttc = max(0, int(runs[0][0]) - 10)
    hi_ttc = min(N_STEPS - 1, int(runs[-1][1]) + 15)
    result.min_ttc = min_ttc(ctx.interp, agents, subject, opponent, lo_ttc, hi_ttc, cfg)
    s_enter = timing.subject.actual_enter if timing.subject is not None else None
    if s_enter is not None:
        result.t_decision_candidates.append(int(round(s_enter)))
    result.t_decision_candidates = sorted(
        {int(t) for t in result.t_decision_candidates if 0 <= int(t) < N_STEPS}
    )
    if result.wait_time is None:
        result.wait_time = 0.0
    return result
