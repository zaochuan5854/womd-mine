"""Per-opponent evidence assessment (spec 3.2-3.6): assemble motion, timing and rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from womomine import behavior
from womomine.events import Evidence, YieldEvidence
from womomine.geometry import true_runs
from womomine.types import AgentType, Scenario

from .causes import other_opponent_mask
from .difficulty import max_decel_value, min_ttc, required_decel, virtual_arrival
from .motion import agent_motion
from .passage import extract_points, region_polygon
from .rules import aborted, braked, short_pet, slowed_or_stopped
from .timing import pair_timing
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
    motion_s = agent_motion(ctx, subject, subject_route_pts, cfg)
    motion_o = agent_motion(ctx, opponent, opponent_route_pts, cfg)
    if int(agents.types[opponent]) != int(AgentType.VEHICLE):
        # Signals explain only vehicle opponents' motion (road-vehicle lanes).
        causes = dict(motion_o.causes)
        causes[RejectionReason.RED_SIGNAL] = np.zeros(N_STEPS, dtype=bool)
        motion_o = replace(
            motion_o,
            causes=causes,
            raw_red=np.zeros(N_STEPS, dtype=bool),
        )
    valid_s = motion_s.valid
    speed_s = motion_s.speed
    result.subject_slow_intervals = behavior.slow_intervals(interp, subject, _bcfg(cfg))
    result.subject_decel_intervals = behavior.decel_intervals(interp, subject, _bcfg(cfg))
    result.subject_stop_intervals = true_runs(
        valid_s & np.isfinite(speed_s) & (speed_s < cfg.stop_speed_mps)
    )
    result.opponent_slow_intervals = behavior.slow_intervals(interp, opponent, _bcfg(cfg))
    result.opponent_decel_intervals = behavior.decel_intervals(interp, opponent, _bcfg(cfg))

    timing = pair_timing(
        ctx,
        subject,
        opponent,
        region_poly,
        subject_route_pts,
        opponent_route_pts,
        cfg,
    )
    result.subject_interval = timing.subject
    result.opponent_interval = timing.opponent
    result.subject_max_decel = max_decel_value(motion_s.accel, valid_s & timing.window)
    result.max_decel = max_decel_value(motion_o.accel, motion_o.valid & timing.window)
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
    s_enter = timing.subject.actual_enter if timing.subject is not None else None
    o_enter = timing.opponent.actual_enter if timing.opponent is not None else None
    o_exit = timing.opponent.actual_exit if timing.opponent is not None else None
    other_s = other_opponent_mask(
        ctx, subject, opponent, region_poly, timing.opponent, context_opponents, cfg
    )
    zeros = np.zeros(N_STEPS, dtype=bool)

    finding = slowed_or_stopped(motion_s, timing, other_s, cfg)
    result.findings[Evidence.SUBJECT_STOPPED] = finding
    if finding.accepted:
        result.evidence.append(Evidence.SUBJECT_STOPPED)
        wait_steps = sum((b - a + 1 for a, b in finding.runs))
        result.wait_time = float(max(0.0, wait_steps * cfg.dt))
        for a, _b in finding.runs:
            result.t_decision_candidates.append(int(a))
            for t in range(a, N_STEPS):
                if valid_s[t] and np.isfinite(speed_s[t]) and (speed_s[t] >= cfg.slow_speed_mps):
                    result.t_decision_candidates.append(int(t))
                    break
    elif finding.rejection is not None:
        result.rejected[Evidence.SUBJECT_STOPPED] = finding.rejection

    finding = braked(motion_s, timing, other_s, cfg)
    result.findings[Evidence.SUBJECT_DECEL] = finding
    if finding.accepted:
        result.evidence.append(Evidence.SUBJECT_DECEL)
        if finding.value is not None:
            result.subject_evidence_max_decel = -float(finding.value)
        for a, _b in finding.runs:
            result.t_decision_candidates.append(int(a))
    elif finding.rejection is not None:
        result.rejected[Evidence.SUBJECT_DECEL] = finding.rejection

    finding = slowed_or_stopped(motion_o, timing, zeros, cfg)
    result.findings[Evidence.OPPONENT_STOPPED] = finding
    if finding.accepted:
        result.evidence.append(Evidence.OPPONENT_STOPPED)
    elif finding.rejection is not None:
        result.rejected[Evidence.OPPONENT_STOPPED] = finding.rejection

    finding = braked(motion_o, timing, zeros, cfg)
    result.findings[Evidence.OPPONENT_DECEL] = finding
    if finding.accepted:
        result.evidence.append(Evidence.OPPONENT_DECEL)
        if finding.value is not None:
            result.opponent_evidence_max_decel = -float(finding.value)
    elif finding.rejection is not None:
        result.rejected[Evidence.OPPONENT_DECEL] = finding.rejection

    finding = short_pet(motion_s, motion_o, timing, cfg)
    result.findings[Evidence.SHORT_PET] = finding
    if finding.accepted:
        result.evidence.append(Evidence.SHORT_PET)
    elif finding.rejection is not None:
        result.rejected[Evidence.SHORT_PET] = finding.rejection

    result.aborted = timing.gave_up_step is not None
    finding = aborted(motion_s, timing, cfg)
    result.findings[Evidence.ABORTED] = finding
    if finding.accepted:
        result.evidence.append(Evidence.ABORTED)
    elif finding.rejection is not None:
        result.rejected[Evidence.ABORTED] = finding.rejection

    found = set(result.evidence)
    result.evidence = [ev for ev in Evidence if ev in found]
    result.rejected = {ev: reason for ev, reason in result.rejected.items() if ev not in found}
    if timing.opponent_first is True and (
        Evidence.SUBJECT_STOPPED in found or Evidence.SUBJECT_DECEL in found
    ):
        opp_target = (
            timing.opponent.start
            if timing.opponent is not None and timing.opponent.start is not None
            else None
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
