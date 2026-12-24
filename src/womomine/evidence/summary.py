"""Event-level summary of per-opponent evidence assessments."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from womomine.events import Opponent, Outcome, YieldEvidence

from .types import DEFAULT_CONFIG, N_STEPS, EventSummary, EvidenceConfig, OpponentAssessment


def round_step(value: float | None) -> int | None:
    if value is None or not np.isfinite(value):
        return None
    return int(np.clip(int(round(float(value))), 0, N_STEPS - 1))


def summarize(
    assessments: Iterable[OpponentAssessment], *, config: EvidenceConfig = DEFAULT_CONFIG
) -> EventSummary:
    """Keep opponents with evidence and build timing/outcome/gap summary fields."""
    all_assess = list(assessments)
    retained = [a for a in all_assess if a.evidence]
    if not retained:
        return EventSummary(num_opponents=0)
    opponents = [
        Opponent(
            id=a.opponent_id,
            object_type=a.object_type,
            passed_before_subject=a.passed_before_subject,
            pet=None if a.pet is None else max(0.0, float(a.pet)),
            min_ttc=a.min_ttc,
            max_decel=a.max_decel,
            evidence=list(a.evidence),
        )
        for a in retained
    ]
    starts = [a.t_start for a in retained if a.t_start is not None]
    t_start = round_step(min(starts)) if starts else None
    subject_enters = [
        a.subject_interval.actual_enter
        for a in all_assess
        if a.subject_interval is not None and a.subject_interval.actual_enter is not None
    ]
    subject_exits = [
        a.subject_interval.actual_exit
        for a in all_assess
        if a.subject_interval is not None and a.subject_interval.actual_exit is not None
    ]
    subject_enter = min(subject_enters) if subject_enters else None
    subject_exit = max(subject_exits) if subject_exits else None
    t_conflict = round_step(subject_enter)
    aborted = any(a.aborted for a in retained)
    any_yield = any(a.passed_before_subject is True for a in retained)
    if aborted:
        outcome = Outcome.ABORTED
    elif subject_enter is None:
        outcome = Outcome.UNRESOLVED
    elif any_yield:
        outcome = Outcome.YIELDED
    elif subject_exit is None:
        outcome = Outcome.UNRESOLVED
    else:
        outcome = Outcome.WENT_FIRST
    yield_ev = YieldEvidence.NONE
    if outcome == Outcome.YIELDED:
        rank = {YieldEvidence.NONE: 0, YieldEvidence.WEAK: 1, YieldEvidence.STRONG: 2}
        for a in retained:
            if a.passed_before_subject is True and rank[a.yield_evidence] > rank[yield_ev]:
                yield_ev = a.yield_evidence
    if outcome == Outcome.UNRESOLVED and subject_enter is None:
        t_decision = None
    else:
        cands = sorted({t for a in retained for t in a.t_decision_candidates if 0 <= t < N_STEPS})
        if t_start is not None:
            cands = [t for t in cands if t >= t_start]
        if cands:
            t_decision = int(cands[0])
        elif outcome != Outcome.UNRESOLVED and t_start is not None:
            t_decision = int(t_start)
        else:
            t_decision = None
    if t_conflict is not None and t_start is not None:
        t_conflict = max(t_conflict, t_start)
    if t_decision is not None and t_start is not None:
        t_decision = max(t_decision, t_start)
        if t_conflict is not None and t_decision > t_conflict:
            t_decision = t_conflict
    if (
        subject_exit is not None
        and retained
        and all(
            a.opponent_interval is not None
            and a.opponent_interval.end_basis == "observed"
            and (a.opponent_interval.end is not None)
            for a in retained
        )
    ):
        exits = [subject_exit] + [float(a.opponent_interval.end) for a in retained]
        t_end = round_step(max(exits))
    else:
        t_end = N_STEPS - 1
    if t_end is not None:
        for v in (t_start, t_decision, t_conflict):
            if v is not None:
                t_end = max(t_end, int(v))
    pets = [a.pet for a in retained if a.pet is not None]
    ttcs = [a.min_ttc for a in retained if a.min_ttc is not None]
    s_decels = [a.subject_max_decel for a in retained if a.subject_max_decel is not None]
    reqs = [
        a.required_decel
        for a in retained
        if a.required_decel is not None
        and np.isfinite(a.required_decel)
        and (a.required_decel >= 0)
    ]
    waits = [a.wait_time for a in retained if a.wait_time is not None]
    intervals = [
        (a.opponent_interval.start, a.opponent_interval.end)
        for a in all_assess
        if a.opponent_interval is not None
        and a.opponent_interval.actual_enter is not None
        and (a.opponent_interval.actual_exit is not None)
    ]
    accepted_gap: float | None = None
    rejected_gaps: int | None = None
    if all_assess:
        if subject_enter is not None:
            passed = sorted(
                [iv for iv in intervals if iv[1] <= subject_enter + 1e-09], key=lambda iv: iv[1]
            )
            rejected_gaps = len(passed)
            nxt = min(
                (
                    iv
                    for iv in intervals
                    if iv[0] >= subject_enter - 1e-09 and iv[0] > (passed[-1][1] if passed else -1)
                ),
                key=lambda iv: iv[0],
                default=None,
            )
            if passed and nxt is not None:
                accepted_gap = max(0.0, float(nxt[0] - passed[-1][1]) * config.dt)
        else:
            rejected_gaps = sum(1 for iv in intervals if iv[1] <= float(N_STEPS - 1) + 1e-09)
            accepted_gap = None
    summary = EventSummary(
        t_start=t_start,
        t_decision=t_decision,
        t_conflict=t_conflict,
        t_end=t_end,
        outcome=outcome,
        yield_evidence=yield_ev,
        min_pet=min(pets) if pets else None,
        min_ttc=min(ttcs) if ttcs else None,
        subject_max_decel=min(s_decels) if s_decels else None,
        required_decel=max(reqs) if reqs else None,
        wait_time=max(waits) if waits else None,
        rejected_gaps=rejected_gaps,
        accepted_gap=accepted_gap,
        num_opponents=len(opponents),
        opponents=opponents,
        assessments=retained,
    )
    return summary
