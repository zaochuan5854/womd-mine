"""From "these agents may conflict" to an ``Event`` or ``NearMiss``.

Detectors describe *who* meets *where*; this module runs the shared evidence
assessment and fills in the record. It contains no rule that applies to only
one event type.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from shapely.geometry import MultiPoint

from womomine.context import ScenarioContext
from womomine.events import (
    ConflictLocation,
    Event,
    EventType,
    Evidence,
    IntentSource,
    NearMiss,
)
from womomine.evidence import (
    DEFAULT_CONFIG,
    EventSummary,
    EvidenceConfig,
    OpponentAssessment,
    assess_opponent,
    summarize,
)
from womomine.evidence.score import DEFAULT_SCORE_CONFIG, score_opponent
from womomine.evidence.types import CAUSE_REJECTIONS as _CAUSE_REJECTIONS
from womomine.signals import SignalClassification
from womomine.track_quality import track_jumps


@dataclass(frozen=True)
class OpponentCandidate:
    """An agent the detector considers a possible opponent, and where they meet."""

    agent: int
    region: np.ndarray
    route: np.ndarray | None
    location: ConflictLocation | None = None


@dataclass(frozen=True)
class Encounter:
    """One subject maneuver with all its possible opponents."""

    type: EventType
    subject: int
    route: np.ndarray
    candidates: tuple[OpponentCandidate, ...]
    intent_source: IntentSource
    evidence_config: EvidenceConfig = DEFAULT_CONFIG


@dataclass(frozen=True)
class AssessedEncounter:
    encounter: Encounter
    assessments: tuple[OpponentAssessment, ...]  # parallel to encounter.candidates
    summary: EventSummary = field(repr=False)

    @property
    def has_evidence(self) -> bool:
        return bool(self.summary.opponents)


def assess(ctx: ScenarioContext, encounter: Encounter) -> AssessedEncounter:
    """Assess every candidate and summarise."""
    assessments: list[OpponentAssessment] = []
    for cand in encounter.candidates:
        assessments.append(
            assess_opponent(
                ctx,
                encounter.subject,
                cand.agent,
                cand.region,
                subject_route=encounter.route,
                opponent_route=cand.route,
                config=encounter.evidence_config,
            )
        )
    summary = summarize(assessments, config=encounter.evidence_config)
    return AssessedEncounter(encounter, tuple(assessments), summary)


def _evidence_region(assessments: list[OpponentAssessment]) -> np.ndarray | None:
    regions: list[np.ndarray] = []
    for assessment in assessments:
        arr = np.asarray(assessment.region, dtype=np.float64).reshape(-1, 2)
        if arr.shape[0] >= 3 and np.isfinite(arr).all():
            regions.append(arr)
    if not regions:
        return None
    if len(regions) == 1:
        return regions[0]
    hull = MultiPoint(np.vstack(regions)).convex_hull
    if hull.geom_type == "Polygon" and not hull.is_empty:
        return np.asarray(hull.exterior.coords[:-1], dtype=np.float64)
    return regions[0]


# One second before the conflict is enough to show the reaction to it.
_TRACK_LEAD_STEPS = 10


def _track_jumps_in_conflict(ctx: ScenarioContext, assessment: OpponentAssessment) -> bool:
    """Whether either track leaps between just before the conflict and its last passage."""
    if not assessment.conflict_runs:
        return False
    first = int(assessment.conflict_runs[0][0]) - _TRACK_LEAD_STEPS
    last = float(assessment.conflict_runs[-1][1])
    for interval in (assessment.subject_interval, assessment.opponent_interval):
        end = None if interval is None else interval.end
        last = max(last, np.inf if end is None else end)
    for agent in (assessment.subject, assessment.opponent):
        jumps = track_jumps(ctx, agent)
        if bool(np.any((jumps >= first) & (jumps <= last + 1))):
            return True
    return False


def _score(ctx: ScenarioContext, encounter: Encounter, assessment: OpponentAssessment) -> float:
    score = score_opponent(assessment, encounter.evidence_config, encounter.intent_source)
    if _track_jumps_in_conflict(ctx, assessment):
        score *= DEFAULT_SCORE_CONFIG.track_jump_factor
    return score


def _d1_tag(summary: EventSummary, config: EvidenceConfig) -> bool:
    if not summary.opponents:
        return False
    if (
        config.d1_pet_s is not None
        and summary.min_pet is not None
        and summary.min_pet < config.d1_pet_s - 1e-09
    ):
        return True
    if summary.min_ttc is not None and summary.min_ttc < config.d1_ttc_s - 1e-09:
        return True
    for assessment in summary.assessments:
        if (
            assessment.subject_evidence_max_decel is not None
            and assessment.subject_evidence_max_decel <= -config.d1_decel_mps2 + 1e-09
        ):
            return True
        if (
            assessment.opponent_evidence_max_decel is not None
            and assessment.opponent_evidence_max_decel <= -config.d1_decel_mps2 + 1e-09
        ):
            return True
    return False


def _censoring(
    ctx: ScenarioContext, encounter: Encounter, summary: EventSummary
) -> tuple[bool, bool]:
    """Whether the conflict's start or end was not visible (spec chapter 6)."""
    first_seen = {
        agent: int(np.flatnonzero(ctx.interp.valid[agent])[0])
        for agent in {int(encounter.subject), *(int(a.opponent) for a in summary.assessments)}
    }
    left = right = False
    for item in summary.assessments:
        both_visible = max(first_seen[int(encounter.subject)], first_seen[int(item.opponent)])
        left |= item.conflict_runs[0][0] <= both_visible
        for interval in (item.subject_interval, item.opponent_interval):
            right |= interval is None or interval.actual_exit is None
    return left, right


def build_event(
    ctx: ScenarioContext,
    assessed: AssessedEncounter,
    signal: SignalClassification | None = None,
) -> Event:
    """Complete event record: identity, opponents, times, signal, censoring, D1 tag."""
    scenario = ctx.scenario
    encounter = assessed.encounter
    summary = assessed.summary
    agents = scenario.agents
    subject = int(encounter.subject)
    subject_id = int(agents.ids[subject])
    candidate_by_id = {int(agents.ids[int(c.agent)]): c for c in encounter.candidates}
    assessment_by_id = {int(a.opponent_id): a for a in summary.assessments}
    opponents = []
    for opponent in summary.opponents:
        candidate = candidate_by_id.get(int(opponent.id))
        location = candidate.location if candidate is not None else None
        assessment = assessment_by_id[int(opponent.id)]
        score = _score(ctx, encounter, assessment)
        opponents.append(replace(opponent, location=location, score=score))

    signal_state: int | None = None
    signal_control = None
    signal_source = None
    if signal is not None:
        if signal.state is not None and int(signal.state) > 0:
            signal_state = int(signal.state)
        signal_control = signal.control
        signal_source = signal.source

    left_censored, right_censored = _censoring(ctx, encounter, summary)
    d1_tag = _d1_tag(summary, encounter.evidence_config)
    ttp = {int(v) for v in scenario.ttp_indices}
    kwargs = summary.to_event_kwargs()
    kwargs["opponents"] = opponents
    return Event(
        split=str(scenario.split),
        shard=int(scenario.shard),
        scenario_id=str(scenario.scenario_id),
        type=encounter.type,
        subject_id=subject_id,
        is_sdc=subject == int(scenario.sdc_index),
        is_ttp=subject in ttp,
        **kwargs,
        signal_state=signal_state,
        signal_control=signal_control,
        signal_source=signal_source,
        intent_source=encounter.intent_source,
        d1_tag=d1_tag,
        left_censored=left_censored,
        right_censored=right_censored,
        track_jump=any(
            _track_jumps_in_conflict(ctx, assessment_by_id[int(o.id)]) for o in summary.opponents
        ),
        region=_evidence_region(summary.assessments),
    )


# ---------------------------------------------------------------------------
# Evidence near misses


@dataclass(frozen=True)
class _Relaxation:
    delta: float
    rationale: str


# One relaxation width per threshold.  A near miss is a candidate that clears
# the evidence bar with this small margin, not a scene that merely resembles an
# event.  The widths match one observation/sensor step: 0.3 s, 0.2 s, 0.2 m/s,
# 0.1 m/s and 0.3 m/s of speed drop.  They are initial values to tune with the
# thresholds in EvidenceConfig.
_NEAR_MISS_RELAXATIONS: dict[str, _Relaxation] = {
    "short_pet_s": _Relaxation(0.3, "0.3 s: three 10 Hz steps above the PET limit"),
    "slow_min_s": _Relaxation(-0.2, "0.2 s: two steps shorter wait duration"),
    "slow_speed_mps": _Relaxation(0.2, "0.2 m/s faster slow speed"),
    "stop_speed_mps": _Relaxation(0.1, "0.1 m/s faster stop speed"),
    "decel_drop_vehicle_mps": _Relaxation(-0.3, "0.3 m/s weaker speed drop"),
}

_VALUE_KEYS = {
    "short_pet_s": "pet",
    "slow_min_s": "wait_for_opponent_s",
    "slow_speed_mps": "speed_mps",
    "stop_speed_mps": "speed_mps",
    "decel_drop_vehicle_mps": "speed_drop_mps",
}


def _relaxed_condition_value(
    ctx: ScenarioContext,
    encounter: Encounter,
    candidate: OpponentCandidate,
    relaxed: OpponentAssessment,
    condition: str,
    original_cfg: EvidenceConfig,
    relaxed_cfg: EvidenceConfig,
) -> float | None:
    """Actual measured value that just cleared the relaxed threshold."""
    if condition == "short_pet_s":
        finding = relaxed.findings.get(Evidence.SHORT_PET)
        if finding is None or not finding.accepted:
            return None
        return finding.value
    if condition == "slow_min_s":
        values = [
            finding.value
            for ev in (Evidence.SUBJECT_STOPPED, Evidence.OPPONENT_STOPPED)
            if (finding := relaxed.findings.get(ev)) is not None
            and finding.accepted
            and finding.value is not None
        ]
        return max(values) if values else None
    if condition in ("slow_speed_mps", "stop_speed_mps"):
        from womomine.evidence.motion import agent_motion
        from womomine.evidence.passage import extract_points

        old_thr = float(getattr(original_cfg, condition))
        new_thr = float(getattr(relaxed_cfg, condition))
        values: list[float] = []
        for ev, agent, route in (
            (Evidence.SUBJECT_STOPPED, int(encounter.subject), encounter.route),
            (Evidence.OPPONENT_STOPPED, int(candidate.agent), candidate.route),
        ):
            finding = relaxed.findings.get(ev)
            if finding is None or not finding.accepted:
                continue
            motion = agent_motion(ctx, agent, extract_points(route), relaxed_cfg)
            near_values: list[float] = []
            for a, b in finding.runs:
                speeds = motion.speed[a : b + 1]
                near = speeds[np.isfinite(speeds) & (speeds >= old_thr) & (speeds < new_thr)]
                if near.size:
                    near_values.append(float(np.min(near)))
            if near_values:
                values.append(min(near_values))
        return min(values) if values else None
    if condition == "decel_drop_vehicle_mps":
        values = [
            finding.value
            for ev in (Evidence.SUBJECT_DECEL, Evidence.OPPONENT_DECEL)
            if (finding := relaxed.findings.get(ev)) is not None
            and finding.accepted
            and finding.value is not None
        ]
        return max(values) if values else None
    return None


def evidence_near_misses(ctx: ScenarioContext, assessed: AssessedEncounter) -> list[NearMiss]:
    """Candidates that gain evidence when exactly one threshold is relaxed a little."""
    encounter = assessed.encounter
    scenario = ctx.scenario
    agents = scenario.agents
    subject_id = int(agents.ids[int(encounter.subject)])
    misses: list[NearMiss] = []
    for candidate, assessment in zip(
        encounter.candidates, assessed.assessments, strict=True
    ):
        if assessment.has_evidence:
            continue
        if assessment.eligibility_rejection is not None:
            continue
        if not assessment.conflict_runs:
            continue
        if assessment.rejected and all(
            reason in _CAUSE_REJECTIONS for reason in assessment.rejected.values()
        ):
            continue
        cfg = encounter.evidence_config
        hits: list[tuple[float, str, float, OpponentAssessment]] = []
        for condition, relaxation in _NEAR_MISS_RELAXATIONS.items():
            threshold = float(getattr(cfg, condition))
            relaxed_value = threshold + relaxation.delta
            relaxed_cfg = replace(cfg, **{condition: relaxed_value})
            relaxed = assess_opponent(
                ctx,
                encounter.subject,
                candidate.agent,
                candidate.region,
                subject_route=encounter.route,
                opponent_route=candidate.route,
                config=relaxed_cfg,
            )
            if not relaxed.has_evidence:
                continue
            actual = _relaxed_condition_value(
                ctx, encounter, candidate, relaxed, condition, cfg, relaxed_cfg
            )
            if actual is None:
                continue
            if relaxation.delta < 0:
                in_margin = relaxed_value - 1e-09 <= actual < threshold - 1e-09
            else:
                in_margin = threshold - 1e-09 <= actual < relaxed_value - 1e-09
            if not in_margin:
                continue
            span = abs(relaxation.delta)
            if span <= 0:
                continue
            slack = abs(actual - threshold) / span
            hits.append((slack, condition, float(actual), relaxed))
        if not hits:
            continue
        hits.sort(key=lambda item: (item[0], item[1]))
        _slack, condition, actual, relaxed_assessment = hits[0]
        score = _score(ctx, encounter, relaxed_assessment)
        misses.append(
            NearMiss(
                split=str(scenario.split),
                shard=int(scenario.shard),
                scenario_id=str(scenario.scenario_id),
                subject_id=subject_id,
                opponent_id=int(agents.ids[int(candidate.agent)]),
                type=encounter.type,
                failed_conditions=[condition],
                values={_VALUE_KEYS[condition]: actual},
                score=score,
            )
        )
    return misses


def condition_near_miss(
    ctx: ScenarioContext,
    encounter: Encounter,
    opponent: int | None,
    condition: str,
    values: Mapping[str, float | int | None],
) -> NearMiss:
    """Near miss for a type-specific condition that only the detector knows."""
    scenario = ctx.scenario
    agents = scenario.agents
    if opponent is None:
        opponent_id = None
    else:
        idx = int(opponent)
        opponent_id = int(agents.ids[idx]) if 0 <= idx < len(agents.ids) else idx
    return NearMiss(
        split=str(scenario.split),
        shard=int(scenario.shard),
        scenario_id=str(scenario.scenario_id),
        subject_id=int(agents.ids[int(encounter.subject)]),
        opponent_id=opponent_id,
        type=encounter.type,
        failed_conditions=[str(condition)],
        values=dict(values),
    )
