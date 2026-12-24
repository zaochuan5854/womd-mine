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
    N_STEPS,
    EventSummary,
    EvidenceConfig,
    OpponentAssessment,
    RejectionReason,
    assess_opponent,
    summarize,
)
from womomine.signals import SignalClassification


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
    # Agents that are no opponents of this event type but may be the real reason
    # for the subject's motion, e.g. a pedestrian (A3) while assessing an A1.
    bystanders: tuple[OpponentCandidate, ...] = ()
    evidence_config: EvidenceConfig = DEFAULT_CONFIG


@dataclass(frozen=True)
class AssessedEncounter:
    encounter: Encounter
    assessments: tuple[OpponentAssessment, ...]  # parallel to encounter.candidates
    summary: EventSummary = field(repr=False)

    @property
    def has_evidence(self) -> bool:
        return bool(self.summary.opponents)


def _context_for(encounter: Encounter, candidate_index: int) -> tuple[OpponentCandidate, ...]:
    """The other candidates and every bystander, passed to the evidence layer."""
    others = tuple(cand for idx, cand in enumerate(encounter.candidates) if idx != candidate_index)
    return others + tuple(encounter.bystanders)


def assess(ctx: ScenarioContext, encounter: Encounter) -> AssessedEncounter:
    """Assess every candidate against the others and the bystanders, and summarise.

    Bystanders only explain motion away; they never become opponents.
    """
    assessments: list[OpponentAssessment] = []
    for idx, cand in enumerate(encounter.candidates):
        assessments.append(
            assess_opponent(
                ctx,
                encounter.subject,
                cand.agent,
                cand.region,
                subject_route=encounter.route,
                opponent_route=cand.route,
                context_opponents=_context_for(encounter, idx),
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


def _d1_tag(summary: EventSummary, config: EvidenceConfig) -> bool:
    if not summary.opponents:
        return False
    if summary.min_pet is not None and summary.min_pet < config.d1_pet_s - 1e-09:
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
    subject = int(encounter.subject)
    retained = list(summary.assessments)
    valid_cache: dict[int, np.ndarray] = {}

    def valid_steps(agent: int) -> np.ndarray:
        if agent not in valid_cache:
            valid_cache[agent] = np.flatnonzero(np.asarray(ctx.interp.valid[agent], dtype=bool))
        return valid_cache[agent]

    if not retained:
        steps = valid_steps(subject)
        if steps.size == 0:
            return True, True
        return (int(steps[0]) > 0, int(steps[-1]) < N_STEPS - 1)

    left = False
    right = False
    for assessment in retained:
        opponent = int(assessment.opponent)
        runs = assessment.conflict_runs
        if not runs:
            continue
        run_start = int(runs[0][0])
        for agent in (subject, opponent):
            steps = valid_steps(agent)
            if steps.size == 0:
                left = True
                right = True
                continue
            first = int(steps[0])
            if first > 0 and run_start <= first + 1e-09:
                left = True
        subject_interval = assessment.subject_interval
        opponent_interval = assessment.opponent_interval
        if subject_interval is None or subject_interval.actual_exit is None:
            right = True
        if opponent_interval is None or opponent_interval.actual_exit is None:
            right = True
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
    opponents = []
    for opponent in summary.opponents:
        candidate = candidate_by_id.get(int(opponent.id))
        location = candidate.location if candidate is not None else None
        opponents.append(replace(opponent, location=location))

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
        region=_evidence_region(summary.assessments),
    )


# ---------------------------------------------------------------------------
# Evidence near misses


@dataclass(frozen=True)
class _Relaxation:
    delta: float
    rationale: str


# One relaxation width per threshold, in threshold units.  A near miss is a
# candidate that clears the evidence bar with this small margin, not a scene
# that merely resembles an event.  The widths are about one observation-frame
# or sensor-resolution step for the timing/speed values (0.3 s, 0.2 s, 0.2 m/s)
# and 0.3 m/s^2 for braking; they are initial values to tune with the
# thresholds in EvidenceConfig.
_NEAR_MISS_RELAXATIONS: dict[str, _Relaxation] = {
    "short_pet_s": _Relaxation(0.3, "0.3 s: three 10 Hz steps above the PET limit"),
    "slow_min_s": _Relaxation(-0.2, "0.2 s: two steps shorter slow duration"),
    "slow_speed_mps": _Relaxation(0.2, "0.2 m/s faster slow speed"),
    "stop_speed_mps": _Relaxation(0.1, "0.1 m/s faster stop speed"),
    "decel_mps2": _Relaxation(-0.3, "0.3 m/s^2 weaker braking"),
}

_CAUSE_REJECTIONS = frozenset(
    {
        RejectionReason.RED_SIGNAL,
        RejectionReason.STOP_SIGN,
        RejectionReason.LAUNCHING,
        RejectionReason.LEADER,
        RejectionReason.OTHER_OPPONENT,
        RejectionReason.OPPONENT_ALREADY_CLEARED,
        RejectionReason.OPPONENT_HELD_BY_SIGNAL,
        RejectionReason.NO_CONFLICT,
        RejectionReason.NO_PATH_OVERLAP,
        RejectionReason.INFERRED_ONLY,
    }
)

_VALUE_KEYS = {
    "short_pet_s": "pet",
    "slow_min_s": "slow_duration_s",
    "slow_speed_mps": "speed_mps",
    "stop_speed_mps": "speed_mps",
    "decel_mps2": "decel_mps2",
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
    if condition == "decel_mps2":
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
    for idx, (candidate, assessment) in enumerate(
        zip(encounter.candidates, assessed.assessments, strict=True)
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
        context = _context_for(encounter, idx)
        cfg = encounter.evidence_config
        hits: list[tuple[float, str, float]] = []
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
                context_opponents=context,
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
            hits.append((slack, condition, float(actual)))
        if not hits:
            continue
        hits.sort(key=lambda item: (item[0], item[1]))
        _slack, condition, actual = hits[0]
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
