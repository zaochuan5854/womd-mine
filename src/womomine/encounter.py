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

from womomine import kinematics
from womomine.context import ScenarioContext
from womomine.events import ConflictLocation, Event, EventType, IntentSource, NearMiss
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
from womomine.geometry import true_runs
from womomine.signals import SignalClassification
from womomine.types import AgentType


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


def _speed_series(ctx: ScenarioContext, agent: int) -> np.ndarray:
    valid = np.asarray(ctx.interp.valid[agent], dtype=bool)
    return np.asarray(kinematics.speed(ctx.interp.vel[agent], valid), dtype=np.float64)


def _run_duration(a: int, b: int, dt: float) -> float:
    return float(b - a) * dt


def _relaxed_slow_value(
    speed: np.ndarray, valid: np.ndarray, old: float, new: float, dt: float, min_s: float
) -> float | None:
    if new <= old:
        return None
    mask = valid & np.isfinite(speed) & (speed < new)
    best: float | None = None
    for a, b in true_runs(mask):
        if _run_duration(a, b, dt) < min_s - 1e-09:
            continue
        run = speed[a : b + 1]
        near = run[np.isfinite(run) & (run >= old) & (run < new)]
        if near.size == 0:
            continue
        value = float(np.min(near))
        if best is None or value < best:
            best = value
    return best


def _slow_duration_near(
    speed: np.ndarray,
    valid: np.ndarray,
    threshold: float,
    old_min: float,
    new_min: float,
    dt: float,
) -> float | None:
    mask = valid & np.isfinite(speed) & (speed < threshold)
    near: list[float] = []
    for a, b in true_runs(mask):
        duration = _run_duration(a, b, dt)
        if new_min - 1e-09 <= duration < old_min - 1e-09:
            near.append(duration)
    return max(near) if near else None


def _condition_candidates(
    ctx: ScenarioContext,
    encounter: Encounter,
    candidate: OpponentCandidate,
    assessment: OpponentAssessment,
) -> list[tuple[float, str, float]]:
    """(slack fraction, condition name, actual value) for plausible relaxations."""
    cfg = encounter.evidence_config
    agents = ctx.scenario.agents
    subject = int(encounter.subject)
    opponent = int(candidate.agent)
    speed_s = _speed_series(ctx, subject)
    speed_o = _speed_series(ctx, opponent)
    valid_s = np.asarray(ctx.interp.valid[subject], dtype=bool)
    valid_o = np.asarray(ctx.interp.valid[opponent], dtype=bool)
    near: list[tuple[float, str, float]] = []

    def add(condition: str, actual: float) -> None:
        threshold = float(getattr(cfg, condition))
        relaxed = threshold + _NEAR_MISS_RELAXATIONS[condition].delta
        span = abs(relaxed - threshold)
        if span > 0:
            near.append((abs(actual - threshold) / span, condition, actual))

    # PET.
    pet = assessment.pet
    if pet is not None:
        th = cfg.short_pet_s
        new = th + _NEAR_MISS_RELAXATIONS["short_pet_s"].delta
        if th - 1e-09 <= pet < new - 1e-09:
            add("short_pet_s", float(pet))

    # Slow duration and speed thresholds for both participants.
    for agent, speed, valid in ((subject, speed_s, valid_s), (opponent, speed_o, valid_o)):
        is_vehicle = int(agents.types[agent]) == int(AgentType.VEHICLE)
        slow_thr = cfg.slow_speed_mps if is_vehicle else cfg.stop_speed_mps
        dur_actual = _slow_duration_near(
            speed,
            valid,
            slow_thr,
            cfg.slow_min_s,
            cfg.slow_min_s + _NEAR_MISS_RELAXATIONS["slow_min_s"].delta,
            cfg.dt,
        )
        if dur_actual is not None:
            add("slow_min_s", dur_actual)
        # Increasing the slow-speed threshold can only matter if speed is in the margin.
        old_speed = cfg.slow_speed_mps
        new_speed = old_speed + _NEAR_MISS_RELAXATIONS["slow_speed_mps"].delta
        val = _relaxed_slow_value(speed, valid, old_speed, new_speed, cfg.dt, cfg.slow_min_s)
        if val is not None:
            add("slow_speed_mps", val)
        if not is_vehicle:
            old_stop = cfg.stop_speed_mps
            new_stop = old_stop + _NEAR_MISS_RELAXATIONS["stop_speed_mps"].delta
            val = _relaxed_slow_value(speed, valid, old_stop, new_stop, cfg.dt, cfg.slow_min_s)
            if val is not None:
                add("stop_speed_mps", val)

    # Deceleration.
    decel_thr = cfg.decel_mps2
    new_decel = decel_thr + _NEAR_MISS_RELAXATIONS["decel_mps2"].delta
    decel_values: list[float] = []
    for value in (assessment.subject_max_decel, assessment.max_decel):
        if value is not None and np.isfinite(value):
            decel_values.append(max(0.0, -float(value)))
    if decel_values:
        actual_decel = max(decel_values)
        if new_decel - 1e-09 <= actual_decel < decel_thr - 1e-09:
            add("decel_mps2", float(actual_decel))
    near.sort(key=lambda item: (item[0], item[1]))
    return near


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
        conditions = _condition_candidates(ctx, encounter, candidate, assessment)
        context = _context_for(encounter, idx)
        for _slack, condition, actual in conditions:
            delta = _NEAR_MISS_RELAXATIONS[condition].delta
            relaxed_value = float(getattr(encounter.evidence_config, condition)) + delta
            relaxed_cfg = replace(encounter.evidence_config, **{condition: relaxed_value})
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
            break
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
