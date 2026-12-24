"""Plausibility score for one opponent (design 11.9).

The score is a ranking aid in [0, 1], not a probability:

    score = M * I
    I = 1 - (1 - subject_reaction) * (1 - opponent_reaction)
            * (1 - short_pet) * (1 - aborted)

Each reaction is ``A * N * (0.5 + 0.5 R) * X * C``.  Only values already
measured by the evidence assessment are used; no trajectory or scene is read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from womomine.events import Evidence, IntentSource
from womomine.types import AgentType

from .types import DEFAULT_CONFIG, EvidenceConfig, Finding, OpponentAssessment


@dataclass(frozen=True)
class ScoreConfig:
    """Constants specific to the score formula, with units and rationale.

    These are separate from the evidence thresholds in :class:`EvidenceConfig`;
    those thresholds are read from the evidence config so there is one source.
    """

    # N: e_before inside +/-1 s means the two would still overlap without a
    # reaction (design 11.9).  The 3 s scale makes a 3 s miss half strength.
    overlap_margin_s: float = 1.0  # s
    near_width_s: float = 3.0  # s: same scale as the conflict / PET horizon
    # R: logistic centre at e_after = 0, and its neutral value when unknown.
    neutral_effect: float = 0.5  # 1 / (1 + exp(0))
    # X: partial discount when another cause (leader/signal/curve) is present.
    explained_factor: float = 0.7
    # C: discount when the other agent's passage start is only predicted.
    predicted_passage_factor: float = 0.8
    # Short PET: cap 0.7 because no reaction is visible in PET alone.
    short_pet_cap: float = 0.7
    # Aborted maneuver term in I.
    aborted_factor: float = 0.8
    # M: route certainty when the subject's region entry is not observed.
    observed_intent_factor: float = 0.9  # observed or dedicated_lane route
    inferred_intent_factor: float = 0.7  # inferred route


DEFAULT_SCORE_CONFIG = ScoreConfig()


@dataclass(frozen=True)
class ReactionPart:
    """Components of one side's reaction contribution (stopped or decel)."""

    evidence: Evidence | None
    value: float  # final reaction contribution
    v: float
    threshold: float
    magnitude: float  # A
    necessity: float  # N
    effect: float  # R
    explanation_factor: float  # X
    passage_factor: float  # C
    e_before: float | None = None
    e_after: float | None = None
    explanations: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpponentScore:
    """Full breakdown of one opponent's score (design 11.9)."""

    score: float
    subject_reaction: float
    opponent_reaction: float
    short_pet: float
    aborted: float
    interaction: float  # I
    route_certainty: float  # M
    subject_reaction_parts: ReactionPart
    opponent_reaction_parts: ReactionPart


def _finite(value: float | None) -> bool:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(float(value))


def _sig(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _decel_threshold(agent_type: AgentType | int, config: EvidenceConfig) -> float:
    kind = int(agent_type)
    if kind == int(AgentType.PEDESTRIAN):
        return float(config.pedestrian_stop_ratio * config.pedestrian_default_speed_mps)
    if kind == int(AgentType.CYCLIST):
        return float(config.decel_drop_cyclist_mps)
    return float(config.decel_drop_vehicle_mps)


def _passage_factor(
    assessment: OpponentAssessment, *, reacting_is_subject: bool, config: ScoreConfig
) -> float:
    # C uses the *other* side's passage as seen from the side that reacted.
    other_interval = (
        assessment.opponent_interval if reacting_is_subject else assessment.subject_interval
    )
    observed = other_interval is not None and other_interval.start_basis == "observed"
    return 1.0 if observed else float(config.predicted_passage_factor)


def _reaction_part(
    assessment: OpponentAssessment,
    finding: Finding | None,
    evidence: Evidence,
    *,
    reacting_is_subject: bool,
    threshold: float,
    config: EvidenceConfig,
    score_config: ScoreConfig,
) -> ReactionPart:
    if finding is None or not finding.accepted:
        return ReactionPart(
            evidence=None,
            value=0.0,
            v=0.0,
            threshold=float(threshold),
            magnitude=0.0,
            necessity=0.0,
            effect=float(score_config.neutral_effect),
            explanation_factor=1.0,
            passage_factor=1.0,
        )
    raw_v = finding.value
    v = float(raw_v) if _finite(raw_v) and float(raw_v) > 0.0 else 0.0
    magnitude = v / (v + threshold) if threshold > 0.0 else 0.0
    if not math.isfinite(magnitude):
        magnitude = 0.0

    e_before = finding.e_before
    if e_before is None or not _finite(e_before):
        necessity = 1.0
    else:
        eb = float(e_before)
        x = max(0.0, -score_config.overlap_margin_s - eb, eb - score_config.overlap_margin_s)
        necessity = 1.0 / (1.0 + (x / score_config.near_width_s) ** 2)

    e_after = finding.e_after
    effect = (
        float(score_config.neutral_effect)
        if e_after is None or not _finite(e_after)
        else _sig(float(e_after))
    )
    explanation_factor = (
        float(score_config.explained_factor) if finding.explanations else 1.0
    )
    passage_factor = _passage_factor(
        assessment, reacting_is_subject=reacting_is_subject, config=score_config
    )
    value = (
        magnitude
        * necessity
        * (0.5 + 0.5 * effect)
        * explanation_factor
        * passage_factor
    )
    return ReactionPart(
        evidence=evidence,
        value=float(value),
        v=v,
        threshold=float(threshold),
        magnitude=float(magnitude),
        necessity=float(necessity),
        effect=float(effect),
        explanation_factor=float(explanation_factor),
        passage_factor=float(passage_factor),
        e_before=None if e_before is None else float(e_before),
        e_after=None if e_after is None else float(e_after),
        explanations=tuple(finding.explanations),
    )


def _side_reaction(
    assessment: OpponentAssessment,
    *,
    is_subject: bool,
    config: EvidenceConfig,
    score_config: ScoreConfig,
) -> tuple[float, ReactionPart]:
    stopped_ev = Evidence.SUBJECT_STOPPED if is_subject else Evidence.OPPONENT_STOPPED
    decel_ev = Evidence.SUBJECT_DECEL if is_subject else Evidence.OPPONENT_DECEL
    agent_type = AgentType.VEHICLE if is_subject else assessment.object_type
    candidates = [
        _reaction_part(
            assessment,
            assessment.findings.get(stopped_ev),
            stopped_ev,
            reacting_is_subject=is_subject,
            threshold=float(config.slow_min_s),
            config=config,
            score_config=score_config,
        ),
        _reaction_part(
            assessment,
            assessment.findings.get(decel_ev),
            decel_ev,
            reacting_is_subject=is_subject,
            threshold=_decel_threshold(agent_type, config),
            config=config,
            score_config=score_config,
        ),
    ]
    # Stopped and decelerating are the same movement of one agent: take the
    # larger contribution rather than adding them.
    best = max(candidates, key=lambda part: part.value)
    return float(best.value), best


def _short_pet_part(assessment: OpponentAssessment, config: EvidenceConfig, score_config: ScoreConfig) -> float:
    finding = assessment.findings.get(Evidence.SHORT_PET)
    if finding is None or not finding.accepted:
        return 0.0
    pet = finding.value
    if not _finite(pet) or float(pet) < 0.0:
        return 0.0
    limit = float(config.short_pet_s)
    if limit <= 0.0:
        return 0.0
    l2 = limit * limit
    pet2 = float(pet) * float(pet)
    return float(score_config.short_pet_cap * l2 / (l2 + pet2))


def _route_certainty(
    assessment: OpponentAssessment,
    intent_source: IntentSource | None,
    score_config: ScoreConfig,
) -> float:
    subject_interval = assessment.subject_interval
    if subject_interval is not None and subject_interval.start_basis == "observed":
        return 1.0
    if intent_source == IntentSource.INFERRED or intent_source == "inferred":
        return float(score_config.inferred_intent_factor)
    return float(score_config.observed_intent_factor)


def score_parts(
    assessment: OpponentAssessment,
    config: EvidenceConfig = DEFAULT_CONFIG,
    intent_source: IntentSource | None = None,
    *,
    score_config: ScoreConfig = DEFAULT_SCORE_CONFIG,
) -> OpponentScore:
    """Return all score parts for one opponent (design 11.9)."""
    subject_reaction, subject_detail = _side_reaction(
        assessment,
        is_subject=True,
        config=config,
        score_config=score_config,
    )
    opponent_reaction, opponent_detail = _side_reaction(
        assessment,
        is_subject=False,
        config=config,
        score_config=score_config,
    )
    pet_part = _short_pet_part(assessment, config, score_config)
    aborted_finding = assessment.findings.get(Evidence.ABORTED)
    aborted_part = (
        float(score_config.aborted_factor)
        if aborted_finding is not None and aborted_finding.accepted
        else 0.0
    )
    interaction = 1.0 - (
        (1.0 - subject_reaction)
        * (1.0 - opponent_reaction)
        * (1.0 - pet_part)
        * (1.0 - aborted_part)
    )
    route_certainty = _route_certainty(assessment, intent_source, score_config)
    raw_score = route_certainty * interaction
    score = min(1.0, max(0.0, float(raw_score)))
    if not math.isfinite(score):
        score = 0.0
    return OpponentScore(
        score=score,
        subject_reaction=float(subject_reaction),
        opponent_reaction=float(opponent_reaction),
        short_pet=float(pet_part),
        aborted=float(aborted_part),
        interaction=float(interaction),
        route_certainty=float(route_certainty),
        subject_reaction_parts=subject_detail,
        opponent_reaction_parts=opponent_detail,
    )


def score_opponent(
    assessment: OpponentAssessment,
    config: EvidenceConfig = DEFAULT_CONFIG,
    intent_source: IntentSource | None = None,
    *,
    score_config: ScoreConfig = DEFAULT_SCORE_CONFIG,
) -> float:
    """Return the plausibility score in [0, 1] for one opponent."""
    return score_parts(
        assessment,
        config,
        intent_source,
        score_config=score_config,
    ).score


def breakdown_to_dict(parts: OpponentScore) -> dict[str, Any]:
    """Plain mapping useful for logs and CLI explanations."""
    return {
        "score": parts.score,
        "subject_reaction": parts.subject_reaction,
        "opponent_reaction": parts.opponent_reaction,
        "short_pet": parts.short_pet,
        "aborted": parts.aborted,
        "interaction": parts.interaction,
        "route_certainty": parts.route_certainty,
        "subject_evidence": (
            None
            if parts.subject_reaction_parts.evidence is None
            else str(parts.subject_reaction_parts.evidence.value)
        ),
        "opponent_evidence": (
            None
            if parts.opponent_reaction_parts.evidence is None
            else str(parts.opponent_reaction_parts.evidence.value)
        ),
    }


__all__ = [
    "DEFAULT_SCORE_CONFIG",
    "OpponentScore",
    "ReactionPart",
    "ScoreConfig",
    "breakdown_to_dict",
    "score_opponent",
    "score_parts",
]
