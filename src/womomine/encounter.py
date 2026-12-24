"""From "these agents may conflict" to an ``Event`` or ``NearMiss``.

Detectors describe *who* meets *where*; this module runs the shared evidence
assessment and fills in the record. It contains no rule that applies to only
one event type.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from womomine.context import ScenarioContext
from womomine.events import ConflictLocation, Event, EventType, IntentSource, NearMiss
from womomine.evidence import DEFAULT_CONFIG, EventSummary, EvidenceConfig, OpponentAssessment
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


def assess(ctx: ScenarioContext, encounter: Encounter) -> AssessedEncounter:
    """Assess every candidate against the others and the bystanders, and summarise.

    Bystanders only explain motion away; they never become opponents.
    """
    raise NotImplementedError


def build_event(
    ctx: ScenarioContext,
    assessed: AssessedEncounter,
    signal: SignalClassification | None = None,
) -> Event:
    """Complete event record: identity, opponents, times, signal, censoring, D1 tag."""
    raise NotImplementedError


def evidence_near_misses(ctx: ScenarioContext, assessed: AssessedEncounter) -> list[NearMiss]:
    """Candidates that gain evidence when exactly one threshold is relaxed a little."""
    raise NotImplementedError


def condition_near_miss(
    ctx: ScenarioContext,
    encounter: Encounter,
    opponent: int | None,
    condition: str,
    values: Mapping[str, float | int | None],
) -> NearMiss:
    """Near miss for a type-specific condition that only the detector knows."""
    raise NotImplementedError
