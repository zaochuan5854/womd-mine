"""Per-opponent decision evidence shared by detector types (spec 3.2-3.6).

Detector-independent: checks whether *this* opponent in *this* conflict region
changed the subject/opponent motion or produced a short PET while the 3.2
conflict condition held. Bodies are measured as rectangles; route extensions
give inferred passages with an explicit observed/inferred basis.
"""

from __future__ import annotations

from .assess import assess_opponent
from .score import (
    DEFAULT_SCORE_CONFIG,
    OpponentScore,
    ReactionPart,
    ScoreConfig,
    breakdown_to_dict,
    score_opponent,
    score_parts,
)
from .summary import summarize
from .types import (
    DEFAULT_CONFIG,
    N_STEPS,
    SAME_DIRECTION_CONFIG,
    EventSummary,
    EvidenceConfig,
    OpponentAssessment,
    PassageInterval,
    RejectionReason,
)

__all__ = [
    "DEFAULT_CONFIG",
    "DEFAULT_SCORE_CONFIG",
    "SAME_DIRECTION_CONFIG",
    "OpponentScore",
    "ReactionPart",
    "ScoreConfig",
    "breakdown_to_dict",
    "score_opponent",
    "score_parts",
    "N_STEPS",
    "EventSummary",
    "EvidenceConfig",
    "OpponentAssessment",
    "PassageInterval",
    "RejectionReason",
    "assess_opponent",
    "summarize",
]
