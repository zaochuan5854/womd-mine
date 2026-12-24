"""When two agents competed for one region, and in which order they used it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext

from .types import EvidenceConfig, PassageInterval, RejectionReason


@dataclass(frozen=True)
class PairTiming:
    """Spec 3.2 for one subject, one opponent and one region."""

    subject: PassageInterval | None
    opponent: PassageInterval | None
    conflict_runs: tuple[tuple[int, int], ...]  # inclusive steps where 3.2 holds
    window: np.ndarray  # (91,) conflict_runs extended by the reaction grace
    opponent_first: bool | None
    pet: float | None  # seconds
    gave_up_step: int | None  # subject had started into the region and turned back
    rejection: RejectionReason | None  # why this pair is no conflict at all


def pair_timing(
    ctx: ScenarioContext,
    subject: int,
    opponent: int,
    region: np.ndarray,
    subject_route: np.ndarray | None,
    opponent_route: np.ndarray | None,
    config: EvidenceConfig,
) -> PairTiming:
    """Passage of both bodies through the region and the resulting conflict."""
    raise NotImplementedError
