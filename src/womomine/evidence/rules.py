"""One function per kind of evidence in spec 3.3.

Each rule answers one question from facts already computed by ``motion`` and
``timing``. Rules do not read trajectories and do not call each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .motion import AgentMotion
from .timing import PairTiming
from .types import EvidenceConfig, RejectionReason


@dataclass(frozen=True)
class Finding:
    """Outcome of one rule. ``rejection`` is None when accepted or not applicable."""

    accepted: bool
    runs: tuple[tuple[int, int], ...] = ()  # accepted steps, inclusive
    rejection: RejectionReason | None = None
    value: float | None = None  # duration, deceleration or PET that was tested


def slowed_or_stopped(
    motion: AgentMotion, timing: PairTiming, others: np.ndarray, config: EvidenceConfig
) -> Finding:
    """Did the agent wait in front of the region because of the other one?

    ``others`` marks steps already explained by a more urgent third agent.
    """
    raise NotImplementedError


def braked(
    motion: AgentMotion, timing: PairTiming, others: np.ndarray, config: EvidenceConfig
) -> Finding:
    """Did the agent brake because of the other one?"""
    raise NotImplementedError


def short_pet(
    subject: AgentMotion, opponent: AgentMotion, timing: PairTiming, config: EvidenceConfig
) -> Finding:
    """Did both really pass within the threshold, not timed by a signal or sign?"""
    raise NotImplementedError


def aborted(subject: AgentMotion, timing: PairTiming, config: EvidenceConfig) -> Finding:
    """Did the subject give up a movement it had begun during the conflict?"""
    raise NotImplementedError
