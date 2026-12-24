"""How one agent moved, and what explains it without any opponent.

Everything here depends on a single agent (and its route), so it is computed
once per agent and reused for every opponent it is paired with.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext

from .types import EvidenceConfig, RejectionReason


@dataclass(frozen=True)
class AgentMotion:
    """Per-step facts of one agent; all arrays have shape (91,)."""

    agent: int
    valid: np.ndarray
    speed: np.ndarray
    accel: np.ndarray  # longitudinal, negative while braking
    slow: np.ndarray  # below the slow (vehicles) or stop (others) threshold
    braking: np.ndarray  # at least the evidence deceleration
    # Steps whose slowness or braking has a cause other than an opponent:
    # red signal, stop sign, launching, leader. Kept apart so that a rejection
    # can name its reason.
    causes: dict[RejectionReason, np.ndarray]


def agent_motion(
    ctx: ScenarioContext, agent: int, route: np.ndarray | None, config: EvidenceConfig
) -> AgentMotion:
    """Motion and opponent-independent causes, cached per scenario, agent and route."""
    raise NotImplementedError
