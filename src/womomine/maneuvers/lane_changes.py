"""Lane changes and lane-change attempts (used by B1 and B3)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from womomine.context import ScenarioContext


class LaneChangeStage(StrEnum):
    COMPLETED = "completed"  # settled in the target lane
    IN_PROGRESS = "in_progress"  # observation ended while moving across
    ABORTED = "aborted"  # started to move across and returned


@dataclass(frozen=True)
class LaneChange:
    """One lane change of one agent. Steps are 0..90."""

    agent: int
    stage: LaneChangeStage
    side: str  # "left" or "right"
    from_lane: int
    to_lane: int  # target lane at the moment the boundary is (or would be) crossed
    t_start: int  # lateral movement begins
    t_cross: int | None  # body centre crosses the lane boundary
    t_end: int  # settled, returned, or last observed step
    lateral_shift_m: float  # largest shift toward the target lane
    lane_width_m: float
    route: np.ndarray  # observed path, extended along the target lane
    left_censored: bool  # movement was already under way when first observed
    # Names of checks that fell slightly short; empty for a clear case.
    doubts: tuple[str, ...]


def find_lane_changes(ctx: ScenarioContext, agent: int) -> list[LaneChange]:
    """Lane changes of ``agent`` in time order, for subjects and opponents alike.

    A lane-id change alone is not a lane change: real lateral motion between
    neighbouring lanes is required. Forks, connectors and lanes that end or
    join another lane (see ``merges``) are not lane changes.
    """
    raise NotImplementedError
