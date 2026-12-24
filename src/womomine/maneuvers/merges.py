"""Places where lanes join outside intersections, and vehicles using them (B2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from womomine.context import ScenarioContext


class MergeKind(StrEnum):
    CONNECTED = "connected"  # several lanes share one successor
    LANE_END = "lane_end"  # a lane ends beside the lane it must join


@dataclass(frozen=True)
class MergeSite:
    """A genuine merge on the map. Map artefacts and junctions are excluded."""

    kind: MergeKind
    xy: np.ndarray
    downstream_lane: int
    approach_lanes: tuple[int, ...]


class MergeStage(StrEnum):
    COMPLETED = "completed"
    IN_PROGRESS = "in_progress"  # observation ended before the lanes had joined


@dataclass(frozen=True)
class Merge:
    """One agent passing (or approaching) one merge site."""

    agent: int
    site: MergeSite
    stage: MergeStage
    approach_lane: int  # which of ``site.approach_lanes`` it came from
    t_first: int  # first step observed on that approach
    t_merge: int | None  # body centre reaches the downstream lane
    entered_by_lane_change: bool  # moved into approach_lane shortly before the merge
    route: np.ndarray  # observed path, extended along the downstream lane
    # Names of checks that fell slightly short; empty for a clear case.
    doubts: tuple[str, ...]


def find_merge_sites(ctx: ScenarioContext) -> list[MergeSite]:
    """All merge sites of the scene."""
    raise NotImplementedError


def find_merges(ctx: ScenarioContext, agent: int) -> list[Merge]:
    """Merge sites that ``agent`` passes or approaches, in time order.

    Agents whose approach lane was never observed are left out: without it a
    merge cannot be told apart from following.
    """
    raise NotImplementedError
