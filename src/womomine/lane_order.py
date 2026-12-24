"""Who is directly ahead of and behind a position in a lane (B1, B2, B3)."""

from __future__ import annotations

from dataclasses import dataclass

from womomine.context import ScenarioContext


@dataclass(frozen=True)
class AdjacentVehicle:
    agent: int
    gap_m: float  # bumper to bumper along the lane; negative while overlapping
    headway_s: float | None  # gap over the rear vehicle's speed; None if it stands


@dataclass(frozen=True)
class LaneNeighbours:
    ahead: AdjacentVehicle | None
    behind: AdjacentVehicle | None


def neighbours_in_lane(ctx: ScenarioContext, agent: int, lane_id: int, t: int) -> LaneNeighbours:
    """Nearest vehicle on each side of ``agent``'s projection onto ``lane_id``.

    The lane is continued through its predecessors and successors. ``agent``
    itself need not be in the lane, so this also answers "who would be next to
    me if I moved over now". Vehicles in other lanes are never returned.
    """
    raise NotImplementedError
