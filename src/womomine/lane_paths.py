"""One continuous centreline through a lane, and the lanes that run beside it.

WOMD cuts a lane into short pieces at every topology change. Measuring a
lateral position against a single piece, or against its straight extension past
the end, turns the end of a piece or a kink in its centreline into sideways
motion of the vehicle. Every question of the form "how far is this body from
that lane" is therefore asked of a :class:`LanePath`, never of a lane id.

This module describes the road only. What a vehicle did (``maneuvers``) and who
is next to it (``lane_order``) are decided by its callers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext


@dataclass(frozen=True)
class LanePath:
    """Connected lanes joined into one polyline, in driving order."""

    lane_ids: tuple[int, ...]
    points: np.ndarray  # (P,2)
    lane_start_s: tuple[float, ...]  # arclength at which each lane begins

    def locate(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(s, d)`` of each point; left is positive.

        Both are NaN for a point beyond either end: a path that ends says
        nothing about positions after it, and the caller must not guess.
        """
        raise NotImplementedError

    def lane_at(self, s: float) -> int:
        """Lane id at arclength ``s`` (within the path)."""
        raise NotImplementedError


def lane_path(
    ctx: ScenarioContext,
    lane_id: int,
    *,
    follow: np.ndarray | None = None,
    back_m: float = 120.0,
    ahead_m: float = 120.0,
) -> LanePath:
    """The path through ``lane_id``, continued both ways.

    Where the lane forks or is joined, the branch nearest to ``follow`` (a
    polyline, normally an observed trajectory) is taken as far as ``follow``
    reaches; beyond it, or without it, the branch that bends least.
    """
    raise NotImplementedError


@dataclass(frozen=True)
class Beside:
    """A same-direction path next to another one."""

    path: LanePath
    separation_m: float  # centre to centre at the queried position
    # Range of arclength on the *base* path over which the two are separate
    # lanes. Outside it they fork, join or no longer both exist.
    s_from: float
    s_to: float
    # What bounds that range: "fork" (they part from one lane), "join" (they
    # become one lane), "opens"/"ends" (the neighbour begins or stops without a
    # connection), or "horizon" (still separate where the path was cut off).
    from_reason: str
    to_reason: str


def path_beside(
    ctx: ScenarioContext,
    base: LanePath,
    s: float,
    side: str,
    *,
    follow: np.ndarray | None = None,
) -> Beside | None:
    """The nearest same-direction lane on ``side`` ("left"/"right") at ``s``.

    Decided from geometry; WOMD neighbour lists are incomplete and only break
    ties. ``None`` when no separate lane is there, e.g. before a fork.
    """
    raise NotImplementedError
