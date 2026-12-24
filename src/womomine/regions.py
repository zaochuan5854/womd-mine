"""Where two agents' paths overlap.

This module answers only "which area do both bodies need". Whether anybody
reacted, who has priority and which event type applies are decided elsewhere.
All regions are (P,2) polygons accepted by ``evidence.assess_opponent``.
"""

from __future__ import annotations

import numpy as np

from womomine.context import ScenarioContext


def agent_route(ctx: ScenarioContext, agent: int) -> np.ndarray | None:
    """Observed path of an agent, extended along its lane (or straight ahead).

    Meant for opponents. A maneuver already carries the better ``route`` of its
    own agent. ``None`` when the agent never moves enough to have a direction.
    """
    raise NotImplementedError


def crossing_region(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    opponent: int,
    opponent_route: np.ndarray,
) -> np.ndarray | None:
    """First area covered by both bodies on paths that cross or oppose.

    ``None`` when the body-width paths do not overlap, e.g. two vehicles
    entering different lanes of the same road.
    """
    raise NotImplementedError


def joining_region(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    opponent: int,
    opponent_route: np.ndarray,
) -> np.ndarray | None:
    """Short area where two paths that end up in the same lane start to overlap.

    It begins where the bodies can no longer be side by side, not at the point
    where the map joins the lanes, and it is short so that the time between the
    first body leaving and the second one entering is the real gap.
    """
    raise NotImplementedError


def crosswalk_region(
    ctx: ScenarioContext,
    crosswalk_id: int,
    subject: int,
    subject_route: np.ndarray,
) -> np.ndarray | None:
    """Part of a crosswalk swept by the subject, or ``None`` if it is not crossed."""
    raise NotImplementedError
