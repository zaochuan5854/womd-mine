"""Whether people on a crosswalk may walk, inferred from vehicle signals.

WOMD records no pedestrian signals. A person who stands at the kerb and starts
when the light changes did not yield to a turning car, so the light has to be
inferred from the vehicle signals around the crosswalk. This module answers
only "may people walk now"; why one particular person waited is for
``evidence`` to decide.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from womomine.context import ScenarioContext


class WalkState(IntEnum):
    UNKNOWN = 0  # no signal here, or the recorded ones do not settle it
    HELD = 1  # vehicles that people must not walk in front of have the green
    FREE = 2  # those are held, and traffic running along the crosswalk may go


def walk_series(ctx: ScenarioContext, crosswalk_id: int) -> np.ndarray:
    """(91,) ``WalkState`` of one crosswalk.

    HELD while traffic going straight across it, or turning across it on a
    protected arrow, has the green. Also HELD while both that traffic and the
    traffic running along the crosswalk have red (another phase or all-red).
    A turn that crosses it on a round green says nothing: it must give way.
    """
    raise NotImplementedError
