"""How a vehicle's heading swung away from a lane path and back.

A lane change is an S-shaped movement: relative to the road the heading leaves
parallel, points towards the new lane, and becomes parallel again. A turn only
decays towards parallel once the vehicle is in its new road. This module
describes the swings; whether one is a lane change is for
``maneuvers.lane_changes`` to decide.

Headings are compared with the path direction at the vehicle's position, so a
curved road gives no swing. The opposite error exists too: a lane that bends
away under a vehicle going straight gives a swing relative to that lane only.
``own_turn_rad`` tells the two apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext
from womomine.lane_paths import LanePath


@dataclass(frozen=True)
class HeadingSwing:
    """One swing to one side. Steps are 0..90; angles are radians."""

    side: str  # "left" or "right": where the vehicle points relative to the path
    t_start: int  # the angle starts to grow, from parallel or from a remaining angle
    t_peak: int
    t_end: int  # parallel again, or the last step before the angle grows again
    start_rad: float  # angle still left at t_start; near 0 when it began parallel
    peak_rad: float
    end_rad: float
    own_turn_rad: float  # change of the vehicle's own heading from t_start to t_peak,
    # positive towards ``side``; near 0 when the road bends and the vehicle does not
    grew: bool  # False: the angle was only ever decaying, as when leaving a turn
    start_observed: bool  # False: already under way at the first observed step
    end_observed: bool  # False: observation ended before it was parallel again


def relative_heading(ctx: ScenarioContext, agent: int, path: LanePath) -> np.ndarray:
    """(91,) smoothed heading minus path direction, positive to the left.

    NaN where the agent is not observed or not alongside the path, and where it
    is too slow for its heading to say where it is going.
    """
    raise NotImplementedError


def heading_swings(ctx: ScenarioContext, agent: int, path: LanePath) -> tuple[HeadingSwing, ...]:
    """All swings against ``path`` in time order, small ones included.

    Consecutive swings to the same side are separate when the angle clearly
    dipped in between, as in two lane changes in a row.
    """
    raise NotImplementedError
