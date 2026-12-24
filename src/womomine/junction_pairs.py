"""How two junction passes relate (shared by A4 and A5).

Answers three questions about two vehicles at one intersection: do they come
from different approaches, where do their routes meet, and does the pair meet
A4's stop-sign arrival condition.  Keeping the arrival condition here makes A4
and A5 complementary by construction.  Whether anybody reacted is left to
``evidence``.
"""

from __future__ import annotations

import numpy as np

from womomine import regions
from womomine.context import ScenarioContext
from womomine.maneuvers.junction_passes import JunctionPass

STEPS_PER_SECOND = 10.0


def approach_angle_deg(a: JunctionPass, b: JunctionPass) -> float | None:
    """Difference of the approach travel directions, 0..180 degrees."""
    if a.approach_heading is None or b.approach_heading is None:
        return None
    diff = float(a.approach_heading) - float(b.approach_heading)
    return float(abs(np.degrees((diff + np.pi) % (2.0 * np.pi) - np.pi)))


def different_approaches(a: JunctionPass, b: JunctionPass, min_angle_deg: float) -> bool:
    """Same intersection, entered from different roads."""
    if a.intersection is None or a.intersection != b.intersection:
        return False
    angle = approach_angle_deg(a, b)
    if angle is None or angle < min_angle_deg:
        return False
    return a.approach_lane is None or a.approach_lane != b.approach_lane


def same_exit_lane(a: JunctionPass, b: JunctionPass) -> bool:
    return a.exit_lane is not None and a.exit_lane == b.exit_lane


def meeting_region(
    ctx: ScenarioContext, a: JunctionPass, b: JunctionPass
) -> np.ndarray | None:
    """Where the two routes join or cross; ``None`` when they do not meet."""
    if same_exit_lane(a, b):
        return regions.joining_region(
            ctx, a.agent, a.route, b.agent, b.route, known_join=True
        )
    return regions.crossing_region(ctx, a.agent, a.route, b.agent, b.route)


def arrival_gap_s(a: JunctionPass, b: JunctionPass) -> float | None:
    """Observed difference of the stop-line arrivals."""
    if a.t_arrive is None or b.t_arrive is None:
        return None
    return abs(a.t_arrive - b.t_arrive) / STEPS_PER_SECOND


def _may_still_wait(earlier: JunctionPass, later: JunctionPass) -> bool:
    """``earlier`` may be at its stop line at a possible arrival of ``later``."""
    first_possible = max(later.arrive_bounds[0], earlier.arrive_bounds[0])
    if earlier.t_depart is not None and earlier.t_depart < first_possible:
        return False
    if earlier.t_exit is not None and earlier.t_exit <= first_possible:
        return False
    if earlier.arrived_by_stop:
        return True
    if earlier.t_arrive is None and earlier.arrive_bounds[1] < np.inf:
        # First seen past its line: it is not waiting there any more.
        return False
    return earlier.t_enter is None or earlier.t_enter > first_possible


def is_stop_sign_order(a: JunctionPass, b: JunctionPass, window_s: float) -> bool:
    """A4's condition: both approaches have a stop sign, the junction has no
    signal, and the arrivals are at most ``window_s`` apart or the earlier
    vehicle still waits when the later one arrives.

    Arrivals outside the observation are only known as ranges; such a pair
    qualifies unless the ranges rule the condition out.
    """
    for p in (a, b):
        if not p.has_stop_sign or p.has_signal or p.intersection_has_signal:
            return False
    (a_lo, a_hi), (b_lo, b_hi) = a.arrive_bounds, b.arrive_bounds
    smallest_gap = max(a_lo - b_hi, b_lo - a_hi, 0.0)
    if smallest_gap <= window_s * STEPS_PER_SECOND + 1e-9:
        return True
    return _may_still_wait(a, b) if a_hi < b_lo else _may_still_wait(b, a)


__all__ = [
    "approach_angle_deg",
    "arrival_gap_s",
    "different_approaches",
    "is_stop_sign_order",
    "meeting_region",
    "same_exit_lane",
]
