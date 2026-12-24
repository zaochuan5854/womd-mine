"""How a vehicle would have moved from some moment on if nobody were in its way.

This is the yardstick for "it slowed for somebody": a vehicle that slows no
more than the bend ahead requires has not reacted, and two road users who would
have come close without the change are the ones who had something to settle.
Signals, stop signs and other road users are left out on purpose; ``evidence``
adds them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext


@dataclass(frozen=True)
class FreeMotion:
    """Motion along ``route`` from step ``t0``, sampled every 0.1 s."""

    t0: int
    s: np.ndarray  # (N,) m along the route, s[0] at the vehicle centre at t0
    v: np.ndarray  # (N,) m/s
    curve_limited: np.ndarray  # (N,) bool: slower than at t0 because of a bend ahead


def curve_speed(route: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Speed (m/s) at which vehicles usually take the bend at each ``s``; inf if straight."""
    raise NotImplementedError


def free_motion(
    ctx: ScenarioContext, agent: int, route: np.ndarray, t0: int, horizon_s: float = 8.0
) -> FreeMotion:
    """Motion of a vehicle or cyclist along ``route`` (P, 2) from its state at ``t0``.

    Keeps the speed it had at ``t0``, or sets off to a usual speed when it was
    standing, and slows in time for bends with a usual deceleration.
    """
    raise NotImplementedError
