"""Which observed positions belong to one physical object?

Tracks sometimes switch to another object: the position leaps tens of metres
within one 0.1 s step.  Such a leap looks like a stop, a reversal or a violent
reaction, so whatever is measured across it says nothing about the driver.
"""

from __future__ import annotations

import numpy as np

from womomine.context import ScenarioContext

# A step may differ from the median of its neighbours by this much.  1 m in
# 0.1 s is a speed change of 10 m/s; hard braking (8 m/s^2) gives under 0.1 m.
MAX_STEP_DEVIATION_M = 1.0
NEIGHBOUR_STEPS = 3


def jump_steps(xy: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Steps ``t`` whose recorded position leapt from ``t - 1`` (both observed)."""
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    ok = np.asarray(valid, dtype=bool)
    observed = ok[1:] & ok[:-1]
    if not observed.any():
        return np.zeros(0, dtype=np.int64)
    moves = np.where(observed[:, None], np.diff(pts, axis=0), np.nan)
    padded = np.pad(moves, ((NEIGHBOUR_STEPS, NEIGHBOUR_STEPS), (0, 0)), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * NEIGHBOUR_STEPS + 1, axis=0)
    steps = np.flatnonzero(observed)
    typical = np.nanmedian(windows[steps], axis=-1)
    deviation = np.hypot(*(moves[steps] - typical).T)
    return steps[deviation > MAX_STEP_DEVIATION_M] + 1


def track_jumps(ctx: ScenarioContext, agent: int) -> np.ndarray:
    """:func:`jump_steps` of one agent's recorded track, once per scene."""
    idx = int(agent)

    def compute() -> np.ndarray:
        agents = ctx.scenario.agents
        return jump_steps(agents.xy[idx], agents.valid[idx])

    return ctx.memo(("track_quality.jumps", idx), compute)


__all__ = ["MAX_STEP_DEVIATION_M", "jump_steps", "track_jumps"]
