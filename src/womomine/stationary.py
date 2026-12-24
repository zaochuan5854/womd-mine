"""Which vehicles stayed stopped over a time range.

Several stage-3 questions need the same fact: was this vehicle stationary for
the whole range?  B4 treats a stopped vehicle in the lane as an obstacle,
``narrow_sections`` treats stopped vehicles at the roadside as boundaries of
the drivable width, and C1 uses the same answer.  Tracking jitter can make a
stopped vehicle appear to move for a step or two, so the test is based on a
robust position spread and median drift rather than on instantaneous speed.

The answer includes only vehicles (``AgentType.VEHICLE``).  A vehicle that is
not observed over enough of the range is not called stationary: motion outside
the observation cannot be ruled out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext
from womomine.types import AgentType

N_STEPS = 91


@dataclass(frozen=True)
class StationaryConfig:
    """Thresholds for "stayed stopped" (metres and fractions).

    ``min_observed_fraction=0.5`` requires at least half of the time range to
    be observed, so a vehicle seen only briefly is not assumed stopped.
    ``max_jitter_radius_m=1.5`` and ``jitter_quantile=0.9`` allow a few
    tracking jumps: 90% of observed positions must stay within 1.5 m of the
    median position.  ``max_median_drift_m=1.0`` compares the median positions
    in the first and last quarters of the valid observations, which rejects a
    slow creep (0.2 m/s over 9 s moves 1.8 m) while tolerating jitter.
    """

    min_observed_fraction: float = 0.5
    jitter_quantile: float = 0.9
    max_jitter_radius_m: float = 1.5
    max_median_drift_m: float = 1.0


DEFAULT_CONFIG = StationaryConfig()


def _stationary_mask_arrays(
    xy: np.ndarray,
    valid: np.ndarray,
    types: np.ndarray,
    start: int,
    end: int,
    config: StationaryConfig,
) -> np.ndarray:
    n = xy.shape[0]
    out = np.zeros(n, dtype=bool)
    if end < start or n == 0:
        return out
    steps = slice(start, end + 1, None)
    xys = np.asarray(xy[:, steps, :], dtype=np.float64)
    keep = np.asarray(valid[:, steps], dtype=bool) & np.isfinite(xys).all(axis=-1)
    n_steps = end - start + 1
    count = np.count_nonzero(keep, axis=1)
    enough = (
        (types == int(AgentType.VEHICLE))
        & (count >= 2)
        & (count >= config.min_observed_fraction * n_steps - 1e-9)
    )
    if not np.any(enough):
        return out
    rows = np.flatnonzero(enough)
    pts = xys[rows]
    keep_r = keep[rows]
    cnt = count[rows].astype(np.float64)
    # Mean centre is sufficient because tracking jitter has no systematic bias,
    # and counting the fraction inside the radius avoids a slow nan-quantile.
    x_sum = np.sum(np.where(keep_r, pts[:, :, 0], 0.0), axis=1)
    y_sum = np.sum(np.where(keep_r, pts[:, :, 1], 0.0), axis=1)
    cx = x_sum / np.maximum(cnt, 1.0)
    cy = y_sum / np.maximum(cnt, 1.0)
    dx = pts[:, :, 0] - cx[:, None]
    dy = pts[:, :, 1] - cy[:, None]
    dist = np.sqrt(dx * dx + dy * dy)
    within = keep_r & (dist <= config.max_jitter_radius_m + 1e-9)
    frac_inside = np.count_nonzero(within, axis=1) / np.maximum(cnt, 1.0)
    q = max(1, n_steps // 4)
    first_keep = keep_r[:, :q]
    last_keep = keep_r[:, -q:]
    first_cnt = np.count_nonzero(first_keep, axis=1).astype(np.float64)
    last_cnt = np.count_nonzero(last_keep, axis=1).astype(np.float64)
    first_x = np.sum(np.where(first_keep, pts[:, :q, 0], 0.0), axis=1) / np.maximum(first_cnt, 1.0)
    first_y = np.sum(np.where(first_keep, pts[:, :q, 1], 0.0), axis=1) / np.maximum(first_cnt, 1.0)
    last_x = np.sum(np.where(last_keep, pts[:, -q:, 0], 0.0), axis=1) / np.maximum(last_cnt, 1.0)
    last_y = np.sum(np.where(last_keep, pts[:, -q:, 1], 0.0), axis=1) / np.maximum(last_cnt, 1.0)
    drift = np.sqrt((last_x - first_x) ** 2 + (last_y - first_y) ** 2)
    ok = (
        (frac_inside >= config.jitter_quantile - 1e-9)
        & (first_cnt > 0)
        & (last_cnt > 0)
        & (drift <= config.max_median_drift_m + 1e-9)
    )
    out[rows[ok]] = True
    return out


def stationary_mask(
    ctx: ScenarioContext,
    start: int = 0,
    end: int = N_STEPS - 1,
    config: StationaryConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Boolean mask (one entry per agent) of vehicles stationary over the range."""
    start_i = max(0, int(start))
    end_i = min(N_STEPS - 1, int(end))

    def compute() -> np.ndarray:
        agents = ctx.scenario.agents
        n = len(agents.ids)
        out = np.zeros(n, dtype=bool)
        if end_i < start_i:
            return out
        interp = ctx.interp
        xy = np.asarray(interp.xy, dtype=np.float64)
        valid = np.asarray(interp.valid, dtype=bool)
        types = np.asarray(agents.types, dtype=np.int64)
        return _stationary_mask_arrays(
            xy, valid, types, start_i, end_i, config
        )

    return ctx.memo(
        ("stationary.mask", start_i, end_i, config),
        compute,
    )


def stationary_agents(
    ctx: ScenarioContext,
    start: int = 0,
    end: int = N_STEPS - 1,
    config: StationaryConfig = DEFAULT_CONFIG,
) -> list[int]:
    """Agent indices of vehicles stationary over the range."""
    mask = stationary_mask(ctx, start, end, config)
    return [int(i) for i in np.flatnonzero(mask).tolist()]


def is_stationary(
    ctx: ScenarioContext,
    agent: int,
    start: int = 0,
    end: int = N_STEPS - 1,
    config: StationaryConfig = DEFAULT_CONFIG,
) -> bool:
    mask = stationary_mask(ctx, start, end, config)
    idx = int(agent)
    return 0 <= idx < mask.shape[0] and bool(mask[idx])


__all__ = [
    "DEFAULT_CONFIG",
    "StationaryConfig",
    "is_stationary",
    "stationary_agents",
    "stationary_mask",
]
