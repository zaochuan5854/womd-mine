"""Difficulty metrics: required deceleration, minimum TTC and maximum deceleration."""

from __future__ import annotations

from typing import Any

import numpy as np
from shapely.geometry import Polygon

from womomine import kinematics
from womomine.geometry import agent_size

from .motion import phase_profile
from .passage import route_projection, route_region_profile
from .types import N_STEPS, EvidenceConfig


def _speed_at_step(ctx: Any, agent: int, t_start: float) -> float | None:
    profile = phase_profile(ctx, int(agent))
    valid = np.flatnonzero(profile.valid)
    if valid.size == 0:
        return None
    near = valid[np.argmin(np.abs(valid.astype(float) - float(t_start)))]
    sp = profile.speed[int(near)]
    return float(sp) if np.isfinite(sp) else None


def virtual_arrival(
    ctx: Any,
    subject: int,
    t_start: float,
    region: Polygon,
    subject_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> float | None:
    """Free-motion arrival at the region from the conflict start (spec 3.5)."""
    from .timing import ArrivalModel

    model = ArrivalModel(ctx, int(subject), subject_route, region, cfg)
    return model.arrival_from(int(round(float(t_start))))


def required_decel(
    ctx: Any,
    subject: int,
    region: Polygon,
    t_start: float,
    opponent_target: float | None,
    subject_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> float | None:
    if opponent_target is None or opponent_target <= t_start:
        return None
    if subject_route is None:
        return None
    profile_info = route_region_profile(ctx, int(subject), subject_route, region, cfg)
    if profile_info is None or profile_info.s_enter is None:
        return None
    s_arr, _d = route_projection(ctx, int(subject), subject_route)
    valid = np.flatnonzero(np.isfinite(s_arr))
    if valid.size == 0:
        return None
    step = int(valid[np.argmin(np.abs(valid.astype(float) - float(t_start)))])
    s_now = float(s_arr[step])
    dist = float(profile_info.s_enter - s_now)
    if dist <= 0.001:
        return None
    speed = _speed_at_step(ctx, int(subject), float(t_start))
    if speed is None:
        return None
    arrival = (float(opponent_target) - float(t_start)) * cfg.dt
    if arrival <= 0:
        return None
    v, d, t = float(speed), float(dist), float(arrival)
    if v <= 0.0:
        return 0.0
    if v * t <= d + 1e-12:
        return 0.0
    val = 2.0 * (v * t - d) / (t * t) if d >= 0.5 * v * t - 1e-12 else v * v / (2.0 * d)
    return float(val) if np.isfinite(val) and val >= 0 else None


def min_ttc(
    interp: kinematics.InterpolationResult,
    agents: Any,
    subject: int,
    opponent: int,
    lo: int,
    hi: int,
    cfg: EvidenceConfig,
) -> float | None:
    ls, ws = agent_size(agents, subject)
    lo_, wo = agent_size(agents, opponent)
    hl_s, hw_s, hl_o, hw_o = (0.5 * ls, 0.5 * ws, 0.5 * lo_, 0.5 * wo)
    from womomine import geometry

    return geometry.min_ttc_steps(
        interp.valid[subject],
        interp.valid[opponent],
        interp.xy[subject],
        interp.xy[opponent],
        interp.vel[subject],
        interp.vel[opponent],
        interp.heading[subject],
        interp.heading[opponent],
        int(lo),
        int(hi),
        hl_s,
        hw_s,
        hl_o,
        hw_o,
        float(cfg.ttc_horizon_s),
    )


def max_decel_value(
    accel: np.ndarray, valid: np.ndarray, lo: int = 0, hi: int = N_STEPS - 1
) -> float | None:
    vals = np.asarray(accel, dtype=np.float64)[max(0, lo) : min(N_STEPS - 1, hi) + 1]
    m = np.asarray(valid, dtype=bool)[max(0, lo) : min(N_STEPS - 1, hi) + 1]
    finite = vals[m & np.isfinite(vals)]
    if finite.size == 0:
        return None
    return float(np.min(finite))
