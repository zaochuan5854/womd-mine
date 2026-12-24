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
    start = max(0, lo)
    stop = min(N_STEPS - 1, hi)
    if start > stop:
        return None
    steps = np.arange(start, stop + 1, dtype=np.int64)
    valid_s = np.asarray(interp.valid[subject], dtype=bool)[steps]
    valid_o = np.asarray(interp.valid[opponent], dtype=bool)[steps]
    sel = valid_s & valid_o
    if not np.any(sel):
        return None
    steps = steps[sel]
    ps = np.asarray(interp.xy[subject, steps], dtype=np.float64)
    po = np.asarray(interp.xy[opponent, steps], dtype=np.float64)
    vs = np.asarray(interp.vel[subject, steps], dtype=np.float64)
    vo = np.asarray(interp.vel[opponent, steps], dtype=np.float64)
    hs = np.asarray(interp.heading[subject, steps], dtype=np.float64)
    ho = np.asarray(interp.heading[opponent, steps], dtype=np.float64)
    finite = (
        np.isfinite(ps).all(axis=1)
        & np.isfinite(po).all(axis=1)
        & np.isfinite(hs)
        & np.isfinite(ho)
    )
    if not np.any(finite):
        return None
    ps = ps[finite]
    po = po[finite]
    vs = vs[finite]
    vo = vo[finite]
    hs = hs[finite]
    ho = ho[finite]
    n = ps.shape[0]
    cs, ss = np.cos(hs), np.sin(hs)
    co, so = np.cos(ho), np.sin(ho)
    us = np.stack([cs, ss], axis=1)
    vls = np.stack([-ss, cs], axis=1)
    uo = np.stack([co, so], axis=1)
    vlo = np.stack([-so, co], axis=1)
    d = po - ps
    vr = vo - vs
    tau_lo = np.zeros(n, dtype=np.float64)
    tau_hi = np.full(n, float(cfg.ttc_horizon_s), dtype=np.float64)
    hit = np.ones(n, dtype=bool)
    for axis in (us, vls, uo, vlo):
        du = np.abs(np.sum(axis * us, axis=1))
        dv = np.abs(np.sum(axis * vls, axis=1))
        duo = np.abs(np.sum(axis * uo, axis=1))
        dvo = np.abs(np.sum(axis * vlo, axis=1))
        r = du * hl_s + dv * hw_s + duo * hl_o + dvo * hw_o
        da = np.sum(axis * d, axis=1)
        va = np.sum(axis * vr, axis=1)
        par = np.abs(va) <= 1e-09
        hit &= ~(par & (np.abs(da) > r + 1e-09))
        nonpar = ~par
        if np.any(nonpar):
            safe_va = np.where(nonpar, va, 1.0)
            t1 = (-r - da) / safe_va
            t2 = (r - da) / safe_va
            swap = t1 > t2
            lo_t = np.where(swap, t2, t1)
            hi_t = np.where(swap, t1, t2)
            tau_lo = np.where(nonpar, np.maximum(tau_lo, lo_t), tau_lo)
            tau_hi = np.where(nonpar, np.minimum(tau_hi, hi_t), tau_hi)
            hit &= ~(nonpar & (tau_lo > tau_hi + 1e-09))
    ok = hit & (tau_lo <= tau_hi + 1e-09) & (tau_hi >= -1e-09)
    if not np.any(ok):
        return None
    tau = np.maximum(0.0, tau_lo[ok])
    return float(np.min(tau))


def max_decel_value(
    accel: np.ndarray, valid: np.ndarray, lo: int = 0, hi: int = N_STEPS - 1
) -> float | None:
    vals = np.asarray(accel, dtype=np.float64)[max(0, lo) : min(N_STEPS - 1, hi) + 1]
    m = np.asarray(valid, dtype=bool)[max(0, lo) : min(N_STEPS - 1, hi) + 1]
    finite = vals[m & np.isfinite(vals)]
    if finite.size == 0:
        return None
    return float(np.min(finite))
