"""Difficulty metrics: required deceleration, minimum TTC and maximum deceleration."""

from __future__ import annotations

from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from womomine import behavior, kinematics
from womomine.geometry import agent_size

from .types import N_STEPS, EvidenceConfig, _bcfg


def path_for_agent(
    interp: kinematics.InterpolationResult, agent: int, t_start: float, route_pts: np.ndarray | None
) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return (None, None, None)
    idx = valid[np.argmin(np.abs(valid.astype(float) - float(t_start)))]
    pos = np.asarray(interp.xy[agent, int(idx)], dtype=np.float64)
    if not np.isfinite(pos).all():
        return (None, None, None)
    vel = np.asarray(interp.vel[agent, int(idx)], dtype=np.float64)
    speed = float(np.linalg.norm(vel)) if np.isfinite(vel).all() else 0.0
    parts = [pos[None, :]]
    later = valid[valid >= idx]
    if later.size > 1:
        pts = np.asarray(interp.xy[agent, later], dtype=np.float64)
        if np.isfinite(pts).all():
            parts.append(pts[1:])
    if route_pts is not None:
        parts.append(route_pts)
    raw = np.vstack(parts)
    keep = np.ones(raw.shape[0], dtype=bool)
    if raw.shape[0] > 1:
        keep[1:] = np.linalg.norm(np.diff(raw, axis=0), axis=1) > 1e-06
    raw = raw[keep]
    return (raw if raw.shape[0] >= 2 else None, pos, speed)


def distance_to_region(
    path_pts: np.ndarray, start_pos: np.ndarray, region: Polygon
) -> float | None:
    line = LineString(path_pts)
    s0 = float(line.project(Point(float(start_pos[0]), float(start_pos[1]))))
    inter = line.intersection(region)
    if inter.is_empty:
        return None
    coords: list[tuple[float, float]] = []
    geoms = list(getattr(inter, "geoms", [inter]))
    while geoms:
        g = geoms.pop()
        if hasattr(g, "exterior"):
            coords.extend(list(g.exterior.coords))
        elif hasattr(g, "coords"):
            coords.extend(list(g.coords))
        elif hasattr(g, "geoms"):
            geoms.extend(list(g.geoms))
    cand = []
    for c in coords:
        s = float(line.project(Point(float(c[0]), float(c[1]))))
        if s >= s0 - 1e-06:
            cand.append(s)
    if not cand:
        return None
    return max(0.0, min(cand) - s0)


def virtual_arrival(
    ctx: Any,
    subject: int,
    t_start: float,
    region: Polygon,
    subject_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> float | None:
    path, pos, _speed = path_for_agent(ctx.interp, subject, t_start, subject_route)
    if path is None or pos is None:
        return None
    dist = distance_to_region(path, pos, region)
    if dist is None:
        return None
    return behavior.free_flow_arrival(
        ctx.scenario, subject, float(t_start), path, dist, None, _bcfg(cfg)
    )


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
    path, pos, speed = path_for_agent(ctx.interp, subject, t_start, subject_route)
    if path is None or pos is None or speed is None:
        return None
    dist = distance_to_region(path, pos, region)
    if dist is None or dist <= 0.001:
        return None
    arrival = (float(opponent_target) - float(t_start)) * cfg.dt
    val = behavior.required_decel(speed, dist, arrival)
    if not np.isfinite(val) or val < 0:
        return None
    return float(val)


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
