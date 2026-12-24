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
    try:
        return behavior.free_flow_arrival(
            ctx.scenario, subject, float(t_start), path, dist, None, _bcfg(cfg)
        )
    except Exception:
        return None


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
    try:
        val = behavior.required_decel(speed, dist, arrival)
    except Exception:
        return None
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
    best: float | None = None
    for t in range(max(0, lo), min(N_STEPS - 1, hi) + 1):
        if not (bool(interp.valid[subject, t]) and bool(interp.valid[opponent, t])):
            continue
        ps = np.asarray(interp.xy[subject, t], dtype=np.float64)
        po = np.asarray(interp.xy[opponent, t], dtype=np.float64)
        vs = np.asarray(interp.vel[subject, t], dtype=np.float64)
        vo = np.asarray(interp.vel[opponent, t], dtype=np.float64)
        hs = float(interp.heading[subject, t])
        ho = float(interp.heading[opponent, t])
        if not (
            np.isfinite(ps).all() and np.isfinite(po).all() and np.isfinite(hs) and np.isfinite(ho)
        ):
            continue
        us = np.array([np.cos(hs), np.sin(hs)])
        vls = np.array([-np.sin(hs), np.cos(hs)])
        uo = np.array([np.cos(ho), np.sin(ho)])
        vlo = np.array([-np.sin(ho), np.cos(ho)])
        d = po - ps
        vr = vo - vs
        tau_lo, tau_hi = (0.0, cfg.ttc_horizon_s)
        hit = True
        for axis in (us, vls, uo, vlo):
            r = (
                abs(float(axis @ us)) * hl_s
                + abs(float(axis @ vls)) * hw_s
                + abs(float(axis @ uo)) * hl_o
                + abs(float(axis @ vlo)) * hw_o
            )
            da, va = (float(axis @ d), float(axis @ vr))
            if abs(va) <= 1e-09:
                if abs(da) > r + 1e-09:
                    hit = False
                    break
                continue
            t1, t2 = ((-r - da) / va, (r - da) / va)
            if t1 > t2:
                t1, t2 = (t2, t1)
            tau_lo, tau_hi = (max(tau_lo, t1), min(tau_hi, t2))
            if tau_lo > tau_hi + 1e-09:
                hit = False
                break
        if hit and tau_lo <= tau_hi + 1e-09 and (tau_hi >= -1e-09):
            tau = max(0.0, tau_lo)
            if best is None or tau < best:
                best = tau
    return best


def max_decel_value(
    accel: np.ndarray, valid: np.ndarray, lo: int = 0, hi: int = N_STEPS - 1
) -> float | None:
    vals = np.asarray(accel, dtype=np.float64)[max(0, lo) : min(N_STEPS - 1, hi) + 1]
    m = np.asarray(valid, dtype=bool)[max(0, lo) : min(N_STEPS - 1, hi) + 1]
    finite = vals[m & np.isfinite(vals)]
    if finite.size == 0:
        return None
    return float(np.min(finite))
