"""Per-scene, per-agent observation facts shared by stage-3 modules.

Repeatedly filtering valid positions, speeds, bounding boxes and headings for
every subject/opponent pair was a large part of the B4/C1 cost.  These arrays
are derived once per scene and memoized in ``ScenarioContext``; callers must
treat them as read-only.

Only observation facts live here.  Lane selection is ``ScenarioContext``'s
shared lane track, lane paths are ``lane_paths`` and route continuation belongs
to ``regions.agent_routes`` / ``route_extension``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womdmine.context import ScenarioContext

N_STEPS = 91


@dataclass(frozen=True)
class AgentFacts:
    """Observation arrays for all agents in one scene."""

    xy: np.ndarray  # (N, 91, 2)
    valid_xy: np.ndarray  # (N, 91) bool
    minx: np.ndarray  # (N,)
    maxx: np.ndarray
    miny: np.ndarray
    maxy: np.ndarray
    heading: np.ndarray  # (N,), first observed heading or NaN

    def trajectory(self, agent: int) -> np.ndarray:
        idx = int(agent)
        if idx < 0 or idx >= self.xy.shape[0]:
            return np.zeros((0, 2), dtype=np.float64)
        return self.xy[idx][self.valid_xy[idx]]


@dataclass(frozen=True)
class MotionFacts:
    """Per-step speeds of all agents, used only for cheap screening."""

    speed: np.ndarray  # (N, 91), NaN where invalid
    min_speed: np.ndarray  # (N,)
    max_speed: np.ndarray  # (N,)


def _motion_facts(ctx: ScenarioContext) -> MotionFacts:
    interp = ctx.interp
    valid = np.asarray(interp.valid, dtype=bool)
    n = valid.shape[0]
    vel = np.asarray(interp.vel, dtype=np.float64)
    vel_ok = valid & np.isfinite(vel).all(axis=-1)
    speed = np.full((n, N_STEPS), np.nan, dtype=np.float64)
    speed[vel_ok] = np.hypot(vel[vel_ok, 0], vel[vel_ok, 1])
    min_speed = np.full(n, np.nan, dtype=np.float64)
    max_speed = np.full(n, np.nan, dtype=np.float64)
    has_v = np.any(np.isfinite(speed), axis=1)
    if np.any(has_v):
        lo = np.where(np.isfinite(speed), speed, np.inf)
        hi = np.where(np.isfinite(speed), speed, -np.inf)
        min_speed[has_v] = np.min(lo[has_v], axis=1)
        max_speed[has_v] = np.max(hi[has_v], axis=1)
    return MotionFacts(
        speed=np.ascontiguousarray(speed),
        min_speed=min_speed,
        max_speed=max_speed,
    )


def motion_facts(ctx: ScenarioContext) -> MotionFacts:
    return ctx.memo(("agent_facts.motion.v1",), lambda: _motion_facts(ctx))


def _facts(ctx: ScenarioContext) -> AgentFacts:
    interp = ctx.interp
    valid = np.asarray(interp.valid, dtype=bool)
    xy = np.asarray(interp.xy, dtype=np.float64)
    finite = valid & np.isfinite(xy).all(axis=-1)
    n = xy.shape[0]
    heading_raw = np.asarray(interp.heading, dtype=np.float64)
    minx = np.full(n, np.nan, dtype=np.float64)
    maxx = np.full(n, np.nan, dtype=np.float64)
    miny = np.full(n, np.nan, dtype=np.float64)
    maxy = np.full(n, np.nan, dtype=np.float64)
    has = np.any(finite, axis=1)
    if np.any(has):
        x = np.where(finite, xy[:, :, 0], np.inf)
        y = np.where(finite, xy[:, :, 1], np.inf)
        minx[has] = np.min(x[has], axis=1)
        miny[has] = np.min(y[has], axis=1)
        x = np.where(finite, xy[:, :, 0], -np.inf)
        y = np.where(finite, xy[:, :, 1], -np.inf)
        maxx[has] = np.max(x[has], axis=1)
        maxy[has] = np.max(y[has], axis=1)
    heading = np.full(n, np.nan, dtype=np.float64)
    h_ok = valid & np.isfinite(heading_raw)
    h_has = np.any(h_ok, axis=1)
    if np.any(h_has):
        first_idx = np.argmax(h_ok, axis=1)
        rows = np.flatnonzero(h_has)
        heading[rows] = heading_raw[rows, first_idx[rows]]
    missing = np.flatnonzero(~np.isfinite(heading) & has).tolist()
    for i in missing:
        rows = np.flatnonzero(finite[i])
        if rows.size < 2:
            continue
        pts = xy[i, rows]
        for k in range(1, rows.size):
            dvec = pts[k] - pts[k - 1]
            if float(np.hypot(dvec[0], dvec[1])) > 1e-6:
                heading[i] = float(np.arctan2(dvec[1], dvec[0]))
                break
    return AgentFacts(
        xy=np.ascontiguousarray(xy),
        valid_xy=np.ascontiguousarray(finite),
        minx=minx,
        maxx=maxx,
        miny=miny,
        maxy=maxy,
        heading=heading,
    )


def agent_facts(ctx: ScenarioContext) -> AgentFacts:
    return ctx.memo(("agent_facts.v2",), lambda: _facts(ctx))


__all__ = [
    "AgentFacts",
    "MotionFacts",
    "agent_facts",
    "motion_facts",
]
