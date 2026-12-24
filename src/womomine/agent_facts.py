"""Per-scene, per-agent observation facts shared by stage-3 detectors.

Repeatedly filtering valid positions, speeds, bounding boxes and headings for
every subject/opponent pair was a large part of the B4/C1 cost.  These arrays
are derived once per scene and memoized in ``ScenarioContext``; callers must
treat them as read-only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext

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
    heading: np.ndarray  # (N,), NaN if unobserved / unknown

    def trajectory(self, agent: int) -> np.ndarray:
        idx = int(agent)
        if idx < 0 or idx >= self.xy.shape[0]:
            return np.zeros((0, 2), dtype=np.float64)
        return self.xy[idx][self.valid_xy[idx]]


@dataclass(frozen=True)
class MotionFacts:
    """Per-step speeds and travel directions, used by obstacle screening."""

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
    # Fall back to the first observed travel direction only where heading is missing.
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


@dataclass(frozen=True)
class _LaneTable:
    ids: np.ndarray
    flat: np.ndarray
    offsets: np.ndarray
    minx: np.ndarray
    maxx: np.ndarray
    miny: np.ndarray
    maxy: np.ndarray
    dirx: np.ndarray
    diry: np.ndarray
    seg_a: np.ndarray
    seg_b: np.ndarray
    seg_l2: np.ndarray


def _lane_table(ctx: ScenarioContext) -> _LaneTable:
    def build() -> _LaneTable:
        ids: list[int] = []
        chunks: list[np.ndarray] = []
        lengths: list[int] = []
        for lid, lane in ctx.scenario.map.lanes.items():
            raw = lane.centerline
            pts = np.asarray(raw)
            if pts.ndim != 2 or pts.shape[1] != 2:
                pts = pts.reshape(-1, 2)
            if pts.shape[0] < 2:
                continue
            ids.append(int(lid))
            chunks.append(np.ascontiguousarray(pts))
            lengths.append(pts.shape[0])
        if not chunks:
            empty = np.zeros(0, dtype=np.float64)
            return _LaneTable(
                ids=np.zeros(0, dtype=np.int64),
                flat=np.zeros((0, 2), dtype=np.float64),
                offsets=np.zeros(1, dtype=np.int64),
                minx=empty,
                maxx=empty,
                miny=empty,
                maxy=empty,
                dirx=empty,
                diry=empty,
                seg_a=np.zeros((0, 2), dtype=np.float64),
                seg_b=np.zeros((0, 2), dtype=np.float64),
                seg_l2=empty,
            )
        offsets_arr = np.zeros(len(chunks) + 1, dtype=np.int64)
        offsets_arr[1:] = np.cumsum(np.asarray(lengths, dtype=np.int64))
        flat = np.vstack(chunks)
        if not np.isfinite(flat).all():
            bad = ~np.isfinite(flat).all(axis=1)
            bad_per = np.add.reduceat(bad.astype(np.int64), offsets_arr[:-1])
            keep = [i for i, n in enumerate(bad_per.tolist()) if n == 0]
            ids = [ids[i] for i in keep]
            chunks = [chunks[i] for i in keep]
            if not chunks:
                empty = np.zeros(0, dtype=np.float64)
                return _LaneTable(
                    ids=np.zeros(0, dtype=np.int64),
                    flat=np.zeros((0, 2), dtype=np.float64),
                    offsets=np.zeros(1, dtype=np.int64),
                    minx=empty,
                    maxx=empty,
                    miny=empty,
                    maxy=empty,
                    dirx=empty,
                    diry=empty,
                    seg_a=np.zeros((0, 2), dtype=np.float64),
                    seg_b=np.zeros((0, 2), dtype=np.float64),
                    seg_l2=empty,
                )
            lengths = [c.shape[0] for c in chunks]
            offsets_arr = np.zeros(len(chunks) + 1, dtype=np.int64)
            offsets_arr[1:] = np.cumsum(np.asarray(lengths, dtype=np.int64))
            flat = np.vstack(chunks)
        flat64 = np.asarray(flat, dtype=np.float64)
        starts_idx = offsets_arr[:-1]
        ends_idx = offsets_arr[1:] - 1
        minx = np.minimum.reduceat(flat64[:, 0], starts_idx)
        miny = np.minimum.reduceat(flat64[:, 1], starts_idx)
        maxx = np.maximum.reduceat(flat64[:, 0], starts_idx)
        maxy = np.maximum.reduceat(flat64[:, 1], starts_idx)
        starts = flat64[starts_idx]
        ends = flat64[ends_idx]
        vec = ends - starts
        seg_l2 = vec[:, 0] * vec[:, 0] + vec[:, 1] * vec[:, 1]
        seg_l2 = np.where(seg_l2 > 1e-12, seg_l2, 1.0)
        norms = np.hypot(vec[:, 0], vec[:, 1])
        safe = np.where(norms > 1e-9, norms, 1.0)
        dirx = vec[:, 0] / safe
        diry = vec[:, 1] / safe
        dirx[norms <= 1e-9] = 0.0
        diry[norms <= 1e-9] = 0.0
        return _LaneTable(
            ids=np.asarray(ids, dtype=np.int64),
            flat=flat64,
            offsets=offsets_arr,
            minx=np.asarray(minx, dtype=np.float64),
            maxx=np.asarray(maxx, dtype=np.float64),
            miny=np.asarray(miny, dtype=np.float64),
            maxy=np.asarray(maxy, dtype=np.float64),
            dirx=dirx,
            diry=diry,
            seg_a=starts,
            seg_b=ends,
            seg_l2=seg_l2,
        )

    return ctx.memo(("agent_facts.lane_table.v5",), build)


def nearest_lane_id(
    ctx: ScenarioContext,
    point: np.ndarray,
    heading: float | None,
    *,
    max_distance_m: float = 8.0,
    max_angle_rad: float = 1.308996939,
) -> int:
    """Nearest map lane with a compatible travel direction (lightweight match)."""
    table = _lane_table(ctx)
    if table.ids.size == 0:
        return -1
    p = np.asarray(point, dtype=np.float64).reshape(2)
    px, py = float(p[0]), float(p[1])
    pad = float(max_distance_m)
    cand = np.flatnonzero(
        (table.maxx >= px - pad)
        & (table.minx <= px + pad)
        & (table.maxy >= py - pad)
        & (table.miny <= py + pad)
    )
    if cand.size == 0:
        return -1
    if heading is not None and np.isfinite(heading):
        hx = float(np.cos(float(heading)))
        hy = float(np.sin(float(heading)))
        dot = table.dirx[cand] * hx + table.diry[cand] * hy
        cand = cand[dot >= float(np.cos(max_angle_rad))]
        if cand.size == 0:
            return -1
    a = table.seg_a[cand]
    ab = table.seg_b[cand] - a
    l2 = table.seg_l2[cand]
    t = np.clip(
        ((px - a[:, 0]) * ab[:, 0] + (py - a[:, 1]) * ab[:, 1]) / l2,
        0.0,
        1.0,
    )
    dx = px - (a[:, 0] + t * ab[:, 0])
    dy = py - (a[:, 1] + t * ab[:, 1])
    dists = np.hypot(dx, dy)
    if not np.any(np.isfinite(dists)):
        return -1
    best_pos = int(np.argmin(dists))
    if float(dists[best_pos]) > pad:
        return -1
    return int(table.ids[int(cand[best_pos])])


def extended_route(ctx: ScenarioContext, agent: int) -> list[np.ndarray]:
    """Observed route extended along the nearest compatible lane (lightweight)."""
    from womomine import geometry
    from womomine.lane_paths import lane_path

    def compute() -> list[np.ndarray]:
        facts = agent_facts(ctx)
        pts = geometry.route_points(facts.trajectory(int(agent)))
        if pts is None or pts.shape[0] < 2:
            return []
        heading = float(facts.heading[int(agent)])
        if not np.isfinite(heading):
            for k in range(pts.shape[0] - 1, 0, -1):
                d = pts[k] - pts[k - 1]
                if float(np.hypot(d[0], d[1])) > 1e-6:
                    heading = float(np.arctan2(d[1], d[0]))
                    break
        if not np.isfinite(heading):
            return [pts]
        lid = nearest_lane_id(ctx, pts[-1], heading)
        if lid >= 0:
            path = lane_path(
                ctx, int(lid), follow=None, back_m=0.0, ahead_m=120.0
            )
            if path.lane_ids and path.points.shape[0] >= 2:
                prep = path._prepared()
                s_val, dist = geometry.polyline_project(path.points, pts[-1])
                if np.isfinite(s_val) and float(dist) <= 4.0:
                    total = float(prep.total)
                    end_s = min(total, float(s_val) + 55.0)
                    if end_s > float(s_val) + 2.0:
                        ss = np.arange(float(s_val), end_s, 2.0)
                        fwd = geometry.prepared_sample_positions(prep, ss)
                        combined = np.vstack([pts, fwd[1:]])
                        cleaned = geometry.route_points(combined)
                        if cleaned is not None and cleaned.shape[0] >= 2:
                            return [cleaned]
        # Straight extension along the observed travel heading.
        step = np.arange(2.0, 56.0, 2.0)
        ux, uy = float(np.cos(heading)), float(np.sin(heading))
        fwd = pts[-1][None, :] + step[:, None] * np.array([[ux, uy]])
        cleaned = geometry.route_points(np.vstack([pts, fwd]))
        return [cleaned] if cleaned is not None and cleaned.shape[0] >= 2 else [pts]

    return ctx.memo(("agent_facts.extended_route.v3", int(agent)), compute)


def agent_facts(ctx: ScenarioContext) -> AgentFacts:
    return ctx.memo(("agent_facts.v1",), lambda: _facts(ctx))


__all__ = [
    "AgentFacts",
    "agent_facts",
    "extended_route",
    "lane_table",
    "motion_facts",
    "nearest_lane_id",
]


def lane_table(ctx: ScenarioContext) -> _LaneTable:
    return _lane_table(ctx)
