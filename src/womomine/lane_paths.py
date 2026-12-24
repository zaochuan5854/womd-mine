"""One continuous centreline through a lane, and the lanes that run beside it.

WOMD cuts a lane into short pieces at every topology change. Measuring a
lateral position against a single piece, or against its straight extension past
the end, turns the end of a piece or a kink in its centreline into sideways
motion of the vehicle. Every question of the form "how far is this body from
that lane" is therefore asked of a :class:`LanePath`, never of a lane id.

This module describes the road only. What a vehicle did (``maneuvers``) and who
is next to it (``lane_order``) are decided by its callers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine import geometry
from womomine.context import ScenarioContext
from womomine.geometry import wrap_angle

# Geometric tolerances for deciding which lane is beside a path.  They describe
# road geometry (metres and radians), not vehicle behaviour.
_MIN_SEPARATION_M = 0.5
_MAX_SEPARATION_M = 8.0
_SAME_DIRECTION_RAD = np.deg2rad(45.0)
_TIE_TOL_M = 0.10
_FOLLOW_MAX_JUNCTION_DIST_M = 20.0
_FOLLOW_MIN_REACH_M = 1.0


@dataclass(frozen=True)
class LanePath:
    """Connected lanes joined into one polyline, in driving order."""

    lane_ids: tuple[int, ...]
    points: np.ndarray  # (P,2)
    lane_start_s: tuple[float, ...]  # arclength at which each lane begins

    def locate(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(s, d)`` of each point; left is positive.

        Both are NaN for a point beyond either end: a path that ends says
        nothing about positions after it, and the caller must not guess.
        """
        pts = np.asarray(self.points, dtype=np.float64).reshape(-1, 2)
        q = np.asarray(xy, dtype=np.float64)
        single = q.ndim == 1
        q = q.reshape(-1, 2)
        n = q.shape[0]
        s_out = np.full(n, np.nan, dtype=np.float64)
        d_out = np.full(n, np.nan, dtype=np.float64)
        if n == 0 or pts.shape[0] < 2 or self.points is None:
            return (s_out[0], d_out[0]) if single else (s_out, d_out)
        seg = np.diff(pts, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        good = seg_len > 1e-9
        if not np.any(good):
            return (s_out[0], d_out[0]) if single else (s_out, d_out)
        cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        total = float(cum[-1])
        if not np.isfinite(total) or total <= 1e-9:
            return (s_out[0], d_out[0]) if single else (s_out, d_out)
        s_vals, _dist = geometry.polyline_arclengths(pts, q)
        closest = geometry.polyline_sample_positions(pts, s_vals)
        # Vectorised tangent at each closest arclength.
        seg_ids = np.searchsorted(cum, np.clip(s_vals, 0.0, total), side="right") - 1
        seg_ids = np.clip(seg_ids, 0, len(seg) - 1)
        good_ids = np.flatnonzero(good)
        next_good = np.empty(len(seg), dtype=np.int64)
        last_good = int(good_ids[-1])
        for i in range(len(seg) - 1, -1, -1):
            if good[i]:
                last_good = i
            next_good[i] = last_good
        chosen_seg = next_good[seg_ids]
        tangents = seg[chosen_seg] / seg_len[chosen_seg, None]
        first_idx = int(good_ids[0])
        last_idx = int(good_ids[-1])
        first_tan = seg[first_idx] / seg_len[first_idx]
        last_tan = seg[last_idx] / seg_len[last_idx]
        first_pos = pts[first_idx]
        last_pos = pts[last_idx + 1]
        finite_q = np.isfinite(q).all(axis=1)
        ahead_start = np.einsum("ij,ij->i", q - first_pos[None, :], first_tan[None, :])
        ahead_end = np.einsum("ij,ij->i", q - last_pos[None, :], last_tan[None, :])
        keep = (
            finite_q
            & np.isfinite(s_vals)
            & ~((s_vals <= 1e-9) & (ahead_start < -1e-7))
            & ~((s_vals >= total - 1e-9) & (ahead_end > 1e-7))
        )
        delta = q - closest
        d_vals = tangents[:, 0] * delta[:, 1] - tangents[:, 1] * delta[:, 0]
        keep &= np.isfinite(d_vals)
        s_out[keep] = s_vals[keep]
        d_out[keep] = d_vals[keep]
        if single:
            return s_out[0], d_out[0]
        return s_out, d_out

    def lane_at(self, s: float) -> int:
        """Lane id at arclength ``s`` (within the path)."""
        if not self.lane_ids or len(self.lane_start_s) != len(self.lane_ids):
            return -1
        pts = np.asarray(self.points, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] < 2:
            return -1
        total = geometry.polyline_length(pts)
        sf = float(s)
        if not np.isfinite(sf) or sf < -1e-6 or sf > total + 1e-6:
            return -1
        starts = np.asarray(self.lane_start_s, dtype=np.float64)
        k = int(np.searchsorted(starts, sf, side="right") - 1)
        k = min(max(k, 0), len(self.lane_ids) - 1)
        return int(self.lane_ids[k])


def _lane_centerline(ctx: ScenarioContext, lane_id: int) -> np.ndarray | None:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return None
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2 or not np.isfinite(pts).all():
        return None
    return pts


def _lane_length(ctx: ScenarioContext, lane_id: int) -> float:
    pts = _lane_centerline(ctx, lane_id)
    return 0.0 if pts is None else geometry.polyline_length(pts)


def _clean_follow(follow: np.ndarray | None) -> np.ndarray | None:
    if follow is None:
        return None
    pts = geometry.route_points(follow)
    if pts is None:
        return None
    return pts


def _follow_slice(
    follow_pts: np.ndarray | None,
    junction: np.ndarray,
    direction: int,
) -> tuple[np.ndarray, float]:
    """Portion of ``follow`` leaving ``junction`` in ``direction``.

    Returns the ordered polyline (starting at the junction) and its length.
    Empty when ``follow`` does not reach the junction.
    """
    if follow_pts is None or len(follow_pts) < 2:
        return np.zeros((0, 2), dtype=np.float64), 0.0
    s_j, dist_j = geometry.polyline_project(follow_pts, junction)
    if not np.isfinite(dist_j) or dist_j > _FOLLOW_MAX_JUNCTION_DIST_M:
        return np.zeros((0, 2), dtype=np.float64), 0.0
    s_all, _ = geometry.polyline_arclengths(follow_pts, follow_pts)
    mask = s_all > s_j + 1e-6 if direction > 0 else s_all < s_j - 1e-6
    pts = follow_pts[mask]
    if direction > 0:
        ordered = np.vstack([junction.reshape(1, 2), pts])
    else:
        ordered = np.vstack([junction.reshape(1, 2), pts[::-1]])
    if len(ordered) < 2:
        return np.zeros((0, 2), dtype=np.float64), 0.0
    length = geometry.polyline_length(ordered)
    if length < _FOLLOW_MIN_REACH_M:
        return np.zeros((0, 2), dtype=np.float64), 0.0
    return ordered, float(length)


def _oriented_lane(ctx: ScenarioContext, lane_id: int, direction: int) -> np.ndarray | None:
    pts = _lane_centerline(ctx, lane_id)
    if pts is None:
        return None
    return pts if direction > 0 else pts[::-1]


def _heading_at_start(points: np.ndarray) -> float | None:
    tan = geometry.polyline_tangent(points, 0.0)
    if tan is None:
        return None
    return float(np.arctan2(tan[1], tan[0]))


def _heading_at_end(points: np.ndarray) -> float | None:
    tan = geometry.polyline_tangent(points, geometry.polyline_length(points))
    if tan is None:
        return None
    return float(np.arctan2(tan[1], tan[0]))


def _choose_branch(
    ctx: ScenarioContext,
    candidates: list[int],
    junction: np.ndarray,
    direction: int,
    current_lane: int,
    follow_pts: np.ndarray | None,
) -> int | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return int(candidates[0])
    follow_slice, reach = _follow_slice(follow_pts, junction, direction)
    scores: dict[int, float] = {}
    if len(follow_slice) >= 2 and reach >= _FOLLOW_MIN_REACH_M:
        for lid in candidates:
            oriented = _oriented_lane(ctx, lid, direction)
            if oriented is None:
                continue
            cand_len = geometry.polyline_length(oriented)
            if cand_len <= 1e-9:
                continue
            upto = min(reach, cand_len)
            n = max(2, int(np.ceil(upto / 2.0)) + 1)
            ss = np.linspace(0.0, upto, n)
            samples = geometry.polyline_sample_positions(oriented, ss)
            dists = geometry.polyline_distances(samples, follow_slice)
            if np.isfinite(dists).all():
                scores[int(lid)] = float(np.mean(dists))
    if scores:
        best_score = min(scores.values())
        near = [lid for lid, sc in scores.items() if sc <= best_score + 0.25]
        if len(near) == 1:
            return near[0]
        return min(near, key=lambda lid: (scores[lid], lid))

    # Fall back to the straightest continuation through the junction.
    cur_pts = _oriented_lane(ctx, current_lane, direction)
    if cur_pts is None:
        return min(int(c) for c in candidates)
    incoming = _heading_at_end(cur_pts)  # at the junction
    if incoming is None:
        return min(int(c) for c in candidates)
    best: tuple[float, int] | None = None
    for lid in candidates:
        oriented = _oriented_lane(ctx, lid, direction)
        if oriented is None:
            continue
        out_heading = _heading_at_start(oriented)
        if out_heading is None:
            continue
        bend = abs(float(wrap_angle(out_heading - incoming)))
        score = (bend, int(lid))
        if best is None or score < best:
            best = score
    return None if best is None else best[1]


def _joined_path(ctx: ScenarioContext, lane_ids: list[int]) -> LanePath:
    all_pts: list[np.ndarray] = []
    ids: list[int] = []
    start_indices: list[int] = []
    for lid in lane_ids:
        pts = _lane_centerline(ctx, lid)
        if pts is None:
            continue
        if not all_pts:
            ids.append(int(lid))
            start_indices.append(0)
            all_pts.extend(pts.tolist())
            continue
        last = np.asarray(all_pts[-1], dtype=np.float64)
        if float(np.linalg.norm(pts[0] - last)) <= 1e-6:
            ids.append(int(lid))
            start_indices.append(len(all_pts) - 1)
            for p in pts[1:]:
                all_pts.append(p.tolist())
        else:
            ids.append(int(lid))
            start_indices.append(len(all_pts))
            for p in pts:
                all_pts.append(p.tolist())
    if not all_pts:
        return LanePath(lane_ids=(), points=np.zeros((0, 2), dtype=np.float64), lane_start_s=())
    points = np.asarray(all_pts, dtype=np.float64).reshape(-1, 2)
    if len(points) >= 2:
        seg = np.diff(points, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    else:
        cum = np.zeros(len(points), dtype=np.float64)
    starts = tuple(float(cum[int(i)]) for i in start_indices)
    return LanePath(lane_ids=tuple(ids), points=points, lane_start_s=starts)


def lane_path(
    ctx: ScenarioContext,
    lane_id: int,
    *,
    follow: np.ndarray | None = None,
    back_m: float = 120.0,
    ahead_m: float = 120.0,
) -> LanePath:
    """The path through ``lane_id``, continued both ways.

    Where the lane forks or is joined, the branch nearest to ``follow`` (a
    polyline, normally an observed trajectory) is taken as far as ``follow``
    reaches; beyond it, or without it, the branch that bends least.
    """
    lanes = ctx.scenario.map.lanes
    start = int(lane_id)
    if start not in lanes or _lane_centerline(ctx, start) is None:
        return LanePath(lane_ids=(), points=np.zeros((0, 2), dtype=np.float64), lane_start_s=())
    follow_pts = _clean_follow(follow)
    visited: set[int] = {start}

    # Forward continuation.
    fwd: list[int] = []
    cur = start
    remaining = max(0.0, float(ahead_m))
    while remaining > 1e-6:
        lane = lanes.get(cur)
        if lane is None:
            break
        succ = [int(s) for s in lane.exit_lanes if int(s) in lanes and int(s) not in visited]
        if not succ:
            break
        cur_pts = _lane_centerline(ctx, cur)
        lane_end = cur_pts[-1] if cur_pts is not None else np.zeros(2)
        nxt = _choose_branch(ctx, succ, lane_end, +1, cur, follow_pts)
        if nxt is None:
            break
        nlen = _lane_length(ctx, nxt)  # a long lane is taken whole, then we stop
        fwd.append(nxt)
        visited.add(nxt)
        remaining -= nlen
        cur = nxt

    # Backward continuation.
    back: list[int] = []
    cur = start
    remaining = max(0.0, float(back_m))
    back_visited: set[int] = {start}
    while remaining > 1e-6:
        lane = lanes.get(cur)
        if lane is None:
            break
        pred = [
            int(p)
            for p in lane.entry_lanes
            if int(p) in lanes and int(p) not in back_visited and int(p) not in visited
        ]
        if not pred:
            break
        cur_pts = _lane_centerline(ctx, cur)
        lane_start = cur_pts[0] if cur_pts is not None else np.zeros(2)
        nxt = _choose_branch(ctx, pred, lane_start, -1, cur, follow_pts)
        if nxt is None:
            break
        nlen = _lane_length(ctx, nxt)  # a long lane is taken whole, then we stop
        back.append(nxt)
        back_visited.add(nxt)
        remaining -= nlen
        cur = nxt

    seq = list(reversed(back)) + [start] + fwd
    return _joined_path(ctx, seq)


@dataclass(frozen=True)
class Beside:
    """A same-direction path next to another one."""

    path: LanePath
    separation_m: float  # centre to centre at the queried position
    # Range of arclength on the *base* path over which the two are separate
    # lanes. Outside it they fork, join or no longer both exist.
    s_from: float
    s_to: float
    # What bounds that range: "fork" (they part from one lane), "join" (they
    # become one lane), "opens"/"ends" (the neighbour begins or stops without a
    # connection), or "horizon" (still separate where the path was cut off).
    from_reason: str
    to_reason: str


def _path_total(path: LanePath) -> float:
    pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return geometry.polyline_length(pts)


def _lane_index(
    ctx: ScenarioContext,
) -> list[tuple[int, np.ndarray, LanePath, float, float, float, float]]:
    cached = getattr(ctx, "_womomine_lane_path_index", None)
    if cached is not None:
        return cached
    index: list[tuple[int, np.ndarray, LanePath, float, float, float, float]] = []
    for lid, lane in ctx.scenario.map.lanes.items():
        pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] < 2 or not np.isfinite(pts).all():
            continue
        single = LanePath((int(lid),), pts, (0.0,))
        index.append(
            (
                int(lid),
                pts,
                single,
                float(np.min(pts[:, 0])),
                float(np.max(pts[:, 0])),
                float(np.min(pts[:, 1])),
                float(np.max(pts[:, 1])),
            )
        )
    ctx._womomine_lane_path_index = index  # type: ignore[attr-defined]
    return index


def _point_and_tangent(path: LanePath, s: float) -> tuple[np.ndarray, np.ndarray] | None:
    pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return None
    pos, tan = geometry.polyline_sample(pts, float(s))
    if tan is None or not np.isfinite(pos).all() or not np.isfinite(tan).all():
        return None
    return pos, tan


def _neighbor_rank(
    ctx: ScenarioContext, base: LanePath, s: float, cand_lane: int, side: str
) -> int:
    base_lane = base.lane_at(s)
    lane = ctx.scenario.map.lanes.get(int(base_lane))
    if lane is None:
        return 1
    entries = lane.left_neighbors if side == "left" else lane.right_neighbors
    listed = {int(n.lane_id) for n in entries}
    return 0 if int(cand_lane) in listed else 1


def _relation_at(
    base: LanePath,
    other: LanePath,
    s_base: float,
    side_sign: float,
) -> tuple[bool, float]:
    """Whether ``other`` runs beside ``base`` at ``s_base``; (ok, separation)."""
    base_pose = _point_and_tangent(base, s_base)
    if base_pose is None:
        return False, 0.0
    base_xy, base_tan = base_pose
    s_o, d_o = other.locate(base_xy)
    if not np.isfinite(s_o) or not np.isfinite(d_o):
        return False, 0.0
    o_pose = _point_and_tangent(other, float(s_o))
    if o_pose is None:
        return False, 0.0
    _o_xy, o_tan = o_pose
    dot = float(base_tan[0] * o_tan[0] + base_tan[1] * o_tan[1])
    if dot <= 0.0:
        return False, 0.0
    cos_angle = max(-1.0, min(1.0, dot))
    if float(np.arccos(cos_angle)) > _SAME_DIRECTION_RAD:
        return False, 0.0
    other_xy = geometry.polyline_sample_positions(
        np.asarray(other.points, dtype=np.float64), [float(s_o)]
    )[0]
    left = np.array([-base_tan[1], base_tan[0]], dtype=np.float64)
    lateral = float(np.dot(other_xy - base_xy, left))
    if side_sign * lateral <= 0.0:
        return False, 0.0
    separation = abs(lateral)
    if separation < _MIN_SEPARATION_M or separation > _MAX_SEPARATION_M:
        return False, 0.0
    return True, float(separation)


def _event_s_on_base(base: LanePath, points: list[np.ndarray]) -> list[float]:
    if not points:
        return []
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    s_vals, _d = base.locate(arr)
    return [float(s) for s in s_vals if np.isfinite(s)]


def _lane_entries(ctx: ScenarioContext, lane_id: int) -> set[int]:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return set()
    return {int(v) for v in lane.entry_lanes if int(v) in ctx.scenario.map.lanes}


def _lane_exits(ctx: ScenarioContext, lane_id: int) -> set[int]:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return set()
    return {int(v) for v in lane.exit_lanes if int(v) in ctx.scenario.map.lanes}


def _lane_inside_at(path: LanePath, s: float, total: float) -> int:
    eps = min(0.02, max(1e-4, total * 1e-5))
    return path.lane_at(min(max(s, eps), max(eps, total - eps)))


def path_beside(
    ctx: ScenarioContext,
    base: LanePath,
    s: float,
    side: str,
    *,
    follow: np.ndarray | None = None,
) -> Beside | None:
    """The nearest same-direction lane on ``side`` ("left"/"right") at ``s``.

    Decided from geometry; WOMD neighbour lists are incomplete and only break
    ties. ``None`` when no separate lane is there, e.g. before a fork.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    side_sign = 1.0 if side == "left" else -1.0
    if base.lane_ids is None or len(base.points) < 2:
        return None
    base_pts = np.asarray(base.points, dtype=np.float64).reshape(-1, 2)
    total = geometry.polyline_length(base_pts)
    sf = float(s)
    if not np.isfinite(sf) or sf < -1e-6 or sf > total + 1e-6:
        return None
    sf = min(max(sf, 0.0), total)
    base_pose = _point_and_tangent(base, sf)
    if base_pose is None:
        return None
    base_xy, base_tan = base_pose
    base_left = np.array([-base_tan[1], base_tan[0]], dtype=np.float64)
    follow_pts = _clean_follow(follow)
    base_set = set(int(v) for v in base.lane_ids)

    # --- find candidate lanes alongside the queried position ------------
    scored: list[tuple[float, int, int]] = []  # (separation, neighbor_rank, lane_id)
    pad = _MAX_SEPARATION_M + 0.5
    bx, by = float(base_xy[0]), float(base_xy[1])
    for lid_i, pts, single, minx, maxx, miny, maxy in _lane_index(ctx):
        if lid_i in base_set:
            continue
        if bx < minx - pad or bx > maxx + pad or by < miny - pad or by > maxy + pad:
            continue
        s_c, d_c = single.locate(base_xy)
        if not np.isfinite(s_c) or not np.isfinite(d_c):
            continue
        tan_c = geometry.polyline_tangent(pts, float(s_c))
        if tan_c is None:
            continue
        dot = float(base_tan[0] * tan_c[0] + base_tan[1] * tan_c[1])
        if dot <= 0.0:
            continue
        angle = float(np.arccos(max(-1.0, min(1.0, dot))))
        if angle > _SAME_DIRECTION_RAD:
            continue
        closest = geometry.polyline_sample_positions(pts, [float(s_c)])[0]
        delta = closest - base_xy
        lateral = float(np.dot(delta, base_left))
        if side_sign * lateral <= 0.0:
            continue
        separation = abs(lateral)
        if separation < _MIN_SEPARATION_M or separation > _MAX_SEPARATION_M:
            continue
        rank = _neighbor_rank(ctx, base, sf, lid_i, side)
        scored.append((float(separation), rank, lid_i))
    if not scored:
        return None
    best_sep = min(item[0] for item in scored)
    tied = [item for item in scored if item[0] <= best_sep + _TIE_TOL_M]
    tied.sort(key=lambda item: (item[0], item[1], item[2]))
    chosen_lid = int(tied[0][2])

    neighbor = lane_path(ctx, chosen_lid, follow=follow_pts if follow_pts is not None else base_pts)
    neighbor_pts = np.asarray(neighbor.points, dtype=np.float64)
    if neighbor.lane_ids is None or len(neighbor.points) < 2:
        return None
    ok, sep_at_query = _relation_at(base, neighbor, sf, side_sign)
    if not ok:
        return None

    # --- arclength range over which the two paths are separate lanes -----
    events: list[float] = [0.0, total]
    for v in base.lane_start_s:
        if np.isfinite(v):
            events.append(float(v))
    for lid in neighbor.lane_ids:
        cpts = _lane_centerline(ctx, int(lid))
        if cpts is None:
            continue
        events.extend(_event_s_on_base(base, [cpts[0], cpts[-1]]))
    neighbor_start = neighbor_pts[0]
    neighbor_end = neighbor_pts[-1]
    events.extend(_event_s_on_base(base, [neighbor_start, neighbor_end]))
    events = sorted(
        min(max(float(v), 0.0), total)
        for v in events
        if np.isfinite(v) and -1e-6 <= float(v) <= total + 1e-6
    )
    uniq: list[float] = []
    for v in events:
        if not uniq or abs(v - uniq[-1]) > 1e-4:
            uniq.append(v)
    intervals: list[tuple[float, float]] = []
    for a, b in zip(uniq[:-1], uniq[1:], strict=True):
        if b - a <= 1e-6:
            continue
        mid = 0.5 * (a + b)
        valid, _sep = _relation_at(base, neighbor, mid, side_sign)
        if not valid:
            continue
        if intervals and abs(intervals[-1][1] - a) <= 1e-6:
            intervals[-1] = (intervals[-1][0], b)
        else:
            intervals.append((a, b))
    chosen: tuple[float, float] | None = None
    for a, b in intervals:
        if a - 1e-4 <= sf <= b + 1e-4:
            chosen = (a, b)
            break
    if chosen is None:
        # A query exactly at a boundary can still be inside a tiny interval
        # not sampled above; require the exact position itself to be valid.
        valid_now, _ = _relation_at(base, neighbor, sf, side_sign)
        if not valid_now:
            return None
        chosen = (sf, sf)
    s_from, s_to = chosen
    from_reason = _range_reason(
        ctx, base, neighbor, s_from, total, is_start=True, neighbor_pts=neighbor_pts
    )
    to_reason = _range_reason(
        ctx, base, neighbor, s_to, total, is_start=False, neighbor_pts=neighbor_pts
    )
    return Beside(
        path=neighbor,
        separation_m=float(sep_at_query),
        s_from=float(s_from),
        s_to=float(s_to),
        from_reason=from_reason,
        to_reason=to_reason,
    )


def _path_lane_inside(path: LanePath, s: float, total: float, *, after: bool) -> int:
    eps = min(0.05, max(1e-4, total * 1e-4))
    if after:
        probe = min(total, s + eps) if s < total - 1e-9 else s
    else:
        probe = max(0.0, s - eps) if s > 1e-9 else s
    return path.lane_at(probe)


def _lane_ids_at_base_point(
    ctx: ScenarioContext, base: LanePath, s: float, total: float, *, after: bool
) -> int:
    return _path_lane_inside(base, min(max(s, 0.0), total), total, after=after)


def _range_reason(
    ctx: ScenarioContext,
    base: LanePath,
    neighbor: LanePath,
    s_boundary: float,
    base_total: float,
    *,
    is_start: bool,
    neighbor_pts: np.ndarray,
) -> str:
    """Name what bounds a beside range at one end."""
    s_in = min(max(s_boundary + (0.05 if is_start else -0.05), 0.0), base_total)
    base_in_lane = _path_lane_inside(base, s_in, base_total, after=is_start)
    # Neighbor lane at the same place.
    base_pose = _point_and_tangent(base, s_in)
    neighbor_in_lane = -1
    if base_pose is not None:
        sn, _dn = neighbor.locate(base_pose[0])
        if np.isfinite(sn):
            n_total = _path_total(neighbor)
            neighbor_in_lane = _path_lane_inside(neighbor, float(sn), n_total, after=is_start)

    ent_b = _lane_entries(ctx, base_in_lane)
    ent_n = _lane_entries(ctx, neighbor_in_lane)
    base_lane_set = {int(v) for v in base.lane_ids}
    neighbor_lane_set = {int(v) for v in neighbor.lane_ids}
    ext_b_map = _lane_exits(ctx, base_in_lane)
    ext_n_map = _lane_exits(ctx, neighbor_in_lane)

    def is_fork() -> bool:
        if base_in_lane >= 0 and neighbor_in_lane >= 0 and base_in_lane == neighbor_in_lane:
            return False
        common_pred = (ent_b & ent_n) - base_lane_set
        if common_pred:
            return True
        # A sibling branch of the lane immediately before on the base path.
        if ent_n & base_lane_set:
            for p in ent_n & base_lane_set:
                if base_in_lane in _lane_exits(ctx, p):
                    return True
        if ent_b & neighbor_lane_set:
            for p in ent_b & neighbor_lane_set:
                if neighbor_in_lane in _lane_exits(ctx, p):
                    return True
        # Both are exits of one predecessor lane.
        for p in ent_b | ent_n:
            lifts = _lane_exits(ctx, p)
            if (
                base_in_lane in lifts
                and neighbor_in_lane in lifts
                and base_in_lane != neighbor_in_lane
            ):
                return True
        return False

    def is_join() -> bool:
        if base_in_lane >= 0 and neighbor_in_lane >= 0 and base_in_lane == neighbor_in_lane:
            return True
        # Both lead into the same downstream lane (or neighbor directly enters
        # a lane on the base path).
        if ext_b_map & ext_n_map:
            return True
        if ext_n_map & base_lane_set:
            return True
        if ext_b_map & neighbor_lane_set:
            return True
        if ent_b & neighbor_lane_set and base_in_lane in ext_n_map:
            return True
        return bool(ent_n & base_lane_set and neighbor_in_lane in ext_b_map)

    fork = is_fork()
    join = is_join()

    def neighbor_end_is_cut() -> bool:
        if not neighbor.lane_ids:
            return False
        edge = neighbor.lane_ids[0] if is_start else neighbor.lane_ids[-1]
        rel = _lane_entries(ctx, edge) if is_start else _lane_exits(ctx, edge)
        return bool(rel - neighbor_lane_set)

    def base_end_is_cut() -> bool:
        if not base.lane_ids:
            return False
        edge = base.lane_ids[0] if is_start else base.lane_ids[-1]
        rel = _lane_entries(ctx, edge) if is_start else _lane_exits(ctx, edge)
        return bool(rel - base_lane_set)

    # Whether the boundary coincides with the start/end of the two paths.
    def boundary_is_path_end(path: LanePath) -> bool:
        total = _path_total(path)
        return abs(s_boundary - (0.0 if is_start else total)) <= 0.15

    at_base_end = boundary_is_path_end(base)
    # Map boundary to neighbor path arclength to see whether neighbor starts/ends.
    at_neighbor_edge = False
    n_edge_kind_cut = False
    base_pose = _point_and_tangent(base, s_in)
    if base_pose is not None:
        sn, _dn = neighbor.locate(base_pose[0])
        if np.isfinite(sn):
            n_total = _path_total(neighbor)
            at_neighbor_edge = sn <= 0.15 if is_start else sn >= n_total - 0.15
    if at_neighbor_edge:
        n_edge_kind_cut = neighbor_end_is_cut()

    if is_start:
        if fork:
            return "fork"
        if join and not at_base_end:
            return "join"
        if at_neighbor_edge and not at_base_end:
            if n_edge_kind_cut:
                return "horizon"
            return "opens"
        if at_neighbor_edge and at_base_end:
            if n_edge_kind_cut or base_end_is_cut():
                return "horizon"
            # Both paths begin here without a connection.
            return "opens"
        if at_base_end:
            if base_end_is_cut() or n_edge_kind_cut:
                return "horizon"
            return "opens"
        return "horizon"
    else:
        if join:
            return "join"
        if fork and not at_base_end:
            return "fork"
        if at_neighbor_edge and not at_base_end:
            if n_edge_kind_cut:
                return "horizon"
            return "ends"
        if at_neighbor_edge and at_base_end:
            if n_edge_kind_cut or base_end_is_cut():
                return "horizon"
            return "ends"
        if at_base_end:
            if base_end_is_cut() or n_edge_kind_cut:
                return "horizon"
            return "ends"
        return "horizon"


__all__ = ["Beside", "LanePath", "lane_path", "path_beside"]
