"""Small geometric helpers shared by every layer.

Only stateless geometry belongs here: nothing in this module knows about
scenarios, lanes, opponents or events.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon

from womomine import kernels, kinematics
from womomine.types import Agents, AgentType

# (length, width) in metres, used only when the recorded size is unusable.
DEFAULT_SIZES: dict[int, tuple[float, float]] = {
    int(AgentType.VEHICLE): (4.5, 1.9),
    int(AgentType.PEDESTRIAN): (0.6, 0.6),
    int(AgentType.CYCLIST): (1.8, 0.6),
    int(AgentType.OTHER): (1.0, 1.0),
    int(AgentType.UNSET): (1.0, 1.0),
}


def wrap_angle(angle: Any) -> Any:
    """Wrap radians to (-pi, pi]; works on scalars and arrays."""
    angle_type = type(angle)
    if angle_type is float or angle_type is int:
        return math.pi - ((math.pi - angle) % (2.0 * math.pi))
    return np.pi - np.mod(np.pi - angle, 2.0 * np.pi)


def true_runs(mask: Any) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` index pairs of consecutive true values."""
    if type(mask) is np.ndarray and mask.dtype == np.bool_ and mask.ndim == 1:
        arr = mask
    else:
        arr = np.asarray(mask, dtype=bool).reshape(-1)
    n = arr.shape[0]
    if n == 0:
        return []
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    if not bool(arr.any()):
        return []
    if bool(arr.all()):
        return [(0, n - 1)]
    starts = np.empty(n, dtype=np.int64)
    ends = np.empty(n, dtype=np.int64)
    count = int(kernels.mask_true_runs(arr, starts, ends))
    return [(int(starts[i]), int(ends[i])) for i in range(count)]


def unit(vec: Any) -> np.ndarray | None:
    """Unit vector in float64, or ``None`` for a zero/non-finite vector."""
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-9:
        return None
    return arr / norm


def angle_between(a: Any, b: Any) -> float:
    """Unsigned angle between two 2-D vectors in [0, pi]."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    cross = float(va[0] * vb[1] - va[1] * vb[0])
    dot = float(va[0] * vb[0] + va[1] * vb[1])
    return float(abs(np.arctan2(cross, dot)))


def polyline_length(points: Any) -> float:
    """Arclength of a polyline; zero when it has fewer than two points."""
    if (
        type(points) is np.ndarray
        and points.dtype == np.float64
        and points.ndim == 2
        and points.shape[1] == 2
        and points.flags.c_contiguous
    ):
        pts = points
    else:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] >= 2 and not pts.flags.c_contiguous:
            pts = np.ascontiguousarray(pts)
    if pts.shape[0] < 2:
        return 0.0
    lengths = np.empty(pts.shape[0] - 1, dtype=np.float64)
    kernels.polyline_segment_lengths(pts, lengths)
    return float(lengths.sum())


def polyline_end_heading(points: Any) -> float | None:
    """Direction of the last non-degenerate segment of a polyline."""
    if (
        type(points) is np.ndarray
        and points.dtype == np.float64
        and points.ndim == 2
        and points.shape[1] == 2
    ):
        pts = points
    else:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    for k in range(pts.shape[0] - 2, -1, -1):
        seg = pts[k + 1] - pts[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def polyline_start_heading(points: Any) -> float | None:
    """Direction of the first non-degenerate segment of a polyline."""
    if (
        type(points) is np.ndarray
        and points.dtype == np.float64
        and points.ndim == 2
        and points.shape[1] == 2
    ):
        pts = points
    else:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    for k in range(pts.shape[0] - 1):
        seg = pts[k + 1] - pts[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def _polyline_project_ref(pts: np.ndarray, goal: np.ndarray) -> tuple[float, float]:
    """Reference implementation used for non-finite inputs."""
    if pts.shape[0] == 1:
        return 0.0, float(np.linalg.norm(pts[0] - goal))
    if pts.shape[0] == 0:
        return 0.0, float("inf")
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    best_s = 0.0
    best_d = np.inf
    for k in range(len(seg)):
        l2 = float(seg_len[k] * seg_len[k])
        if l2 <= 1e-18:
            t = 0.0
        else:
            t = float((goal - pts[k]) @ seg[k]) / l2
            t = min(1.0, max(0.0, t))
        proj = pts[k] + t * seg[k]
        d = float(np.linalg.norm(goal - proj))
        if d < best_d:
            best_d = d
            best_s = float(cum[k] + t * seg_len[k])
    return best_s, best_d


def polyline_project(points: Any, target: Any) -> tuple[float, float]:
    """Return ``(arclength, distance)`` of the closest point on a polyline."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        pts = pts.reshape(-1, 2)
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    goal = np.asarray(target, dtype=np.float64).reshape(2)
    if not (np.isfinite(pts).all() and np.isfinite(goal).all()):
        return _polyline_project_ref(pts, goal)
    s, d = kernels.polyline_project(pts, goal)
    return float(s), float(d)


def _polyline_arclengths_ref(pts: np.ndarray, goals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if goals.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    if pts.shape[0] == 0:
        return np.zeros((goals.shape[0],), dtype=np.float64), np.full(
            (goals.shape[0],), np.inf, dtype=np.float64
        )
    if pts.shape[0] == 1:
        return (
            np.zeros((goals.shape[0],), dtype=np.float64),
            np.linalg.norm(goals - pts[0], axis=1),
        )
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    seg_len2 = seg_len * seg_len
    delta = goals[:, None, :] - pts[None, :-1, :]
    t = np.sum(delta * seg[None, :, :], axis=2) / np.maximum(seg_len2[None, :], 1e-18)
    t = np.clip(t, 0.0, 1.0)
    proj = pts[None, :-1, :] + t[:, :, None] * seg[None, :, :]
    diff = goals[:, None, :] - proj
    d2 = np.sum(diff * diff, axis=2)
    rows = np.arange(goals.shape[0])
    k = np.argmin(d2, axis=1)
    best_s = cum[k] + t[rows, k] * seg_len[k]
    return best_s, np.sqrt(d2[rows, k])


def polyline_arclengths(points: Any, targets: Any) -> tuple[np.ndarray, np.ndarray]:
    """Closest arclength and distance for each target point, vectorized."""
    if (
        type(points) is np.ndarray
        and points.dtype == np.float64
        and points.ndim == 2
        and points.shape[1] == 2
        and points.flags.c_contiguous
    ):
        pts = points
    else:
        pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    if (
        type(targets) is np.ndarray
        and targets.dtype == np.float64
        and targets.ndim == 2
        and targets.shape[1] == 2
        and targets.flags.c_contiguous
    ):
        goals = targets
    else:
        goals = np.ascontiguousarray(np.asarray(targets, dtype=np.float64).reshape(-1, 2))
    if not (kernels.all_finite_points(pts) and kernels.all_finite_points(goals)):
        return _polyline_arclengths_ref(pts, goals)
    out_s = np.empty(goals.shape[0], dtype=np.float64)
    out_d = np.empty(goals.shape[0], dtype=np.float64)
    kernels.polyline_arclengths(pts, goals, out_s, out_d)
    return out_s, out_d


def _polyline_distances_ref(targets: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if targets.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    if pts.shape[0] == 0:
        return np.full((targets.shape[0],), np.inf, dtype=np.float64)
    if pts.shape[0] == 1:
        return np.linalg.norm(targets - pts[0], axis=1)
    seg = np.diff(pts, axis=0)
    seg_len2 = np.sum(seg * seg, axis=1)
    delta = targets[:, None, :] - pts[None, :-1, :]
    t = np.sum(delta * seg[None, :, :], axis=2) / np.maximum(seg_len2[None, :], 1e-18)
    t = np.clip(t, 0.0, 1.0)
    proj = pts[None, :-1, :] + t[:, :, None] * seg[None, :, :]
    diff = targets[:, None, :] - proj
    return np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))


def polyline_distances(points: Any, polyline: Any) -> np.ndarray:
    """Distance from each point in ``points`` to a polyline, vectorized."""
    targets = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    pts = np.ascontiguousarray(np.asarray(polyline, dtype=np.float64).reshape(-1, 2))
    if not (kernels.all_finite_points(targets) and kernels.all_finite_points(pts)):
        return _polyline_distances_ref(targets, pts)
    out = np.empty(targets.shape[0], dtype=np.float64)
    kernels.polyline_distances(targets, pts, out)
    return out


def polyline_dedupe(points: Any, tol: float = 1e-6) -> np.ndarray:
    """Drop consecutive points closer than ``tol`` (first finite kept)."""
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] == 0:
        return arr
    contig = np.ascontiguousarray(arr)
    out_idx = np.empty(contig.shape[0], dtype=np.int64)
    count = kernels.polyline_dedupe_indices(contig, float(tol), out_idx)
    return contig[out_idx[:count]]


def point_polyline_distance(point: Any, polyline: Any) -> float:
    """Distance from one point to a polyline (``inf`` for an empty line)."""
    target = np.asarray(point, dtype=np.float64).reshape(1, 2)
    pts = np.ascontiguousarray(np.asarray(polyline, dtype=np.float64).reshape(-1, 2))
    if pts.shape[0] == 0:
        return float("inf")
    if not (np.isfinite(target).all() and np.isfinite(pts).all()):
        return float(_polyline_distances_ref(target, pts)[0])
    out = np.empty(1, dtype=np.float64)
    kernels.polyline_distances(target, pts, out)
    return float(out[0])


def project_polyline_many(points: Any, queries: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project query points onto a polyline: ``(s, distance, segment_index)``.

    Batch form matching the former private ``behavior._project_polyline``
    (including its 1e-12 squared-length floor for duplicate segments).
    """
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    q = np.asarray(queries, dtype=np.float64).reshape(-1, 2)
    q = np.ascontiguousarray(q)
    if not (kernels.all_finite_points(pts) and kernels.all_finite_points(q)):
        # Reference computation with the same 1e-12 floor.
        if pts.shape[0] < 2:
            if pts.shape[0] == 0:
                return (
                    np.zeros(q.shape[0], dtype=np.float64),
                    np.full(q.shape[0], np.inf, dtype=np.float64),
                    np.zeros(q.shape[0], dtype=np.int64),
                )
            return (
                np.zeros(q.shape[0], dtype=np.float64),
                np.linalg.norm(q - pts[0], axis=1),
                np.zeros(q.shape[0], dtype=np.int64),
            )
        a = pts[:-1]
        seg = pts[1:] - a
        l2 = np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-12)
        seg_len = np.sqrt(l2)
        cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        qx = q[:, 0, None]
        qy = q[:, 1, None]
        ax = a[None, :, 0]
        ay = a[None, :, 1]
        sx = seg[None, :, 0]
        sy = seg[None, :, 1]
        dx = qx - ax
        dy = qy - ay
        t = np.clip((dx * sx + dy * sy) / l2[None, :], 0.0, 1.0)
        gx = ax + t * sx
        gy = ay + t * sy
        ex = qx - gx
        ey = qy - gy
        dist2 = ex * ex + ey * ey
        idx = np.argmin(dist2, axis=1)
        rows = np.arange(q.shape[0])
        return (
            cum[idx] + t[rows, idx] * seg_len[idx],
            np.sqrt(dist2[rows, idx]),
            idx.astype(np.int64),
        )
    n = q.shape[0]
    out_s = np.empty(n, dtype=np.float64)
    out_d = np.empty(n, dtype=np.float64)
    out_idx = np.empty(n, dtype=np.int64)
    kernels.polyline_project_many(pts, q, out_s, out_d, out_idx)
    return out_s, out_d, out_idx


def polyline_lateral_offsets(points: Any, route: Any) -> np.ndarray:
    """Perpendicular offsets of points from a polyline, NaN outside its ends.

    A point whose nearest point on the polyline is the start or end vertex
    because its projection lies beyond that end is excluded (NaN).  Points at
    the route's own vertices or on interior segments keep their offset.
    """
    route_pts = np.ascontiguousarray(np.asarray(route, dtype=np.float64).reshape(-1, 2))
    queries = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    out = np.full(queries.shape[0], np.nan, dtype=np.float64)
    if route_pts.shape[0] < 2 or queries.shape[0] == 0:
        return out
    if not (np.isfinite(route_pts).all() and np.isfinite(queries).all()):
        keep = np.isfinite(queries).all(axis=1)
        if np.any(keep) and np.isfinite(route_pts).all():
            out[keep] = polyline_lateral_offsets(queries[keep], route_pts)
        return out
    seg = np.diff(route_pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    nonzero = np.flatnonzero(seg_len > 1e-12)
    if nonzero.size == 0:
        return out
    total = float(np.sum(seg_len))
    s, d, _idx = project_polyline_many(route_pts, queries)
    good = np.isfinite(s) & np.isfinite(d)
    tol = 1e-9
    first_seg = int(nonzero[0])
    last_seg = int(nonzero[-1])
    first_vec = seg[first_seg]
    last_vec = seg[last_seg]
    at_start = good & (s <= 1e-9)
    if np.any(at_start):
        t0 = ((queries[at_start] - route_pts[first_seg]) @ first_vec) / float(seg_len[first_seg] ** 2)
        outside_start = np.zeros_like(t0, dtype=bool)
        outside_start[t0 < -tol] = True
        idx = np.flatnonzero(at_start)
        good[idx[outside_start]] = False
    at_end = good & (s >= total - 1e-9)
    if np.any(at_end):
        t1 = ((queries[at_end] - route_pts[last_seg]) @ last_vec) / float(seg_len[last_seg] ** 2)
        outside_end = t1 > 1.0 + tol
        idx = np.flatnonzero(at_end)
        good[idx[outside_end]] = False
    out[good] = d[good]
    return out


def _polyline_sample_positions_ref(pts: np.ndarray, ss: np.ndarray) -> np.ndarray:
    if pts.shape[0] < 2:
        return np.repeat(pts[:1], ss.shape[0], axis=0)
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if total <= 1e-9:
        return np.repeat(pts[:1], ss.shape[0], axis=0)
    s_clipped = np.clip(ss, 0.0, total)
    k = np.searchsorted(cum, s_clipped, side="right") - 1
    k = np.clip(k, 0, len(seg) - 1)
    local = s_clipped - cum[k]
    scale = np.where(seg_len[k] > 1e-12, local / np.maximum(seg_len[k], 1e-12), 0.0)
    return pts[k] + scale[:, None] * seg[k]


def polyline_sample_positions(points: Any, s_values: Any) -> np.ndarray:
    """Positions at several arclengths on a polyline (within its range)."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    ss = np.ascontiguousarray(np.asarray(s_values, dtype=np.float64).reshape(-1))
    if not (np.isfinite(pts).all() and np.isfinite(ss).all()):
        return _polyline_sample_positions_ref(pts, ss)
    out = np.empty((ss.shape[0], 2), dtype=np.float64)
    kernels.polyline_sample_positions(pts, ss, out)
    return out


def polyline_tangent(points: Any, s: float) -> np.ndarray | None:
    """Unit tangent at arclength ``s``, clipped to the polyline range."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return None
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    if cum[-1] <= 1e-9:
        return None
    s = float(np.clip(s, 0.0, float(cum[-1])))
    k = int(np.searchsorted(cum, s, side="right") - 1)
    k = min(max(k, 0), len(seg) - 1)
    while k < len(seg) - 1 and seg_len[k] <= 1e-9:
        k += 1
    return unit(seg[k])


def polyline_sample(points: Any, s: float) -> tuple[np.ndarray, np.ndarray | None]:
    """Position and unit tangent at arclength ``s`` (end-extrapolated)."""
    pts_in = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts_in.shape[0] == 1:
        return pts_in[0].copy(), None
    raw_seg = np.diff(pts_in, axis=0)
    raw_len = np.linalg.norm(raw_seg, axis=1)
    keep = raw_len > 1e-9
    seg_idx = np.flatnonzero(keep)
    if seg_idx.size == 0:
        return pts_in[0].copy(), None
    seg = raw_seg[keep]
    seg_len = raw_len[keep]
    vertex_idx = np.concatenate([seg_idx, [int(seg_idx[-1]) + 1]])
    pts = pts_in[vertex_idx]
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if s <= 0.0:
        k = 0
        local = s
    elif s >= total:
        k = len(seg) - 1
        local = s - float(cum[k])
    else:
        k = int(np.searchsorted(cum, s, side="right") - 1)
        k = min(max(k, 0), len(seg) - 1)
        local = s - float(cum[k])
    tangent = unit(seg[k])
    pos = pts[k] + seg[k] * (local / seg_len[k])
    return pos, tangent


class PreparedPolyline:
    """Precomputed segment tables for repeated queries on one polyline.

    All heavy numerical work still goes through ``kernels``; this only keeps
    the differences, lengths and cumulative arclength from being rebuilt on
    every projection or tangent lookup.  The sample tables are built lazily
    because most queries only need locate/tangent.
    """

    __slots__ = (
        "points",
        "seg",
        "seg_len",
        "cum",
        "total",
        "next_good",
        "first_idx",
        "last_idx",
        "finite",
        "locate_valid",
        "all_good",
        "sample_pts",
        "sample_seg",
        "sample_len",
        "sample_cum",
        "minx",
        "maxx",
        "miny",
        "maxy",
        "heading_start",
        "heading_end",
        "heading_start_rev",
        "heading_end_rev",
        "bvh",
    )

    def __init__(self, **kwargs: Any) -> None:
        for name in self.__slots__:
            setattr(self, name, kwargs[name])


def prepare_polyline(
    points: Any,
    *,
    assume_finite: bool = False,
    need_bounds: bool = True,
    need_headings: bool = True,
) -> PreparedPolyline:
    """Build reusable segment tables for ``points`` (P,2)."""
    if (
        type(points) is np.ndarray
        and points.dtype == np.float64
        and points.ndim == 2
        and points.shape[1] == 2
        and points.flags.c_contiguous
    ):
        pts = points
    else:
        pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    n = pts.shape[0]
    if n >= 2:
        buf = np.empty(5 * n - 4, dtype=np.float64)
        child_n = n - 1
        seg = buf[0 : 2 * child_n].reshape(child_n, 2)
        seg_len = buf[2 * child_n : 3 * child_n]
        cum = buf[3 * child_n : 4 * child_n + 1]
        next_good = buf[4 * child_n + 1 : 5 * child_n + 1].view(np.int64)
        (
            finite,
            total,
            first_idx,
            last_idx,
            all_good,
            locate_valid,
            minx,
            miny,
            maxx,
            maxy,
            heading_start,
            heading_end,
            heading_start_rev,
            heading_end_rev,
        ) = kernels.prepare_polyline_core_full(
            pts,
            seg,
            seg_len,
            cum,
            next_good,
            bool(assume_finite),
            bool(need_bounds),
            bool(need_headings),
        )
        total = float(total)
        first_idx = int(first_idx)
        last_idx = int(last_idx)
        all_good = bool(all_good)
        locate_valid = bool(locate_valid)
        minx = float(minx)
        maxx = float(maxx)
        miny = float(miny)
        maxy = float(maxy)
        heading_start = float(heading_start)
        heading_end = float(heading_end)
        heading_start_rev = float(heading_start_rev)
        heading_end_rev = float(heading_end_rev)
    else:
        finite = True if assume_finite else (bool(np.isfinite(pts).all()) if n else True)
        all_good = False
        seg = np.zeros((0, 2), dtype=np.float64)
        seg_len = np.zeros(0, dtype=np.float64)
        cum = np.zeros(max(n, 1), dtype=np.float64)
        total = 0.0
        next_good = np.zeros(0, dtype=np.int64)
        first_idx = 0
        last_idx = 0
        locate_valid = False
        minx = maxx = miny = maxy = float("nan")
        if need_bounds and n and finite:
            mins = pts.min(axis=0)
            maxs = pts.max(axis=0)
            minx, miny = float(mins[0]), float(mins[1])
            maxx, maxy = float(maxs[0]), float(maxs[1])
        heading_start = heading_end = heading_start_rev = heading_end_rev = float("nan")
    prep = object.__new__(PreparedPolyline)
    prep.points = pts
    prep.seg = seg
    prep.seg_len = seg_len
    prep.cum = cum
    prep.total = total
    prep.next_good = next_good
    prep.first_idx = first_idx
    prep.last_idx = last_idx
    prep.finite = finite
    prep.locate_valid = locate_valid
    prep.all_good = all_good
    prep.sample_pts = None
    prep.sample_seg = None
    prep.sample_len = None
    prep.sample_cum = None
    prep.minx = minx
    prep.maxx = maxx
    prep.miny = miny
    prep.maxy = maxy
    prep.heading_start = heading_start
    prep.heading_end = heading_end
    prep.heading_start_rev = heading_start_rev
    prep.heading_end_rev = heading_end_rev
    prep.bvh = None
    return prep


def _ensure_sample_tables(prep: PreparedPolyline) -> None:
    if prep.sample_seg is not None:
        return
    if prep.points.shape[0] < 2 or not prep.finite:
        prep.sample_pts = prep.points[:1]
        prep.sample_seg = np.zeros((0, 2), dtype=np.float64)
        prep.sample_len = np.zeros(0, dtype=np.float64)
        prep.sample_cum = np.zeros(1, dtype=np.float64)
        return
    if prep.all_good and prep.seg_len.shape[0] > 0:
        sample_cum = np.empty(prep.seg_len.shape[0] + 1, dtype=np.float64)
        sample_cum[0] = 0.0
        np.cumsum(prep.seg_len, out=sample_cum[1:])
        prep.sample_pts = prep.points
        prep.sample_seg = prep.seg
        prep.sample_len = prep.seg_len
        prep.sample_cum = sample_cum
        return
    good = prep.seg_len > 1e-9
    good_ids = np.flatnonzero(good)
    if good_ids.size == 0:
        prep.sample_pts = prep.points[:1]
        prep.sample_seg = np.zeros((0, 2), dtype=np.float64)
        prep.sample_len = np.zeros(0, dtype=np.float64)
        prep.sample_cum = np.zeros(1, dtype=np.float64)
        return
    last_idx = int(good_ids[-1])
    sample_seg = np.ascontiguousarray(prep.seg[good])
    sample_len = np.ascontiguousarray(prep.seg_len[good])
    sample_cum = np.empty(sample_len.shape[0] + 1, dtype=np.float64)
    sample_cum[0] = 0.0
    np.cumsum(sample_len, out=sample_cum[1:])
    vertex_idx = np.concatenate([good_ids, np.asarray([last_idx + 1], dtype=np.int64)])
    prep.sample_pts = np.ascontiguousarray(prep.points[vertex_idx])
    prep.sample_seg = sample_seg
    prep.sample_len = sample_len
    prep.sample_cum = sample_cum


def _prepared_bvh(
    prep: PreparedPolyline,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Lazily built segment AABB tree for prepared polylines with >=2 segments."""
    n_seg = prep.points.shape[0] - 1
    if n_seg < 2:
        return None
    bvh = prep.bvh
    if bvh is None:
        bbox = np.empty((4 * n_seg + 4, 4), dtype=np.float64)
        leaf = np.full(4 * n_seg + 4, -1, dtype=np.int64)
        kernels.build_segment_bvh(prep.points, bbox, leaf)
        bvh = (bbox, leaf)
        prep.bvh = bvh
    return bvh


def prepared_locate_sd(prep: PreparedPolyline, xy: Any) -> tuple[Any, Any]:
    """``(s, d)`` of one point or an array of points against ``prep``."""
    if (
        type(xy) is np.ndarray
        and xy.dtype == np.float64
        and xy.ndim == 2
        and xy.shape[1] == 2
        and xy.flags.c_contiguous
    ):
        single = False
        arr = xy
    else:
        q = np.asarray(xy, dtype=np.float64)
        single = q.ndim == 1
        arr = np.ascontiguousarray(q.reshape(-1, 2))
    n = arr.shape[0]
    if n and prep.locate_valid:
        if n == 1:
            s_val, d_val, _px, _py, _tx, _ty = kernels.polyline_locate_single(
                prep.points,
                prep.seg,
                prep.seg_len,
                prep.cum,
                prep.next_good,
                prep.first_idx,
                prep.last_idx,
                prep.total,
                float(arr[0, 0]),
                float(arr[0, 1]),
            )
            if single:
                return float(s_val), float(d_val)
            return (
                np.array([s_val], dtype=np.float64),
                np.array([d_val], dtype=np.float64),
            )
        s_out = np.empty(n, dtype=np.float64)
        d_out = np.empty(n, dtype=np.float64)
        kernels.polyline_locate_many_sd_blocks(
            prep.points,
            prep.seg,
            prep.seg_len,
            prep.cum,
            prep.next_good,
            prep.first_idx,
            prep.last_idx,
            prep.total,
            arr,
            s_out,
            d_out,
        )
    else:
        s_out = np.full(n, np.nan, dtype=np.float64)
        d_out = np.full(n, np.nan, dtype=np.float64)
    if single:
        return float(s_out[0]), float(d_out[0])
    return s_out, d_out


def prepared_locate_xy(
    prep: PreparedPolyline, qx: float, qy: float
) -> tuple[float, float, float, float, float, float]:
    """Single-point ``(s, d, px, py, tx, ty)`` from float coordinates."""
    if not prep.locate_valid:
        nan = float("nan")
        return nan, nan, nan, nan, nan, nan
    s, d, px, py, tx, ty = kernels.polyline_locate_single(
        prep.points,
        prep.seg,
        prep.seg_len,
        prep.cum,
        prep.next_good,
        prep.first_idx,
        prep.last_idx,
        prep.total,
        float(qx),
        float(qy),
    )
    return float(s), float(d), float(px), float(py), float(tx), float(ty)


def prepared_locate_values(
    prep: PreparedPolyline, xy: Any
) -> tuple[float, float, float, float, float, float]:
    """Single-point ``(s, d, px, py, tx, ty)`` against ``prep``."""
    q = np.asarray(xy, dtype=np.float64).reshape(2)
    return prepared_locate_xy(prep, float(q[0]), float(q[1]))


def prepared_extended_locate(
    prep: PreparedPolyline, xy: Any
) -> tuple[float, float, float] | None:
    """``(s, d, heading)`` with straight extension beyond either path end."""
    if prep.points.shape[0] < 2 or not prep.finite or not prep.locate_valid:
        return None
    q = np.asarray(xy, dtype=np.float64).reshape(2)
    s, d, heading, valid = kernels.extended_locate_prepared(
        prep.points,
        prep.seg,
        prep.seg_len,
        prep.cum,
        prep.next_good,
        prep.first_idx,
        prep.last_idx,
        prep.total,
        float(q[0]),
        float(q[1]),
    )
    if not valid:
        return None
    return float(s), float(d), float(heading)


def prepared_project(prep: PreparedPolyline, target: Any) -> tuple[float, float]:
    """Raw closest arclength and distance on ``prep`` (no end rejection)."""
    q = np.asarray(target, dtype=np.float64).reshape(2)
    if not prep.finite:
        return polyline_project(prep.points, q)
    if prep.points.shape[0] < 2:
        return polyline_project(prep.points, q)
    s, d = kernels.polyline_project(prep.points, q)
    return float(s), float(d)


def prepared_locate_full(
    prep: PreparedPolyline, xy: Any
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Single-point ``(s, d, closest_xy, tangent)`` against ``prep``."""
    s, d, px, py, tx, ty = prepared_locate_values(prep, xy)
    return (
        s,
        d,
        np.array([px, py], dtype=np.float64),
        np.array([tx, ty], dtype=np.float64),
    )


def prepared_locate_full_many(
    prep: PreparedPolyline, xy: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch ``(s, d, closest_xy, tangent)`` against ``prep``."""
    arr = np.ascontiguousarray(np.asarray(xy, dtype=np.float64).reshape(-1, 2))
    n = arr.shape[0]
    if n and prep.locate_valid:
        s_out = np.empty(n, dtype=np.float64)
        d_out = np.empty(n, dtype=np.float64)
        px = np.empty(n, dtype=np.float64)
        py = np.empty(n, dtype=np.float64)
        tx = np.empty(n, dtype=np.float64)
        ty = np.empty(n, dtype=np.float64)
        kernels.polyline_locate_many_full(
            prep.points,
            prep.seg,
            prep.seg_len,
            prep.cum,
            prep.next_good,
            prep.first_idx,
            prep.last_idx,
            prep.total,
            arr,
            s_out,
            d_out,
            px,
            py,
            tx,
            ty,
        )
    else:
        s_out = np.full(n, np.nan, dtype=np.float64)
        d_out = np.full(n, np.nan, dtype=np.float64)
        px = np.full(n, np.nan, dtype=np.float64)
        py = np.full(n, np.nan, dtype=np.float64)
        tx = np.full(n, np.nan, dtype=np.float64)
        ty = np.full(n, np.nan, dtype=np.float64)
    pos = np.column_stack((px, py))
    tangents = np.column_stack((tx, ty))
    return s_out, d_out, pos, tangents


def prepared_sample_values(
    prep: PreparedPolyline, s: float
) -> tuple[float, float, float, float, bool]:
    """Position and unit tangent at ``s`` as floats plus a validity flag."""
    if not prep.finite or prep.points.shape[0] < 1:
        nan = float("nan")
        return nan, nan, nan, nan, False
    _ensure_sample_tables(prep)
    if prep.sample_seg.shape[0] < 1:
        nan = float("nan")
        return nan, nan, nan, nan, False
    px, py, tx, ty, valid = kernels.polyline_sample_prepared(
        prep.sample_pts,
        prep.sample_seg,
        prep.sample_len,
        prep.sample_cum,
        float(s),
    )
    return float(px), float(py), float(tx), float(ty), bool(valid)


def prepared_sample(prep: PreparedPolyline, s: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Position and unit tangent at ``s``, end-extrapolated like polyline_sample."""
    px, py, tx, ty, valid = prepared_sample_values(prep, s)
    if not valid:
        return None
    return np.array([px, py], dtype=np.float64), np.array([tx, ty], dtype=np.float64)


def prepared_sample_position_xy(prep: PreparedPolyline, s: float) -> tuple[float, float]:
    """Position at arclength ``s`` as floats."""
    if prep.points.shape[0] == 0:
        return float("nan"), float("nan")
    if prep.points.shape[0] < 2 or not prep.finite:
        pos = prep.points[0] if prep.points.shape[0] < 2 else _polyline_sample_positions_ref(
            prep.points, np.asarray([float(s)])
        )[0]
        return float(pos[0]), float(pos[1])
    if prep.total <= 1e-9:
        return float(prep.points[0, 0]), float(prep.points[0, 1])
    px, py = kernels.polyline_sample_position_prepared(
        prep.points, prep.cum, prep.total, float(s)
    )
    return float(px), float(py)


def prepared_sample_position(prep: PreparedPolyline, s: float) -> np.ndarray:
    """Position at arclength ``s`` (clipped to the polyline)."""
    px, py = prepared_sample_position_xy(prep, s)
    return np.array([px, py], dtype=np.float64)


def prepared_sample_positions(prep: PreparedPolyline, s_values: Any) -> np.ndarray:
    """Positions at several arclengths (clipped to the polyline)."""
    ss = np.ascontiguousarray(np.asarray(s_values, dtype=np.float64).reshape(-1))
    if prep.points.shape[0] == 0:
        return np.full((ss.shape[0], 2), np.nan, dtype=np.float64)
    if prep.points.shape[0] < 2:
        return np.repeat(prep.points[:1], ss.shape[0], axis=0)
    if not prep.finite or not np.isfinite(ss).all():
        return _polyline_sample_positions_ref(prep.points, ss)
    out = np.empty((ss.shape[0], 2), dtype=np.float64)
    kernels.polyline_sample_positions_prepared(prep.points, prep.cum, prep.total, ss, out)
    return out


def prepared_tangent_values(
    prep: PreparedPolyline, s: float
) -> tuple[float, float, bool]:
    """Unit tangent at ``s`` as floats plus validity, matching polyline_tangent."""
    if prep.points.shape[0] < 2:
        return 0.0, 0.0, False
    if not prep.finite:
        tan = polyline_tangent(prep.points, s)
        if tan is None:
            return 0.0, 0.0, False
        return float(tan[0]), float(tan[1]), True
    tx, ty, valid = kernels.polyline_tangent_prepared(
        prep.seg, prep.seg_len, prep.cum, prep.total, float(s)
    )
    return float(tx), float(ty), bool(valid)


def prepared_tangent(prep: PreparedPolyline, s: float) -> np.ndarray | None:
    """Unit tangent at ``s`` matching ``polyline_tangent``."""
    tx, ty, valid = prepared_tangent_values(prep, s)
    if not valid:
        return None
    return np.array([tx, ty], dtype=np.float64)


def prepared_heading(prep: PreparedPolyline, s: float) -> float | None:
    """Tangent heading at ``s`` in radians, or ``None`` when undefined."""
    tx, ty, valid = prepared_tangent_values(prep, s)
    if not valid or not (math.isfinite(tx) and math.isfinite(ty)):
        return None
    return float(np.arctan2(ty, tx))


def follow_slice_prepared(
    prep: PreparedPolyline,
    junction: Any,
    direction: int,
    max_distance: float,
) -> tuple[np.ndarray, float]:
    """Ordered slice of ``prep`` leaving ``junction`` in ``direction`` + length."""
    j = np.asarray(junction, dtype=np.float64).reshape(2)
    out_pts = np.empty((prep.points.shape[0] + 1, 2), dtype=np.float64)
    count, length = kernels.follow_slice_indices(
        prep.points,
        prep.cum,
        float(j[0]),
        float(j[1]),
        int(direction),
        float(max_distance),
        out_pts,
    )
    count = int(count)
    length = float(length)
    if count < 2:
        return np.zeros((0, 2), dtype=np.float64), 0.0
    return out_pts[:count], length


def prepared_relative_heading(
    prep: PreparedPolyline,
    xy: Any,
    heading: Any,
    finite: Any,
    max_lateral: float,
    window: int,
) -> np.ndarray:
    """Smoothed heading minus path direction (NaN where unavailable)."""
    if (
        type(heading) is np.ndarray
        and heading.dtype == np.float64
        and heading.ndim == 1
        and heading.flags.c_contiguous
    ):
        h = heading
    else:
        h = np.ascontiguousarray(np.asarray(heading, dtype=np.float64).reshape(-1))
    n = h.shape[0]
    if prep.points.shape[0] < 2 or prep.seg.shape[0] < 1 or not prep.finite or n == 0:
        return np.full(n, np.nan, dtype=np.float64)
    if (
        type(xy) is np.ndarray
        and xy.dtype == np.float64
        and xy.ndim == 2
        and xy.shape[1] == 2
        and xy.flags.c_contiguous
    ):
        q = xy
    else:
        q = np.ascontiguousarray(np.asarray(xy, dtype=np.float64).reshape(-1, 2))
    if q.shape[0] != n:
        return np.full(n, np.nan, dtype=np.float64)
    if (
        type(finite) is np.ndarray
        and finite.dtype == np.bool_
        and finite.ndim == 1
        and finite.flags.c_contiguous
    ):
        f = finite
    else:
        f = np.ascontiguousarray(np.asarray(finite, dtype=np.bool_).reshape(-1))
    out = np.empty(n, dtype=np.float64)
    kernels.relative_heading_prepared_blocks(
        prep.points,
        prep.seg,
        prep.seg_len,
        prep.cum,
        prep.next_good,
        prep.first_idx,
        prep.last_idx,
        prep.total,
        q,
        h,
        f,
        float(max_lateral),
        int(window),
        out,
    )
    return out


def extract_heading_swings(
    angle: Any,
    tol: float,
    parallel_rad: float,
    first_obs: int,
) -> list[tuple[int, int, int, int, float, float, float, bool, bool, bool]]:
    """Raw swing tuples from a relative-angle series (see heading_swings)."""
    if (
        type(angle) is np.ndarray
        and angle.dtype == np.float64
        and angle.ndim == 1
        and angle.flags.c_contiguous
    ):
        arr = angle
    else:
        arr = np.ascontiguousarray(np.asarray(angle, dtype=np.float64).reshape(-1))
    n = arr.shape[0]
    if n < 2:
        return []
    side_out = np.empty(n, dtype=np.int64)
    t_start_out = np.empty(n, dtype=np.int64)
    t_peak_out = np.empty(n, dtype=np.int64)
    t_end_out = np.empty(n, dtype=np.int64)
    start_rad_out = np.empty(n, dtype=np.float64)
    peak_rad_out = np.empty(n, dtype=np.float64)
    end_rad_out = np.empty(n, dtype=np.float64)
    grew_out = np.empty(n, dtype=np.bool_)
    start_obs_out = np.empty(n, dtype=np.bool_)
    end_obs_out = np.empty(n, dtype=np.bool_)
    count = int(
        kernels.heading_swings_extract(
            arr,
            float(tol),
            float(parallel_rad),
            int(first_obs),
            side_out,
            t_start_out,
            t_peak_out,
            t_end_out,
            start_rad_out,
            peak_rad_out,
            end_rad_out,
            grew_out,
            start_obs_out,
            end_obs_out,
        )
    )
    return [
        (
            int(side_out[k]),
            int(t_start_out[k]),
            int(t_peak_out[k]),
            int(t_end_out[k]),
            float(start_rad_out[k]),
            float(peak_rad_out[k]),
            float(end_rad_out[k]),
            bool(grew_out[k]),
            bool(start_obs_out[k]),
            bool(end_obs_out[k]),
        )
        for k in range(count)
    ]


def heading_turn_delta(
    valid: Any,
    heading: Any,
    t0: int,
    t1: int,
    side_sign: float,
    base: int,
) -> float:
    """Unwrapped heading change over steps ``[t0, t1]`` (inclusive window)."""
    lo = max(0, int(t0))
    hi = min(base - 1, int(t1))
    if hi <= lo:
        return 0.0
    if (
        type(heading) is np.ndarray
        and heading.dtype == np.float64
        and heading.ndim == 1
        and heading.flags.c_contiguous
    ):
        h = heading
    else:
        h = np.ascontiguousarray(np.asarray(heading, dtype=np.float64).reshape(-1))
    if (
        type(valid) is np.ndarray
        and valid.dtype == np.bool_
        and valid.ndim == 1
        and valid.flags.c_contiguous
    ):
        v = valid
    else:
        v = np.ascontiguousarray(np.asarray(valid, dtype=np.bool_).reshape(-1))
    return float(
        kernels.heading_turn_delta(v, h, int(lo), int(hi), float(side_sign))
    )


def prepared_distances(prep: PreparedPolyline, targets: Any) -> np.ndarray:
    """Distance from each target point to ``prep``."""
    t = np.ascontiguousarray(np.asarray(targets, dtype=np.float64).reshape(-1, 2))
    out = np.empty(t.shape[0], dtype=np.float64)
    if t.shape[0] == 0:
        return out
    if not prep.finite or prep.points.shape[0] < 2:
        return polyline_distances(t, prep.points)
    kernels.polyline_distances_prepared(prep.points, prep.seg, t, out)
    return out


def prepared_distance(prep: PreparedPolyline, xy: Any) -> float:
    """Distance from one point to ``prep`` (``inf`` for an empty line)."""
    q = np.asarray(xy, dtype=np.float64).reshape(2)
    n = prep.points.shape[0]
    if n == 0:
        return float("inf")
    if not prep.finite:
        return float(polyline_distances(q.reshape(1, 2), prep.points)[0])
    if n == 1:
        dx = float(q[0]) - float(prep.points[0, 0])
        dy = float(q[1]) - float(prep.points[0, 1])
        return float(np.sqrt(dx * dx + dy * dy))
    return float(kernels.polyline_distance_prepared(prep.points, prep.seg, float(q[0]), float(q[1])))


def prepared_relation_values(
    base: PreparedPolyline, s_base: float, other: PreparedPolyline
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, bool]:
    """Raw same-direction geometry values at ``s_base`` on ``base``."""
    nan = float("nan")
    if (
        not base.finite
        or not other.finite
        or base.points.shape[0] < 2
        or other.points.shape[0] < 2
        or not other.locate_valid
    ):
        return nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, False
    _ensure_sample_tables(base)
    _ensure_sample_tables(other)
    if base.sample_seg.shape[0] < 1 or other.sample_seg.shape[0] < 1:
        return nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, False
    values = kernels.beside_relation_values(
        base.sample_pts,
        base.sample_seg,
        base.sample_len,
        base.sample_cum,
        float(s_base),
        other.points,
        other.seg,
        other.seg_len,
        other.cum,
        other.next_good,
        other.first_idx,
        other.last_idx,
        other.total,
        other.sample_pts,
        other.sample_seg,
        other.sample_len,
        other.sample_cum,
    )
    return (
        float(values[0]),
        float(values[1]),
        float(values[2]),
        float(values[3]),
        float(values[4]),
        float(values[5]),
        float(values[6]),
        float(values[7]),
        float(values[8]),
        float(values[9]),
        float(values[10]),
        float(values[11]),
        bool(values[12]),
    )


def prepared_beside_candidate(
    prep: PreparedPolyline,
    bx: float,
    by: float,
    btx: float,
    bty: float,
    side_sign: float,
    same_dir_rad: float,
    min_sep: float,
    max_sep: float,
) -> float:
    """Separation of a candidate lane at the base pose, or -1 when rejected."""
    if not prep.finite or prep.points.shape[0] < 2 or not prep.locate_valid:
        return -1.0
    return float(
        kernels.beside_candidate_check(
            prep.points,
            prep.seg,
            prep.seg_len,
            prep.cum,
            prep.next_good,
            prep.first_idx,
            prep.last_idx,
            prep.total,
            float(bx),
            float(by),
            float(btx),
            float(bty),
            float(side_sign),
            float(same_dir_rad),
            float(min_sep),
            float(max_sep),
        )
    )


def prepared_relation_check(
    base: PreparedPolyline,
    s_base: float,
    other: PreparedPolyline,
    side_sign: float,
    same_dir_rad: float,
    min_sep: float,
    max_sep: float,
) -> tuple[bool, float]:
    """Whether ``other`` is a same-direction adjacent lane at ``s_base``."""
    if (
        not base.finite
        or not other.finite
        or base.points.shape[0] < 2
        or other.points.shape[0] < 2
        or not other.locate_valid
    ):
        return False, 0.0
    _ensure_sample_tables(base)
    _ensure_sample_tables(other)
    if base.sample_seg.shape[0] < 1 or other.sample_seg.shape[0] < 1:
        return False, 0.0
    ok, separation = kernels.beside_relation_check(
        base.sample_pts,
        base.sample_seg,
        base.sample_len,
        base.sample_cum,
        float(s_base),
        other.points,
        other.seg,
        other.seg_len,
        other.cum,
        other.next_good,
        other.first_idx,
        other.last_idx,
        other.total,
        other.sample_pts,
        other.sample_seg,
        other.sample_len,
        other.sample_cum,
        float(side_sign),
        float(same_dir_rad),
        float(min_sep),
        float(max_sep),
    )
    return bool(ok), float(separation)


def prepared_relation_check_many(
    base: PreparedPolyline,
    s_values: Any,
    other: PreparedPolyline,
    side_sign: float,
    same_dir_rad: float,
    min_sep: float,
    max_sep: float,
) -> np.ndarray:
    """Batch same-direction beside checks at several ``s_values`` on ``base``."""
    ss = np.ascontiguousarray(np.asarray(s_values, dtype=np.float64).reshape(-1))
    out = np.zeros(ss.shape[0], dtype=np.bool_)
    if ss.shape[0] == 0:
        return out
    if (
        not base.finite
        or not other.finite
        or base.points.shape[0] < 2
        or other.points.shape[0] < 2
        or not other.locate_valid
    ):
        return out
    _ensure_sample_tables(base)
    _ensure_sample_tables(other)
    if base.sample_seg.shape[0] < 1 or other.sample_seg.shape[0] < 1:
        return out
    flags = np.zeros(ss.shape[0], dtype=np.int64)
    kernels.beside_relation_check_many(
        base.sample_pts,
        base.sample_seg,
        base.sample_len,
        base.sample_cum,
        ss,
        other.points,
        other.seg,
        other.seg_len,
        other.cum,
        other.next_good,
        other.first_idx,
        other.last_idx,
        other.total,
        other.sample_pts,
        other.sample_seg,
        other.sample_len,
        other.sample_cum,
        float(side_sign),
        float(same_dir_rad),
        float(min_sep),
        float(max_sep),
        flags,
    )
    return flags != 0


def prepared_headings(prep: PreparedPolyline, s_values: Any) -> np.ndarray:
    """Tangent headings at arclengths, NaN where non-finite or invalid."""
    ss = np.ascontiguousarray(np.asarray(s_values, dtype=np.float64).reshape(-1))
    out = np.full(ss.shape[0], np.nan, dtype=np.float64)
    if prep.points.shape[0] < 2 or not prep.finite or not prep.locate_valid:
        return out
    kernels.polyline_headings_prepared(
        prep.seg, prep.seg_len, prep.cum, prep.next_good, prep.total, ss, out
    )
    return out


@dataclass(frozen=True)
class PolygonRings:
    """Flattened polygon rings for compiled clipping (outer +1, holes -1)."""

    vertices: np.ndarray  # (V,2) float64
    offsets: np.ndarray  # (R+1,) int64
    signs: np.ndarray  # (R,) float64
    bounds: tuple[float, float, float, float]


def prepare_polygon(polygon: Any) -> PolygonRings | None:
    """Extract finite, valid polygon rings; ``None`` when a fallback is needed."""
    if isinstance(polygon, Polygon):
        poly = polygon
    else:
        try:
            coords = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
        except (TypeError, ValueError):
            return None
        if coords.shape[0] < 3 or not kernels.all_finite_points(coords):
            return None
        poly = Polygon(coords)
    if poly.is_empty or not poly.is_valid or poly.geom_type != "Polygon":
        return None
    rings: list[np.ndarray] = []
    signs: list[float] = []
    for ring, sign in ((poly.exterior, 1.0), *((r, -1.0) for r in poly.interiors)):
        coords = np.asarray(ring.coords, dtype=np.float64).reshape(-1, 2)
        if coords.shape[0] > 1 and bool(
            coords[0, 0] == coords[-1, 0] and coords[0, 1] == coords[-1, 1]
        ):
            coords = coords[:-1]
        if not kernels.all_finite_points(coords):
            return None
        rings.append(coords)
        signs.append(sign)
    if not rings:
        return None
    lengths = [r.shape[0] for r in rings]
    offsets = np.zeros(len(rings) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    vertices = np.ascontiguousarray(np.vstack(rings), dtype=np.float64)
    bounds = tuple(float(v) for v in poly.bounds)
    return PolygonRings(
        vertices=vertices,
        offsets=offsets,
        signs=np.asarray(signs, dtype=np.float64),
        bounds=bounds,  # type: ignore[arg-type]
    )


def polygon_boxes_geometry(
    rings: PolygonRings,
    centers: Any,
    headings: Any,
    half_l: float,
    half_w: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Area and Shapely-equivalent distance of boxes against a polygon."""
    c = np.ascontiguousarray(np.asarray(centers, dtype=np.float64).reshape(-1, 2))
    n = c.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    h = np.asarray(headings, dtype=np.float64)
    if h.ndim == 0:
        h = np.full(n, float(h), dtype=np.float64)
    else:
        h = np.broadcast_to(h.reshape(-1), (n,))
    h = np.ascontiguousarray(h, dtype=np.float64)
    area = np.empty(n, dtype=np.float64)
    dist = np.empty(n, dtype=np.float64)
    kernels.polygon_box_geometry(
        rings.vertices,
        rings.offsets,
        rings.signs,
        c,
        h,
        float(half_l),
        float(half_w),
        area,
        dist,
    )
    return area, dist


def polygon_box_geometry(
    rings: PolygonRings,
    center: Any,
    heading: float,
    half_l: float,
    half_w: float,
) -> tuple[float, float]:
    """Area and distance for one oriented body rectangle."""
    c = np.asarray(center, dtype=np.float64).reshape(1, 2)
    h = np.full(1, float(heading), dtype=np.float64)
    area, dist = polygon_boxes_geometry(rings, c, h, half_l, half_w)
    return float(area[0]), float(dist[0])


def points_polygon_distances(rings: PolygonRings, points: Any) -> np.ndarray:
    """Distance from points to a polygon (body center to region)."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    out = np.empty(pts.shape[0], dtype=np.float64)
    if pts.shape[0] == 0:
        return out
    kernels.points_polygon_distances(rings.vertices, rings.offsets, rings.signs, pts, out)
    return out


def agent_size(agents: Agents, agent: int) -> tuple[float, float]:
    """Recorded (length, width), falling back to a per-type default."""
    default = DEFAULT_SIZES.get(int(agents.types[agent]), (4.5, 1.9))
    size_row = agents.size[agent]
    length = float(size_row[0])
    width = float(size_row[1])
    if not (math.isfinite(length) and length > 0.0):
        length = default[0]
    if not (math.isfinite(width) and width > 0.0):
        width = default[1]
    return (length, width)


def box_polygon(xy: Any, heading: float, length: float, width: float) -> Polygon:
    """Oriented body rectangle at one pose."""
    centre = np.asarray(xy, dtype=np.float64)
    return Polygon(kinematics.oriented_box_vertices(centre, float(heading), length, width))


def box_corners(
    centers: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    half_l: float,
    half_w: float,
) -> np.ndarray:
    """Corners of boxes from centres and forward/left unit axes.

    Same arithmetic as kinematics.oriented_box_vertices, kept in the batch form
    used by the conflict box cache so both paths share one implementation.
    """
    ul = u * half_l
    vl = v * half_w
    return np.stack(
        [centers + ul + vl, centers - ul + vl, centers - ul - vl, centers + ul - vl],
        axis=1,
    )


def box_at_pose(
    center: Any,
    heading: float,
    half_l: float,
    half_w: float,
) -> Polygon:
    """Oriented body rectangle from centre, heading and half dimensions."""
    u = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    v = np.array([-np.sin(heading), np.cos(heading)], dtype=np.float64)
    corners = box_corners(
        np.asarray(center, dtype=np.float64).reshape(1, 2),
        u.reshape(1, 2),
        v.reshape(1, 2),
        half_l,
        half_w,
    )[0]
    return Polygon(corners)


def extend_path_ends(points: np.ndarray, half_l: float) -> np.ndarray | None:
    """Extend a polyline by ``half_l`` along its first and last segments.

    The extension puts the body's front/rear at the endpoints when the path
    is swept with a flat cap.
    """
    n = points.shape[0]
    if n < 2:
        return None
    first_k = -1
    for k in range(n - 1):
        sx = float(points[k + 1, 0]) - float(points[k, 0])
        sy = float(points[k + 1, 1]) - float(points[k, 1])
        if math.sqrt(sx * sx + sy * sy) > 1e-9:
            first_k = k
            break
    if first_k < 0:
        return None
    last_k = first_k
    for k in range(n - 2, first_k - 1, -1):
        sx = float(points[k + 1, 0]) - float(points[k, 0])
        sy = float(points[k + 1, 1]) - float(points[k, 1])
        if math.sqrt(sx * sx + sy * sy) > 1e-9:
            last_k = k
            break
    first_seg = points[first_k + 1] - points[first_k]
    fsx = float(first_seg[0])
    fsy = float(first_seg[1])
    first_len = math.sqrt(fsx * fsx + fsy * fsy)
    last_seg = points[last_k + 1] - points[last_k]
    lsx = float(last_seg[0])
    lsy = float(last_seg[1])
    last_len = math.sqrt(lsx * lsx + lsy * lsy)
    u0 = first_seg / first_len
    u1 = last_seg / last_len
    out = points.copy()
    out[0] = points[0] - u0 * half_l
    out[-1] = points[-1] + u1 * half_l
    return out


# Weak identity cache for swept paths: entries are dropped as soon as the
# caller's points array is released, so nothing survives a finished scene.
_SWEPT_CACHE: dict[
    tuple[int, tuple[int, ...], float, float, int],
    tuple[weakref.ReferenceType[Any], bytes | None, bool, Polygon],
] = {}
_SWEPT_CACHE_LIMIT = 128


def _swept_cache_cleanup(
    ref: weakref.ReferenceType[Any],
    key: tuple[int, tuple[int, ...], float, float, int],
) -> None:
    current = _SWEPT_CACHE.get(key)
    if current is not None and current[0] is ref:
        _SWEPT_CACHE.pop(key, None)


def swept_path(
    points: Any,
    half_l: float,
    half_w: float,
    quad_segs: int = 4,
) -> Polygon | None:
    """Body-width corridor swept along a polyline (flat ends, round joins).

    The path endpoints are extended by ``half_l`` first, so the corridor
    encloses the full body rectangle at every path position.
    """
    raw = np.asarray(points)
    if raw.dtype == np.float64 and raw.ndim == 2 and raw.shape[1] == 2:
        pts = raw
    else:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    cacheable = isinstance(points, np.ndarray) and pts is raw
    key = (id(pts), pts.shape, float(half_l), float(half_w), int(quad_segs))
    payload: bytes | None = None
    if cacheable:
        hit = _SWEPT_CACHE.get(key)
        if hit is not None and hit[0]() is pts:
            if hit[2] and not pts.flags.writeable:
                return hit[3]
            payload = pts.tobytes()
            if hit[1] == payload:
                return hit[3]
        elif pts.flags.writeable:
            payload = pts.tobytes()
    extended = extend_path_ends(pts, float(half_l))
    if extended is None:
        return None
    line = shapely.linestrings(extended)
    if line.is_empty:
        return None
    geom = shapely.buffer(
        line,
        float(half_w),
        cap_style="flat",
        join_style="round",
        quad_segs=int(quad_segs),
    )
    result = largest_polygon(geom)
    if cacheable and result is not None:
        if len(_SWEPT_CACHE) >= _SWEPT_CACHE_LIMIT:
            _SWEPT_CACHE.clear()
        readonly = not bool(pts.flags.writeable)
        stored_payload = None if readonly else payload
        try:
            ref = weakref.ref(pts, lambda r, k=key: _swept_cache_cleanup(r, k))
        except TypeError:  # pragma: no cover - defensive
            return result
        _SWEPT_CACHE[key] = (ref, stored_payload, readonly, result)
    return result


def swept_path_bounds(
    points: Any,
    half_l: float,
    half_w: float,
    margin: float = 1e-3,
) -> tuple[float, float, float, float] | None:
    """Axis-aligned bounds of :func:`swept_path` (without constructing it)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    extended = extend_path_ends(pts, half_l)
    if extended is None:
        return None
    pad = half_w + margin
    return (
        float(np.min(extended[:, 0]) - pad),
        float(np.min(extended[:, 1]) - pad),
        float(np.max(extended[:, 0]) + pad),
        float(np.max(extended[:, 1]) + pad),
    )


def largest_polygon(geom: Any) -> Polygon | None:
    """Largest positive-area polygon of a geometry, or ``None``."""
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else None
    parts = [p for p in shapely.get_parts(geom) if isinstance(p, Polygon) and p.area > 0]
    return max(parts, key=lambda p: p.area) if parts else None


_ROUTE_POINTS_CACHE: dict[
    int, tuple[weakref.ReferenceType[Any], weakref.ReferenceType[Any] | np.ndarray | None]
] = {}
_ROUTE_POINTS_CACHE_LIMIT = 256


def _route_points_cleanup(ref: weakref.ReferenceType[Any], key: int) -> None:
    current = _ROUTE_POINTS_CACHE.get(key)
    if current is not None and current[0] is ref:
        _ROUTE_POINTS_CACHE.pop(key, None)


def route_points(route: Any) -> np.ndarray | None:
    """Clean (P,2) polyline from an array or an object with ``points``.

    Consecutive duplicates are removed. ``None`` when fewer than two distinct
    finite points remain, because such a route has no direction.
    """
    if route is None:
        return None
    raw = route if type(route) is np.ndarray else getattr(route, "points", route)
    if (
        type(raw) is np.ndarray
        and raw.dtype == np.float64
        and raw.ndim == 2
        and raw.shape[1] == 2
    ):
        arr = raw
    else:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            arr = arr.reshape(-1, 2)
    cache_key: int | None = None
    if isinstance(raw, np.ndarray) and raw is arr:
        cache_key = id(arr)
        hit = _ROUTE_POINTS_CACHE.get(cache_key)
        if hit is not None and hit[0]() is arr:
            stored = hit[1]
            result_cached = stored() if isinstance(stored, weakref.ReferenceType) else stored
            if stored is None or result_cached is not None:
                return result_cached
    if arr.shape[0] < 2:
        result = None
    else:
        n_arr = arr.shape[0]
        out_idx = np.empty(n_arr, dtype=np.int64)
        out_pts = np.empty((n_arr, 2), dtype=np.float64)
        cleaned_count = int(kernels.route_points_clean(arr, out_idx, out_pts))
        if cleaned_count < 0:
            result = None
        elif cleaned_count == 0:
            result = arr
        else:
            result = out_pts[:cleaned_count]
            result.setflags(write=False)
    if cache_key is not None:
        if len(_ROUTE_POINTS_CACHE) >= _ROUTE_POINTS_CACHE_LIMIT:
            _ROUTE_POINTS_CACHE.clear()
        try:
            ref = weakref.ref(arr, lambda r, k=cache_key: _route_points_cleanup(r, k))
            if result is arr:
                stored: weakref.ReferenceType[Any] | np.ndarray | None = weakref.ref(result)
            else:
                stored = result
        except TypeError:  # pragma: no cover - defensive
            return result
        _ROUTE_POINTS_CACHE[cache_key] = (ref, stored)
    return result


# ---------------------------------------------------------------------------
# Selection-stage helpers (perf-select): route separation and polygon nearest


def heading_stretch_degrees(heading: Any, steps: Any) -> float:
    """Maximum unwrapped heading range inside contiguous step runs."""
    if (
        type(heading) is np.ndarray
        and heading.dtype == np.float64
        and heading.ndim == 1
        and heading.flags.c_contiguous
    ):
        h = heading
    else:
        h = np.ascontiguousarray(np.asarray(heading, dtype=np.float64).reshape(-1))
    if (
        type(steps) is np.ndarray
        and steps.dtype == np.int64
        and steps.ndim == 1
        and steps.flags.c_contiguous
    ):
        st = steps
    else:
        st = np.ascontiguousarray(np.asarray(steps, dtype=np.int64).reshape(-1))
    return float(
        kernels.heading_stretch_degrees(
            h,
            st,
            float(np.pi),
            float(2.0 * np.pi),
        )
    )


def heading_change_degrees(
    heading: Any, valid: Any, lo: int, hi: int
) -> float:
    """Maximum unwrapped heading change within ``lo..hi`` on valid steps."""
    rad = kernels.heading_change_rad(
        np.asarray(heading, dtype=np.float64),
        np.asarray(valid, dtype=np.bool_),
        int(lo),
        int(hi),
        float(np.pi),
        float(2.0 * np.pi),
    )
    return float(np.degrees(float(rad)))


def junction_crossing_times(
    mask: Any,
    xy: Any,
    heading: Any,
    half: float,
    stop_line: Any,
    has_stop: bool,
    approach_heading: float,
    conn_end: Any,
    has_conn: bool,
    exit_heading: float,
) -> tuple[int | None, int | None]:
    """Entry/exit crossing steps of stop line and connector end."""
    te, tx = kernels.junction_crossing_times(
        np.asarray(mask, dtype=np.bool_),
        np.asarray(xy, dtype=np.float64),
        np.asarray(heading, dtype=np.float64),
        float(half),
        np.asarray(stop_line, dtype=np.float64),
        bool(has_stop),
        float(approach_heading),
        np.asarray(conn_end, dtype=np.float64),
        bool(has_conn),
        float(exit_heading),
    )
    return (None if te < 0 else int(te)), (None if tx < 0 else int(tx))


def warm_perf_kernels() -> None:
    """Compile optimization kernels through public geometry helpers."""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]], dtype=np.float64)
    q = np.array([[0.5, 0.5], [1.5, 0.2]], dtype=np.float64)
    z2 = np.zeros((1, 2), dtype=np.float64)
    zf = np.zeros(0, dtype=np.float64)
    zi = np.zeros(0, dtype=np.int64)
    zb = np.zeros(0, dtype=np.bool_)
    true_runs(np.array([True, False, True], dtype=np.bool_))
    route_points(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64))
    heading_stretch_degrees(np.zeros(3), np.array([0, 1, 2], dtype=np.int64))
    heading_change_degrees(np.zeros(3), np.ones(3, dtype=np.bool_), 0, 2)
    junction_crossing_times(
        np.ones(3, dtype=np.bool_),
        np.zeros((3, 2), dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        1.0,
        np.zeros(2, dtype=np.float64),
        True,
        0.0,
        np.zeros(2, dtype=np.float64),
        True,
        0.0,
    )
    kernels.observed_run_points(np.ones(3, dtype=np.bool_), np.zeros((3, 2), dtype=np.float64))
    points_within_radius_mask = kernels.points_within_radius_mask
    points_within_radius_mask(
        z2,
        z2,
        np.array([0, 1], dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        0.0,
        0.0,
        5.5,
        1,
        1,
        1.0,
        np.zeros(1, dtype=np.bool_),
    )
    prep = prepare_polyline(pts)
    prepared_extended_locate_many(
        prep, np.zeros((512, 2), dtype=np.float64)
    )
    project_polyline_many_within(
        pts, np.zeros((512, 2), dtype=np.float64), 5.0
    )
    warm_ang = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    warm_poly = prepare_polygon(
        Polygon(np.column_stack((10.0 * np.cos(warm_ang), 10.0 * np.sin(warm_ang))))
    )
    if warm_poly is not None:
        polygon_boxes_geometry_limited(
            warm_poly,
            np.zeros((64, 2), dtype=np.float64),
            np.zeros(64, dtype=np.float64),
            0.5,
            0.5,
            np.full(64, 12.0, dtype=np.float64),
        )
    follow_slice_prepared(prep, q[0], 1, 20.0)
    kernels.follow_slice_indices(
        pts,
        prep.cum,
        0.0,
        0.0,
        1,
        20.0,
        np.zeros((4, 2), dtype=np.float64),
    )
    kernels.beside_find_at_point(
        z2,
        zf.reshape(0, 2),
        zf,
        np.zeros(1, dtype=np.float64),
        0.0,
        zf,
        zf,
        zf,
        zf,
        z2,
        np.zeros(2, dtype=np.int64),
        zf.reshape(0, 2),
        zf,
        np.zeros(1, dtype=np.float64),
        zi,
        np.zeros(2, dtype=np.int64),
        zi,
        zi,
        np.zeros(0, dtype=np.float64),
        zb,
        zi,
        zi,
        zi,
        1.0,
        0.7,
        0.5,
        8.0,
        0.1,
        8.5,
        zi,
        zf,
    )


def observed_run_for(ctx: Any, agent: int) -> tuple[int, int, np.ndarray, float] | None:
    """Longest contiguous observed run of an agent with deduped points/length.

    Shared by region routing and junction passes, cached per agent in ``ctx``.
    """
    idx = int(agent)

    def compute() -> tuple[int, int, np.ndarray, float] | None:
        valid = ctx.valid_xy_mask(idx)
        xy = ctx.xy64(idx)
        start, end, pts = kernels.observed_run_points(valid, xy)
        if start < 0:
            return None
        length = float(polyline_length(pts)) if len(pts) >= 2 else 0.0
        return int(start), int(end), pts, length

    return ctx.memo(("geometry.observed_run", idx), compute)


def polylines_within_distance(points_a: Any, points_b: Any, max_distance: float) -> bool:
    """Whether two polylines come within ``max_distance`` of each other.

    Non-finite input returns ``True`` (the caller must not reject on it).
    """
    a = np.ascontiguousarray(np.asarray(points_a, dtype=np.float64).reshape(-1, 2))
    b = np.ascontiguousarray(np.asarray(points_b, dtype=np.float64).reshape(-1, 2))
    if a.shape[0] == 0 or b.shape[0] == 0:
        return False
    dist = float(max_distance)
    if not (np.isfinite(dist) and np.isfinite(a).all() and np.isfinite(b).all()):
        return True
    return bool(kernels.polylines_within_distance(a, b, dist))


def points_polygon_nearest(
    rings: PolygonRings, points: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Distance from points to a polygon and their nearest boundary points."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    n = pts.shape[0]
    dist = np.empty(n, dtype=np.float64)
    nx = np.empty(n, dtype=np.float64)
    ny = np.empty(n, dtype=np.float64)
    if n:
        kernels.points_polygon_nearest(
            rings.vertices, rings.offsets, rings.signs, pts, dist, nx, ny
        )
    return dist, np.column_stack((nx, ny))


def consecutive_runs(indices: Any) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` runs of consecutive integer indices."""
    arr = np.ascontiguousarray(np.asarray(indices, dtype=np.int64).reshape(-1))
    if arr.shape[0] == 0:
        return []
    starts = np.empty(arr.shape[0], dtype=np.int64)
    ends = np.empty(arr.shape[0], dtype=np.int64)
    count = int(kernels.consecutive_runs(arr, starts, ends))
    return [(int(starts[i]), int(ends[i])) for i in range(count)]


def direction_intervals(
    codes: Any,
    lane_ids: Any,
    run_starts: Any,
    run_ends: Any,
) -> list[tuple[int, int, int, tuple[int, ...]]]:
    """Connector intervals as ``(code, start, end, connector_lane_ids)``."""
    c = np.ascontiguousarray(np.asarray(codes, dtype=np.int8).reshape(-1))
    lids = np.ascontiguousarray(np.asarray(lane_ids, dtype=np.int64).reshape(-1))
    rs = np.ascontiguousarray(np.asarray(run_starts, dtype=np.int64).reshape(-1))
    re = np.ascontiguousarray(np.asarray(run_ends, dtype=np.int64).reshape(-1))
    if rs.shape[0] == 0:
        return []
    n = max(1, c.shape[0] + 1)
    out_dir = np.empty(n, dtype=np.int8)
    out_start = np.empty(n, dtype=np.int64)
    out_end = np.empty(n, dtype=np.int64)
    out_conn_start = np.empty(n, dtype=np.int64)
    out_conn_count = np.empty(n, dtype=np.int64)
    out_conn_lanes = np.empty(max(1, c.shape[0]), dtype=np.int64)
    count, _total = kernels.direction_intervals(
        c,
        lids,
        rs,
        re,
        out_dir,
        out_start,
        out_end,
        out_conn_start,
        out_conn_count,
        out_conn_lanes,
    )
    result: list[tuple[int, int, int, tuple[int, ...]]] = []
    for i in range(int(count)):
        start = int(out_conn_start[i])
        n_conn = int(out_conn_count[i])
        connectors = tuple(int(v) for v in out_conn_lanes[start : start + n_conn])
        result.append((int(out_dir[i]), int(out_start[i]), int(out_end[i]), connectors))
    return result


def trailing_below_count(steps: Any, values: Any, threshold: float) -> int:
    """Number of trailing steps whose value is finite and below ``threshold``."""
    st = np.ascontiguousarray(np.asarray(steps, dtype=np.int64).reshape(-1))
    vals = np.ascontiguousarray(np.asarray(values, dtype=np.float64).reshape(-1))
    if st.shape[0] == 0:
        return 0
    return int(kernels.trailing_below_count(st, vals, float(threshold)))


def clip_polyline_near(points_a: Any, points_b: Any, limit: float) -> list[np.ndarray]:
    """Connected pieces of ``points_a`` within ``limit`` of ``points_b``."""
    a = np.ascontiguousarray(np.asarray(points_a, dtype=np.float64).reshape(-1, 2))
    b = np.ascontiguousarray(np.asarray(points_b, dtype=np.float64).reshape(-1, 2))
    if a.shape[0] < 2 or b.shape[0] < 2:
        return []
    if not (
        kernels.all_finite_points(a)
        and kernels.all_finite_points(b)
        and math.isfinite(float(limit))
    ):
        return [a]
    out_points = np.empty((2 * a.shape[0], 2), dtype=np.float64)
    piece_start = np.empty(a.shape[0], dtype=np.int64)
    piece_end = np.empty(a.shape[0], dtype=np.int64)
    _count, pieces = kernels.clip_polyline_near(
        a, b, float(limit), out_points, piece_start, piece_end
    )
    return [
        out_points[int(piece_start[k]) : int(piece_end[k])].copy()
        for k in range(int(pieces))
    ]


def first_moving_heading(
    valid: Any, xy: Any, vel: Any, heading: Any, min_speed: float
) -> float:
    """First finite heading at a step moving at least ``min_speed`` (NaN if none)."""
    v = np.ascontiguousarray(np.asarray(valid, dtype=np.bool_).reshape(-1))
    p = np.ascontiguousarray(np.asarray(xy, dtype=np.float64).reshape(-1, 2))
    u = np.ascontiguousarray(np.asarray(vel, dtype=np.float64).reshape(-1, 2))
    h = np.ascontiguousarray(np.asarray(heading, dtype=np.float64).reshape(-1))
    return float(kernels.first_moving_heading(v, p, u, h, float(min_speed)))


def polyline_intersects_polygon(points: Any, rings: PolygonRings) -> bool:
    """Whether a polyline intersects or lies in a prepared polygon."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    if pts.shape[0] == 0:
        return False
    if not kernels.all_finite_points(pts):
        return True
    return bool(
        kernels.polyline_polygon_intersects(
            pts, rings.vertices, rings.offsets, rings.signs
        )
    )


def approach_heading_from_speeds(
    speeds: Any, heading: Any, steps: Any, min_speed: float
) -> float | None:
    """Heading at the first moving step (or first finite heading), or ``None``."""
    if (
        type(speeds) is np.ndarray
        and speeds.dtype == np.float64
        and speeds.ndim == 1
        and speeds.flags.c_contiguous
    ):
        sp = speeds
    else:
        sp = np.ascontiguousarray(np.asarray(speeds, dtype=np.float64).reshape(-1))
    if (
        type(heading) is np.ndarray
        and heading.dtype == np.float64
        and heading.ndim == 1
        and heading.flags.c_contiguous
    ):
        h = heading
    else:
        h = np.ascontiguousarray(np.asarray(heading, dtype=np.float64).reshape(-1))
    if (
        type(steps) is np.ndarray
        and steps.dtype == np.int64
        and steps.ndim == 1
        and steps.flags.c_contiguous
    ):
        st = steps
    else:
        st = np.ascontiguousarray(np.asarray(steps, dtype=np.int64).reshape(-1))
    if st.shape[0] == 0:
        return None
    value = float(kernels.run_approach_heading(sp, h, st, float(min_speed)))
    return value if math.isfinite(value) else None


def relative_progress_degrees(
    heading: Any, steps: Any, approach_heading: float
) -> np.ndarray:
    """Unwrapped relative heading in degrees over ``steps``."""
    if (
        type(heading) is np.ndarray
        and heading.dtype == np.float64
        and heading.ndim == 1
        and heading.flags.c_contiguous
    ):
        h = heading
    else:
        h = np.ascontiguousarray(np.asarray(heading, dtype=np.float64).reshape(-1))
    if (
        type(steps) is np.ndarray
        and steps.dtype == np.int64
        and steps.ndim == 1
        and steps.flags.c_contiguous
    ):
        st = steps
    else:
        st = np.ascontiguousarray(np.asarray(steps, dtype=np.int64).reshape(-1))
    out = np.empty(st.shape[0], dtype=np.float64)
    if st.shape[0] == 0:
        return out
    kernels.relative_progress_degrees(
        h, st, float(approach_heading), float(np.pi), float(2.0 * np.pi), out
    )
    return out

def prepared_tangents(
    prep: PreparedPolyline, s_values: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit tangents at several arclengths: ``(tx, ty, valid)``."""
    ss = np.ascontiguousarray(np.asarray(s_values, dtype=np.float64).reshape(-1))
    n = ss.shape[0]
    tx = np.zeros(n, dtype=np.float64)
    ty = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=np.bool_)
    if n == 0 or prep.points.shape[0] < 2 or not prep.finite:
        return tx, ty, valid
    if not np.isfinite(ss).all():
        for i in range(n):
            tan = polyline_tangent(prep.points, float(ss[i]))
            if tan is not None:
                tx[i] = tan[0]
                ty[i] = tan[1]
                valid[i] = True
        return tx, ty, valid
    kernels.polyline_tangents_prepared(
        prep.seg, prep.seg_len, prep.cum, prep.total, ss, tx, ty, valid
    )
    return tx, ty, valid


def prepared_extended_locate_many(
    prep: PreparedPolyline, xy: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch ``(s, d, heading, valid)`` with straight extension past either end."""
    if (
        type(xy) is np.ndarray
        and xy.dtype == np.float64
        and xy.ndim == 2
        and xy.shape[1] == 2
        and xy.flags.c_contiguous
    ):
        arr = xy
    else:
        arr = np.ascontiguousarray(np.asarray(xy, dtype=np.float64).reshape(-1, 2))
    n = arr.shape[0]
    if n == 0 or prep.points.shape[0] < 2 or not prep.finite or not prep.locate_valid:
        return (
            np.full(n, np.nan, dtype=np.float64),
            np.full(n, np.nan, dtype=np.float64),
            np.full(n, np.nan, dtype=np.float64),
            np.zeros(n, dtype=np.bool_),
        )
    s_out = np.empty(n, dtype=np.float64)
    d_out = np.empty(n, dtype=np.float64)
    h_out = np.empty(n, dtype=np.float64)
    valid = np.empty(n, dtype=np.bool_)
    if n >= 512:
        kernels.extended_locate_prepared_many_blocks_parallel(
            prep.points,
            prep.seg,
            prep.seg_len,
            prep.cum,
            prep.next_good,
            prep.first_idx,
            prep.last_idx,
            prep.total,
            arr,
            s_out,
            d_out,
            h_out,
            valid,
            128,
        )
    else:
        kernels.extended_locate_prepared_many_blocks(
            prep.points,
            prep.seg,
            prep.seg_len,
            prep.cum,
            prep.next_good,
            prep.first_idx,
            prep.last_idx,
            prep.total,
            arr,
            s_out,
            d_out,
            h_out,
            valid,
        )
    return s_out, d_out, h_out, valid


def prepared_branch_score(
    prep: PreparedPolyline, upto: float, follow: Any
) -> float | None:
    """Mean distance from samples along ``prep`` up to ``upto`` to ``follow``."""
    points = prep.points
    if points.shape[0] < 2 or not prep.finite or prep.total <= 1e-9:
        return None
    fol = np.ascontiguousarray(np.asarray(follow, dtype=np.float64).reshape(-1, 2))
    if fol.shape[0] == 0:
        return None
    score = kernels.branch_distance_score(
        points, prep.cum, prep.total, float(upto), fol
    )
    return None if not np.isfinite(score) else float(score)


def project_polyline_many_within(
    points: Any, queries: Any, lateral_tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Project queries, reporting exact values only within ``lateral_tol``."""
    if (
        type(points) is np.ndarray
        and points.dtype == np.float64
        and points.ndim == 2
        and points.shape[1] == 2
        and points.flags.c_contiguous
    ):
        pts = points
    else:
        pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    if (
        type(queries) is np.ndarray
        and queries.dtype == np.float64
        and queries.ndim == 2
        and queries.shape[1] == 2
        and queries.flags.c_contiguous
    ):
        q = queries
    else:
        q = np.ascontiguousarray(np.asarray(queries, dtype=np.float64).reshape(-1, 2))
    if pts.shape[0] < 2 or not (
        bool(kernels.all_finite_points(pts)) and bool(kernels.all_finite_points(q))
    ):
        s, d, _seg = project_polyline_many(pts, q)
        return s, d
    out_s = np.zeros(q.shape[0], dtype=np.float64)
    out_d = np.full(q.shape[0], np.inf, dtype=np.float64)
    if q.shape[0]:
        if q.shape[0] >= 512:
            kernels.polyline_project_many_within_parallel(
                pts, q, float(lateral_tol), out_s, out_d, 128
            )
        else:
            kernels.polyline_project_many_within(
                pts, q, float(lateral_tol), out_s, out_d
            )
    return out_s, out_d


def polygon_boxes_area(
    rings: PolygonRings,
    centers: Any,
    headings: Any,
    half_l: float,
    half_w: float,
) -> np.ndarray:
    """Overlap area of oriented boxes with a polygon, without distances."""
    c = np.ascontiguousarray(np.asarray(centers, dtype=np.float64).reshape(-1, 2))
    n = c.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    h = np.asarray(headings, dtype=np.float64)
    if h.ndim == 0:
        h = np.full(n, float(h), dtype=np.float64)
    elif h.ndim == 1 and h.shape[0] == n and h.flags.c_contiguous:
        pass
    else:
        h = np.ascontiguousarray(np.broadcast_to(h.reshape(-1), (n,)))
    area = np.empty(n, dtype=np.float64)
    kernels.polygon_boxes_area(
        rings.vertices,
        rings.offsets,
        rings.signs,
        c,
        h,
        float(half_l),
        float(half_w),
        area,
    )
    return area


def polygon_box_area(
    rings: PolygonRings,
    center: Any,
    heading: float,
    half_l: float,
    half_w: float,
) -> float:
    """Overlap area for one oriented body rectangle."""
    c = np.asarray(center, dtype=np.float64).reshape(1, 2)
    h = np.full(1, float(heading), dtype=np.float64)
    return float(polygon_boxes_area(rings, c, h, half_l, half_w)[0])


def polyline_total_length(points: Any) -> float:
    """Arclength accumulated exactly as ``prepare_polyline`` does."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    if pts.shape[0] < 2 or not np.isfinite(pts).all():
        return float(polyline_length(pts))
    return float(kernels.polyline_total_length(pts))


def polygon_boxes_geometry_limited(
    rings: PolygonRings,
    centers: Any,
    headings: Any,
    half_l: float,
    half_w: float,
    cutoffs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Area and distance, skipping boxes whose distance exceeds ``cutoffs``."""
    if (
        type(centers) is np.ndarray
        and centers.dtype == np.float64
        and centers.ndim == 2
        and centers.shape[1] == 2
        and centers.flags.c_contiguous
    ):
        c = centers
    else:
        c = np.ascontiguousarray(np.asarray(centers, dtype=np.float64).reshape(-1, 2))
    n = c.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    h = np.asarray(headings, dtype=np.float64)
    if h.ndim == 0:
        h = np.full(n, float(h), dtype=np.float64)
    elif h.ndim == 1 and h.shape[0] == n and h.flags.c_contiguous:
        pass
    else:
        h = np.ascontiguousarray(np.broadcast_to(h.reshape(-1), (n,)))
    cuts = np.asarray(cutoffs, dtype=np.float64)
    if cuts.ndim == 0:
        cuts = np.full(n, float(cuts), dtype=np.float64)
    elif cuts.ndim == 1 and cuts.shape[0] == n and cuts.flags.c_contiguous:
        pass
    else:
        cuts = np.ascontiguousarray(np.broadcast_to(cuts.reshape(-1), (n,)))
    area = np.empty(n, dtype=np.float64)
    dist = np.empty(n, dtype=np.float64)
    if n >= 32 and rings.vertices.shape[0] >= 64:
        kernels.polygon_boxes_geometry_limited_parallel(
            rings.vertices,
            rings.offsets,
            rings.signs,
            c,
            h,
            float(half_l),
            float(half_w),
            cuts,
            16,
            area,
            dist,
        )
    else:
        kernels.polygon_boxes_geometry_limited(
            rings.vertices,
            rings.offsets,
            rings.signs,
            c,
            h,
            float(half_l),
            float(half_w),
            cuts,
            area,
            dist,
        )
    return area, dist


def leader_geometric_masks(
    xy_c: Any,
    dirs_c: Any,
    dir_ok_c: Any,
    ok_c: Any,
    xy_a: Any,
    dirs_a: Any,
    dir_ok_a: Any,
    speed_a: Any,
    min_ahead: float,
    max_gap: float,
    max_headway: float,
    lateral_m: float,
    tight_m: float,
    same_dir_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Straight-follow and tight-lateral masks for leader screening."""
    xy_c_arr = np.ascontiguousarray(np.asarray(xy_c, dtype=np.float64))
    dirs_c_arr = np.ascontiguousarray(np.asarray(dirs_c, dtype=np.float64))
    dir_ok_c_arr = np.ascontiguousarray(np.asarray(dir_ok_c, dtype=np.bool_))
    ok_c_arr = np.ascontiguousarray(np.asarray(ok_c, dtype=np.bool_))
    xy_a_arr = np.ascontiguousarray(np.asarray(xy_a, dtype=np.float64))
    dirs_a_arr = np.ascontiguousarray(np.asarray(dirs_a, dtype=np.float64))
    dir_ok_a_arr = np.ascontiguousarray(np.asarray(dir_ok_a, dtype=np.bool_))
    speed_a_arr = np.ascontiguousarray(np.asarray(speed_a, dtype=np.float64))
    shape = (xy_c_arr.shape[0], xy_c_arr.shape[1])
    straight = np.zeros(shape, dtype=np.bool_)
    tight = np.zeros(shape, dtype=np.bool_)
    if shape[0] == 0 or shape[1] == 0:
        return straight, tight
    kernels.leader_geometric_masks(
        xy_c_arr,
        dirs_c_arr,
        dir_ok_c_arr,
        ok_c_arr,
        xy_a_arr,
        dirs_a_arr,
        dir_ok_a_arr,
        speed_a_arr,
        float(min_ahead),
        float(max_gap),
        float(max_headway),
        float(lateral_m),
        float(tight_m),
        float(same_dir_rad),
        straight,
        tight,
    )
    return straight, tight


def polyline_distances_multi(
    flat_points: Any, offsets: Any, lane_indices: Any, qx: float, qy: float
) -> np.ndarray:
    """Distance from one point to each selected sub-polyline in a flat array."""
    if (
        type(flat_points) is np.ndarray
        and flat_points.dtype == np.float64
        and flat_points.ndim == 2
        and flat_points.shape[1] == 2
        and flat_points.flags.c_contiguous
    ):
        pts = flat_points
    else:
        pts = np.ascontiguousarray(np.asarray(flat_points, dtype=np.float64).reshape(-1, 2))
    if (
        type(offsets) is np.ndarray
        and offsets.dtype == np.int64
        and offsets.ndim == 1
        and offsets.flags.c_contiguous
    ):
        off = offsets
    else:
        off = np.ascontiguousarray(np.asarray(offsets, dtype=np.int64).reshape(-1))
    if (
        type(lane_indices) is np.ndarray
        and lane_indices.dtype == np.int64
        and lane_indices.ndim == 1
        and lane_indices.flags.c_contiguous
    ):
        idx = lane_indices
    else:
        idx = np.ascontiguousarray(np.asarray(lane_indices, dtype=np.int64).reshape(-1))
    out = np.full(idx.shape[0], np.inf, dtype=np.float64)
    if idx.shape[0] == 0:
        return out
    if pts.shape[0] == 0:
        return out
    if not kernels.all_finite_points(pts) or not (
        math.isfinite(float(qx)) and math.isfinite(float(qy))
    ):
        for j, lane_i in enumerate(idx.tolist()):
            start, end = int(off[lane_i]), int(off[lane_i + 1])
            out[j] = float(polyline_distances(np.array([[qx, qy]]), pts[start:end])[0])
        return out
    kernels.polyline_distances_multi(
        pts, off, idx, float(qx), float(qy), out
    )
    return out


def prepare_lane_index_flat(
    flat_points: Any, offsets: Any
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build flattened prepared-lane tables for all lanes in an index."""
    pts = np.ascontiguousarray(np.asarray(flat_points, dtype=np.float64).reshape(-1, 2))
    off = np.ascontiguousarray(np.asarray(offsets, dtype=np.int64).reshape(-1))
    n_lanes = max(0, off.shape[0] - 1)
    n_pts = pts.shape[0]
    seg = np.zeros((n_pts, 2), dtype=np.float64)
    seg_len = np.zeros(n_pts, dtype=np.float64)
    cum = np.zeros(n_pts, dtype=np.float64)
    next_good = np.zeros(n_pts, dtype=np.int64)
    seg_off = np.zeros(n_lanes + 1, dtype=np.int64)
    first_idx = np.zeros(n_lanes, dtype=np.int64)
    last_idx = np.zeros(n_lanes, dtype=np.int64)
    total = np.zeros(n_lanes, dtype=np.float64)
    valid = np.zeros(n_lanes, dtype=np.bool_)
    if n_lanes > 0 and n_pts > 0:
        kernels.lane_index_prepare_flat(
            pts,
            off,
            seg,
            seg_len,
            cum,
            next_good,
            seg_off,
            first_idx,
            last_idx,
            total,
            valid,
        )
    return (
        seg,
        seg_len,
        cum,
        next_good,
        seg_off,
        first_idx,
        last_idx,
        total,
        valid,
    )


def beside_candidates_many_flat(
    flat: tuple[Any, ...],
    lane_indices: Any,
    bx: float,
    by: float,
    btx: float,
    bty: float,
    side_sign: float,
    same_dir_rad: float,
    min_sep: float,
    max_sep: float,
) -> np.ndarray:
    """Batch beside separation for selected lanes in a flat prepared index."""
    pts, off, seg, seg_len, cum, next_good, seg_off, first_idx, last_idx, total, valid = flat
    idx = np.ascontiguousarray(np.asarray(lane_indices, dtype=np.int64).reshape(-1))
    out = np.full(idx.shape[0], -1.0, dtype=np.float64)
    if idx.shape[0] == 0:
        return out
    kernels.beside_candidates_many_flat(
        pts,
        seg,
        seg_len,
        cum,
        next_good,
        seg_off,
        off,
        first_idx,
        last_idx,
        total,
        valid,
        idx,
        float(bx),
        float(by),
        float(btx),
        float(bty),
        float(side_sign),
        float(same_dir_rad),
        float(min_sep),
        float(max_sep),
        out,
    )
    return out


def boundary_fraction(
    xy: Any,
    heading: Any,
    t_out: int,
    t_in: int,
    rings: PolygonRings,
    half_l: float,
    half_w: float,
    area_eps: float,
    entering: bool,
) -> float:
    """Body-box boundary crossing fraction between two steps."""
    xy_arr = np.ascontiguousarray(np.asarray(xy, dtype=np.float64))
    h_arr = np.ascontiguousarray(np.asarray(heading, dtype=np.float64))
    return float(
        kernels.boundary_fraction_kernel(
            xy_arr,
            h_arr,
            int(t_out),
            int(t_in),
            rings.vertices,
            rings.offsets,
            rings.signs,
            float(half_l),
            float(half_w),
            float(area_eps),
            bool(entering),
        )
    )


def lane_index_candidates(
    minx: Any, maxx: Any, miny: Any, maxy: Any, qx: float, qy: float, pad: float
) -> np.ndarray:
    """Indices of lane bounding boxes within ``pad`` of a query point."""
    x0 = np.ascontiguousarray(np.asarray(minx, dtype=np.float64))
    x1 = np.ascontiguousarray(np.asarray(maxx, dtype=np.float64))
    y0 = np.ascontiguousarray(np.asarray(miny, dtype=np.float64))
    y1 = np.ascontiguousarray(np.asarray(maxy, dtype=np.float64))
    n = x0.shape[0]
    out = np.empty(n, dtype=np.int64)
    if n == 0:
        return out
    count = int(
        kernels.lane_index_candidates(
            x0, x1, y0, y1, float(qx), float(qy), float(pad), out
        )
    )
    return out[:count]


def min_ttc_steps(
    valid_s: Any,
    valid_o: Any,
    xy_s: Any,
    xy_o: Any,
    vel_s: Any,
    vel_o: Any,
    heading_s: Any,
    heading_o: Any,
    lo: int,
    hi: int,
    hl_s: float,
    hw_s: float,
    hl_o: float,
    hw_o: float,
    horizon: float,
) -> float | None:
    """Minimum oriented-box TTC over steps, or ``None`` when no overlap."""
    result = float(
        kernels.min_ttc_kernel(
            np.ascontiguousarray(np.asarray(valid_s, dtype=np.bool_)),
            np.ascontiguousarray(np.asarray(valid_o, dtype=np.bool_)),
            np.ascontiguousarray(np.asarray(xy_s, dtype=np.float64)),
            np.ascontiguousarray(np.asarray(xy_o, dtype=np.float64)),
            np.ascontiguousarray(np.asarray(vel_s, dtype=np.float64)),
            np.ascontiguousarray(np.asarray(vel_o, dtype=np.float64)),
            np.ascontiguousarray(np.asarray(heading_s, dtype=np.float64)),
            np.ascontiguousarray(np.asarray(heading_o, dtype=np.float64)),
            int(lo),
            int(hi),
            float(hl_s),
            float(hw_s),
            float(hl_o),
            float(hw_o),
            float(horizon),
        )
    )
    return None if not np.isfinite(result) else result


def free_motion_profile(
    s_grid: Any,
    kappa: Any,
    pts: Any,
    cum: Any,
    pos: Any,
    pos_valid: bool,
    v0: float,
    target: float,
    a_lat: float,
    a_dec: float,
    a_acc: float,
    dx: float,
    horizon_s: float,
    dt: float,
    curve_tol: float,
    n_out: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Free-motion sampled profile (s, v, curve-limited) along a route."""
    s_out = np.empty(n_out, dtype=np.float64)
    v_out = np.empty(n_out, dtype=np.float64)
    curve_out = np.empty(n_out, dtype=np.bool_)

    def _c1(a: Any) -> np.ndarray:
        if type(a) is np.ndarray and a.dtype == np.float64 and a.flags.c_contiguous:
            return a.reshape(-1)
        return np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1))

    p_arr = pos if pos is not None else np.zeros(2)
    if (
        type(p_arr) is np.ndarray
        and p_arr.dtype == np.float64
        and p_arr.ndim == 1
        and p_arr.flags.c_contiguous
    ):
        pos_arr = p_arr.reshape(2)
    else:
        pos_arr = np.ascontiguousarray(np.asarray(p_arr, dtype=np.float64).reshape(2))
    kernels.free_motion_profile_kernel(
        _c1(s_grid),
        _c1(kappa),
        np.ascontiguousarray(np.asarray(pts, dtype=np.float64).reshape(-1, 2)),
        _c1(cum),
        pos_arr,
        bool(pos_valid),
        float(v0),
        float(target),
        float(a_lat),
        float(a_dec),
        float(a_acc),
        float(dx),
        float(horizon_s),
        float(dt),
        float(curve_tol),
        s_out,
        v_out,
        curve_out,
    )
    return s_out, v_out, curve_out


def leader_directions(
    vel: Any, heading: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Unit travel directions and validity for leader screening."""
    v = np.ascontiguousarray(np.asarray(vel, dtype=np.float64))
    h = np.ascontiguousarray(np.asarray(heading, dtype=np.float64))
    dirs = np.zeros((v.shape[0], v.shape[1], 2), dtype=np.float64)
    dir_ok = np.zeros((v.shape[0], v.shape[1]), dtype=np.bool_)
    if v.shape[0] > 0 and v.shape[1] > 0:
        kernels.leader_directions_kernel(v, h, dirs, dir_ok)
    return dirs, dir_ok


def beside_pick_candidate(
    seps: Any,
    cand_indices: Any,
    lane_ids: Any,
    base_ids: Any,
    listed_ids: Any,
    tie_tol: float,
) -> int:
    """Choose a beside candidate lane from kernel-computed separations."""
    sep_arr = np.ascontiguousarray(np.asarray(seps, dtype=np.float64).reshape(-1))
    cand_arr = np.ascontiguousarray(np.asarray(cand_indices, dtype=np.int64).reshape(-1))
    ids_arr = np.ascontiguousarray(np.asarray(lane_ids, dtype=np.int64).reshape(-1))
    base_arr = np.ascontiguousarray(np.asarray(base_ids, dtype=np.int64).reshape(-1))
    listed_arr = np.ascontiguousarray(np.asarray(listed_ids, dtype=np.int64).reshape(-1))
    return int(
        kernels.beside_pick_candidate(
            sep_arr,
            cand_arr,
            ids_arr,
            base_arr,
            listed_arr,
            float(tie_tol),
        )
    )


def beside_lane_at_point(
    base_prep: PreparedPolyline,
    s_base: float,
    lane_index: Any,
    base_ids: Any,
    listed_ids: Any,
    side_sign: float,
    same_dir_rad: float,
    min_sep: float,
    max_sep: float,
    tie_tol: float,
) -> int:
    """Chosen beside lane id at ``s_base`` in one compiled call, or -1."""
    _ensure_sample_tables(base_prep)
    if base_prep.sample_seg.shape[0] < 1:
        return -1
    pts, offsets, seg, seg_len, cum, next_good, seg_off, first_idx, last_idx, total, valid = (
        lane_index.flat_prepared()
    )
    base_arr = base_ids if isinstance(base_ids, np.ndarray) else np.asarray(base_ids, dtype=np.int64)
    listed_arr = listed_ids if isinstance(listed_ids, np.ndarray) else np.asarray(listed_ids, dtype=np.int64)
    return int(
        kernels.beside_find_at_point(
            base_prep.sample_pts,
            base_prep.sample_seg,
            base_prep.sample_len,
            base_prep.sample_cum,
            float(s_base),
            lane_index.minx,
            lane_index.maxx,
            lane_index.miny,
            lane_index.maxy,
            pts,
            offsets,
            seg,
            seg_len,
            cum,
            next_good,
            seg_off,
            first_idx,
            last_idx,
            total,
            valid,
            lane_index.ids_arr,
            base_arr,
            listed_arr,
            float(side_sign),
            float(same_dir_rad),
            float(min_sep),
            float(max_sep),
            float(tie_tol),
            float(max_sep) + 0.5,
            lane_index.beside_cand,
            lane_index.beside_sep,
        )
    )


def prepared_point_tangent(
    prep: PreparedPolyline, s: float
) -> tuple[float, float, float, float] | None:
    """Prepared pose values at ``s`` or ``None`` when unavailable."""
    if prep.points.shape[0] < 2:
        return None
    px, py, tx, ty, valid = prepared_sample_values(prep, float(s))
    if not valid:
        return None
    if not (
        np.isfinite(px)
        and np.isfinite(py)
        and np.isfinite(tx)
        and np.isfinite(ty)
    ):
        return None
    return px, py, tx, ty


def route_region_span(
    route_pts: Any,
    s0: float,
    s1: float,
    rings: PolygonRings,
    half_l: float,
    half_w: float,
    route_sample_m: float,
    area_eps: float,
) -> tuple[float | None, float | None, float]:
    """First/last sampled route overlap arclengths and route length."""
    pts = np.ascontiguousarray(np.asarray(route_pts, dtype=np.float64).reshape(-1, 2))
    total = polyline_length(pts)
    lo = max(0.0, min(float(s0), float(s1)))
    hi = min(total, max(float(s0), float(s1)))
    if hi - lo <= 1e-09:
        return None, None, total
    n = max(2, int(np.ceil((hi - lo) / float(route_sample_m))) + 1)
    ss = np.ascontiguousarray(np.linspace(lo, hi, n), dtype=np.float64)
    out_span = np.array([np.nan, np.nan], dtype=np.float64)
    kernels.route_region_span_kernel(
        pts,
        ss,
        rings.vertices,
        rings.offsets,
        rings.signs,
        float(half_l),
        float(half_w),
        float(area_eps),
        out_span,
    )
    if not np.isfinite(out_span[0]):
        return None, None, total
    return float(out_span[0]), float(out_span[1]), total


def condition_mask_series(
    valid: Any,
    inside: Any,
    dist: Any,
    fitted_speed: Any,
    xy: Any,
    vel: Any,
    has_end: bool,
    end: float,
    has_start_obs: bool,
    start_obs: float,
    cx: float,
    cy: float,
    subject_near_m: float,
    max_eta: float,
    eta_min_speed: float,
    dt: float,
    is_subject: bool,
) -> np.ndarray:
    """Per-step region condition mask computed by a compiled kernel."""
    out = np.zeros(91, dtype=np.bool_)
    kernels.condition_mask_kernel(
        np.ascontiguousarray(np.asarray(valid, dtype=np.bool_)),
        np.ascontiguousarray(np.asarray(inside, dtype=np.bool_)),
        np.ascontiguousarray(np.asarray(dist, dtype=np.float64)),
        np.ascontiguousarray(np.asarray(fitted_speed, dtype=np.float64)),
        np.ascontiguousarray(np.asarray(xy, dtype=np.float64)),
        np.ascontiguousarray(np.asarray(vel, dtype=np.float64)),
        bool(has_end),
        float(end),
        bool(has_start_obs),
        float(start_obs),
        float(cx),
        float(cy),
        float(subject_near_m),
        float(max_eta),
        float(eta_min_speed),
        float(dt),
        bool(is_subject),
        out,
    )
    return out


def queue_blocked_ahead(
    valid: Any,
    xy: Any,
    heading: Any,
    types: Any,
    subject: int,
    step: int,
    stop_line: Any,
    fwd: Any,
    d_subject: float,
    lateral_max: float,
    past_line: float,
    gap: float,
    heading_cos: float,
    vehicle_type: int,
) -> bool:
    """Whether another vehicle sits ahead in the same queue at ``step``."""
    stop = np.asarray(stop_line, dtype=np.float64).reshape(2)
    direction = np.asarray(fwd, dtype=np.float64).reshape(2)
    return bool(
        kernels.queue_blocked_ahead(
            np.asarray(valid, dtype=np.bool_),
            np.asarray(xy),
            np.asarray(heading),
            np.asarray(types),
            int(subject),
            int(step),
            float(stop[0]),
            float(stop[1]),
            float(direction[0]),
            float(direction[1]),
            float(d_subject),
            float(lateral_max),
            float(past_line),
            float(gap),
            float(heading_cos),
            int(vehicle_type),
        )
    )
