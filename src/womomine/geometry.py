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
from shapely.geometry import LineString, Polygon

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
    return np.pi - np.mod(np.pi - angle, 2.0 * np.pi)


def true_runs(mask: Any) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` index pairs of consecutive true values."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool).reshape(-1), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True)]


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
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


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
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 2))
    goals = np.ascontiguousarray(np.asarray(targets, dtype=np.float64).reshape(-1, 2))
    if not (np.isfinite(pts).all() and np.isfinite(goals).all()):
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
    if not (np.isfinite(targets).all() and np.isfinite(pts).all()):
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
    if not (np.isfinite(pts).all() and np.isfinite(q).all()):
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
        if coords.shape[0] < 3 or not np.isfinite(coords).all():
            return None
        poly = Polygon(coords)
    if poly.is_empty or not poly.is_valid or poly.geom_type != "Polygon":
        return None
    rings: list[np.ndarray] = []
    signs: list[float] = []
    for ring, sign in ((poly.exterior, 1.0), *((r, -1.0) for r in poly.interiors)):
        coords = np.asarray(ring.coords, dtype=np.float64).reshape(-1, 2)
        if coords.shape[0] > 1 and np.allclose(coords[0], coords[-1], rtol=0.0, atol=0.0):
            coords = coords[:-1]
        if not np.isfinite(coords).all():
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
    if points.shape[0] < 2:
        return None
    seg = np.diff(points, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    keep = lens > 1e-9
    if not np.any(keep):
        return None
    first_k = int(np.flatnonzero(keep)[0])
    last_k = int(np.flatnonzero(keep)[-1])
    u0 = seg[first_k] / lens[first_k]
    u1 = seg[last_k] / lens[last_k]
    out = points.copy()
    out[0] = points[0] - u0 * half_l
    out[-1] = points[-1] + u1 * half_l
    return out


# Weak identity cache for swept paths: entries are dropped as soon as the
# caller's points array is released, so nothing survives a finished scene.
_SWEPT_CACHE: dict[
    tuple[int, tuple[int, ...], float, float, int],
    tuple[weakref.ReferenceType[Any], bytes, Polygon],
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
        payload = pts.tobytes()
        hit = _SWEPT_CACHE.get(key)
        if hit is not None and hit[0]() is pts and hit[1] == payload:
            return hit[2]
    extended = extend_path_ends(pts, float(half_l))
    if extended is None:
        return None
    line = LineString(extended)
    if line.is_empty:
        return None
    geom = line.buffer(
        float(half_w),
        cap_style="flat",
        join_style="round",
        quad_segs=int(quad_segs),
    )
    result = largest_polygon(geom)
    if cacheable and result is not None:
        if len(_SWEPT_CACHE) >= _SWEPT_CACHE_LIMIT:
            _SWEPT_CACHE.clear()
        try:
            ref = weakref.ref(pts, lambda r, k=key: _swept_cache_cleanup(r, k))
        except TypeError:  # pragma: no cover - defensive
            return result
        _SWEPT_CACHE[key] = (ref, payload, result)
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
    raw = getattr(route, "points", route)
    if (
        isinstance(raw, np.ndarray)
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
    if arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
        result = None
    else:
        diffs = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        keep = np.ones(arr.shape[0], dtype=bool)
        keep[1:] = diffs > 1e-9
        cleaned = arr if np.all(keep) else arr[keep]
        result = cleaned if cleaned.shape[0] >= 2 else None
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
