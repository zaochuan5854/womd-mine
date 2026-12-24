"""Small geometric helpers shared by every layer.

Only stateless geometry belongs here: nothing in this module knows about
scenarios, lanes, opponents or events.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from womomine import kinematics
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


def polyline_project(points: Any, target: Any) -> tuple[float, float]:
    """Return ``(arclength, distance)`` of the closest point on a polyline."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    goal = np.asarray(target, dtype=np.float64).reshape(2)
    if pts.shape[0] == 1:
        return 0.0, float(np.linalg.norm(pts[0] - goal))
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


def polyline_arclengths(points: Any, targets: Any) -> tuple[np.ndarray, np.ndarray]:
    """Closest arclength and distance for each target point, vectorized."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    goals = np.asarray(targets, dtype=np.float64).reshape(-1, 2)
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


def polyline_distances(points: Any, polyline: Any) -> np.ndarray:
    """Distance from each point in ``points`` to a polyline, vectorized."""
    targets = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    pts = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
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


def polyline_sample_positions(points: Any, s_values: Any) -> np.ndarray:
    """Positions at several arclengths on a polyline (within its range)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    ss = np.asarray(s_values, dtype=np.float64).reshape(-1)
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


def agent_size(agents: Agents, agent: int) -> tuple[float, float]:
    """Recorded (length, width), falling back to a per-type default."""
    default = DEFAULT_SIZES.get(int(agents.types[agent]), (4.5, 1.9))
    length, width = (float(v) for v in agents.size[agent])
    return (
        length if np.isfinite(length) and length > 0 else default[0],
        width if np.isfinite(width) and width > 0 else default[1],
    )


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
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    extended = extend_path_ends(pts, half_l)
    if extended is None:
        return None
    line = LineString(extended)
    if line.is_empty:
        return None
    geom = line.buffer(
        half_w,
        cap_style="flat",
        join_style="round",
        quad_segs=quad_segs,
    )
    return largest_polygon(geom)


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
    parts = [p for p in shapely.get_parts(geom) if isinstance(p, Polygon) and p.area > 0]
    return max(parts, key=lambda p: p.area) if parts else None


def route_points(route: Any) -> np.ndarray | None:
    """Clean (P,2) polyline from an array or an object with ``points``.

    Consecutive duplicates are removed. ``None`` when fewer than two distinct
    finite points remain, because such a route has no direction.
    """
    if route is None:
        return None
    points = np.asarray(getattr(route, "points", route), dtype=np.float64).reshape(-1, 2)
    if points.shape[0] < 2 or not np.all(np.isfinite(points)):
        return None
    keep = np.ones(points.shape[0], dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9
    points = points[keep]
    return points if points.shape[0] >= 2 else None
