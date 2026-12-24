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
