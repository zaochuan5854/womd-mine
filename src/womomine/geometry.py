"""Small geometric helpers shared by every layer.

Only stateless geometry belongs here: nothing in this module knows about
scenarios, lanes, opponents or events.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon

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
    default = DEFAULT_SIZES[int(agents.types[agent])]
    length, width = (float(v) for v in agents.size[agent])
    return (
        length if np.isfinite(length) and length > 0 else default[0],
        width if np.isfinite(width) and width > 0 else default[1],
    )


def box_polygon(xy: Any, heading: float, length: float, width: float) -> Polygon:
    """Oriented body rectangle at one pose."""
    centre = np.asarray(xy, dtype=np.float64)
    return Polygon(kinematics.oriented_box_vertices(centre, float(heading), length, width))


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
