"""Fact-only visualization and textual description of a single traffic case.

This module serves two purposes:

* :func:`render_case` draws a self-contained PNG with six subject-centred
  bird's-eye panels, map geometry, signals, trajectories, and speed/distance
  graphs.  It never draws a detector's event name or outcome.
* :func:`describe_case` produces a Japanese, measurement-only description that
  can be read by a model that cannot view images.
* :func:`review_sheet` writes multiple cases plus an offline HTML index.

Figure text is intentionally ASCII-only so PNGs do not depend on Japanese fonts
being installed.  Matplotlib is used through the Agg canvas without pyplot, so
calls are independent across worker processes.

All thresholds are grouped in :class:`VizStyle` and :class:`DescribeConfig`
and carry their units and rationale.
"""

from __future__ import annotations

import html
import math
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patheffects import withStroke
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from womomine import kinematics
from womomine.types import AgentType, MapData, Scenario

N_STEPS = 91
DT = 0.1

_MUTED_RC = {
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "svg.hashsalt": "womomine",
}


@dataclass(frozen=True)
class VizStyle:
    """Rendering options and thresholds.

    Units: meters, seconds, steps at 10 Hz, pixels via ``dpi``.
    The defaults target a 40 m half-width view (an intersection plus its
    approaches) and a 1700x1250 px page that stays readable when embedded in a
    side-by-side review sheet.
    """

    half_range_m: float = 40.0  # visible half width/height for frame="subject"
    n_panels: int = 6  # default equally spaced time panels
    past_s: float = 2.0  # solid past trajectory duration
    dpi: int = 100
    figsize: tuple[float, float] = (16.0, 13.0)
    # Fixed frame ("fixed") bounds: fit the subject path and close opponent
    # positions, with half extent clamped to 20..50 m.  If the path does not fit
    # within the maximum, panels pan with the subject while keeping the initial
    # heading fixed (translation only, no rotation).
    fixed_min_half_range_m: float = 20.0
    fixed_max_half_range_m: float = 50.0
    fixed_margin_m: float = 3.0
    fixed_opponent_close_m: float = 25.0  # opponent positions counted as close time
    # Automatic opponent selection when ``opponents`` is empty.  Moving agents
    # whose future trajectories intersect the subject path with a small time
    # difference are ranked first; parallel-only and stopped agents are demoted.
    auto_opponent_max: int = 2  # keep figures/graphs readable
    auto_opponent_range_m: float = 20.0
    auto_stopped_speed_mps: float = 0.5  # below this = stopped for ranking
    auto_no_cross_penalty_s: float = 100.0
    auto_stopped_penalty_s: float = 50.0
    auto_path_tol_m: float = 0.75
    # Direction arrows along lane centerlines.
    arrow_spacing_m: float = 20.0
    arrow_length_m: float = 2.6
    # Scale bar drawn in the lower-left corner of each panel.
    scale_bar_m: float = 10.0
    # Display minimum sizes so pedestrians/cyclists remain visible at 40 m.
    # These affect drawing only, never measurements in ``describe_case``.
    min_ped_draw_m: float = 1.0
    min_cyclist_length_m: float = 1.8
    min_cyclist_width_m: float = 0.8


@dataclass(frozen=True)
class DescribeConfig:
    """Text-description options and thresholds."""

    sample_steps: int = 5  # 0.5 s at 10 Hz
    auto_opponent_max: int = 2  # same default as VizStyle for consistent numbering
    auto_opponent_range_m: float = 20.0
    stop_sign_near_m: float = 8.0  # route passes within this distance of a sign
    path_point_tol_m: float = 0.75  # arrival-time projection tolerance
    max_intersection_points: int = 3
    # Signal section: nearby stop points and simple-lane matching.
    signal_near_m: float = 50.0  # stop point distance to subject trajectory
    max_other_stop_points: int = 6
    signal_heading_weight_m_per_rad: float = 4.0  # heading error as metres
    signal_direction_tol_deg: float = 45.0  # four-way approach classification
    # Stop-fact section.
    stop_speed_mps: float = 0.5  # below this speed = stopped interval
    stop_max_intervals: int = 4
    lead_range_m: float = 15.0  # forward distance for "car just ahead"
    lead_lateral_m: float = 2.0  # lateral band for "car just ahead"
    max_chars: int = 4500  # hard upper bound for describe_case output


@dataclass(frozen=True)
class SignalGlyph:
    kind: str  # "circle", "arrow", "flashing", "unknown", "none"
    marker: str
    facecolor: str
    edgecolor: str
    label: str


_SIGNAL_GLYPHS: dict[int, SignalGlyph] = {
    -1: SignalGlyph("none", "s", "none", "#9e9e9e", "signal: no record"),
    0: SignalGlyph("unknown", "x", "none", "#212121", "signal: unknown"),
    1: SignalGlyph("arrow", ">", "#d32f2f", "#7f0000", "signal: arrow stop"),
    2: SignalGlyph("arrow", ">", "#f9a825", "#8d6e00", "signal: arrow caution"),
    3: SignalGlyph("arrow", ">", "#2e7d32", "#1b5e20", "signal: arrow go"),
    4: SignalGlyph("circle", "o", "#d32f2f", "#7f0000", "signal: round stop"),
    5: SignalGlyph("circle", "o", "#f9a825", "#8d6e00", "signal: round caution"),
    6: SignalGlyph("circle", "o", "#2e7d32", "#1b5e20", "signal: round go"),
    7: SignalGlyph("flashing", "D", "none", "#d32f2f", "signal: flashing stop"),
    8: SignalGlyph("flashing", "D", "none", "#f9a825", "signal: flashing caution"),
}

_SIGNAL_JA: dict[int, str] = {
    -1: "記録なし",
    0: "不明",
    1: "赤の矢印",
    2: "黄の矢印",
    3: "青の矢印",
    4: "赤の丸",
    5: "黄の丸",
    6: "青の丸",
    7: "赤の点滅",
    8: "黄の点滅",
}

_AGENT_TYPE_JA: dict[int, str] = {
    int(AgentType.UNSET): "未設定",
    int(AgentType.VEHICLE): "車両",
    int(AgentType.PEDESTRIAN): "歩行者",
    int(AgentType.CYCLIST): "自転車",
    int(AgentType.OTHER): "その他",
}

SUBJECT_COLOR = "#e6007e"
OPPONENT_COLORS = (
    "#1565c0",
    "#2e7d32",
    "#ef6c00",
    "#6a1b9a",
    "#00838f",
    "#5d4037",
    "#bcbd22",
    "#3949ab",
)
OTHER_COLOR = "#9e9e9e"
LANE_COLOR = "#90a4ae"
ROAD_EDGE_COLOR = "#546e7a"
ROAD_LINE_COLOR = "#78909c"
ROAD_LINE_YELLOW = "#c9a227"


def signal_glyph(state: int | np.integer) -> SignalGlyph:
    """Return the shape/colour mapping for a WOMD signal state value.

    Accepts -1 (no record at this step) and 0..8 (SignalState values).
    """
    value = int(state)
    glyph = _SIGNAL_GLYPHS.get(value)
    if glyph is None:
        return SignalGlyph("unknown", "x", "none", "#212121", f"signal: unknown ({value})")
    return glyph


# ---------------------------------------------------------------------------
# Coordinate transforms


def world_to_panel_frame(
    points: np.ndarray,
    center: Sequence[float],
    heading: float,
) -> np.ndarray:
    """Transform world/local points to a subject-centred panel frame.

    The subject is at the origin, its heading points along +v (screen up, +y
    in matplotlib), and the subject's left side points toward -u (screen left,
    -x).  This is a pure rotation (det = +1) followed by translation.

    Args:
        points: Array with shape ``(..., 2)`` in scenario coordinates.
        center: Subject ``(x, y)`` at the panel time.
        heading: Subject heading in radians (CCW from +x).
    """
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape[-1:] != (2,):
        raise ValueError(f"points must have shape (..., 2), got {arr.shape}")
    d = arr - np.asarray(center, dtype=np.float64)
    c = math.cos(float(heading))
    s = math.sin(float(heading))
    u = d[..., 0] * s - d[..., 1] * c
    v = d[..., 0] * c + d[..., 1] * s
    return np.stack([u, v], axis=-1)


def panel_to_world_frame(
    points: np.ndarray,
    center: Sequence[float],
    heading: float,
) -> np.ndarray:
    """Inverse of :func:`world_to_panel_frame`."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape[-1:] != (2,):
        raise ValueError(f"points must have shape (..., 2), got {arr.shape}")
    c = math.cos(float(heading))
    s = math.sin(float(heading))
    u = arr[..., 0]
    v = arr[..., 1]
    # forward = (c, s), left = (-s, c); panel u = -left, v = forward.
    x = v * c + u * s
    y = v * s - u * c
    return np.stack([x, y], axis=-1) + np.asarray(center, dtype=np.float64)


def world_to_describe_frame(
    points: np.ndarray,
    origin: Sequence[float],
    heading: float,
) -> np.ndarray:
    """Transform to the description frame: x = initial forward, y = left.

    This is a rotation by ``-heading`` plus translation to ``origin``.
    """
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape[-1:] != (2,):
        raise ValueError(f"points must have shape (..., 2), got {arr.shape}")
    d = arr - np.asarray(origin, dtype=np.float64)
    c = math.cos(float(heading))
    s = math.sin(float(heading))
    forward = d[..., 0] * c + d[..., 1] * s
    left = -d[..., 0] * s + d[..., 1] * c
    return np.stack([forward, left], axis=-1)


def _wrap_rad(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _wrap_deg(angle: float) -> float:
    return float((angle + 180.0) % 360.0 - 180.0)


# ---------------------------------------------------------------------------
# Small geometry / scenario helpers


def _normalize_t_range(t_range: Sequence[int] | None) -> tuple[int, int]:
    if t_range is None:
        return 0, N_STEPS - 1
    if len(t_range) != 2:
        raise ValueError("t_range must be (start_step, end_step)")
    t0, t1 = int(t_range[0]), int(t_range[1])
    if t0 > t1:
        raise ValueError(f"t_range start {t0} is after end {t1}")
    if not (0 <= t0 <= t1 < N_STEPS):
        raise ValueError(f"t_range must be within 0..{N_STEPS - 1}, got {t0}..{t1}")
    return t0, t1


def _validate_agent_index(scenario: Scenario, idx: int, what: str) -> int:
    n = len(scenario.agents.ids)
    value = int(idx)
    if not (0 <= value < n):
        raise ValueError(f"{what} agent index {value} out of range 0..{n - 1}")
    return value


def _agent_valid(scenario: Scenario, idx: int, step: int) -> bool:
    agents = scenario.agents
    if not bool(agents.valid[idx, step]):
        return False
    return bool(np.isfinite(agents.xy[idx, step]).all() and np.isfinite(agents.heading[idx, step]))


def _min_center_distance(
    scenario: Scenario, a: int, b: int, t0: int, t1: int
) -> float:
    agents = scenario.agents
    valid = agents.valid[a, t0 : t1 + 1] & agents.valid[b, t0 : t1 + 1]
    if not np.any(valid):
        return math.inf
    xy_a = np.asarray(agents.xy[a, t0 : t1 + 1][valid], dtype=np.float64)
    xy_b = np.asarray(agents.xy[b, t0 : t1 + 1][valid], dtype=np.float64)
    if not (np.isfinite(xy_a).all() and np.isfinite(xy_b).all()):
        return math.inf
    return float(np.min(np.linalg.norm(xy_a - xy_b, axis=1)))


def _valid_xy_mask(agents: Any, idx: int, t0: int, t1: int) -> np.ndarray:
    steps = np.arange(N_STEPS)
    mask = (
        np.asarray(agents.valid[idx], dtype=bool)
        & np.isfinite(agents.xy[idx]).all(axis=-1)
        & (steps >= t0)
        & (steps <= t1)
    )
    return mask


def _trajectory_time_gap(
    scenario: Scenario,
    subject: int,
    opponent: int,
    start_step: int,
    end_step: int,
    tol_m: float,
) -> float | None:
    """Smallest absolute arrival-time difference at observed path intersections.

    Only steps in ``start_step..end_step`` are used (the future part of the
    period when available).  Returns ``None`` when the two trajectories do not
    intersect or when arrival times cannot be interpolated.
    """
    agents = scenario.agents
    subj_pts = np.asarray(agents.xy[subject], dtype=np.float64)
    opp_pts = np.asarray(agents.xy[opponent], dtype=np.float64)
    subj_mask = _valid_xy_mask(agents, subject, start_step, end_step)
    opp_mask = _valid_xy_mask(agents, opponent, start_step, end_step)
    if np.count_nonzero(subj_mask) < 2 or np.count_nonzero(opp_mask) < 2:
        return None
    subj_runs = _run_linestrings(subj_pts, subj_mask)
    opp_runs = _run_linestrings(opp_pts, opp_mask)
    best: float | None = None
    for s_line, _, _ in subj_runs:
        for o_line, _, _ in opp_runs:
            if not s_line.intersects(o_line):
                continue
            geom = s_line.intersection(o_line)
            for px, py in _geometry_points(geom):
                point = np.array([px, py], dtype=np.float64)
                t_s = _arrival_time_at_point(subj_pts, subj_mask, point, tol_m)
                t_o = _arrival_time_at_point(opp_pts, opp_mask, point, tol_m)
                if t_s is None or t_o is None:
                    continue
                gap = abs(float(t_s) - float(t_o))
                if best is None or gap < best:
                    best = gap
    return best


def resolve_opponents(
    scenario: Scenario,
    subject: int,
    opponents: Sequence[int] = (),
    *,
    t_range: Sequence[int] | None = None,
    max_auto: int = 2,
    auto_range_m: float = 20.0,
    auto_stopped_speed_mps: float = 0.5,
    auto_no_cross_penalty_s: float = 100.0,
    auto_stopped_penalty_s: float = 50.0,
    auto_path_tol_m: float = 0.75,
) -> list[int]:
    """Return explicit opponents, or neutral nearby opponents when empty.

    Explicit indices are validated, de-duplicated, and keep their order (which
    is their numbering in figures/descriptions).  When ``opponents`` is empty,
    agents within ``auto_range_m`` are ranked by neutral geometry only:

    * moving agents whose future trajectories cross the subject's future
      trajectory with a small arrival-time gap come first;
    * agents with no path intersection (parallel/adjacent only), then stopped
      agents, are demoted by fixed penalties;
    * minimum center distance and agent ID break ties.

    No detector output or event label is used.
    """
    subject = _validate_agent_index(scenario, subject, "subject")
    t0, t1 = _normalize_t_range(t_range)
    explicit = [int(v) for v in opponents]
    if explicit:
        result: list[int] = []
        seen: set[int] = set()
        for value in explicit:
            idx = _validate_agent_index(scenario, value, "opponent")
            if idx == subject:
                raise ValueError("subject cannot also be listed as an opponent")
            if idx not in seen:
                seen.add(idx)
                result.append(idx)
        return result

    n = len(scenario.agents.ids)
    agents = scenario.agents
    current = int(scenario.current_time_index)
    future0 = min(max(t0, current), t1)
    # Use the future part when the subject is observed there; otherwise fall
    # back to the requested period as a whole.
    if np.count_nonzero(_valid_xy_mask(agents, subject, future0, t1)) < 2:
        future0 = t0
    ranked: list[tuple[float, float, int, int]] = []
    for idx in range(n):
        if idx == subject:
            continue
        if not np.any(agents.valid[idx, t0 : t1 + 1]):
            continue
        dist = _min_center_distance(scenario, subject, idx, t0, t1)
        if dist > auto_range_m:
            continue
        valid = np.asarray(agents.valid[idx, t0 : t1 + 1], dtype=bool)
        speeds = _speed_series(agents, idx)[t0 : t1 + 1]
        finite_speeds = speeds[valid & np.isfinite(speeds)]
        max_speed = float(np.max(finite_speeds)) if finite_speeds.size else 0.0
        stopped = max_speed < auto_stopped_speed_mps
        gap = _trajectory_time_gap(
            scenario, subject, idx, future0, t1, auto_path_tol_m
        )
        if gap is None:
            score = auto_no_cross_penalty_s
        else:
            score = min(float(gap), auto_no_cross_penalty_s - 10.0)
        if stopped:
            score += auto_stopped_penalty_s
        ranked.append((score, dist, int(agents.ids[idx]), idx))
    ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return [idx for _, _, _, idx in ranked[: max(0, int(max_auto))]]


def _body_geometry(scenario_or_agents: Any, idx: int, step: int) -> BaseGeometry | None:
    agents = scenario_or_agents.agents if isinstance(scenario_or_agents, Scenario) else scenario_or_agents
    if not bool(agents.valid[idx, step]):
        return None
    xy = np.asarray(agents.xy[idx, step], dtype=np.float64)
    heading = float(agents.heading[idx, step])
    if not (np.isfinite(xy).all() and np.isfinite(heading)):
        return None
    length = float(agents.size[idx, 0])
    width = float(agents.size[idx, 1])
    if length <= 0.0 or width <= 0.0:
        return Point(float(xy[0]), float(xy[1]))
    verts = kinematics.oriented_box_vertices(xy, heading, length, width)
    return Polygon(verts)


def body_distance_at(
    scenario_or_agents: Any, agent_a: int, agent_b: int, step: int
) -> float:
    """Minimum body-to-body distance (m) between two agent rectangles at a step."""
    geom_a = _body_geometry(scenario_or_agents, agent_a, step)
    geom_b = _body_geometry(scenario_or_agents, agent_b, step)
    if geom_a is None or geom_b is None:
        return math.nan
    return float(geom_a.distance(geom_b))


def body_distance_series(
    scenario_or_agents: Any, agent_a: int, agent_b: int, t0: int = 0, t1: int = N_STEPS - 1
) -> np.ndarray:
    """Body-to-body distance at every step in ``t0..t1`` (NaN where invalid)."""
    out = np.full(N_STEPS, np.nan, dtype=np.float64)
    for step in range(max(0, t0), min(N_STEPS - 1, t1) + 1):
        out[step] = body_distance_at(scenario_or_agents, agent_a, agent_b, step)
    return out


def _valid_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive (start, end) runs of True in a 1-D bool array."""
    arr = np.asarray(mask, dtype=bool)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, value in enumerate(arr):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(arr) - 1))
    return runs


class _LaneIndex:
    """Simple nearest-lane lookup for visualisation/description (no T2 dependency)."""

    def __init__(self, map_data: MapData) -> None:
        p0_list: list[np.ndarray] = []
        seg_list: list[np.ndarray] = []
        lane_list: list[np.ndarray] = []
        head_list: list[np.ndarray] = []
        for lane_id in sorted(map_data.lanes):
            lane = map_data.lanes[lane_id]
            pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
            if len(pts) < 2:
                continue
            p0 = pts[:-1]
            seg = pts[1:] - p0
            l2 = np.sum(seg * seg, axis=1)
            good = l2 > 1e-12
            if not np.any(good):
                continue
            p0 = p0[good]
            seg = seg[good]
            p0_list.append(p0)
            seg_list.append(seg)
            lane_list.append(np.full(len(p0), int(lane_id), dtype=np.int64))
            head_list.append(np.arctan2(seg[:, 1], seg[:, 0]))
        if p0_list:
            self._p0 = np.concatenate(p0_list, axis=0)
            self._seg = np.concatenate(seg_list, axis=0)
            self._lane = np.concatenate(lane_list, axis=0)
            self._head = np.concatenate(head_list, axis=0)
            self._l2 = np.sum(self._seg * self._seg, axis=1)
        else:
            self._p0 = np.zeros((0, 2), dtype=np.float64)
            self._seg = np.zeros((0, 2), dtype=np.float64)
            self._lane = np.zeros((0,), dtype=np.int64)
            self._head = np.zeros((0,), dtype=np.float64)
            self._l2 = np.zeros((0,), dtype=np.float64)

    def query(self, point: Sequence[float]) -> tuple[int, float, float] | None:
        """Return (lane_id, heading_rad, distance_m) of the nearest lane segment."""
        if len(self._p0) == 0:
            return None
        p = np.asarray(point, dtype=np.float64).reshape(2)
        w = p[None, :] - self._p0
        t = np.clip(np.sum(w * self._seg, axis=1) / self._l2, 0.0, 1.0)
        closest = self._p0 + t[:, None] * self._seg
        dist = np.linalg.norm(closest - p[None, :], axis=1)
        j = int(np.argmin(dist))
        return int(self._lane[j]), float(self._head[j]), float(dist[j])


def _lane_heading_relative(lane_heading: float, initial_heading: float) -> float:
    return _wrap_deg(math.degrees(lane_heading - initial_heading))


def _speed_series(agents: Any, idx: int) -> np.ndarray:
    return kinematics.speed(agents.vel[idx], agents.valid[idx]).astype(np.float64)


# ---------------------------------------------------------------------------
# Signal lane matching and signal text helpers (no T2 dependency)


def _lane_points(map_data: MapData, lane_id: int) -> np.ndarray | None:
    lane = map_data.lanes.get(int(lane_id))
    if lane is None:
        return None
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2 or not np.isfinite(pts).all():
        return None
    return pts


def _polyline_project(
    pts: np.ndarray, point: Sequence[float]
) -> tuple[float, float]:
    """Return (distance_m, segment_heading_rad) to the nearest point on pts."""
    p = np.asarray(point, dtype=np.float64).reshape(2)
    p0 = pts[:-1]
    seg = pts[1:] - p0
    l2 = np.sum(seg * seg, axis=1)
    good = l2 > 1e-12
    if not np.any(good):
        heading = float(np.arctan2(pts[-1, 1] - pts[0, 1], pts[-1, 0] - pts[0, 0]))
        return float(np.linalg.norm(p - pts[0])), heading
    p0g = p0[good]
    segg = seg[good]
    l2g = l2[good]
    w = p[None, :] - p0g
    t = np.clip(np.sum(w * segg, axis=1) / l2g, 0.0, 1.0)
    closest = p0g + t[:, None] * segg
    dist = np.linalg.norm(closest - p[None, :], axis=1)
    j = int(np.argmin(dist))
    heading = float(np.arctan2(segg[j, 1], segg[j, 0]))
    return float(dist[j]), heading


def _lane_heading_at_point(lane: Any, point: Sequence[float]) -> float | None:
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2 or not np.isfinite(pts).all():
        return None
    _, heading = _polyline_project(pts, point)
    return heading


def _is_intersection_lane(map_data: MapData, lane_id: int) -> bool:
    """True if this lane crosses another lane's centerline at a different heading.

    Intersection connectors (turning or straight through an intersection) cross
    other approaches, whereas ordinary approach/outgoing lanes do not.
    """
    pts = _lane_points(map_data, lane_id)
    if pts is None:
        return False
    line = LineString(pts)
    xmin, ymin, xmax, ymax = line.bounds
    for other_id, _other in map_data.lanes.items():
        if int(other_id) == int(lane_id):
            continue
        opts = _lane_points(map_data, other_id)
        if opts is None:
            continue
        if (
            opts[:, 0].max() < xmin - 0.5
            or opts[:, 0].min() > xmax + 0.5
            or opts[:, 1].max() < ymin - 0.5
            or opts[:, 1].min() > ymax + 0.5
        ):
            continue
        oline = LineString(opts)
        if not line.intersects(oline):
            continue
        geom = line.intersection(oline)
        for px, py in _geometry_points(geom):
            p = np.array([px, py], dtype=np.float64)
            near_own_end = min(
                float(np.linalg.norm(p - pts[0])), float(np.linalg.norm(p - pts[-1]))
            )
            near_other_end = min(
                float(np.linalg.norm(p - opts[0])), float(np.linalg.norm(p - opts[-1]))
            )
            if near_own_end < 0.5 and near_other_end < 0.5:
                continue
            _, h1 = _polyline_project(pts, p)
            _, h2 = _polyline_project(opts, p)
            if abs(_wrap_deg(math.degrees(h1 - h2))) > 20.0:
                return True
    return False


def _trajectory_lane_cost(
    map_data: MapData,
    lane_id: int,
    xy: np.ndarray,
    heading: np.ndarray,
    valid: np.ndarray,
    t0: int,
    t1: int,
    heading_weight: float,
) -> float:
    pts = _lane_points(map_data, lane_id)
    if pts is None:
        return math.inf
    total = 0.0
    count = 0
    for step in range(t0, t1 + 1):
        if not bool(valid[step]):
            continue
        p = np.asarray(xy[step], dtype=np.float64)
        h = float(heading[step])
        if not (np.isfinite(p).all() and math.isfinite(h)):
            continue
        dist, lane_h = _polyline_project(pts, p)
        err = abs(_wrap_rad(h - lane_h))
        total += dist + heading_weight * err
        count += 1
    if count == 0:
        return math.inf
    return total


def _track_lane_sequence(track: Any) -> list[tuple[int, int, int]]:
    """Normalize a duck-typed LaneTrack into ordered (lane_id, start, end)."""
    if track is None:
        return []
    seq = getattr(track, "sequence", None)
    out: list[tuple[int, int, int]] = []
    if seq is not None:
        for item in seq:
            try:
                lid, a, b = item
                lid_i = int(lid)
            except (TypeError, ValueError):
                continue
            if lid_i >= 0:
                out.append((lid_i, int(a), int(b)))
    if out:
        return out
    lane_arr = getattr(track, "lane_id", None)
    if lane_arr is None:
        return []
    arr = np.asarray(lane_arr).reshape(-1)
    start: int | None = None
    prev: int | None = None
    for step, value in enumerate(arr[:N_STEPS]):
        lid = int(value)
        if lid < 0:
            if prev is not None and start is not None:
                out.append((prev, start, step - 1))
                prev = None
                start = None
            continue
        if prev is None:
            prev, start = lid, step
        elif lid != prev:
            out.append((prev, start, step - 1))
            prev, start = lid, step
    if prev is not None and start is not None:
        out.append((prev, start, min(N_STEPS, len(arr)) - 1))
    return out


def _choose_entry_for_connector(
    map_data: MapData,
    connector_id: int,
    subject_xy: np.ndarray,
    subject_heading: np.ndarray,
) -> int | None:
    connector = map_data.lanes.get(int(connector_id))
    if connector is None:
        return None
    entries = [int(v) for v in connector.entry_lanes if int(v) in map_data.lanes]
    if not entries:
        return None
    best: tuple[float, int] | None = None
    for lid in entries:
        pts = _lane_points(map_data, lid)
        if pts is None:
            continue
        dist, lane_h = _polyline_project(pts, subject_xy)
        err = abs(_wrap_rad(float(subject_heading) - lane_h))
        score = dist + 4.0 * err
        if best is None or score < best[0]:
            best = (score, lid)
    return None if best is None else best[1]


def _choose_subject_lanes(
    scenario: Scenario,
    subject: int,
    t0: int,
    t1: int,
    lane_index: _LaneIndex,
    lane_track: Any,
    config: DescribeConfig,
) -> tuple[int | None, int | None, bool]:
    """Return (entry_lane_id, connector_lane_id, used_lane_track).

    With a LaneTrack, its ordered lane sequence is used.  Otherwise the subject's
    starting lane is the entry lane and the connector (if the entry has several
    exits) is the exit lane minimizing summed distance + heading error over the
    observed trajectory.
    """
    map_data = scenario.map
    agents = scenario.agents
    xy = np.asarray(agents.xy[subject], dtype=np.float64)
    heading = np.asarray(agents.heading[subject], dtype=np.float64)
    valid = (
        np.asarray(agents.valid[subject], dtype=bool)
        & np.isfinite(xy).all(axis=-1)
        & np.isfinite(heading)
    )

    def reference_step() -> int | None:
        steps = np.flatnonzero(valid[t0 : t1 + 1]) + t0
        if steps.size:
            return int(steps[0])
        all_steps = np.flatnonzero(valid)
        return int(all_steps[0]) if all_steps.size else None

    track_seq = _track_lane_sequence(lane_track)
    if track_seq:
        lanes_ordered: list[int] = []
        for lid, _, _ in track_seq:
            if lid in map_data.lanes and (not lanes_ordered or lanes_ordered[-1] != lid):
                lanes_ordered.append(lid)
        if lanes_ordered:
            # First lane in the sequence that is an intersection connector.
            for i, lid in enumerate(lanes_ordered):
                if not _is_intersection_lane(map_data, lid):
                    continue
                connector = lid
                entry: int | None = None
                if i > 0:
                    prev = lanes_ordered[i - 1]
                    prev_lane = map_data.lanes[prev]
                    if connector in [int(v) for v in prev_lane.exit_lanes]:
                        entry = prev
                    else:
                        entry = _choose_entry_for_connector(
                            map_data, connector, xy[reference_step() or 0], heading[reference_step() or 0]
                        )
                else:
                    ref = reference_step() or 0
                    entry = _choose_entry_for_connector(
                        map_data, connector, xy[ref], heading[ref]
                    )
                return entry, connector, True
            # No geometric connector recognized: accept a consecutive lane
            # topology transition, preferring a marked heading change (turning
            # connector) when available.
            transitions: list[tuple[int, int, float]] = []
            for i in range(1, len(lanes_ordered)):
                prev, nxt = lanes_ordered[i - 1], lanes_ordered[i]
                prev_lane = map_data.lanes[prev]
                if nxt not in [int(v) for v in prev_lane.exit_lanes]:
                    continue
                p_prev = _lane_points(map_data, prev)
                p_next = _lane_points(map_data, nxt)
                if p_prev is None or p_next is None:
                    continue
                _, h_prev = _polyline_project(p_prev, p_prev[-1])
                _, h_next = _polyline_project(p_next, p_next[0])
                diff = abs(_wrap_deg(math.degrees(h_next - h_prev)))
                if diff > 20.0:
                    return prev, nxt, True
                transitions.append((prev, nxt, diff))
            if transitions:
                return transitions[0][0], transitions[0][1], True
            return lanes_ordered[0], None, True

    start_step = reference_step()
    if start_step is None:
        return None, None, False
    query = lane_index.query(xy[start_step])
    if query is None:
        return None, None, False
    start_lane = int(query[0])
    if start_lane not in map_data.lanes:
        return None, None, False

    if _is_intersection_lane(map_data, start_lane):
        connector = start_lane
        entry = _choose_entry_for_connector(
            map_data, connector, xy[start_step], float(heading[start_step])
        )
        return entry, connector, False

    entry = start_lane
    lane = map_data.lanes[entry]
    candidates = [
        int(v)
        for v in lane.exit_lanes
        if int(v) in map_data.lanes and _lane_points(map_data, int(v)) is not None
    ]
    if not candidates:
        return entry, None, False
    if len(candidates) == 1:
        return entry, candidates[0], False
    costs = [
        (
            _trajectory_lane_cost(
                map_data,
                lid,
                xy,
                heading,
                valid,
                t0,
                t1,
                config.signal_heading_weight_m_per_rad,
            ),
            lid,
        )
        for lid in candidates
    ]
    costs.sort(key=lambda item: (item[0], item[1]))
    return entry, costs[0][1], False


_SIGNAL_IMPUTED_JA: dict[int, str] = {
    -1: "記録なし",
    0: "不明",
    1: "赤",
    2: "黄",
    3: "青",
    4: "赤",
    5: "黄",
    6: "青",
    7: "赤点滅",
    8: "黄点滅",
}


class _SignalContext:
    """Source-aware signal lookup for one scenario (SignalView optional)."""

    def __init__(self, scenario: Scenario, signal_view: Any | None = None) -> None:
        self.scenario = scenario
        self.view = signal_view
        self.signals = scenario.signals
        self.recorded_index = {
            int(lid): k for k, lid in enumerate(self.signals.lane_ids.tolist())
        }
        self.stop_points: dict[int, np.ndarray] = {}
        for k, lid in enumerate(self.signals.lane_ids.tolist()):
            point = np.asarray(self.signals.stop_point[k], dtype=np.float64).reshape(2)
            if np.isfinite(point).all():
                self.stop_points[int(lid)] = point
        self.lanes: set[int] = set(self.recorded_index)
        if signal_view is not None:
            for attr in ("recorded_lanes", "imputed_lanes"):
                try:
                    values = getattr(signal_view, attr)
                except Exception:
                    continue
                if values is not None:
                    self.lanes.update(int(v) for v in values)

    def _recorded_raw(self, lane_id: int, step: int) -> int | None:
        row = self.recorded_index.get(int(lane_id))
        if row is None:
            return None
        return int(self.signals.state[row, step])

    def lookup(self, lane_id: int, step: int) -> tuple[int, str | None]:
        lid = int(lane_id)
        if self.view is not None:
            try:
                state, source = self.view.get(lid, step)
            except Exception:
                return -1, None
            source_val = None if source is None else str(getattr(source, "value", source))
            if source_val is not None:
                return int(state), source_val
            raw = self._recorded_raw(lid, step)
            if raw == 0:
                return 0, None
            return -1, None
        raw = self._recorded_raw(lid, step)
        if raw is None:
            return -1, None
        if raw > 0:
            return raw, "recorded"
        return raw, None

    def series(self, lane_id: int, t0: int, t1: int) -> list[tuple[int, str | None]]:
        return [self.lookup(lane_id, step) for step in range(t0, t1 + 1)]

    def stop_point(self, lane_id: int) -> np.ndarray | None:
        return self.stop_points.get(int(lane_id))

    def has_record(self, lane_id: int, t0: int, t1: int) -> bool:
        if int(lane_id) not in self.lanes:
            return False
        return any(st >= 0 for st, _ in self.series(lane_id, t0, t1))


def _signal_state_text(
    state: int, source: str | None, use_source_labels: bool
) -> str:
    if state < 0:
        return "記録なし"
    if state == 0:
        return "不明"
    if use_source_labels and source == "imputed":
        name = _SIGNAL_IMPUTED_JA.get(state, f"不明な値({state})")
        return f"{name}［補正］"
    if use_source_labels and source == "recorded":
        name = _SIGNAL_JA.get(state, f"不明な値({state})")
        return f"{name}［記録］"
    return _SIGNAL_JA.get(state, f"不明な値({state})")


def _compress_signal_series(
    series: Sequence[tuple[int, str | None]],
) -> list[tuple[int, int, tuple[int, str | None]]]:
    if not series:
        return []
    runs: list[tuple[int, int, tuple[int, str | None]]] = []
    start = 0
    for i in range(1, len(series) + 1):
        if i == len(series) or series[i] != series[start]:
            runs.append((start, i - 1, series[start]))
            start = i
    return runs


def _format_signal_series(
    series: Sequence[tuple[int, str | None]],
    t0: int,
    use_source_labels: bool,
) -> str:
    if not series:
        return "—"
    runs = _compress_signal_series(series)
    parts: list[str] = []
    for a, b, (state, source) in runs:
        name = _signal_state_text(state, source, use_source_labels)
        if a == 0 and b == len(series) - 1:
            parts.append(f"全期間 {name}")
            continue
        start_s = (t0 + a) * DT
        end_s = (t0 + b) * DT
        if a == b:
            parts.append(f"{start_s:.1f}s {name}")
        else:
            parts.append(f"{start_s:.1f}-{end_s:.1f}s {name}")
    return " → ".join(parts)


def _describe_direction_label(
    lane_heading: float, initial_heading: float, tol_deg: float
) -> str:
    rel = _wrap_deg(math.degrees(lane_heading - initial_heading))
    if abs(rel) <= tol_deg:
        return "同方向"
    if abs(rel) >= 180.0 - tol_deg:
        return "対向"
    if rel < 0:
        return "左から"
    return "右から"


def _describe_signal_section(
    scenario: Scenario,
    subject: int,
    t0: int,
    t1: int,
    origin: np.ndarray,
    h0: float,
    lane_index: _LaneIndex,
    lane_track: Any | None,
    signal_view: Any | None,
    config: DescribeConfig,
) -> str:
    sigctx = _SignalContext(scenario, signal_view)
    use_labels = signal_view is not None
    lines: list[str] = []
    lines.append("■ 信号（主体の進入レーン・接続レーンと近くの他の進入路）")
    if use_labels:
        lines.append(
            "（「記録」=元データの状態、「補正（矢印と丸の区別は不可）」=補正データ。"
            "補正データは色のみで、矢印と丸の区別はない。以下では［記録］［補正］と略記。）"
        )
    if not sigctx.lanes:
        lines.append("・このシーンには信号の状態記録がない。")
        return "\n".join(lines)

    entry, connector, used_track = _choose_subject_lanes(
        scenario, subject, t0, t1, lane_index, lane_track, config
    )
    lines.append("・主体の信号（進入レーンと実際に通った接続レーンのみ）:")
    if used_track:
        lines.append("  レーン特定: LaneTrackの順序を使用。")
    else:
        lines.append(
            "  レーン特定: 簡易（開始位置の進入レーンと、その出口候補のうち"
            "期間軌跡との距離＋向きの合計が最小の接続レーン）。"
        )
    for role, lid in (("進入レーン", entry), ("接続レーン", connector)):
        if lid is None:
            lines.append(f"  {role}: 特定なし。")
        elif not sigctx.has_record(lid, t0, t1):
            lines.append(f"  {role}ID {int(lid)}: 記録なし。")
        else:
            text = _format_signal_series(sigctx.series(lid, t0, t1), t0, use_labels)
            lines.append(f"  {role}ID {int(lid)}: {text}")

    # Nearby other approaches grouped by stop point.
    groups: dict[tuple[int, int], list[int]] = {}
    for lid in sorted(sigctx.lanes):
        sp = sigctx.stop_point(lid)
        if sp is None:
            continue
        key = (round(float(sp[0]), 1), round(float(sp[1]), 1))
        groups.setdefault(key, []).append(lid)

    agents = scenario.agents
    subj_valid = (
        np.asarray(agents.valid[subject], dtype=bool)
        & np.isfinite(agents.xy[subject]).all(axis=-1)
    )
    subj_steps = [
        step
        for step in range(t0, t1 + 1)
        if bool(subj_valid[step])
    ]
    subj_xy = np.asarray(agents.xy[subject], dtype=np.float64)
    subj_lines = _run_linestrings(subj_xy, subj_valid)
    subject_lanes = {v for v in (entry, connector) if v is not None}

    nearby: list[
        tuple[float, tuple[int, int], np.ndarray, list[int], float]
    ] = []
    for key, lids in groups.items():
        if subject_lanes.intersection(lids):
            continue
        points = [sigctx.stop_point(lid) for lid in lids]
        points = [p for p in points if p is not None]
        if not points:
            continue
        sp = np.mean(np.asarray(points, dtype=np.float64), axis=0)
        if subj_lines:
            dist = min(float(line.distance(Point(float(sp[0]), float(sp[1])))) for line, _, _ in subj_lines)
        elif subj_steps:
            dist = min(
                float(np.linalg.norm(subj_xy[step] - sp))
                for step in subj_steps
            )
        else:
            dist = math.inf
        if dist > config.signal_near_m:
            continue
        headings: list[float] = []
        for lid in lids:
            lane = scenario.map.lanes.get(int(lid))
            if lane is None:
                continue
            heading = _lane_heading_at_point(lane, sp)
            if heading is not None and math.isfinite(heading):
                headings.append(heading)
        if not headings:
            continue
        mean_vec = np.mean(
            [[math.cos(h), math.sin(h)] for h in headings], axis=0
        )
        mean_heading = float(math.atan2(mean_vec[1], mean_vec[0]))
        nearby.append((dist, key, sp, lids, mean_heading))
    nearby.sort(key=lambda item: (item[0], item[1]))
    shown = nearby[: max(0, int(config.max_other_stop_points))]
    omitted = len(nearby) - len(shown)
    if not shown:
        lines.append("・近くの他の進入路: 停止点のある信号記録なし。")
    else:
        lines.append(
            "・近くの他の進入路（主体の開始時の向きで分類、停止点ごと; "
            "()内は説明座標の停止点位置 m）:"
        )
        for dist, _key, sp, lids, mean_heading in shown:
            direction = _describe_direction_label(
                mean_heading, h0, config.signal_direction_tol_deg
            )
            sp_desc = world_to_describe_frame(sp.reshape(1, 2), origin, h0)[0]
            # Group lanes that have identical state/source time series.
            series_groups: dict[
                tuple[tuple[int, str | None], ...], list[int]
            ] = {}
            for lid in lids:
                key_series = tuple(sigctx.series(lid, t0, t1))
                series_groups.setdefault(key_series, []).append(lid)
            series_parts: list[str] = []
            for key_series, lane_ids in series_groups.items():
                text = _format_signal_series(list(key_series), t0, use_labels)
                series_parts.append(f"レーンID {lane_ids}: {text}")
            lines.append(
                f"  - {direction}（停止点 ({sp_desc[0]:.1f},{sp_desc[1]:.1f}) m、"
                f"主体軌跡から {dist:.1f} m）: " + " / ".join(series_parts)
            )
        if omitted > 0:
            lines.append(f"  （他 {omitted} 停止点は省略。）")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stop-fact helpers


def _nearest_forward_stop_feature(
    scenario: Scenario,
    subject: int,
    step: int,
) -> tuple[float, str] | None:
    agents = scenario.agents
    xy = np.asarray(agents.xy[subject, step], dtype=np.float64)
    heading = float(agents.heading[subject, step])
    if not (np.isfinite(xy).all() and math.isfinite(heading)):
        return None
    unit = np.array([math.cos(heading), math.sin(heading)], dtype=np.float64)
    origin_pt = Point(float(xy[0]), float(xy[1]))
    candidates: list[tuple[float, int, str]] = []

    for cid in sorted(scenario.map.crosswalks):
        verts = np.asarray(scenario.map.crosswalks[cid], dtype=np.float64).reshape(-1, 2)
        if len(verts) < 3 or not np.isfinite(verts).all():
            continue
        poly = Polygon(verts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        dist = float(poly.distance(origin_pt))
        nearest = nearest_points(origin_pt, poly)[1]
        vec = np.array([nearest.x, nearest.y], dtype=np.float64) - xy
        if float(vec @ unit) <= 0.0:
            continue
        candidates.append((dist, 0, f"横断歩道ID {cid}まで {dist:.2f} m"))

    signals = scenario.signals
    for k, lid in enumerate(signals.lane_ids.tolist()):
        sp = np.asarray(signals.stop_point[k], dtype=np.float64).reshape(2)
        if not np.isfinite(sp).all():
            continue
        vec = sp - xy
        if float(vec @ unit) <= 0.0:
            continue
        dist = float(np.linalg.norm(vec))
        candidates.append(
            (dist, 1, f"信号停止点（レーンID {int(lid)}）まで {dist:.2f} m")
        )

    for _sign_idx, sign in enumerate(scenario.map.stop_signs):
        sp = np.asarray(sign.position, dtype=np.float64).reshape(2)
        if not np.isfinite(sp).all():
            continue
        vec = sp - xy
        if float(vec @ unit) <= 0.0:
            continue
        dist = float(np.linalg.norm(vec))
        lane_ids = [int(v) for v in sign.lane_ids]
        candidates.append(
            (dist, 2, f"停止標識（対象レーンID {lane_ids}）まで {dist:.2f} m")
        )
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][0], candidates[0][2]


def _lead_vehicle_at(
    scenario: Scenario,
    subject: int,
    step: int,
    config: DescribeConfig,
) -> tuple[int, float, float, float] | None:
    agents = scenario.agents
    if not _agent_valid(scenario, subject, step):
        return None
    xy = np.asarray(agents.xy[subject, step], dtype=np.float64)
    heading = float(agents.heading[subject, step])
    if not math.isfinite(heading):
        return None
    unit = np.array([math.cos(heading), math.sin(heading)], dtype=np.float64)
    left = np.array([-math.sin(heading), math.cos(heading)], dtype=np.float64)
    best: tuple[float, int, float, float, float] | None = None
    for idx in range(len(agents.ids)):
        if idx == subject:
            continue
        if int(agents.types[idx]) != int(AgentType.VEHICLE):
            continue
        if not _agent_valid(scenario, idx, step):
            continue
        other = np.asarray(agents.xy[idx, step], dtype=np.float64)
        rel = other - xy
        forward = float(rel @ unit)
        lateral = float(rel @ left)
        if forward <= 0.0 or forward > config.lead_range_m:
            continue
        if abs(lateral) > config.lead_lateral_m:
            continue
        body = body_distance_at(agents, subject, idx, step)
        if not math.isfinite(body):
            body = forward
        cand = (forward, idx, lateral, body, float(agents.ids[idx]))
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        return None
    forward, idx, lateral, body, _track_id = best
    return int(agents.ids[idx]), forward, lateral, body


def _describe_stop_section(
    scenario: Scenario,
    subject: int,
    t0: int,
    t1: int,
    origin: np.ndarray,
    h0: float,
    config: DescribeConfig,
) -> str:
    agents = scenario.agents
    valid = (
        np.asarray(agents.valid[subject], dtype=bool)
        & np.isfinite(agents.xy[subject]).all(axis=-1)
    )
    speed = _speed_series(agents, subject)
    stop_steps = [
        step
        for step in range(t0, t1 + 1)
        if bool(valid[step])
        and math.isfinite(float(speed[step]))
        and float(speed[step]) < config.stop_speed_mps
    ]
    runs = _steps_to_runs(stop_steps)
    lines = [
        f"■ 主体の停止と周囲の事実（速度 {config.stop_speed_mps:g} m/s 未満）"
    ]
    if not runs:
        lines.append("・停止区間: なし。")
        return "\n".join(lines)
    shown = runs[: max(1, int(config.stop_max_intervals))]
    max_len = max(b - a + 1 for a, b in runs)
    lines.append(
        f"・停止区間: {len(runs)}区間（最長 {max_len} ステップ、"
        f"{max_len * DT:.1f} s）。位置は区間中央時点の説明座標（x=開始時進行方向、y=左）。"
    )
    for a, b in shown:
        mid = (a + b) // 2
        xy = np.asarray(agents.xy[subject, mid], dtype=np.float64)
        desc = world_to_describe_frame(xy.reshape(1, 2), origin, h0)[0]
        feature = _nearest_forward_stop_feature(scenario, subject, mid)
        if feature is None:
            feature_txt = "前方の横断歩道・停止点: なし"
        else:
            feature_txt = f"最寄り前方の横断歩道・停止点: {feature[1]}"
        lead = _lead_vehicle_at(scenario, subject, mid, config)
        if lead is None:
            lead_txt = (
                f"すぐ前の車: なし（前方 {config.lead_range_m:g} m・"
                f"左右 ±{config.lead_lateral_m:g} m以内に車両なし）"
            )
        else:
            track_id, forward, lateral, body = lead
            lead_txt = (
                f"すぐ前の車: あり（ID {track_id}、前方 {forward:.2f} m・"
                f"左右 {lateral:+.2f} m・車体間 {body:.2f} m）"
            )
        lines.append(
            f"  - {_format_step_runs([(a, b)])}: 停止位置（説明座標）"
            f"({desc[0]:.2f},{desc[1]:.2f}) m、{feature_txt}、{lead_txt}。"
        )
    if len(runs) > len(shown):
        lines.append(f"  （他 {len(runs) - len(shown)} 停止区間は省略。）")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Rendering


def _opponent_color(k: int) -> str:
    return OPPONENT_COLORS[k % len(OPPONENT_COLORS)]


def _transform_visible(
    points: np.ndarray, center: Sequence[float], heading: float, half_range: float
) -> tuple[np.ndarray, bool]:
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64), False
    finite = np.isfinite(arr).all(axis=1)
    if not np.any(finite):
        return np.zeros((0, 2), dtype=np.float64), False
    tf = world_to_panel_frame(arr[finite], center, heading)
    inside = (
        (tf[:, 0].max() >= -half_range)
        and (tf[:, 0].min() <= half_range)
        and (tf[:, 1].max() >= -half_range)
        and (tf[:, 1].min() <= half_range)
    )
    return tf, bool(inside)


def _lane_arrows(points: np.ndarray, style: VizStyle) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Sample arrow positions/tangents along one panel-frame polyline."""
    if len(points) < 2:
        return [], []
    seg = np.diff(points, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    total = float(np.sum(seg_len))
    if total <= 1e-6:
        return [], []
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    spacing = max(style.arrow_spacing_m, 1.0)
    s_vals = list(np.arange(spacing * 0.5, total, spacing))
    if not s_vals:
        s_vals = [total * 0.5]
    pos: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    limit = style.half_range_m * 0.95
    for s in s_vals:
        idx = int(np.searchsorted(cum, s, side="right") - 1)
        idx = max(0, min(idx, len(seg) - 1))
        if seg_len[idx] <= 1e-9:
            continue
        frac = (s - cum[idx]) / seg_len[idx]
        p = points[idx] + frac * seg[idx]
        if abs(p[0]) > limit or abs(p[1]) > limit:
            continue
        pos.append(p)
        dirs.append(seg[idx] / seg_len[idx])
    return pos, dirs


def _draw_map(
    ax: Any,
    scenario: Scenario,
    center: np.ndarray,
    heading: float,
    step: int,
    style: VizStyle,
    signal_view: Any | None = None,
) -> None:
    half = style.half_range_m
    map_data = scenario.map

    # Lane centerlines and direction arrows
    lane_polys: list[np.ndarray] = []
    arrow_pos: list[np.ndarray] = []
    arrow_dir: list[np.ndarray] = []
    for lane_id in sorted(map_data.lanes):
        lane = map_data.lanes[lane_id]
        pts, visible = _transform_visible(lane.centerline, center, heading, half)
        if len(pts) < 2 or not visible:
            continue
        lane_polys.append(pts)
        ap, ad = _lane_arrows(pts, style)
        arrow_pos.extend(ap)
        arrow_dir.extend(ad)
    if lane_polys:
        ax.add_collection(
            LineCollection(lane_polys, colors=LANE_COLOR, linewidths=0.85, zorder=1.0)
        )
    if arrow_pos:
        arr_p = np.asarray(arrow_pos, dtype=np.float64)
        arr_d = np.asarray(arrow_dir, dtype=np.float64) * style.arrow_length_m
        ax.quiver(
            arr_p[:, 0],
            arr_p[:, 1],
            arr_d[:, 0],
            arr_d[:, 1],
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.0035,
            headwidth=3.2,
            headlength=3.8,
            headaxislength=3.3,
            color="#546e7a",
            zorder=2.0,
            pivot="middle",
        )

    # Road edges
    edges: list[np.ndarray] = []
    for edge in map_data.road_edges:
        pts, visible = _transform_visible(edge, center, heading, half)
        if len(pts) >= 2 and visible:
            edges.append(pts)
    if edges:
        ax.add_collection(
            LineCollection(edges, colors=ROAD_EDGE_COLOR, linewidths=1.4, zorder=2.2)
        )

    # Road lines: yellow vs gray, broken vs solid
    groups: dict[tuple[bool, bool], list[np.ndarray]] = {}
    for road_line in map_data.road_lines:
        pts, visible = _transform_visible(road_line.polyline, center, heading, half)
        if len(pts) < 2 or not visible:
            continue
        yellow = int(road_line.type) in {3, 4, 5, 8, 9, 11, 13}
        broken = int(road_line.type) >= 6
        groups.setdefault((yellow, broken), []).append(pts)
    for (yellow, broken), polys in groups.items():
        ax.add_collection(
            LineCollection(
                polys,
                colors=ROAD_LINE_YELLOW if yellow else ROAD_LINE_COLOR,
                linewidths=0.75,
                linestyles="--" if broken else "-",
                zorder=2.1,
            )
        )

    # Crosswalks
    cross_polys: list[np.ndarray] = []
    for poly in map_data.crosswalks.values():
        pts, visible = _transform_visible(poly, center, heading, half)
        if len(pts) >= 3 and visible:
            cross_polys.append(pts)
    if cross_polys:
        ax.add_collection(
            PolyCollection(
                cross_polys,
                facecolors="#b3e5fc",
                edgecolors="#0288d1",
                linewidths=0.8,
                alpha=0.65,
                zorder=0.9,
            )
        )

    # Driveways
    drive_polys: list[np.ndarray] = []
    for poly in map_data.driveways.values():
        pts, visible = _transform_visible(poly, center, heading, half)
        if len(pts) >= 3 and visible:
            drive_polys.append(pts)
    if drive_polys:
        ax.add_collection(
            PolyCollection(
                drive_polys,
                facecolors="#ffe0b2",
                edgecolors="#ef6c00",
                linewidths=0.8,
                linestyles="--",
                alpha=0.7,
                zorder=0.8,
            )
        )

    # Stop signs
    sign_xy: list[np.ndarray] = []
    for sign in map_data.stop_signs:
        tf = world_to_panel_frame(np.asarray(sign.position, dtype=np.float64).reshape(1, 2), center, heading)[0]
        if np.isfinite(tf).all() and abs(tf[0]) <= half and abs(tf[1]) <= half:
            sign_xy.append(tf)
    if sign_xy:
        arr = np.asarray(sign_xy, dtype=np.float64)
        ax.scatter(
            arr[:, 0],
            arr[:, 1],
            marker="8",
            s=70,
            facecolors="#c62828",
            edgecolors="black",
            linewidths=0.7,
            zorder=5.0,
        )

    # Signals at stop points, grouped by glyph style.  Imputed states are
    # additionally ringed so recorded and imputed values remain distinguishable.
    signal_ctx = _SignalContext(scenario, signal_view)
    glyph_groups: dict[tuple[str, str, str, str], list[np.ndarray]] = {}
    imputed_ring: list[np.ndarray] = []
    for lid in sorted(signal_ctx.stop_points):
        point = signal_ctx.stop_points[lid]
        if not np.isfinite(point).all():
            continue
        tf = world_to_panel_frame(point, center, heading)
        if abs(tf[0]) > half or abs(tf[1]) > half:
            continue
        state, source = signal_ctx.lookup(lid, step)
        glyph = signal_glyph(state)
        glyph_groups.setdefault(
            (glyph.kind, glyph.marker, glyph.facecolor, glyph.edgecolor), []
        ).append(tf)
        if source == "imputed":
            imputed_ring.append(tf)
    for (kind, marker, face, edge), pts_list in glyph_groups.items():
        arr = np.asarray(pts_list, dtype=np.float64)
        size = 62 if kind in ("circle", "arrow") else 52
        if kind == "arrow":
            size = 78
        if face == "none":
            if marker == "x":
                ax.scatter(
                    arr[:, 0],
                    arr[:, 1],
                    marker=marker,
                    s=size,
                    color=edge,
                    linewidths=1.6,
                    zorder=6.0,
                )
            else:
                ax.scatter(
                    arr[:, 0],
                    arr[:, 1],
                    marker=marker,
                    s=size,
                    facecolors="none",
                    edgecolors=edge,
                    linewidths=1.5,
                    zorder=6.0,
                )
        else:
            ax.scatter(
                arr[:, 0],
                arr[:, 1],
                marker=marker,
                s=size,
                facecolors=face,
                edgecolors=edge,
                linewidths=1.2,
                zorder=6.0,
            )
    if imputed_ring:
        arr = np.asarray(imputed_ring, dtype=np.float64)
        ax.scatter(
            arr[:, 0],
            arr[:, 1],
            marker="o",
            s=150,
            facecolors="none",
            edgecolors="#212121",
            linewidths=1.4,
            zorder=7.0,
        )


def _agent_panel_vertices(
    scenario: Scenario,
    idx: int,
    step: int,
    center: np.ndarray,
    heading: float,
    style: VizStyle,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (polygon vertices in panel frame, centre in panel frame) at one step."""
    agents = scenario.agents
    if not _agent_valid(scenario, idx, step):
        return None
    xy = np.asarray(agents.xy[idx, step], dtype=np.float64)
    agent_heading = float(agents.heading[idx, step])
    length = float(agents.size[idx, 0])
    width = float(agents.size[idx, 1])
    center_panel = world_to_panel_frame(xy.reshape(1, 2), center, heading)[0]
    kind = int(agents.types[idx])
    if kind == int(AgentType.PEDESTRIAN):
        radius = max(max(length, width) * 0.5, style.min_ped_draw_m * 0.5)
        angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        verts = center_panel + np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
        # Add a small heading tick: extend a narrow triangle forward (+v)
        nose = center_panel + np.array([[0.0, radius * 1.45], [-radius * 0.45, radius], [radius * 0.45, radius]])
        return np.concatenate([verts, nose], axis=0), center_panel
    if kind == int(AgentType.CYCLIST):
        hl = max(length * 0.5, style.min_cyclist_length_m * 0.5)
        hw = max(width * 0.5, style.min_cyclist_width_m * 0.5)
        local = np.array([[0.0, hl], [-hw, 0.0], [0.0, -hl], [hw, 0.0]])
        return center_panel + local, center_panel
    if kind in (int(AgentType.OTHER), int(AgentType.UNSET)):
        radius = max(max(length, width) * 0.5, 0.55)
        angles = np.linspace(0.0, 2.0 * math.pi, 7, endpoint=False)
        verts = center_panel + np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
        return verts, center_panel
    # Vehicle (and fallback): oriented rectangle in the panel frame.
    hl = max(length * 0.5, 0.3)
    hw = max(width * 0.5, 0.2)
    world_pts = kinematics.oriented_box_vertices(xy, agent_heading, 2.0 * hl, 2.0 * hw)
    return world_to_panel_frame(world_pts, center, heading), center_panel


def _draw_agent(
    ax: Any,
    scenario: Scenario,
    idx: int,
    panel_step: int,
    center: np.ndarray,
    heading: float,
    style: VizStyle,
    t0: int,
    t1: int,
    *,
    role: str,
    color: str,
    label: str | None,
) -> dict[str, Any]:
    agents = scenario.agents
    valid = np.asarray(agents.valid[idx], dtype=bool) & np.isfinite(agents.xy[idx]).all(axis=-1)
    xy = np.asarray(agents.xy[idx], dtype=np.float64)
    half = style.half_range_m * 1.05
    steps = np.arange(N_STEPS)
    past_start = max(t0, panel_step - int(round(style.past_s / DT)))
    past_mask = (steps >= past_start) & (steps <= panel_step) & valid
    future_mask = (steps >= panel_step) & (steps <= t1) & valid

    def make_trace(mask: np.ndarray) -> np.ndarray:
        out = np.full((N_STEPS, 2), np.nan, dtype=np.float64)
        if np.any(mask):
            out[mask] = world_to_panel_frame(xy[mask], center, heading)
        return out

    past = make_trace(past_mask)
    future = make_trace(future_mask)

    def counts(trace: np.ndarray) -> int:
        good = np.isfinite(trace).all(axis=1)
        if not np.any(good):
            return 0
        # Count only points near the panel so far-away agents are not drawn.
        return int(
            np.sum(
                good & (np.abs(trace[:, 0]) <= half) & (np.abs(trace[:, 1]) <= half)
            )
        )

    past_count = counts(past)
    future_count = counts(future)
    box = _agent_panel_vertices(scenario, idx, panel_step, center, heading, style)
    box_visible = False
    if box is not None:
        verts, center_panel = box
        if (
            np.isfinite(verts).all()
            and np.isfinite(center_panel).all()
            and abs(center_panel[0]) <= half
            and abs(center_panel[1]) <= half
        ):
            box_visible = True
        else:
            box = None

    if role == "other":
        line_past, line_future = 0.65, 0.65
        alpha = 0.5
        z = 8.0
    else:
        line_past, line_future = 1.5, 1.15
        alpha = 0.95
        z = 10.0 if role == "subject" else 9.0

    # Draw trajectories only when there are valid in-view points.
    if past_count or future_count:
        if past_count:
            ax.plot(
                past[:, 0],
                past[:, 1],
                color=color,
                lw=line_past,
                linestyle="-",
                alpha=alpha,
                zorder=z,
            )
        if future_count:
            ax.plot(
                future[:, 0],
                future[:, 1],
                color=color,
                lw=line_future,
                linestyle=(0, (4.0, 3.0)),
                alpha=alpha,
                zorder=z,
            )

    if box_visible and box is not None:
        verts, center_panel = box
        edge = "black" if role != "other" else "#424242"
        ax.add_patch(
            MplPolygon(
                verts,
                closed=True,
                facecolor=color,
                edgecolor=edge,
                linewidth=1.0 if role == "subject" else 0.75,
                alpha=0.9 if role != "other" else 0.55,
                zorder=z + 2.0,
            )
        )
        if label is not None:
            kind = int(agents.types[idx])
            if kind == int(AgentType.VEHICLE):
                lx, ly = float(center_panel[0]), float(center_panel[1])
                size = 7.2 if role == "subject" else 6.8
                text_color = "white"
                stroke = 0.9
                ha, va = "center", "center"
            else:
                # Place the label above small shapes so the shape stays visible.
                lx = float(center_panel[0])
                ly = float(center_panel[1]) + 2.0
                size = 8.2 if role == "subject" else 7.6
                text_color = color
                stroke = 2.0
                ha, va = "center", "bottom"
            ax.text(
                lx,
                ly,
                label,
                ha=ha,
                va=va,
                fontsize=size,
                fontweight="bold",
                color=text_color,
                zorder=21.0 if role == "subject" else 20.0,
                path_effects=[withStroke(linewidth=stroke, foreground="black" if text_color == "white" else "white")],
            )

    return {
        "index": int(idx),
        "role": role,
        "past_points": past_count,
        "future_points": future_count,
        "box": bool(box_visible),
    }


def _draw_panel(
    ax: Any,
    scenario: Scenario,
    subject: int,
    opponent_map: dict[int, int],
    panel_step: int,
    center: np.ndarray,
    heading: float,
    style: VizStyle,
    t0: int,
    t1: int,
    signal_view: Any | None = None,
) -> dict[str, Any]:
    half = style.half_range_m
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#fbfbfb")
    tick_step = 20.0 if half >= 30.0 else max(5.0, round(half / 2.0 / 5.0) * 5.0)
    ticks = np.arange(-math.floor(half / tick_step) * tick_step, half + 1e-6, tick_step)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=6.5, colors="#546e7a", length=2, pad=1.5)
    ax.grid(True, color="#cfd8dc", linewidth=0.45, linestyle=":", alpha=0.65, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#b0bec5")
        spine.set_linewidth(0.7)

    _draw_map(ax, scenario, center, heading, panel_step, style, signal_view)

    agents = scenario.agents
    draw_order: list[int] = []
    for idx in range(len(agents.ids)):
        if idx != subject and idx not in opponent_map:
            if not np.any(agents.valid[idx, t0 : t1 + 1]):
                continue
            draw_order.append(idx)
    for idx in sorted(opponent_map, key=lambda i: opponent_map[i]):
        if idx in draw_order:
            draw_order.remove(idx)
        draw_order.append(idx)
    if subject in draw_order:
        draw_order.remove(subject)
    draw_order.append(subject)

    agent_info: list[dict[str, Any]] = []
    for idx in draw_order:
        if idx == subject:
            role = "subject"
            color = SUBJECT_COLOR
            label = "S"
        elif idx in opponent_map:
            role = "opponent"
            k = opponent_map[idx]
            color = _opponent_color(k - 1)
            label = str(k)
        else:
            role = "other"
            color = OTHER_COLOR
            label = None
        info = _draw_agent(
            ax,
            scenario,
            idx,
            panel_step,
            center,
            heading,
            style,
            t0,
            t1,
            role=role,
            color=color,
            label=label,
        )
        if info["box"] or info["past_points"] or info["future_points"]:
            agent_info.append(info)

    # Time label
    title = f"t = {panel_step * DT:.1f} s"
    if not _agent_valid(scenario, subject, panel_step):
        title += " (subject not observed)"
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=4.0, color="#263238")

    # Scale bar in lower-left corner
    scale_len = min(style.scale_bar_m, half * 0.6)
    if scale_len <= 0:
        scale_len = half * 0.3
    sx0 = -half + 0.08 * half
    sy0 = -half + 0.08 * half
    ax.plot([sx0, sx0 + scale_len], [sy0, sy0], color="black", lw=2.2, zorder=20, solid_capstyle="butt")
    ax.plot(
        [sx0, sx0 + scale_len],
        [sy0 - 0.015 * half, sy0 - 0.015 * half],
        color="black",
        lw=0.0,
        zorder=20,
    )
    for xx in (sx0, sx0 + scale_len):
        ax.plot([xx, xx], [sy0 - 0.025 * half, sy0 + 0.025 * half], color="black", lw=1.1, zorder=20)
    ax.text(
        sx0 + scale_len * 0.5,
        sy0 + 0.035 * half,
        f"{scale_len:g} m",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="black",
        zorder=21,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.0},
    )

    return {
        "step": int(panel_step),
        "subject_valid": bool(_agent_valid(scenario, subject, panel_step)),
        "center": [float(center[0]), float(center[1])],
        "heading": float(heading),
        "half_range_m": float(half),
        "agents": agent_info,
    }


def _plot_graphs(
    ax_speed: Any,
    ax_dist: Any,
    scenario: Scenario,
    subject: int,
    opponents: list[int],
    t0: int,
    t1: int,
    panel_steps: Sequence[int],
) -> None:
    times = np.arange(t0, t1 + 1) * DT
    t_lo, t_hi = t0 * DT, t1 * DT

    agents = scenario.agents
    subj_speed = _speed_series(agents, subject)[t0 : t1 + 1]
    ax_speed.plot(times, subj_speed, color=SUBJECT_COLOR, lw=1.8, label="Subject")
    for k, idx in enumerate(opponents, start=1):
        sp = _speed_series(agents, idx)[t0 : t1 + 1]
        ax_speed.plot(
            times,
            sp,
            color=_opponent_color(k - 1),
            lw=1.4,
            label=f"Opp {k} (id {int(agents.ids[idx])})",
        )
    for step in panel_steps:
        ax_speed.axvline(float(step) * DT, color="#78909c", lw=0.6, ls=":", alpha=0.55, zorder=0)
    ax_speed.set_xlim(t_lo, t_hi)
    speed_vals = [subj_speed] + [_speed_series(agents, idx)[t0 : t1 + 1] for idx in opponents]
    finite_speed = [arr[np.isfinite(arr)] for arr in speed_vals]
    top_speed = max([float(np.max(a)) for a in finite_speed if a.size] + [1.0])
    ax_speed.set_ylim(0.0, top_speed * 1.15 + 0.2)
    ax_speed.set_xlabel("Time (s)", fontsize=8.5)
    ax_speed.set_ylabel("Speed (m/s)", fontsize=8.5)
    ax_speed.set_title("Speed vs time", fontsize=9.5, fontweight="bold")
    ax_speed.grid(True, color="#cfd8dc", lw=0.5, alpha=0.6)
    ax_speed.tick_params(labelsize=7.5)
    ax_speed.legend(fontsize=7.0, loc="best", frameon=True, framealpha=0.85, ncol=2)

    for k, idx in enumerate(opponents, start=1):
        dist = body_distance_series(agents, subject, idx, t0, t1)[t0 : t1 + 1]
        ax_dist.plot(
            times,
            dist,
            color=_opponent_color(k - 1),
            lw=1.4,
            label=f"Opp {k} (id {int(agents.ids[idx])})",
        )
    for step in panel_steps:
        ax_dist.axvline(float(step) * DT, color="#78909c", lw=0.6, ls=":", alpha=0.55, zorder=0)
    ax_dist.set_xlim(t_lo, t_hi)
    dist_arrays = [body_distance_series(agents, subject, idx, t0, t1)[t0 : t1 + 1] for idx in opponents]
    finite_dist = [arr[np.isfinite(arr)] for arr in dist_arrays]
    top_dist = max([float(np.max(a)) for a in finite_dist if a.size] + [1.0])
    ax_dist.set_ylim(0.0, top_dist * 1.12 + 0.2)
    ax_dist.set_xlabel("Time (s)", fontsize=8.5)
    ax_dist.set_ylabel("Body distance to subject (m)", fontsize=8.5)
    ax_dist.set_title("Distance to subject vs time", fontsize=9.5, fontweight="bold")
    ax_dist.grid(True, color="#cfd8dc", lw=0.5, alpha=0.6)
    ax_dist.tick_params(labelsize=7.5)
    if opponents:
        ax_dist.legend(fontsize=7.0, loc="best", frameon=True, framealpha=0.85, ncol=2)
    else:
        ax_dist.text(
            0.5,
            0.5,
            "No opponents selected",
            transform=ax_dist.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="#607d8b",
        )


def _legend_handles() -> list[Any]:
    handles: list[Any] = [
        Patch(facecolor=SUBJECT_COLOR, edgecolor="black", label="Subject (S)"),
        Patch(facecolor=_opponent_color(0), edgecolor="black", label="Opponent (numbered)"),
        Patch(facecolor=OTHER_COLOR, edgecolor="#424242", alpha=0.65, label="Other agent"),
        Patch(facecolor="#cfd8dc", edgecolor="#424242", label="Vehicle (box)"),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=7,
            markerfacecolor="#cfd8dc",
            markeredgecolor="#263238",
            label="Pedestrian (circle)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markersize=7,
            markerfacecolor="#cfd8dc",
            markeredgecolor="#263238",
            label="Cyclist (diamond)",
        ),
        Line2D(
            [0],
            [0],
            marker="h",
            linestyle="none",
            markersize=7,
            markerfacecolor="#cfd8dc",
            markeredgecolor="#263238",
            label="Other type (hexagon)",
        ),
        Line2D([0], [0], color="#263238", lw=1.5, ls="-", label="Past 2 s (solid)"),
        Line2D([0], [0], color="#263238", lw=1.3, ls=(0, (4, 3)), label="Future (dashed)"),
        Line2D(
            [0],
            [0],
            color=LANE_COLOR,
            lw=1.2,
            marker=">",
            markersize=6,
            label="Lane centerline + direction",
        ),
        Line2D([0], [0], color=ROAD_EDGE_COLOR, lw=1.6, label="Road edge"),
        Line2D([0], [0], color=ROAD_LINE_COLOR, lw=1.0, label="Road line"),
        Patch(facecolor="#b3e5fc", edgecolor="#0288d1", label="Crosswalk"),
        Patch(facecolor="#ffe0b2", edgecolor="#ef6c00", label="Driveway"),
        Line2D(
            [0],
            [0],
            marker="8",
            linestyle="none",
            markersize=8,
            markerfacecolor="#c62828",
            markeredgecolor="black",
            label="Stop sign",
        ),
    ]
    for state in (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8):
        glyph = signal_glyph(state)
        handles.append(
            Line2D(
                [0],
                [0],
                marker=glyph.marker,
                linestyle="none",
                markersize=7.5 if glyph.kind != "arrow" else 8.5,
                markerfacecolor=glyph.facecolor,
                markeredgecolor=glyph.edgecolor,
                markeredgewidth=1.4,
                label=glyph.label,
            )
        )
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=9.0,
            markerfacecolor="none",
            markeredgecolor="#212121",
            markeredgewidth=1.4,
            label="signal: imputed (ringed; arrow/round not distinguishable)",
        )
    )
    return handles


def _subject_reference_step(
    scenario: Scenario, subject: int, t0: int, t1: int
) -> int:
    """First valid step in the period (else nearest valid step overall)."""
    agents = scenario.agents
    valid = (
        np.asarray(agents.valid[subject], dtype=bool)
        & np.isfinite(agents.xy[subject]).all(axis=-1)
        & np.isfinite(agents.heading[subject])
    )
    in_range = np.flatnonzero(valid[t0 : t1 + 1]) + t0
    if in_range.size:
        return int(in_range[0])
    overall = np.flatnonzero(valid)
    if not overall.size:
        raise ValueError("subject has no valid positions to centre panels on")
    return int(overall[0])


def _panel_tick_step(half: float) -> float:
    return 20.0 if half >= 30.0 else max(5.0, round(half / 2.0 / 5.0) * 5.0)


def _closest_approach_step(
    scenario: Scenario, subject: int, opponent: int, t0: int, t1: int
) -> int | None:
    dist = body_distance_series(scenario.agents, subject, opponent, t0, t1)
    values = dist[t0 : t1 + 1]
    finite = np.isfinite(values)
    if not np.any(finite):
        return None
    min_val = float(np.min(values[finite]))
    near = np.flatnonzero(finite & (values <= min_val + 0.05)) + t0
    runs = _steps_to_runs([int(v) for v in near.tolist()])
    if not runs:
        return None
    arg_step = int(t0 + int(np.nanargmin(values)))
    chosen = runs[0]
    for run in runs:
        if run[0] <= arg_step <= run[1]:
            chosen = run
            break
    return int((chosen[0] + chosen[1]) // 2)


def _default_panel_steps(
    scenario: Scenario,
    subject: int,
    opponents: Sequence[int],
    t0: int,
    t1: int,
    n_panels: int,
) -> list[int]:
    """Evenly spaced panels plus panels bracketing the closest approach."""
    n = max(1, int(n_panels))
    if n == 1:
        return [int(round((t0 + t1) / 2.0))]
    base = sorted(
        set(int(round(v)) for v in np.linspace(t0, t1, n))
    )
    # Fill missing count if linspace rounding collapsed steps.
    while len(base) < n and len(base) < t1 - t0 + 1:
        gaps = [(base[i + 1] - base[i], i) for i in range(len(base) - 1)]
        if not gaps:
            break
        _, i = max(gaps)
        mid = (base[i] + base[i + 1]) // 2
        if mid in base:
            break
        base.append(mid)
        base.sort()
    if not opponents or n < 4:
        return base

    closest_candidates: list[tuple[float, int]] = []
    for opp in opponents:
        step = _closest_approach_step(scenario, subject, opp, t0, t1)
        if step is None:
            continue
        dist_series = body_distance_series(scenario.agents, subject, opp, t0, t1)
        value = dist_series[step]
        if not math.isfinite(float(value)):
            value = math.inf
        closest_candidates.append((float(value), step))
    if not closest_candidates:
        return base
    closest_candidates.sort(key=lambda item: (item[0], item[1]))
    tm = closest_candidates[0][1]
    delta = max(1, int(round(0.5 / DT)))  # 0.5 s before/after closest approach
    before = max(t0, tm - delta)
    after = min(t1, tm + delta)
    selected: set[int] = {t0, t1, before, after}
    if len(selected) > n:
        essential = sorted({t0, t1, before, after})[:n]
        return essential
    while len(selected) < n:
        ordered = sorted(selected)
        gaps = [
            (ordered[i + 1] - ordered[i], ordered[i], ordered[i + 1])
            for i in range(len(ordered) - 1)
        ]
        gaps = [g for g in gaps if g[2] - g[1] > 1]
        if not gaps:
            for candidate in base:
                if candidate not in selected:
                    selected.add(candidate)
                    break
            else:
                break
            continue
        _, a, b = max(gaps, key=lambda item: (item[0], -item[1]))
        mid = (a + b) // 2
        if mid in selected:
            break
        selected.add(mid)
    return sorted(selected)


def _fixed_frame_layout(
    scenario: Scenario,
    subject: int,
    opponents: Sequence[int],
    t0: int,
    t1: int,
    style: VizStyle,
) -> dict[str, Any]:
    """Compute the shared fixed-frame center/heading/range.

    The frame keeps the subject's initial heading pointing up and fits the
    subject path plus opponent positions during close time.  When the needed
    half extent exceeds the configured maximum, panels pan with the subject
    (translation only, same heading).
    """
    agents = scenario.agents
    ref_step = _subject_reference_step(scenario, subject, t0, t1)
    center0 = np.asarray(agents.xy[subject, ref_step], dtype=np.float64)
    h0 = float(agents.heading[subject, ref_step])
    steps = np.arange(N_STEPS)
    subj_mask = (
        np.asarray(agents.valid[subject], dtype=bool)
        & np.isfinite(agents.xy[subject]).all(axis=-1)
        & np.isfinite(agents.heading[subject])
        & (steps >= t0)
        & (steps <= t1)
    )
    point_blocks: list[np.ndarray] = []
    if np.any(subj_mask):
        point_blocks.append(np.asarray(agents.xy[subject][subj_mask], dtype=np.float64))
    else:
        point_blocks.append(center0.reshape(1, 2))

    for opp in opponents:
        opp_valid = (
            np.asarray(agents.valid[opp], dtype=bool)
            & np.isfinite(agents.xy[opp]).all(axis=-1)
        )
        both = subj_mask & opp_valid
        if not np.any(both):
            continue
        subj_xy = np.asarray(agents.xy[subject], dtype=np.float64)
        opp_xy = np.asarray(agents.xy[opp], dtype=np.float64)
        dist = np.linalg.norm(subj_xy - opp_xy, axis=1)
        close = both & (dist <= style.fixed_opponent_close_m)
        if not np.any(close):
            idx_both = np.flatnonzero(both)
            j = int(idx_both[int(np.argmin(dist[idx_both]))])
            close = np.zeros(N_STEPS, dtype=bool)
            close[j] = True
        point_blocks.append(opp_xy[close])

    points = np.concatenate(point_blocks, axis=0)
    panel_pts = world_to_panel_frame(points, center0, h0)
    mins = np.min(panel_pts, axis=0)
    maxs = np.max(panel_pts, axis=0)
    mid_panel = 0.5 * (mins + maxs)
    needed = float(np.max(maxs - mins) * 0.5) + style.fixed_margin_m
    max_half = float(style.fixed_max_half_range_m)
    min_half = float(style.fixed_min_half_range_m)
    if needed <= max_half:
        half = max(min_half, min(max_half, math.ceil(needed)))
        center_fixed = panel_to_world_frame(mid_panel.reshape(1, 2), center0, h0)[0]
        return {
            "center": center_fixed,
            "heading": h0,
            "half_range_m": float(half),
            "panned": False,
            "reference_step": ref_step,
        }
    return {
        "center": center0,
        "heading": h0,
        "half_range_m": max_half,
        "panned": True,
        "reference_step": ref_step,
    }


def build_render_figure(
    scenario: Scenario,
    subject: int,
    opponents: Sequence[int] = (),
    *,
    t_range: Sequence[int] | None = None,
    style: VizStyle | None = None,
    panel_times: Sequence[int] | None = None,
    frame: str = "fixed",
    signal_view: Any | None = None,
) -> tuple[Figure, dict[str, Any]]:
    """Build the rendering figure and return it with measurement metadata.

    Most callers use :func:`render_case`; this helper exposes the figure and
    per-panel metadata (e.g. which boxes were drawn at invalid steps) for tests.

    ``frame="fixed"`` (default) keeps the subject's heading at the start of the
    period pointing up in every panel and uses the same map range in every panel
    unless a high-speed path exceeds the maximum range, in which case panels pan
    with the subject without rotating.  ``frame="subject"`` is the legacy
    per-panel subject-centred rotation.
    """
    if frame not in ("fixed", "subject"):
        raise ValueError(f"frame must be 'fixed' or 'subject', got {frame!r}")
    style = style or VizStyle()
    t0, t1 = _normalize_t_range(t_range)
    subject = _validate_agent_index(scenario, subject, "subject")
    opponents = resolve_opponents(
        scenario,
        subject,
        opponents,
        t_range=(t0, t1),
        max_auto=style.auto_opponent_max,
        auto_range_m=style.auto_opponent_range_m,
        auto_stopped_speed_mps=style.auto_stopped_speed_mps,
        auto_no_cross_penalty_s=style.auto_no_cross_penalty_s,
        auto_stopped_penalty_s=style.auto_stopped_penalty_s,
        auto_path_tol_m=style.auto_path_tol_m,
    )
    opponent_map = {idx: k for k, idx in enumerate(opponents, start=1)}

    if panel_times is None:
        panel_steps = _default_panel_steps(
            scenario, subject, opponents, t0, t1, int(style.n_panels)
        )
    else:
        panel_steps = [int(v) for v in panel_times]
        if not panel_steps:
            raise ValueError("panel_times must not be empty")
        if len(panel_steps) > 6:
            raise ValueError("at most 6 panel_times are supported by the 2x3 layout")
        for step in panel_steps:
            if not (0 <= step < N_STEPS):
                raise ValueError(f"panel time {step} out of range 0..{N_STEPS - 1}")

    if int(style.n_panels) < 1:
        raise ValueError("n_panels must be positive")

    fixed_layout: dict[str, Any] | None = None
    if frame == "fixed":
        fixed_layout = _fixed_frame_layout(
            scenario, subject, opponents, t0, t1, style
        )

    with mpl.rc_context(_MUTED_RC):
        fig = Figure(figsize=style.figsize, dpi=style.dpi, facecolor="white")
        FigureCanvasAgg(fig)
        n_panels = len(panel_steps)
        ncols = 3 if n_panels > 1 else 1
        nrows = 2 if n_panels > 3 else 1
        gs = fig.add_gridspec(
            nrows + 2,
            ncols,
            height_ratios=[1.0] * nrows + [0.54, 0.24],
            hspace=0.20,
            wspace=0.09,
            left=0.032,
            right=0.992,
            top=0.968,
            bottom=0.012,
        )

        agents = scenario.agents
        # Subject reference for centres when invalid at a panel step.
        subject_valid_steps = np.flatnonzero(
            np.asarray(agents.valid[subject], dtype=bool)
            & np.isfinite(agents.xy[subject]).all(axis=-1)
            & np.isfinite(agents.heading[subject])
        )
        if subject_valid_steps.size == 0:
            raise ValueError("subject has no valid positions to centre panels on")
        valid_step_set = set(subject_valid_steps.tolist())

        def nearest_valid_step(step: int) -> int:
            if step in valid_step_set:
                return step
            return int(subject_valid_steps[np.argmin(np.abs(subject_valid_steps - step))])

        panel_infos: list[dict[str, Any]] = []
        for p_idx, step in enumerate(panel_steps):
            row = p_idx // ncols
            col = p_idx % ncols
            ax = fig.add_subplot(gs[row, col])
            if frame == "fixed" and fixed_layout is not None:
                heading = float(fixed_layout["heading"])
                half = float(fixed_layout["half_range_m"])
                if fixed_layout["panned"]:
                    center_step = nearest_valid_step(step)
                    center = np.asarray(agents.xy[subject, center_step], dtype=np.float64)
                else:
                    center = np.asarray(fixed_layout["center"], dtype=np.float64)
            else:
                center_step = nearest_valid_step(step)
                center = np.asarray(agents.xy[subject, center_step], dtype=np.float64)
                heading = float(agents.heading[subject, center_step])
                half = float(style.half_range_m)
            panel_style = replace(style, half_range_m=half)
            panel_infos.append(
                _draw_panel(
                    ax,
                    scenario,
                    subject,
                    opponent_map,
                    step,
                    center,
                    heading,
                    panel_style,
                    t0,
                    t1,
                    signal_view,
                )
            )
        # Hide unused map axes if fewer than 6 panels were requested.
        used = nrows * ncols
        for p_idx in range(n_panels, used):
            ax = fig.add_subplot(gs[p_idx // ncols, p_idx % ncols])
            ax.axis("off")

        graph_gs = gs[nrows, :].subgridspec(1, 2, wspace=0.12)
        ax_speed = fig.add_subplot(graph_gs[0, 0])
        ax_dist = fig.add_subplot(graph_gs[0, 1])
        _plot_graphs(ax_speed, ax_dist, scenario, subject, opponents, t0, t1, panel_steps)

        legend_ax = fig.add_subplot(gs[nrows + 1, :])
        legend_ax.axis("off")
        legend_ax.legend(
            handles=_legend_handles(),
            loc="center",
            ncol=6,
            fontsize=6.7,
            frameon=False,
            borderaxespad=0.0,
            handlelength=1.7,
            columnspacing=1.0,
            labelspacing=0.35,
        )

        first_half = (
            float(panel_infos[0]["half_range_m"])
            if panel_infos
            else float(style.half_range_m)
        )
        tick_step = _panel_tick_step(first_half)
        if frame == "fixed":
            frame_txt = (
                "fixed frame, up = subject heading at start, panels pan with subject"
                if fixed_layout is not None and fixed_layout["panned"]
                else "fixed frame, up = subject heading at start, same map range"
            )
        else:
            frame_txt = "subject-centred, up = subject heading"
        fig.suptitle(
            f"Scenario {scenario.scenario_id}  |  subject agent id {int(agents.ids[subject])}  |  "
            f"panels: {frame_txt}, grid = {tick_step:g} m",
            fontsize=11.0,
            fontweight="bold",
            y=0.989,
        )
        fig.canvas.draw()

    info = {
        "subject": subject,
        "opponents": opponents,
        "t_range": (t0, t1),
        "panel_steps": panel_steps,
        "panels": panel_infos,
        "frame": frame,
        "half_range_m": first_half,
        "panned": bool(fixed_layout["panned"]) if fixed_layout is not None else False,
    }
    if fixed_layout is not None:
        info["reference_step"] = fixed_layout["reference_step"]
    return fig, info


def render_case(
    scenario: Scenario,
    subject: int,
    opponents: Sequence[int] = (),
    t_range: Sequence[int] | None = None,
    out_path: str | Path | None = None,
    style: VizStyle | None = None,
    panel_times: Sequence[int] | None = None,
    frame: str = "fixed",
    signal_view: Any | None = None,
    lane_track: Any | None = None,
) -> Path:
    """Render one case to a PNG and return its path.

    Args:
        scenario: Scenario in local coordinates.
        subject: Agent index (not track ID) of the subject.
        opponents: Opponent agent indices; empty selects nearby agents neutrally.
        t_range: Inclusive step range ``(start, end)`` in 0..90; default all.
        out_path: Output PNG path; defaults to ``case_<scenario_id>.png``.
        style: Optional :class:`VizStyle`.
        panel_times: Optional explicit panel step indices (up to 6).
        frame: ``"fixed"`` (default) or legacy ``"subject"``.
        signal_view: Optional source-aware :class:`womomine.signals.SignalView`.
        lane_track: Optional duck-typed LaneTrack (accepted for API symmetry
            with :func:`describe_case`; the drawing itself does not use it).
    """
    del lane_track  # kept in the signature so review sheets can pass both objects
    style = style or VizStyle()
    fig, _ = build_render_figure(
        scenario,
        subject,
        opponents,
        t_range=t_range,
        style=style,
        panel_times=panel_times,
        frame=frame,
        signal_view=signal_view,
    )
    if out_path is None:
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(scenario.scenario_id))
        path = Path(f"case_{safe}.png")
    else:
        path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(_MUTED_RC):
        fig.savefig(path, format="png", dpi=style.dpi, facecolor="white")
    return path


# ---------------------------------------------------------------------------
# Text description


def _fmt(value: float | None, digits: int = 2) -> str:
    if value is None or not isinstance(value, (int, float, np.floating, np.integer)):
        return "—"
    v = float(value)
    if not math.isfinite(v):
        return "—"
    if digits == 0:
        return f"{v:.0f}"
    return f"{v:.{digits}f}"


def _sample_steps(t0: int, t1: int, every: int) -> list[int]:
    if every <= 1:
        return list(range(t0, t1 + 1))
    steps = list(range(t0, t1 + 1, every))
    if steps[-1] != t1:
        steps.append(t1)
    return steps


def _cumulative_heading_change(heading: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(len(heading), np.nan, dtype=np.float64)
    idx = np.flatnonzero(valid & np.isfinite(heading))
    if idx.size == 0:
        return out
    total = 0.0
    out[idx[0]] = 0.0
    prev = float(heading[idx[0]])
    for j in idx[1:]:
        cur = float(heading[j])
        total += _wrap_rad(cur - prev)
        out[j] = total
        prev = cur
    return out


def _desc_points(agents: Any, idx: int, origin: np.ndarray, h0: float) -> np.ndarray:
    xy = np.asarray(agents.xy[idx], dtype=np.float64)
    return world_to_describe_frame(xy, origin, h0)


def _run_linestrings(points: np.ndarray, valid: np.ndarray) -> list[tuple[LineString, int, int]]:
    out: list[tuple[LineString, int, int]] = []
    for a, b in _valid_runs(valid):
        if b > a and np.isfinite(points[a : b + 1]).all():
            out.append((LineString(points[a : b + 1]), a, b))
    return out


def _geometry_points(geom: BaseGeometry) -> list[tuple[float, float]]:
    if geom.is_empty:
        return []
    if isinstance(geom, Point):
        return [(float(geom.x), float(geom.y))]
    if isinstance(geom, MultiPoint):
        return [(float(p.x), float(p.y)) for p in geom.geoms]
    if isinstance(geom, LineString):
        mid = geom.interpolate(0.5, normalized=True)
        return [(float(mid.x), float(mid.y))]
    if isinstance(geom, MultiLineString):
        out: list[tuple[float, float]] = []
        for part in geom.geoms:
            out.extend(_geometry_points(part))
        return out
    if hasattr(geom, "geoms"):
        out = []
        for part in geom.geoms:  # type: ignore[attr-defined]
            out.extend(_geometry_points(part))
        return out
    return [(float(geom.centroid.x), float(geom.centroid.y))]


def _arrival_time_at_point(
    points: np.ndarray, valid: np.ndarray, target: np.ndarray, tol_m: float
) -> float | None:
    """Interpolated time (s) when a trajectory passes closest to ``target``."""
    best: tuple[float, float] | None = None  # (distance, time)
    for a, b in _valid_runs(valid):
        if b <= a:
            continue
        for i in range(a, b):
            p0 = points[i]
            p1 = points[i + 1]
            seg = p1 - p0
            l2 = float(seg @ seg)
            if l2 <= 1e-12:
                continue
            u = float((target - p0) @ seg / l2)
            u_clamped = min(1.0, max(0.0, u))
            closest = p0 + u_clamped * seg
            dist = float(np.linalg.norm(closest - target))
            if dist <= tol_m:
                t_sec = (i + u_clamped) * DT
                if best is None or dist < best[0] - 1e-9 or (
                    abs(dist - best[0]) <= 1e-9 and t_sec < best[1]
                ):
                    best = (dist, t_sec)
    if best is None:
        # Fallback to the nearest valid sample if it is very close.
        good = np.flatnonzero(valid)
        if good.size == 0:
            return None
        d = np.linalg.norm(points[good] - target[None, :], axis=1)
        j = int(np.argmin(d))
        if float(d[j]) <= tol_m:
            return float(good[j]) * DT
        return None
    return float(best[1])


def _nearest_lane_per_step(
    lane_index: _LaneIndex, xy: np.ndarray, valid: np.ndarray
) -> list[tuple[int, float, float] | None]:
    result: list[tuple[int, float, float] | None] = []
    for step in range(N_STEPS):
        if bool(valid[step]) and np.isfinite(xy[step]).all():
            result.append(lane_index.query(xy[step]))
        else:
            result.append(None)
    return result


def _describe_subject_section(
    scenario: Scenario,
    subject: int,
    t0: int,
    t1: int,
    origin: np.ndarray,
    h0: float,
    lane_index: _LaneIndex,
    lane_per_step: list[tuple[int, float, float] | None],
    config: DescribeConfig,
) -> tuple[str, list[int]]:
    agents = scenario.agents
    valid = np.asarray(agents.valid[subject], dtype=bool) & np.isfinite(agents.xy[subject]).all(axis=-1)
    speed = _speed_series(agents, subject)
    accel = kinematics.longitudinal_acceleration(agents)[subject].astype(np.float64)
    heading_change = np.degrees(_cumulative_heading_change(
        np.asarray(agents.heading[subject], dtype=np.float64), valid
    ))
    sample_steps = _sample_steps(t0, t1, config.sample_steps)

    lines: list[str] = []
    lines.append(
        "■ 主体の時間変化（0.5秒ごと; +x=開始時の進行方向、+y=左、角度は反時計回り正、deg）"
    )
    lines.append("|時刻s|速さm/s|加速度m/s²|累積向き変化deg|最寄りレーンの向きdeg/ID|")
    lines.append("|---|---|---|---|---|")
    for step in sample_steps:
        t = step * DT
        if not valid[step]:
            lines.append(f"|{t:.1f}|—|—|—|—|")
            continue
        lane = lane_per_step[step]
        if lane is None:
            lane_desc = "—"
        else:
            lane_id, lane_heading, _ = lane
            lane_desc = f"{_lane_heading_relative(lane_heading, h0):+.1f}/{lane_id}"
        hc = heading_change[step]
        if not math.isfinite(hc):
            hc = None
        lines.append(
            f"|{t:.1f}|{_fmt(speed[step])}|{_fmt(accel[step])}|{_fmt(hc, 1)}|{lane_desc}|"
        )
    return "\n".join(lines), sample_steps


def _describe_opponent_section(
    scenario: Scenario,
    subject: int,
    opponent: int,
    number: int,
    t0: int,
    t1: int,
    origin: np.ndarray,
    h0: float,
    subj_points: np.ndarray,
    subj_valid: np.ndarray,
    config: DescribeConfig,
) -> str:
    agents = scenario.agents
    valid = np.asarray(agents.valid[opponent], dtype=bool) & np.isfinite(agents.xy[opponent]).all(axis=-1)
    opp_points = _desc_points(agents, opponent, origin, h0)
    opp_speed = _speed_series(agents, opponent)
    opp_heading = np.asarray(agents.heading[opponent], dtype=np.float64)
    subj_heading = np.asarray(agents.heading[subject], dtype=np.float64)
    dist_series = body_distance_series(agents, subject, opponent, t0, t1)
    finite_dists = dist_series[t0 : t1 + 1]
    if np.any(np.isfinite(finite_dists)):
        j = int(np.nanargmin(finite_dists))
        min_dist_t = float((t0 + j) * DT)
        min_dist = float(finite_dists[j])
    else:
        min_dist_t = math.nan
        min_dist = math.nan

    lines: list[str] = []
    kind_name = _AGENT_TYPE_JA.get(int(agents.types[opponent]), f"種別{int(agents.types[opponent])}")
    length = float(agents.size[opponent, 0])
    width = float(agents.size[opponent, 1])
    lines.append(
        f"■ 相手{number}: ID {int(agents.ids[opponent])}、{kind_name}、"
        f"長さ {length:.2f} m・幅 {width:.2f} m"
    )
    obs_steps = int(np.sum(valid[t0 : t1 + 1]))
    lines.append(
        f"・有効観測 {obs_steps}/{t1 - t0 + 1} ステップ、車体間最短 {_fmt(min_dist)} m"
        f"（{_fmt(min_dist_t, 1)} s）。"
    )

    # Path intersection and arrival times
    subj_runs = _run_linestrings(subj_points, subj_valid)
    opp_runs = _run_linestrings(opp_points, valid)
    if not subj_runs:
        lines.append("・主体の有効な観測軌跡（2点以上の連続区間）がないため、経路交差は算出できない。")
    elif not opp_runs:
        lines.append("・相手の有効な観測軌跡（2点以上の連続区間）がないため、経路交差は算出できない。")
    else:
        intersection_pts: list[np.ndarray] = []
        for s_line, _, _ in subj_runs:
            for o_line, _, _ in opp_runs:
                if not s_line.intersects(o_line):
                    continue
                geom = s_line.intersection(o_line)
                for px, py in _geometry_points(geom):
                    candidate = np.array([px, py], dtype=np.float64)
                    if all(float(np.linalg.norm(candidate - old)) > 0.3 for old in intersection_pts):
                        intersection_pts.append(candidate)
        if intersection_pts:
            intersection_pts.sort(key=lambda p: (p[0], p[1]))
            shown = intersection_pts[: config.max_intersection_points]
            lines.append(
                f"・観測軌跡（連続有効時刻の折れ線）は交差: {len(intersection_pts)}点"
                "（到着時刻は折れ線への最近接点を線形補間）。"
            )
            for j, pt in enumerate(shown, start=1):
                t_subj = _arrival_time_at_point(subj_points, subj_valid, pt, config.path_point_tol_m)
                t_opp = _arrival_time_at_point(opp_points, valid, pt, config.path_point_tol_m)
                t_subj_txt = "算出不可" if t_subj is None else f"{t_subj:.2f} s（ステップ{t_subj / DT:.1f}相当）"
                t_opp_txt = "算出不可" if t_opp is None else f"{t_opp:.2f} s（ステップ{t_opp / DT:.1f}相当）"
                lines.append(
                    f"  交点{j}: (x,y)=({pt[0]:.2f},{pt[1]:.2f}) m、"
                    f"主体到着 {t_subj_txt}、相手到着 {t_opp_txt}。"
                )
            if len(intersection_pts) > len(shown):
                lines.append(f"  （他 {len(intersection_pts) - len(shown)} 点の交差あり。）")
        else:
            s_all = MultiLineString([line for line, _, _ in subj_runs]) if len(subj_runs) > 1 else subj_runs[0][0]
            o_all = MultiLineString([line for line, _, _ in opp_runs]) if len(opp_runs) > 1 else opp_runs[0][0]
            lines.append(
                f"・観測軌跡は交差しない（軌跡間の最短距離 {float(s_all.distance(o_all)):.2f} m）。"
            )

    lines.append(
        "・表（0.5秒ごと; 相対位置=相手−主体で+xが前・+yが左、車体間=矩形間最短、向き差=相手−主体、—=無効）"
    )
    lines.append("|時刻s|前後m|左右m|速さm/s|車体間m|向き差deg|")
    lines.append("|---|---|---|---|---|---|")
    for step in _sample_steps(t0, t1, config.sample_steps):
        t = step * DT
        if not valid[step]:
            lines.append(f"|{t:.1f}|—|—|—|—|—|")
            continue
        if not subj_valid[step]:
            lines.append(f"|{t:.1f}|—|—|{_fmt(opp_speed[step])}|—|—|")
            continue
        rel = opp_points[step] - subj_points[step]
        dist = body_distance_at(agents, subject, opponent, step)
        h_diff = _wrap_deg(math.degrees(float(opp_heading[step] - subj_heading[step])))
        lines.append(
            f"|{t:.1f}|{rel[0]:+.2f}|{rel[1]:+.2f}|{_fmt(opp_speed[step])}|"
            f"{_fmt(dist)}|{h_diff:+.1f}|"
        )
    return "\n".join(lines)


def _polygon_path_times(
    points: np.ndarray,
    valid: np.ndarray,
    polygon: Polygon,
    t0: int,
    t1: int,
) -> list[tuple[int, int]]:
    inside_steps: list[int] = []
    for step in range(t0, t1 + 1):
        if not bool(valid[step]):
            continue
        pt = np.asarray(points[step], dtype=np.float64)
        if np.isfinite(pt).all() and polygon.covers(Point(float(pt[0]), float(pt[1]))):
            inside_steps.append(step)
    return _steps_to_runs(inside_steps)


def _steps_to_runs(steps: list[int]) -> list[tuple[int, int]]:
    if not steps:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = steps[0]
    for s in steps[1:]:
        if s == prev + 1:
            prev = s
        else:
            runs.append((start, prev))
            start = prev = s
    runs.append((start, prev))
    return runs


def _format_step_runs(runs: list[tuple[int, int]]) -> str:
    parts = []
    for a, b in runs:
        ta, tb = a * DT, b * DT
        if a == b:
            parts.append(f"{ta:.1f} s（ステップ{a}）")
        else:
            parts.append(f"{ta:.1f}〜{tb:.1f} s（ステップ{a}〜{b}）")
    return "、".join(parts)


def _describe_map_section(
    scenario: Scenario,
    subject: int,
    t0: int,
    t1: int,
    origin: np.ndarray,
    h0: float,
    lane_per_step: list[tuple[int, float, float] | None],
    config: DescribeConfig,
) -> str:
    agents = scenario.agents
    map_data = scenario.map
    valid = np.asarray(agents.valid[subject], dtype=bool) & np.isfinite(agents.xy[subject]).all(axis=-1)
    xy = np.asarray(agents.xy[subject], dtype=np.float64)
    subj_runs = _run_linestrings(xy, valid)

    lines: list[str] = []
    lines.append("■ 地図と経路の事実")
    lines.append(
        f"・地図要素数: レーン {len(map_data.lanes)}、横断歩道 {len(map_data.crosswalks)}、"
        f"停止標識 {len(map_data.stop_signs)}、私道 {len(map_data.driveways)}、"
        f"道路端 {len(map_data.road_edges)}、道路線 {len(map_data.road_lines)}。"
    )

    # Crosswalks crossed by the subject path (centre inside polygon)
    crossed_crosswalks: list[str] = []
    for cid in sorted(map_data.crosswalks):
        poly_pts = np.asarray(map_data.crosswalks[cid], dtype=np.float64).reshape(-1, 2)
        if len(poly_pts) < 3:
            continue
        poly = Polygon(poly_pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        runs = _polygon_path_times(xy, valid, poly, t0, t1)
        line_hit = False
        if not runs and subj_runs:
            for line, _, _ in subj_runs:
                if line.intersects(poly):
                    line_hit = True
                    break
        if runs:
            crossed_crosswalks.append(
                f"横断歩道ID {cid}: 主体中心が多角形内にある時間 {_format_step_runs(runs)}"
            )
        elif line_hit:
            crossed_crosswalks.append(
                f"横断歩道ID {cid}: 観測軌跡の線分が多角形と交差（中心が内側に入る観測時刻なし）"
            )
    if crossed_crosswalks:
        lines.append("・主体の経路が通る横断歩道: " + " / ".join(crossed_crosswalks) + "。")
    else:
        lines.append("・主体の経路が通る（中心が多角形内に入る、または軌跡が交差する）横断歩道: なし。")

    # Driveways crossed
    crossed_driveways: list[str] = []
    for did in sorted(map_data.driveways):
        poly_pts = np.asarray(map_data.driveways[did], dtype=np.float64).reshape(-1, 2)
        if len(poly_pts) < 3:
            continue
        poly = Polygon(poly_pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        runs = _polygon_path_times(xy, valid, poly, t0, t1)
        line_hit = any(line.intersects(poly) for line, _, _ in subj_runs) if subj_runs else False
        if runs:
            crossed_driveways.append(
                f"私道ID {did}: 主体中心が多角形内にある時間 {_format_step_runs(runs)}"
            )
        elif line_hit:
            crossed_driveways.append(f"私道ID {did}: 観測軌跡の線分が多角形と交差")
    if crossed_driveways:
        lines.append("・主体の経路が通る私道: " + " / ".join(crossed_driveways) + "。")
    else:
        lines.append("・主体の経路が通る（多角形内に入る、または軌跡が交差する）私道: なし。")

    # Stop signs near the subject path
    near_signs: list[tuple[float, int, int]] = []
    if map_data.stop_signs:
        good_steps = np.flatnonzero(valid)
        for s_idx, sign in enumerate(map_data.stop_signs):
            pos = np.asarray(sign.position, dtype=np.float64).reshape(2)
            if good_steps.size == 0 or not np.isfinite(pos).all():
                continue
            d = np.linalg.norm(xy[good_steps] - pos[None, :], axis=1)
            j = int(np.argmin(d))
            dist = float(d[j])
            step = int(good_steps[j])
            if dist <= config.stop_sign_near_m:
                near_signs.append((dist, step, s_idx))
    if not map_data.stop_signs:
        lines.append("・停止標識: 地図に記録なし。")
    elif near_signs:
        near_signs.sort(key=lambda item: (item[0], item[1], item[2]))
        parts = []
        for dist, step, s_idx in near_signs[:4]:
            sign = map_data.stop_signs[s_idx]
            lane_ids = [int(v) for v in sign.lane_ids]
            lane_at = lane_per_step[step]
            match_txt = "最寄りレーン取得不可"
            if lane_at is not None:
                match_txt = (
                    f"最寄りレーンID {lane_at[0]} は対象レーンに含まれる"
                    if lane_at[0] in lane_ids
                    else f"最寄りレーンID {lane_at[0]} は対象レーンに含まれない"
                )
            parts.append(
                f"停止標識（対象レーンID {lane_ids}、位置は地図座標）から主体の観測位置までの最短距離 "
                f"{dist:.2f} m（時刻 {step * DT:.1f} s、ステップ{step}）、{match_txt}"
            )
        lines.append(
            f"・停止標識 {len(map_data.stop_signs)} 基のうち{config.stop_sign_near_m:g} m以内にあるもの: "
            + " / ".join(parts)
            + (f" / 他 {len(near_signs) - min(4, len(near_signs))} 基。" if len(near_signs) > 4 else "。")
        )
    else:
        # report closest sign distance
        best = None
        good_steps = np.flatnonzero(valid)
        if good_steps.size:
            for sign in map_data.stop_signs:
                pos = np.asarray(sign.position, dtype=np.float64).reshape(2)
                if not np.isfinite(pos).all():
                    continue
                d = np.linalg.norm(xy[good_steps] - pos[None, :], axis=1)
                j = int(np.argmin(d))
                cand = (float(d[j]), int(good_steps[j]))
                if best is None or cand[0] < best[0]:
                    best = cand
        if best is not None:
            lines.append(
                f"・停止標識 {len(map_data.stop_signs)} 基のうち{config.stop_sign_near_m:g} m以内にあるもの: なし"
                f"（最短距離 {best[0]:.2f} m、時刻 {best[1] * DT:.1f} s）。"
            )
        else:
            lines.append(f"・停止標識 {len(map_data.stop_signs)} 基のうち近傍算出可能なもの: なし。")

    # Lane branching / merging along the subject's nearest lanes
    lane_seq: list[int] = []
    for lane in lane_per_step[t0 : t1 + 1]:
        if lane is not None and (not lane_seq or lane_seq[-1] != lane[0]):
            lane_seq.append(lane[0])
    branch_parts: list[str] = []
    merge_parts: list[str] = []
    for lid in lane_seq:
        lane = map_data.lanes.get(lid)
        if lane is None:
            continue
        if len(lane.exit_lanes) > 1:
            branch_parts.append(f"レーンID {lid} の出口レーンは {sorted(lane.exit_lanes)}（{len(lane.exit_lanes)}方向）")
        if len(lane.entry_lanes) > 1:
            merge_parts.append(f"レーンID {lid} の入口レーンは {sorted(lane.entry_lanes)}（{len(lane.entry_lanes)}本）")
    unique_lanes = []
    for lid in lane_seq:
        if lid not in unique_lanes:
            unique_lanes.append(lid)
    if branch_parts or merge_parts:
        txt = "・分岐・合流: 主体が期間内に最寄りとしたレーンID " + str(unique_lanes) + "。"
        if branch_parts:
            txt += "分岐あり（" + " / ".join(branch_parts) + "）。"
        else:
            txt += "複数出口の分岐なし。"
        if merge_parts:
            txt += "合流あり（" + " / ".join(merge_parts) + "）。"
        else:
            txt += "複数入口の合流なし。"
        lines.append(txt)
    elif unique_lanes:
        lines.append(
            f"・分岐・合流: 主体が期間内に最寄りとしたレーンID {unique_lanes} に、"
            "複数出口の分岐はなく、複数入口の合流もない。"
        )
    else:
        lines.append("・分岐・合流: 最寄りレーンを取得できないため算出不可。")

    return "\n".join(lines)


def describe_case(
    scenario: Scenario,
    subject: int,
    opponents: Sequence[int] = (),
    t_range: Sequence[int] | None = None,
    config: DescribeConfig | None = None,
    *,
    lane_track: Any | None = None,
    signal_view: Any | None = None,
) -> str:
    """Return a measurement-only Japanese description (at most 4,500 chars).

    ``lane_track`` is an optional duck-typed :class:`womomine.lanes.LaneTrack`
    whose ordered lane sequence identifies the subject's entry/connector lanes.
    ``signal_view`` is an optional :class:`womomine.signals.SignalView`; when
    present, recorded and imputed signal values are labelled separately.
    """
    config = config or DescribeConfig()
    t0, t1 = _normalize_t_range(t_range)
    subject = _validate_agent_index(scenario, subject, "subject")
    opponents = resolve_opponents(
        scenario,
        subject,
        opponents,
        t_range=(t0, t1),
        max_auto=config.auto_opponent_max,
        auto_range_m=config.auto_opponent_range_m,
    )
    agents = scenario.agents

    valid_subject_all = np.asarray(agents.valid[subject], dtype=bool) & np.isfinite(
        agents.xy[subject]
    ).all(axis=-1)
    subj_valid = valid_subject_all
    valid_range_steps = np.flatnonzero(valid_subject_all[t0 : t1 + 1]) + t0
    if valid_range_steps.size == 0:
        valid_all_steps = np.flatnonzero(valid_subject_all)
        if valid_all_steps.size == 0:
            raise ValueError("subject has no valid positions")
        start_step = int(valid_all_steps[0])
    else:
        start_step = int(valid_range_steps[0])
    origin = np.asarray(agents.xy[subject, start_step], dtype=np.float64)
    h0 = float(agents.heading[subject, start_step])
    subj_points = world_to_describe_frame(
        np.asarray(agents.xy[subject], dtype=np.float64), origin, h0
    )
    lane_index = _LaneIndex(scenario.map)
    lane_per_step = _nearest_lane_per_step(lane_index, np.asarray(agents.xy[subject], dtype=np.float64), valid_subject_all)

    kind = int(agents.types[subject])
    kind_name = _AGENT_TYPE_JA.get(kind, f"種別{kind}")
    length = float(agents.size[subject, 0])
    width = float(agents.size[subject, 1])
    n_valid_range = int(np.sum(valid_subject_all[t0 : t1 + 1]))
    invalid_ranges = _steps_to_runs(
        [s for s in range(t0, t1 + 1) if not bool(valid_subject_all[s])]
    )
    if invalid_ranges:
        invalid_txt = "無効区間 " + _format_step_runs(invalid_ranges)
    else:
        invalid_txt = "無効区間なし"

    lines: list[str] = []
    lines.append("■ 事例と座標系（測定値のみ。事実のみを記載）")
    lines.append(
        f"・シナリオ {scenario.scenario_id}（{scenario.split}/shard {scenario.shard}/index "
        f"{scenario.index}、current_time_index={scenario.current_time_index}）。"
    )
    lines.append(
        f"・期間 ステップ{t0}〜{t1}（{t0 * DT:.1f}〜{t1 * DT:.1f} s、0.1 s間隔）、"
        f"主体の有効観測 {n_valid_range}/{t1 - t0 + 1}、{invalid_txt}。"
    )
    lines.append(
        f"・主体: エージェント番号 {subject}（ID {int(agents.ids[subject])}）、{kind_name}、"
        f"長さ {length:.2f} m・幅 {width:.2f} m。ステップ{start_step}（{start_step * DT:.1f} s）の"
        "位置を原点、その時の進行方向を+x軸、左を+y軸とする。"
    )
    if not opponents:
        lines.append(
            f"・主要な相手: 期間内に主体から中心距離 {config.auto_opponent_range_m:g} m以内に"
            "近づく他エージェントはない（自動選択なし）。"
        )
    else:
        parts = []
        for k, idx in enumerate(opponents, start=1):
            o_kind = _AGENT_TYPE_JA.get(int(agents.types[idx]), f"種別{int(agents.types[idx])}")
            parts.append(
                f"相手{k}=エージェント番号 {idx}（ID {int(agents.ids[idx])}、{o_kind}、"
                f"長さ {float(agents.size[idx, 0]):.2f} m・幅 {float(agents.size[idx, 1]):.2f} m）"
            )
        lines.append("・主要な相手: " + " / ".join(parts) + "。")

    subject_text, _ = _describe_subject_section(
        scenario, subject, t0, t1, origin, h0, lane_index, lane_per_step, config
    )
    lines.append(subject_text)

    for k, idx in enumerate(opponents, start=1):
        lines.append(
            _describe_opponent_section(
                scenario,
                subject,
                idx,
                k,
                t0,
                t1,
                origin,
                h0,
                subj_points,
                subj_valid,
                config,
            )
        )

    lines.append(
        _describe_map_section(
            scenario, subject, t0, t1, origin, h0, lane_per_step, config
        )
    )
    lines.append(
        _describe_stop_section(
            scenario, subject, t0, t1, origin, h0, config
        )
    )
    lines.append(
        _describe_signal_section(
            scenario,
            subject,
            t0,
            t1,
            origin,
            h0,
            lane_index,
            lane_track,
            signal_view,
            config,
        )
    )
    text = "\n".join(lines)
    if len(text) > config.max_chars:
        # Keep the factual prefix sections and trim only the tail if an
        # unusually dense case would exceed the hard character bound.
        text = text[: config.max_chars - 2].rstrip() + "\n…"
    return text


# ---------------------------------------------------------------------------
# Review sheet


@dataclass(frozen=True)
class ReviewCase:
    """One case supplied to :func:`review_sheet`."""

    scenario: Scenario
    subject: int
    opponents: tuple[int, ...] = ()
    label: str = ""  # optional caller label; never written into the sheet
    lane_track: Any | None = None
    signal_view: Any | None = None
    render_key: str = ""  # optional cache identity; never written into the sheet


def _as_review_case(item: Any) -> ReviewCase:
    if isinstance(item, ReviewCase):
        return item
    if isinstance(item, Mapping):
        scenario = item["scenario"]
        subject = int(item["subject"])
        opponents = tuple(int(v) for v in item.get("opponents", ()))
        label = str(item.get("label", item.get("case_id", "")))
        return ReviewCase(
            scenario=scenario,
            subject=subject,
            opponents=opponents,
            label=label,
            lane_track=item.get("lane_track"),
            signal_view=item.get("signal_view"),
            render_key=str(item.get("render_key", "")),
        )
    if isinstance(item, (tuple, list)):
        if len(item) == 2:
            scenario, subject = item
            return ReviewCase(scenario=scenario, subject=int(subject))
        if len(item) == 3:
            scenario, subject, opponents = item
            return ReviewCase(
                scenario=scenario, subject=int(subject), opponents=tuple(int(v) for v in opponents)
            )
        if len(item) == 4:
            label, scenario, subject, opponents = item
            return ReviewCase(
                scenario=scenario,
                subject=int(subject),
                opponents=tuple(int(v) for v in opponents),
                label=str(label),
            )
    raise TypeError(f"unsupported review case entry: {type(item)!r}")


def review_sheet(
    cases: Iterable[Any],
    out_dir: str | Path,
    *,
    style: VizStyle | None = None,
    config: DescribeConfig | None = None,
    id_salt: str = "womomine-review",
    t_range: Sequence[int] | None = None,
    frame: str = "fixed",
    id_mode: str = "hash",
    id_prefix: str | None = None,
    shuffle: bool = True,
    sequential_start: int = 1,
    render_cache_dir: str | Path | None = None,
) -> Path:
    """Write case figures/descriptions plus an offline ``index.html``.

    Default output IDs are opaque hashes of the scenario identity and a salt
    (``case_<10hex>.png/.txt``), and case order is shuffled deterministically
    so input ordering (e.g. positives first) is not leaked.  ``id_mode=
    "sequential"`` writes consecutive IDs instead (``001.png/.txt`` when
    ``id_prefix=""``), preserving the supplied order when ``shuffle=False``;
    callers are responsible for shuffling in that mode.  Per-case
    ``signal_view`` and ``lane_track`` are passed to the text description and
    ``signal_view`` to the figure; ``frame`` follows :func:`render_case`.
    ``render_cache_dir`` optionally reuses rendered case files across two
    review sheets (for example two raters seeing the same cases in different
    order/numbering).  No external resources are used.  Returns the path to
    ``index.html``.
    """
    if id_mode not in ("hash", "sequential"):
        raise ValueError(f"id_mode must be 'hash' or 'sequential', got {id_mode!r}")
    if frame not in ("fixed", "subject"):
        raise ValueError(f"frame must be 'fixed' or 'subject', got {frame!r}")
    if id_prefix is None:
        id_prefix = "case_" if id_mode == "hash" else ""
    style = style or VizStyle()
    config = config or DescribeConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = None if render_cache_dir is None else Path(render_cache_dir)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    resolved = [_as_review_case(item) for item in cases]

    def make_hash_id(case: ReviewCase, position: int) -> str:
        scn = case.scenario
        key = (
            f"{id_salt}|{scn.split}|{scn.shard}|{scn.index}|{scn.scenario_id}|"
            f"{case.subject}|{','.join(str(v) for v in case.opponents)}|{position}"
        )
        return sha256(key.encode("utf-8")).hexdigest()[:10]

    order_key = sha256(f"{id_salt}|shuffle".encode()).hexdigest()
    if id_mode == "hash":
        entries: list[tuple[str, str, ReviewCase]] = [
            (
                raw := make_hash_id(case, pos),
                f"{id_prefix}{raw}",
                case,
            )
            for pos, case in enumerate(resolved)
        ]
        if shuffle:
            entries.sort(
                key=lambda item: (sha256((order_key + item[0]).encode()).hexdigest(), item[0])
            )
    else:
        ordered = list(resolved)
        if shuffle:
            def _seq_order_key(pair: tuple[int, ReviewCase]) -> tuple[str, int]:
                pos, case = pair
                scn = case.scenario
                raw_key = (
                    f"{id_salt}|{scn.split}|{scn.shard}|{scn.index}|{scn.scenario_id}|"
                    f"{case.subject}|{','.join(str(v) for v in case.opponents)}|{pos}"
                )
                return (sha256((order_key + raw_key).encode()).hexdigest(), pos)

            indexed = sorted(enumerate(ordered), key=_seq_order_key)
            ordered = [case for _, case in indexed]
        width = max(3, len(str(int(sequential_start) + len(ordered) - 1)))
        entries = []
        for pos, case in enumerate(ordered):
            raw = f"{int(sequential_start) + pos:0{width}d}"
            entries.append((raw, f"{id_prefix}{raw}", case))

    cards: list[str] = []
    for raw_id, full_id, case in entries:
        png_path = out / f"{full_id}.png"
        txt_path = out / f"{full_id}.txt"
        cache_key = sha256(
            (
                f"{case.scenario.split}|{case.scenario.shard}|{case.scenario.index}|"
                f"{case.scenario.scenario_id}|{case.subject}|"
                f"{','.join(str(v) for v in case.opponents)}|{t_range}|{frame}|"
                f"{style!r}|{config!r}|"
                f"{tuple(getattr(case.lane_track, 'sequence', ()))}|"
                f"{id(case.signal_view) if case.signal_view is not None else 0}|"
                f"{case.render_key}"
            ).encode()
        ).hexdigest()[:24]
        cached_png = None if cache_dir is None else cache_dir / f"render_{cache_key}.png"
        cached_txt = None if cache_dir is None else cache_dir / f"render_{cache_key}.txt"
        if cached_png is not None and cached_png.exists() and cached_txt.exists():
            shutil.copyfile(cached_png, png_path)
            shutil.copyfile(cached_txt, txt_path)
            text = cached_txt.read_text(encoding="utf-8")
        else:
            render_target = png_path if cached_png is None else cached_png
            render_case(
                case.scenario,
                case.subject,
                case.opponents,
                t_range=t_range,
                out_path=render_target,
                style=style,
                frame=frame,
                signal_view=case.signal_view,
                lane_track=case.lane_track,
            )
            text = describe_case(
                case.scenario,
                case.subject,
                case.opponents,
                t_range=t_range,
                config=config,
                lane_track=case.lane_track,
                signal_view=case.signal_view,
            )
            if cached_txt is not None:
                cached_txt.write_text(text, encoding="utf-8")
                shutil.copyfile(render_target, png_path)
                shutil.copyfile(cached_txt, txt_path)
            else:
                txt_path.write_text(text, encoding="utf-8")
        png_name = html.escape(png_path.name)
        txt_name = html.escape(txt_path.name)
        cards.append(
            f'<section class="case" id="case-{html.escape(raw_id)}">\n'
            f"  <h2>Case {html.escape(raw_id)}</h2>\n"
            '  <div class="grid">\n'
            f'    <figure><img src="{png_name}" alt="Case {html.escape(raw_id)} figure">'
            f"<figcaption>{png_name}</figcaption></figure>\n"
            f'    <article><pre>{html.escape(text)}</pre>'
            f"<p class=\"file\">{txt_name}</p></article>\n"
            "  </div>\n"
            "</section>"
        )

    nav = "\n".join(
        f'<a href="#case-{html.escape(raw_id)}">Case {html.escape(raw_id)}</a>'
        for raw_id, _, _ in entries
    )
    document = (
        "<!doctype html>\n"
        '<html lang="ja">\n<head>\n<meta charset="utf-8">\n'
        "<title>Review sheet</title>\n"
        "<style>\n"
        "body{font-family:sans-serif;margin:0;padding:16px;background:#eceff1;color:#263238;}\n"
        "header{background:#fff;padding:12px 16px;margin-bottom:16px;border-radius:6px;}\n"
        "nav a{display:inline-block;margin:2px 8px 2px 0;font-size:12px;}\n"
        ".case{background:#fff;margin:0 0 20px;padding:12px 16px;border-radius:6px;}\n"
        ".case h2{font-size:16px;margin:0 0 8px;}\n"
        ".grid{display:grid;grid-template-columns:minmax(0,3fr) minmax(320px,2fr);gap:16px;align-items:start;}\n"
        "figure{margin:0;} img{width:100%;height:auto;border:1px solid #cfd8dc;}\n"
        "figcaption,.file{font-size:11px;color:#607d8b;}\n"
        "pre{white-space:pre-wrap;word-break:break-word;font-family:monospace;font-size:12px;"
        "line-height:1.45;margin:0;}\n"
        "article{max-height:1100px;overflow:auto;border:1px solid #eceff1;padding:8px;}\n"
        "</style>\n</head>\n<body>\n"
        f"<header><h1>Review sheet ({len(entries)} cases)</h1><nav>{nav}</nav></header>\n"
        + "\n".join(cards)
        + "\n</body>\n</html>\n"
    )
    index_path = out / "index.html"
    index_path.write_text(document, encoding="utf-8")
    return index_path


__all__ = [
    "DescribeConfig",
    "ReviewCase",
    "SignalGlyph",
    "VizStyle",
    "body_distance_at",
    "body_distance_series",
    "build_render_figure",
    "describe_case",
    "panel_to_world_frame",
    "render_case",
    "resolve_opponents",
    "review_sheet",
    "signal_glyph",
    "world_to_describe_frame",
    "world_to_panel_frame",
]
