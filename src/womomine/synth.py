"""Synthetic WOMD-like scenarios for tests.

The base geometry is a right-hand-traffic four-way cross intersection with
lanes, lane connections (straight / left / right), crosswalks, stop signs and
road edges.  Scenes are built in a raw world frame and then translated exactly
like the WOMD reader: the origin is the SDC position at ``current_time_index``
(default 0), no rotation is applied, and ``Scenario.origin`` stores the raw
SDC position.

Directions are indexed counter-clockwise: 0=East(+x), 1=North(+y),
2=West(-x), 3=South(-y).  In right-hand traffic an East-bound lane is at
``y=-OFFSET`` and a West-bound lane at ``y=+OFFSET``; North-bound is at
``x=+OFFSET`` and South-bound at ``x=-OFFSET``.

Components:
- :class:`SpeedPlan` with helpers :func:`constant_speed`,
  :func:`accelerate_from_rest`, :func:`stop_then_go`, :func:`stop_and_wait`.
  Motion is analytically integrated (piecewise constant acceleration), and
  ``time_at_distance`` solves the phase equations directly.
- :class:`Path` (polyline with arclength sampling) and
  :func:`project_point` / :func:`passage_time`.
- :class:`SceneBuilder` to place agents on paths with speed plans.
- Prebuilt scenarios registered in :data:`PREBUILT`; their exact raw conflict
  points are returned by the ``*_conflict_point`` helpers below, and passage
  times follow analytically from ``plan.time_at_distance(s - s0)``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from womomine.types import (
    Agents,
    AgentType,
    Lane,
    LaneNeighbor,
    LaneType,
    MapData,
    RoadLine,
    Scenario,
    Signals,
    StopSign,
)

N_STEPS = 91
DT = 0.1
LANE_WIDTH = 3.5
OFFSET = LANE_WIDTH / 2.0  # 1.75 m lane center offset from road centerline
BOX = 5.0  # half-width of the intersection box
ARM_LENGTH = 30.0  # lane centerline extends to +/- ARM_LENGTH on each leg
CROSSWALK_NEAR = 6.0
CROSSWALK_FAR = 8.0
CROSSWALK_MID = 0.5 * (CROSSWALK_NEAR + CROSSWALK_FAR)
ARC_SEGMENTS = 32
LEFT_RADIUS = BOX + OFFSET  # 6.75 m
RIGHT_RADIUS = BOX - OFFSET  # 3.25 m
MERGE_X = 10.0
LANE_CHANGE_START = -5.0
LANE_CHANGE_END = 5.0

DIR_VECTORS = (
    np.array([1.0, 0.0]),  # East
    np.array([0.0, 1.0]),  # North
    np.array([-1.0, 0.0]),  # West
    np.array([0.0, -1.0]),  # South
)
DIRECTION_NAMES = ("E", "N", "W", "S")


def right_of(f: np.ndarray) -> np.ndarray:
    return np.array([f[1], -f[0]], dtype=np.float64)


def left_of(f: np.ndarray) -> np.ndarray:
    return np.array([-f[1], f[0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Speed plans


@dataclass(frozen=True)
class Phase:
    duration: float
    accel: float = 0.0


class SpeedPlan:
    """Piecewise constant-acceleration speed profile.

    Starts at speed ``v0`` at t=0. After the final finite phase the speed stays
    at the final phase's end speed forever. Speed is clamped at zero only for
    floating-point roundoff; a phase that would drive speed negative raises.
    """

    def __init__(self, v0: float, phases: Sequence[Phase] | None = None) -> None:
        if v0 < 0:
            raise ValueError("v0 must be non-negative")
        phases = list(phases or [])
        times = [0.0]
        dists = [0.0]
        v_starts: list[float] = []
        accels: list[float] = []
        v = float(v0)
        d = 0.0
        for phase in phases:
            dur = float(phase.duration)
            a = float(phase.accel)
            if dur <= 0:
                raise ValueError("phase duration must be positive")
            v_end = v + a * dur
            if v_end < -1e-9:
                raise ValueError("phase would make speed negative")
            v_end = max(0.0, v_end)
            seg_d = v * dur + 0.5 * a * dur * dur
            if seg_d < -1e-9:
                raise ValueError("phase would move backwards")
            seg_d = max(0.0, seg_d)
            v_starts.append(v)
            accels.append(a)
            times.append(times[-1] + dur)
            dists.append(dists[-1] + seg_d)
            v = v_end
            d += seg_d
        self.v0 = float(v0)
        self.phases = phases
        self._times = np.asarray(times, dtype=np.float64)
        self._dists = np.asarray(dists, dtype=np.float64)
        self._v_starts = np.asarray(v_starts, dtype=np.float64)
        self._accels = np.asarray(accels, dtype=np.float64)
        self.final_time = float(self._times[-1])
        self.final_distance = float(self._dists[-1])
        self.final_speed = float(v)

    def _phase_index(self, t: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self._times, t, side="right") - 1
        return np.clip(idx, 0, max(len(self.phases) - 1, 0))

    def speed(self, t: float | np.ndarray) -> float | np.ndarray:
        scalar = np.ndim(t) == 0
        arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.empty_like(arr)
        if len(self.phases) == 0:
            out[:] = self.v0
        else:
            late = arr >= self.final_time
            early = arr <= 0.0
            mid = ~(late | early)
            out[early] = self.v0
            out[late] = self.final_speed
            if np.any(mid):
                tm = arr[mid]
                idx = self._phase_index(tm)
                dt = tm - self._times[idx]
                vals = self._v_starts[idx] + self._accels[idx] * dt
                out[mid] = np.maximum(vals, 0.0)
        if scalar:
            return float(out[0])
        return out.reshape(np.asarray(t).shape)

    def distance(self, t: float | np.ndarray) -> float | np.ndarray:
        scalar = np.ndim(t) == 0
        arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.empty_like(arr)
        early = arr <= 0.0
        late = arr >= self.final_time
        mid = ~(early | late)
        out[early] = self.v0 * np.minimum(arr[early], 0.0)  # 0 at t=0
        out[late] = self.final_distance + self.final_speed * (arr[late] - self.final_time)
        if np.any(mid):
            tm = arr[mid]
            if len(self.phases) == 0:
                out[mid] = self.v0 * tm
            else:
                idx = self._phase_index(tm)
                dt = tm - self._times[idx]
                out[mid] = (
                    self._dists[idx]
                    + self._v_starts[idx] * dt
                    + 0.5 * self._accels[idx] * dt * dt
                )
        if scalar:
            return float(out[0])
        return out.reshape(np.asarray(t).shape)

    def time_at_distance(self, s: float) -> float | None:
        """Return the first time at which distance from start equals ``s``.

        Returns None if the plan never reaches ``s`` (e.g. stopped forever) or
        ``s < 0``.
        """
        s = float(s)
        if s < 0:
            return None
        if s == 0:
            return 0.0
        eps = 1e-9
        for j in range(len(self.phases)):
            d1 = float(self._dists[j + 1])
            if s <= d1 + eps:
                rem = s - float(self._dists[j])
                if rem <= eps:
                    return float(self._times[j])
                v0 = float(self._v_starts[j])
                a = float(self._accels[j])
                disc = v0 * v0 + 2.0 * a * rem
                if disc < -1e-7:
                    return None
                disc = max(disc, 0.0)
                denom = v0 + float(np.sqrt(disc))
                if denom <= 1e-12:
                    if rem <= eps:
                        return float(self._times[j])
                    continue
                dt = 2.0 * rem / denom
                dur = float(self._times[j + 1] - self._times[j])
                if dt <= dur + 1e-7:
                    return float(self._times[j] + min(dt, dur))
        if self.final_speed > 1e-12:
            return self.final_time + (s - self.final_distance) / self.final_speed
        return None


def constant_speed(v: float) -> SpeedPlan:
    return SpeedPlan(v)


def accelerate_from_rest(accel: float, cruise_speed: float, delay: float = 0.0) -> SpeedPlan:
    if accel <= 0 or cruise_speed <= 0:
        raise ValueError("accel and cruise_speed must be positive")
    phases: list[Phase] = []
    if delay > 0:
        phases.append(Phase(delay, 0.0))
    phases.append(Phase(cruise_speed / accel, accel))
    return SpeedPlan(0.0, phases)


def stop_then_go(
    approach_speed: float,
    decel: float,
    wait_s: float,
    accel: float,
    cruise_speed: float,
) -> SpeedPlan:
    """Brake to a stop, wait, then accelerate to ``cruise_speed`` and cruise."""
    phases: list[Phase] = []
    if approach_speed > 0:
        if decel <= 0:
            raise ValueError("decel must be positive")
        phases.append(Phase(approach_speed / decel, -decel))
    if wait_s > 0:
        phases.append(Phase(wait_s, 0.0))
    if accel <= 0 or cruise_speed <= 0:
        raise ValueError("accel and cruise_speed must be positive")
    phases.append(Phase(cruise_speed / accel, accel))
    return SpeedPlan(approach_speed, phases)


def stop_and_wait(approach_speed: float, decel: float, wait_s: float = 1e6) -> SpeedPlan:
    phases: list[Phase] = []
    if approach_speed > 0:
        if decel <= 0:
            raise ValueError("decel must be positive")
        phases.append(Phase(approach_speed / decel, -decel))
    if wait_s > 0:
        phases.append(Phase(wait_s, 0.0))
    return SpeedPlan(approach_speed, phases)


# ---------------------------------------------------------------------------
# Paths and geometry helpers


def _dedupe_points(points: Iterable[Sequence[float]], tol: float = 1e-9) -> np.ndarray:
    arr = np.asarray(list(points), dtype=np.float64).reshape(-1, 2)
    kept: list[np.ndarray] = []
    for p in arr:
        if not kept or float(np.linalg.norm(p - kept[-1])) > tol:
            kept.append(p)
    if not kept:
        raise ValueError("path has no points")
    return np.asarray(kept, dtype=np.float64)


class Path:
    """Polyline path with arclength sampling and linear end extrapolation."""

    def __init__(self, points: Iterable[Sequence[float]]) -> None:
        arr = _dedupe_points(points)
        if len(arr) < 2:
            raise ValueError("path needs at least two distinct points")
        self.points = arr
        seg = np.diff(arr, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        self.cumulative = np.concatenate([[0.0], np.cumsum(seg_len)])
        self.length = float(self.cumulative[-1])
        if self.length <= 0:
            raise ValueError("path has zero length")

    def sample(self, s: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sample xy (...,2) and heading (...,) at arclength(s).

        Positions beyond either end extend linearly along the end segment.
        """
        arr = np.asarray(s, dtype=np.float64)
        shape = arr.shape
        flat = arr.reshape(-1)
        n_seg = len(self.points) - 1
        idx = np.clip(np.searchsorted(self.cumulative, flat, side="right") - 1, 0, n_seg - 1)
        p0 = self.points[idx]
        p1 = self.points[idx + 1]
        seg = p1 - p0
        seg_len = self.cumulative[idx + 1] - self.cumulative[idx]
        local = flat - self.cumulative[idx]
        t = local / seg_len
        xy = p0 + t[:, None] * seg
        heading = np.arctan2(seg[:, 1], seg[:, 0])
        return xy.reshape(shape + (2,)), heading.reshape(shape)


def _as_path(path: Path | Iterable[Sequence[float]]) -> Path:
    return path if isinstance(path, Path) else Path(path)


def project_point(
    path: Path | Iterable[Sequence[float]], point: Sequence[float]
) -> tuple[float, float]:
    """Return (arclength, distance) of the closest point on the polyline."""
    p = _as_path(path)
    target = np.asarray(point, dtype=np.float64).reshape(2)
    best_d = np.inf
    best_s = 0.0
    for i in range(len(p.points) - 1):
        a = p.points[i]
        b = p.points[i + 1]
        seg = b - a
        l2 = float(seg @ seg)
        if l2 <= 0:
            t = 0.0
        else:
            t = float((target - a) @ seg) / l2
            t = min(1.0, max(0.0, t))
        closest = a + t * seg
        d = float(np.linalg.norm(target - closest))
        if d < best_d:
            best_d = d
            best_s = float(p.cumulative[i] + t * np.sqrt(l2))
    return best_s, best_d


def passage_time(
    path: Path | Iterable[Sequence[float]],
    plan: SpeedPlan,
    s0: float,
    point: Sequence[float],
) -> tuple[float | None, float]:
    """Analytic passage time of ``point`` along ``path`` given start offset s0.

    Returns (time or None if never reached, distance from point to path).
    """
    s, dist = project_point(path, point)
    return plan.time_at_distance(s - s0), dist


def _arc_points(center: np.ndarray, radius: float, start_angle: float, sweep: float) -> np.ndarray:
    angles = start_angle + np.linspace(0.0, sweep, ARC_SEGMENTS + 1)
    pts = center[None, :] + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    # Pin endpoints exactly to avoid trigonometric roundoff in lane joins.
    pts[0] = center + radius * np.array([np.cos(start_angle), np.sin(start_angle)])
    end_angle = start_angle + sweep
    pts[-1] = center + radius * np.array([np.cos(end_angle), np.sin(end_angle)])
    return pts


def _connector_points(direction: int, turn: str) -> np.ndarray:
    f = DIR_VECTORS[direction]
    r_vec = right_of(f)
    l_vec = left_of(f)
    start = -BOX * f + OFFSET * r_vec
    if turn == "straight":
        end = BOX * f + OFFSET * r_vec
        return np.stack([start, end])
    if turn == "left":
        center = start + LEFT_RADIUS * l_vec
        start_angle = float(np.arctan2(start[1] - center[1], start[0] - center[0]))
        pts = _arc_points(center, LEFT_RADIUS, start_angle, np.pi / 2.0)
        pts[0] = start
        pts[-1] = center + LEFT_RADIUS * f
        return pts
    if turn == "right":
        center = start + RIGHT_RADIUS * r_vec
        start_angle = float(np.arctan2(start[1] - center[1], start[0] - center[0]))
        pts = _arc_points(center, RIGHT_RADIUS, start_angle, -np.pi / 2.0)
        pts[0] = start
        pts[-1] = center + RIGHT_RADIUS * f
        return pts
    raise ValueError(f"unknown turn {turn!r}")


def _arm_incoming_points(direction: int) -> np.ndarray:
    f = DIR_VECTORS[direction]
    r_vec = right_of(f)
    start = -ARM_LENGTH * f + OFFSET * r_vec
    end = -BOX * f + OFFSET * r_vec
    return np.stack([start, end])


def _arm_outgoing_points(direction: int) -> np.ndarray:
    f = DIR_VECTORS[direction]
    r_vec = right_of(f)
    start = BOX * f + OFFSET * r_vec
    end = ARM_LENGTH * f + OFFSET * r_vec
    return np.stack([start, end])


def route(direction: int, turn: str = "straight") -> np.ndarray:
    """Polyline route through the cross intersection from one approach.

    Includes the incoming arm, the connector (straight/left/right) and the
    outgoing arm. Starts at distance ``ARM_LENGTH`` before the intersection
    center and ends ``ARM_LENGTH`` after it.
    """
    if turn == "straight":
        out_dir = direction
    elif turn == "left":
        out_dir = (direction + 1) % 4
    elif turn == "right":
        out_dir = (direction - 1) % 4
    else:
        raise ValueError(f"unknown turn {turn!r}")
    parts = [
        _arm_incoming_points(direction),
        _connector_points(direction, turn),
        _arm_outgoing_points(out_dir),
    ]
    return _dedupe_points(np.concatenate(parts, axis=0))


def straight_route(direction: int) -> np.ndarray:
    return route(direction, "straight")


def left_turn_conflict_point() -> np.ndarray:
    """Raw conflict point of an East-bound left turn with West-bound straight.

    Exact intersection of the left-turn circular arc (center (-BOX, BOX),
    radius BOX+OFFSET) with the oncoming lane y=+OFFSET:
    x = -BOX + sqrt((BOX+OFFSET)^2 - (BOX-OFFSET)^2) = -BOX + 2*sqrt(BOX*OFFSET).
    """
    dx = 2.0 * np.sqrt(BOX * OFFSET)
    return np.array([-BOX + dx, OFFSET], dtype=np.float64)


def crossing_conflict_point() -> np.ndarray:
    """Raw crossing point of East-bound straight and North-bound straight lanes."""
    return np.array([OFFSET, -OFFSET], dtype=np.float64)


def merge_point() -> np.ndarray:
    return np.array([MERGE_X, 0.0], dtype=np.float64)


def lane_change_conflict_point() -> np.ndarray:
    """Raw point where the subject finishes the lane change into the left lane."""
    return np.array([LANE_CHANGE_END, OFFSET], dtype=np.float64)


def turn_crosswalk_conflict_point() -> np.ndarray:
    """Raw crossing of the East->North left turn with the North crosswalk."""
    return np.array([OFFSET, CROSSWALK_MID], dtype=np.float64)


def raw_to_local(scenario: Scenario, raw_point: Sequence[float]) -> np.ndarray:
    """Convert a raw synthetic coordinate into ``scenario`` local coordinates."""
    return np.asarray(raw_point, dtype=np.float64) - scenario.origin[:2]


# ---------------------------------------------------------------------------
# Map builders


def _make_lane(
    lane_id: int,
    points: np.ndarray,
    *,
    entry_lanes: list[int] | None = None,
    exit_lanes: list[int] | None = None,
    left_neighbors: list[LaneNeighbor] | None = None,
    right_neighbors: list[LaneNeighbor] | None = None,
    speed_limit_mps: float | None = 11.176,
    interpolating: bool = False,
) -> Lane:
    return Lane(
        id=lane_id,
        type=LaneType.SURFACE_STREET,
        speed_limit_mps=speed_limit_mps,
        interpolating=interpolating,
        centerline=np.asarray(points, dtype=np.float32),
        entry_lanes=list(entry_lanes or []),
        exit_lanes=list(exit_lanes or []),
        left_neighbors=list(left_neighbors or []),
        right_neighbors=list(right_neighbors or []),
    )


def cross_lane_ids(direction: int) -> dict[str, int]:
    return {
        "incoming": 1 + direction,
        "right": 13 + direction,
        "left": 9 + direction,
        "straight": 5 + direction,
        "outgoing": 17 + direction,
    }


def build_cross_intersection_map(
    *,
    with_crosswalks: bool = True,
    with_stop_signs: bool = True,
) -> MapData:
    """Right-hand four-way cross intersection map."""
    lanes: dict[int, Lane] = {}
    for d in range(4):
        ids = cross_lane_ids(d)
        left_dir = (d + 1) % 4
        right_dir = (d - 1) % 4
        lanes[ids["incoming"]] = _make_lane(
            ids["incoming"],
            _arm_incoming_points(d),
            exit_lanes=[ids["straight"], ids["left"], ids["right"]],
        )
        lanes[ids["straight"]] = _make_lane(
            ids["straight"],
            _connector_points(d, "straight"),
            entry_lanes=[ids["incoming"]],
            exit_lanes=[cross_lane_ids(d)["outgoing"]],
        )
        lanes[ids["left"]] = _make_lane(
            ids["left"],
            _connector_points(d, "left"),
            entry_lanes=[ids["incoming"]],
            exit_lanes=[cross_lane_ids(left_dir)["outgoing"]],
        )
        lanes[ids["right"]] = _make_lane(
            ids["right"],
            _connector_points(d, "right"),
            entry_lanes=[ids["incoming"]],
            exit_lanes=[cross_lane_ids(right_dir)["outgoing"]],
        )
        lanes[ids["outgoing"]] = _make_lane(
            ids["outgoing"],
            _arm_outgoing_points(d),
            entry_lanes=[
                cross_lane_ids(d)["straight"],
                cross_lane_ids((d - 1) % 4)["left"],
                cross_lane_ids((d + 1) % 4)["right"],
            ],
        )

    crosswalks: dict[int, np.ndarray] = {}
    if with_crosswalks:
        half_road = OFFSET + LANE_WIDTH / 2.0  # 3.5 m
        for d in range(4):
            f = DIR_VECTORS[d]
            l_vec = left_of(f)
            near = CROSSWALK_NEAR * f
            far = CROSSWALK_FAR * f
            poly = np.stack(
                [
                    near - half_road * l_vec,
                    far - half_road * l_vec,
                    far + half_road * l_vec,
                    near + half_road * l_vec,
                ]
            ).astype(np.float32)
            crosswalks[100 + d] = poly

    stop_signs: list[StopSign] = []
    if with_stop_signs:
        half_road = OFFSET + LANE_WIDTH / 2.0
        for d in range(4):
            ids = cross_lane_ids(d)
            f = DIR_VECTORS[d]
            r_vec = right_of(f)
            pos = -BOX * f + half_road * r_vec
            stop_signs.append(
                StopSign(lane_ids=[ids["incoming"]], position=pos.astype(np.float32))
            )

    road_edges: list[np.ndarray] = []
    half_road = OFFSET + LANE_WIDTH / 2.0
    for d in range(4):
        f = DIR_VECTORS[d]
        l_vec = left_of(f)
        edge_left = np.stack([BOX * f + half_road * l_vec, ARM_LENGTH * f + half_road * l_vec])
        edge_right = np.stack([BOX * f - half_road * l_vec, ARM_LENGTH * f - half_road * l_vec])
        road_edges.append(edge_left.astype(np.float32))
        road_edges.append(edge_right.astype(np.float32))

    return MapData(
        lanes=lanes,
        stop_signs=stop_signs,
        crosswalks=crosswalks,
        driveways={},
        road_edges=road_edges,
        road_lines=[],
    )


def build_open_area_map() -> MapData:
    """Off-road open area (parking lot / private road) with no lanes."""
    return MapData(
        lanes={},
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )


def build_two_lane_road_map() -> MapData:
    """Straight East-bound two-lane road (left lane y=+OFFSET, right y=-OFFSET)."""
    xs = np.array([-ARM_LENGTH, 0.0, ARM_LENGTH])
    left_pts = np.stack([xs, np.full_like(xs, +OFFSET)], axis=1)
    right_pts = np.stack([xs, np.full_like(xs, -OFFSET)], axis=1)
    p_last = len(xs) - 1
    lanes = {
        1: _make_lane(
            1,
            left_pts,
            right_neighbors=[LaneNeighbor(2, 0, p_last, 0, p_last)],
        ),
        2: _make_lane(
            2,
            right_pts,
            left_neighbors=[LaneNeighbor(1, 0, p_last, 0, p_last)],
        ),
    }
    half_road = OFFSET + LANE_WIDTH / 2.0
    edges = [
        np.array([[-ARM_LENGTH, +half_road], [ARM_LENGTH, +half_road]], dtype=np.float32),
        np.array([[-ARM_LENGTH, -half_road], [ARM_LENGTH, -half_road]], dtype=np.float32),
    ]
    return MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=edges,
        road_lines=[],
    )


def build_two_way_road_map(
    *,
    lane_offset: float = OFFSET,
    road_half_width: float = 2.0 * OFFSET,
    xs: tuple[float, float] = (-ARM_LENGTH, ARM_LENGTH),
) -> MapData:
    """Straight two-way road: East-bound lane on -y and West-bound on +y.

    Lane 1 runs from ``xs[0]`` to ``xs[1]`` at ``y=-lane_offset``; lane 2 runs
    the opposite way at ``y=+lane_offset``.  Road edges are at
    ``y=+-road_half_width``.
    """
    x0, x1 = float(xs[0]), float(xs[1])
    east = np.array([[x0, -lane_offset], [x1, -lane_offset]], dtype=np.float32)
    west = np.array([[x1, +lane_offset], [x0, +lane_offset]], dtype=np.float32)
    lanes = {
        1: _make_lane(1, east),
        2: _make_lane(2, west),
    }
    edges = [
        np.array([[x0, -road_half_width], [x1, -road_half_width]], dtype=np.float32),
        np.array([[x0, +road_half_width], [x1, +road_half_width]], dtype=np.float32),
    ]
    return MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=edges,
        road_lines=[],
    )


def build_shoulder_road_map(shoulder_half_width_m: float = 5.5) -> MapData:
    """Two East-bound lanes with paved shoulders carrying curb parking."""
    m = build_two_lane_road_map()
    edge_y = float(shoulder_half_width_m)
    m.road_edges = [
        np.array([[-ARM_LENGTH, +edge_y], [ARM_LENGTH, +edge_y]], dtype=np.float32),
        np.array([[-ARM_LENGTH, -edge_y], [ARM_LENGTH, -edge_y]], dtype=np.float32),
    ]
    return m
def swerve_route(
    *,
    y0: float = -OFFSET,
    shift: float = 2.5,
    x_peak: float = 0.0,
    half_span: float = 10.0,
    x0: float = -ARM_LENGTH,
    x1: float = ARM_LENGTH,
) -> np.ndarray:
    """Straight route that moves sideways by ``shift`` at ``x_peak`` and returns."""
    xa = float(x_peak) - float(half_span)
    xb = float(x_peak) + float(half_span)
    xs_left = np.linspace(float(x0), xa, 15)
    xs_mid = np.linspace(xa, xb, 41)
    t = (xs_mid - xa) / max(1e-9, 2.0 * float(half_span))
    ys_mid = float(y0) + float(shift) * (np.sin(np.pi * t) ** 2)
    xs_right = np.linspace(xb, float(x1), 15)
    points = np.vstack(
        [
            np.column_stack([xs_left, np.full_like(xs_left, float(y0))]),
            np.column_stack([xs_mid, ys_mid]),
            np.column_stack([xs_right, np.full_like(xs_right, float(y0))]),
        ]
    )
    return _dedupe_points(points)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def merge_lane_points(side: int) -> np.ndarray:
    """Centerline of merge approach lane: side=+1 left lane, -1 right lane."""
    if side not in (1, -1):
        raise ValueError("side must be +1 or -1")
    ys = side * OFFSET * (1.0 - _smoothstep(np.linspace(0.0, 1.0, 21)))
    xs_transition = np.linspace(0.0, MERGE_X, 21)
    pts_transition = np.stack([xs_transition, ys], axis=1)
    start = np.array([[-ARM_LENGTH, side * OFFSET]])
    return np.concatenate([start, pts_transition], axis=0)


def build_merge_map() -> MapData:
    """Two East-bound lanes merging into one lane at x=MERGE_X, y=0."""
    lane_a_pts = merge_lane_points(+1)
    lane_b_pts = merge_lane_points(-1)
    lane_c_pts = np.array([[MERGE_X, 0.0], [ARM_LENGTH, 0.0]])
    lanes = {
        1: _make_lane(1, lane_a_pts, exit_lanes=[3]),
        2: _make_lane(2, lane_b_pts, exit_lanes=[3]),
        3: _make_lane(3, lane_c_pts, entry_lanes=[1, 2]),
    }
    half_road = OFFSET + LANE_WIDTH / 2.0
    edges = [
        np.array([[-ARM_LENGTH, +half_road], [MERGE_X, +half_road]], dtype=np.float32),
        np.array([[-ARM_LENGTH, -half_road], [MERGE_X, -half_road]], dtype=np.float32),
    ]
    return MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=edges,
        road_lines=[],
    )


def merge_route(side: int) -> np.ndarray:
    approach = merge_lane_points(side)
    downstream = np.array([[MERGE_X, 0.0], [ARM_LENGTH, 0.0]])
    return _dedupe_points(np.concatenate([approach, downstream], axis=0))


def lane_change_route() -> np.ndarray:
    """Route starting in the right lane, changing to the left lane, East-bound."""
    n = 41
    xs = np.linspace(LANE_CHANGE_START, LANE_CHANGE_END, n)
    t = (xs - LANE_CHANGE_START) / (LANE_CHANGE_END - LANE_CHANGE_START)
    ys = -OFFSET + 2.0 * OFFSET * _smoothstep(t)
    trans = np.stack([xs, ys], axis=1)
    parts = [
        np.array([[-ARM_LENGTH, -OFFSET], [LANE_CHANGE_START, -OFFSET]]),
        trans,
        np.array([[LANE_CHANGE_END, +OFFSET], [ARM_LENGTH, +OFFSET]]),
    ]
    return _dedupe_points(np.concatenate(parts, axis=0))


# ---------------------------------------------------------------------------
# Scene builder


def _translate_map(map_data: MapData, origin_xy: np.ndarray) -> MapData:
    ox, oy = float(origin_xy[0]), float(origin_xy[1])

    def shift(arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float32).copy()
        if out.size:
            out[..., 0] -= np.float32(ox)
            out[..., 1] -= np.float32(oy)
        return out

    lanes: dict[int, Lane] = {}
    for lid, lane in map_data.lanes.items():
        lanes[lid] = Lane(
            id=lane.id,
            type=lane.type,
            speed_limit_mps=lane.speed_limit_mps,
            interpolating=lane.interpolating,
            centerline=shift(lane.centerline),
            entry_lanes=list(lane.entry_lanes),
            exit_lanes=list(lane.exit_lanes),
            left_neighbors=list(lane.left_neighbors),
            right_neighbors=list(lane.right_neighbors),
        )
    stop_signs = [StopSign(lane_ids=list(ss.lane_ids), position=shift(ss.position)) for ss in map_data.stop_signs]
    return MapData(
        lanes=lanes,
        stop_signs=stop_signs,
        crosswalks={k: shift(v) for k, v in map_data.crosswalks.items()},
        driveways={k: shift(v) for k, v in map_data.driveways.items()},
        road_edges=[shift(e) for e in map_data.road_edges],
        road_lines=[
            RoadLine(type=rl.type, polyline=shift(rl.polyline)) for rl in map_data.road_lines
        ],
    )


@dataclass
class _AgentSpec:
    path: Path
    plan: SpeedPlan
    s0: float
    agent_type: AgentType
    length: float
    width: float
    track_id: int
    valid: np.ndarray | None = None


class SceneBuilder:
    """Collect paths/speed plans on a map and build a Scenario."""

    def __init__(
        self,
        map_data: MapData | None = None,
        *,
        scenario_id: str = "synthetic",
        current_time_index: int = 0,
        split: str = "synthetic",
        shard: int = 0,
        index: int = 0,
    ) -> None:
        self.map = map_data if map_data is not None else build_cross_intersection_map()
        self.scenario_id = scenario_id
        self.current_time_index = int(current_time_index)
        self.split = split
        self.shard = int(shard)
        self.index = int(index)
        self._agents: list[_AgentSpec] = []
        self._signals: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}

    def add_agent(
        self,
        path: Path | Iterable[Sequence[float]],
        plan: SpeedPlan | float,
        s0: float = 0.0,
        *,
        agent_type: AgentType = AgentType.VEHICLE,
        length: float = 4.5,
        width: float = 1.9,
        track_id: int | None = None,
        valid: np.ndarray | None = None,
    ) -> int:
        p = _as_path(path)
        sp = constant_speed(float(plan)) if isinstance(plan, (int, float)) else plan
        if not isinstance(sp, SpeedPlan):
            raise TypeError("plan must be a SpeedPlan or a constant speed number")
        idx = len(self._agents)
        tid = (100 + idx) if track_id is None else int(track_id)
        if any(a.track_id == tid for a in self._agents):
            raise ValueError(f"duplicate track_id {tid}")
        self._agents.append(
            _AgentSpec(
                path=p,
                plan=sp,
                s0=float(s0),
                agent_type=AgentType(agent_type),
                length=float(length),
                width=float(width),
                track_id=tid,
                valid=None if valid is None else np.asarray(valid, dtype=bool).copy(),
            )
        )
        return idx

    def set_signal(
        self,
        lane_id: int,
        state: Sequence[int] | np.ndarray,
        stop_point: Sequence[float] | None = None,
    ) -> None:
        states = np.asarray(state, dtype=np.int8)
        if states.shape != (N_STEPS,):
            raise ValueError(f"signal state must have {N_STEPS} steps")
        point = None if stop_point is None else np.asarray(stop_point, dtype=np.float64).reshape(2)
        self._signals[int(lane_id)] = (states, point)

    def build(
        self,
        *,
        sdc_index: int = 0,
        ttp_indices: list[int] | None = None,
        objects_of_interest: list[int] | None = None,
    ) -> Scenario:
        if not self._agents:
            raise ValueError("scene has no agents")
        n = len(self._agents)
        if not (0 <= sdc_index < n):
            raise ValueError("sdc_index out of range")
        if not (0 <= self.current_time_index < N_STEPS):
            raise ValueError("current_time_index out of range")
        times = np.arange(N_STEPS, dtype=np.float64) * DT

        ids = np.zeros(n, dtype=np.int64)
        types = np.zeros(n, dtype=np.int8)
        valid = np.zeros((n, N_STEPS), dtype=bool)
        xy_raw = np.full((n, N_STEPS, 2), np.nan, dtype=np.float64)
        heading = np.full((n, N_STEPS), np.nan, dtype=np.float32)
        vel = np.full((n, N_STEPS, 2), np.nan, dtype=np.float32)
        size = np.zeros((n, 2), dtype=np.float32)

        for i, spec in enumerate(self._agents):
            ids[i] = spec.track_id
            types[i] = int(spec.agent_type)
            size[i, 0] = spec.length
            size[i, 1] = spec.width
            s = spec.s0 + spec.plan.distance(times)
            xy_i, h_i = spec.path.sample(s)
            speed_i = spec.plan.speed(times)
            speed_arr = np.asarray(speed_i, dtype=np.float64)
            vel_i = np.stack([speed_arr * np.cos(h_i), speed_arr * np.sin(h_i)], axis=1)
            v_mask = np.ones(N_STEPS, dtype=bool) if spec.valid is None else spec.valid
            if v_mask.shape != (N_STEPS,):
                raise ValueError(f"valid mask must have {N_STEPS} entries")
            valid[i] = v_mask
            xy_raw[i, v_mask] = xy_i[v_mask]
            heading[i, v_mask] = h_i[v_mask].astype(np.float32)
            vel[i, v_mask] = vel_i[v_mask].astype(np.float32)

        origin_xy = xy_raw[sdc_index, self.current_time_index].copy()
        if not np.all(np.isfinite(origin_xy)):
            raise ValueError("SDC is invalid at current_time_index")
        origin = np.array([origin_xy[0], origin_xy[1], 0.0], dtype=np.float64)
        xy = (xy_raw - origin_xy).astype(np.float32)
        agents = Agents(
            ids=ids,
            types=types,
            valid=valid,
            xy=xy,
            heading=heading,
            vel=vel,
            size=size,
        )

        map_local = _translate_map(self.map, origin_xy)

        if self._signals:
            lane_ids = np.asarray(sorted(self._signals), dtype=np.int64)
            state_arr = np.stack([self._signals[int(lid)][0] for lid in lane_ids], axis=0)
            stop = np.full((len(lane_ids), 2), np.nan, dtype=np.float32)
            for j, lid in enumerate(lane_ids):
                pt = self._signals[int(lid)][1]
                if pt is not None:
                    stop[j] = (pt - origin_xy).astype(np.float32)
            signals = Signals(lane_ids=lane_ids, state=state_arr, stop_point=stop)
        else:
            signals = Signals(
                lane_ids=np.zeros((0,), dtype=np.int64),
                state=np.zeros((0, N_STEPS), dtype=np.int8),
                stop_point=np.zeros((0, 2), dtype=np.float32),
            )

        return Scenario(
            scenario_id=self.scenario_id,
            split=self.split,
            shard=self.shard,
            index=self.index,
            origin=origin,
            current_time_index=self.current_time_index,
            sdc_index=sdc_index,
            ttp_indices=list(range(n)) if ttp_indices is None else list(ttp_indices),
            objects_of_interest=(
                [] if objects_of_interest is None else [int(v) for v in objects_of_interest]
            ),
            agents=agents,
            map=map_local,
            signals=signals,
        )


# ---------------------------------------------------------------------------
# Prebuilt scenarios


def _base_builder(name: str, map_data: MapData | None = None) -> SceneBuilder:
    return SceneBuilder(
        map_data if map_data is not None else build_cross_intersection_map(),
        scenario_id=name,
    )


def crossing_two_vehicles() -> Scenario:
    """Two perpendicular straight vehicles (East subject vs North opponent).

    Raw conflict point: ``crossing_conflict_point() = (OFFSET, -OFFSET)``.
    - agent 0 (SDC, East straight): constant 8 m/s, s0=0
      passage time = (ARM_LENGTH + OFFSET) / 8 = 31.75 / 8 = 3.96875 s.
    - agent 1 (North straight): constant 9 m/s, s0=0
      passage time = (ARM_LENGTH - OFFSET) / 9 = 28.25 / 9 = 3.1389 s.
    """
    b = _base_builder("crossing_two_vehicles")
    b.add_agent(route(0, "straight"), constant_speed(8.0), 0.0)
    b.add_agent(route(1, "straight"), constant_speed(9.0), 0.0)
    return b.build()


def left_turn_waits_for_oncoming() -> Scenario:
    """East-bound left turn stops and waits for West-bound oncoming straight.

    - agent 0 (SDC, East left): s0=16, stop_then_go(6, 2, 1.2, 2, 6).
      Stops at stop line (distance 25) at t=3.0, waits 1.2 s (releases t=4.2),
      then accelerates; conflict point distance is (D-BOX)+LEFT_RADIUS*delta.
    - agent 1 (West straight): constant 8 m/s, s0=0; raw conflict point
      ``left_turn_conflict_point()`` reached at t≈3.636 s, before release.
    """
    b = _base_builder("left_turn_waits_for_oncoming")
    b.add_agent(route(0, "left"), stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0), 16.0)
    b.add_agent(route(2, "straight"), constant_speed(8.0), 0.0)
    return b.build()


def left_turn_passes_first() -> Scenario:
    """East-bound left turn passes the conflict point before oncoming straight.

    - agent 0 (SDC, East left): constant 7 m/s, s0=14 (conflict ≈2.60 s).
    - agent 1 (West straight): constant 7 m/s, s0=0 (conflict ≈4.15 s).
    """
    b = _base_builder("left_turn_passes_first")
    b.add_agent(route(0, "left"), constant_speed(7.0), 14.0)
    b.add_agent(route(2, "straight"), constant_speed(7.0), 0.0)
    return b.build()


def waits_until_end() -> Scenario:
    """East-bound left turn stops at the stop line and waits until observation ends.

    - agent 0 (SDC, East left): s0=16, stop_and_wait(6, 2, wait=1e6):
      stops at distance 25 (stop line) at t=3.0 and never moves again.
    - agent 1 (West straight): constant 8 m/s, s0=0, passes conflict at ≈3.64 s.
    """
    b = _base_builder("waits_until_end")
    b.add_agent(route(0, "left"), stop_and_wait(6.0, 2.0), 16.0)
    b.add_agent(route(2, "straight"), constant_speed(8.0), 0.0)
    return b.build()


def following_same_lane() -> Scenario:
    """Follower and leader moving in the same East-bound lane.

    - agent 0 (SDC, follower): constant 8 m/s, s0=0 (at x=-30).
    - agent 1 (leader): constant 7 m/s, s0=15 (at x=-15).
    Gap shrinks from 15 m to 6 m over 9 s. Conflict point e.g. (0, -OFFSET):
    follower arrives at 30/8=3.75 s, leader at 15/7≈2.143 s.
    """
    b = _base_builder("following_same_lane")
    r = route(0, "straight")
    b.add_agent(r, constant_speed(8.0), 0.0)
    b.add_agent(r, constant_speed(7.0), 15.0)
    return b.build()


def oncoming_pass_no_conflict() -> Scenario:
    """Opposite-direction vehicles passing in separate lanes (no conflict).

    - agent 0 (SDC, East-bound lane y=-OFFSET): constant 8 m/s, s0=0.
    - agent 1 (West-bound lane y=+OFFSET): constant 7 m/s, s0=0.
    Paths are parallel with 3.5 m lateral separation and never intersect.
    """
    b = _base_builder("oncoming_pass_no_conflict")
    b.add_agent(route(0, "straight"), constant_speed(8.0), 0.0)
    b.add_agent(route(2, "straight"), constant_speed(7.0), 0.0)
    return b.build()


def two_lane_merge() -> Scenario:
    """Two lanes merge into one; two vehicles approach the merge from each lane.

    Raw merge point: ``merge_point() = (MERGE_X, 0)``.
    - agent 0 (SDC, left approach lane A): constant 8 m/s, s0=8.
    - agent 1 (right approach lane B): constant 8 m/s, s0=0.
    Passage times are ``(s_merge - s0) / 8`` using each route's arclength.
    """
    b = _base_builder("two_lane_merge", build_merge_map())
    b.add_agent(merge_route(+1), constant_speed(8.0), 8.0)
    b.add_agent(merge_route(-1), constant_speed(8.0), 0.0)
    return b.build()


def lane_change_with_trailing_vehicle() -> Scenario:
    """Subject changes from right to left lane with a trailing car in the target lane.

    The subject path starts at x=-ARM_LENGTH in the right lane (y=-OFFSET) and
    changes smoothly to the left lane (y=+OFFSET) over x in [-5, +5].
    - agent 0 (SDC, subject): constant 8 m/s, s0=15 (starts at x=-15, right lane).
    - agent 1 (trailing vehicle, left lane straight): constant 9 m/s, s0=5
      (starts at x=-25).
    The conflict point is ``lane_change_conflict_point() = (5, OFFSET)``.
    """
    b = _base_builder("lane_change_with_trailing_vehicle", build_two_lane_road_map())
    b.add_agent(lane_change_route(), constant_speed(8.0), 15.0)
    b.add_agent(
        np.array([[-ARM_LENGTH, +OFFSET], [ARM_LENGTH, +OFFSET]]),
        constant_speed(9.0),
        5.0,
    )
    return b.build()


def turn_with_crosswalk_pedestrian() -> Scenario:
    """East-bound left turn interacting with a pedestrian on the North crosswalk.

    Raw conflict point: ``turn_crosswalk_conflict_point() = (OFFSET, CROSSWALK_MID)``.
    - agent 0 (SDC, East->North left turn): constant 6 m/s, s0=8.
    - agent 1 (pedestrian on North crosswalk y=CROSSWALK_MID): walks East from
      x=-3.5 to x=+3.5 at constant 1.2 m/s, s0=0.
    Pedestrian reaches the conflict point at (1.75+3.5)/1.2 = 4.375 s; the
    SDC reaches it at (route arclength - 8)/6 ≈ 4.93 s.
    """
    b = _base_builder("turn_with_crosswalk_pedestrian")
    b.add_agent(route(0, "left"), constant_speed(6.0), 8.0)
    half_road = OFFSET + LANE_WIDTH / 2.0
    ped_path = np.array(
        [[-half_road, CROSSWALK_MID], [half_road, CROSSWALK_MID]], dtype=np.float64
    )
    b.add_agent(
        ped_path,
        constant_speed(1.2),
        0.0,
        agent_type=AgentType.PEDESTRIAN,
        length=0.6,
        width=0.6,
    )
    return b.build()


PREBUILT: dict[str, Callable[[], Scenario]] = {
    "crossing_two_vehicles": crossing_two_vehicles,
    "left_turn_waits_for_oncoming": left_turn_waits_for_oncoming,
    "left_turn_passes_first": left_turn_passes_first,
    "waits_until_end": waits_until_end,
    "following_same_lane": following_same_lane,
    "oncoming_pass_no_conflict": oncoming_pass_no_conflict,
    "two_lane_merge": two_lane_merge,
    "lane_change_with_trailing_vehicle": lane_change_with_trailing_vehicle,
    "turn_with_crosswalk_pedestrian": turn_with_crosswalk_pedestrian,
}
