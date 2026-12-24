"""Detector-independent broad population rules for blind evaluation sampling.

Each rule answers: is this (scenario, subject) in the broad population for a
given event type?  Rules deliberately use only neutral scene data (trajectory,
map lanes, lane graph).  Detector modules are never imported and detector
thresholds are not reused.

New event types can register a rule with :func:`register_population`; rules
receive ``(scenario, subject_index, lane_graph) -> bool`` and must be
deterministic and independent of detector outputs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from womomine import kinematics, lanes
from womomine.lanes import LaneGraph, TurnType
from womomine.types import AgentType, Scenario

PopulationRule = Callable[[Scenario, int, LaneGraph], bool]
LikelyRule = Callable[[Scenario, int, LaneGraph], bool]

POPULATION_RULES: dict[str, PopulationRule] = {}
LIKELY_RULES: dict[str, LikelyRule] = {}

# Broad-population thresholds.  They are intentionally loose: the purpose is
# to define an unbiased denominator, not to reproduce detector decisions.
TURN_MIN_DEG = 45.0  # "turned left/right" as a visible heading change
UTURN_MIN_DEG = 150.0  # exclude near-U-turns from A3's right/left turns
SLOW_SPEED_MPS = 2.0  # event_spec 3.1 low speed / stop threshold
SLOW_MIN_STEPS = 10  # 1 s at 10 Hz
MOVING_MIN_SPEED_MPS = 1.0  # event_spec 2.1 subject motion threshold


def register_population(type_id: str, rule: PopulationRule | None = None):
    """Register a broad-population predicate for an event type.

    Can be used directly (``register_population("A1", fn)``) or as a
    decorator.  A later registration for the same type replaces the previous
    rule, which keeps tests and extensions simple.
    """
    key = str(type_id).strip()
    if not key:
        raise ValueError("type_id must be non-empty")

    def _do(fn: PopulationRule) -> PopulationRule:
        if not callable(fn):
            raise TypeError("population rule must be callable")
        POPULATION_RULES[key] = fn
        return fn

    if rule is None:
        return _do
    return _do(rule)


def available_population_types() -> list[str]:
    return sorted(POPULATION_RULES)


def get_population_rule(type_id: str) -> PopulationRule:
    key = str(type_id).strip()
    try:
        return POPULATION_RULES[key]
    except KeyError as exc:
        available = ", ".join(available_population_types()) or "(none)"
        raise KeyError(
            f"no broad-population rule registered for type {key!r}; available: {available}"
        ) from exc


def register_likely(type_id: str, rule: LikelyRule | None = None):
    """Register a loose, detector-independent proximity rule for ``rand_likely``.

    A likely rule marks a subject in the broad population whose neutral scene
    geometry is close to a possible interaction partner.  It is intentionally
    loose; it is used only to split ``rand`` into a richer ``rand_likely``
    stratum and the remaining ``rand_rest`` stratum.
    """
    key = str(type_id).strip()
    if not key:
        raise ValueError("type_id must be non-empty")

    def _do(fn: LikelyRule) -> LikelyRule:
        if not callable(fn):
            raise TypeError("likely rule must be callable")
        LIKELY_RULES[key] = fn
        return fn

    if rule is None:
        return _do
    return _do(rule)


def available_likely_types() -> list[str]:
    return sorted(LIKELY_RULES)


def get_likely_rule(type_id: str) -> LikelyRule:
    key = str(type_id).strip()
    try:
        return LIKELY_RULES[key]
    except KeyError as exc:
        available = ", ".join(available_likely_types()) or "(none)"
        raise KeyError(
            f"no likely rule registered for type {key!r}; available: {available}"
        ) from exc


def _speed(scenario: Scenario, subject: int) -> np.ndarray:
    agents = scenario.agents
    return kinematics.speed(agents.vel[subject], agents.valid[subject]).astype(np.float64)


def _max_speed(scenario: Scenario, subject: int) -> float:
    speed = _speed(scenario, subject)
    valid = np.asarray(scenario.agents.valid[subject], dtype=bool) & np.isfinite(speed)
    if not np.any(valid):
        return 0.0
    return float(np.max(speed[valid]))


def _heading_turns_rad(scenario: Scenario, subject: int) -> tuple[float, float]:
    """Return (max left excursion, max absolute excursion) in radians.

    Excursions are measured from the first valid heading after unwrapping, so
    a turn that later straightens out is still counted in the broad population.
    Left is CCW positive.
    """
    agents = scenario.agents
    heading = np.asarray(agents.heading[subject], dtype=np.float64)
    valid = np.asarray(agents.valid[subject], dtype=bool) & np.isfinite(heading)
    if np.count_nonzero(valid) < 2:
        return 0.0, 0.0
    unwrapped = np.unwrap(heading[valid])
    delta = unwrapped - unwrapped[0]
    return float(np.max(delta)), float(np.max(np.abs(delta)))


def _has_slow_interval(scenario: Scenario, subject: int) -> bool:
    """True if speed < 2 m/s persists for at least 1 s (10 steps)."""
    agents = scenario.agents
    speed = _speed(scenario, subject)
    valid = np.asarray(agents.valid[subject], dtype=bool) & np.isfinite(speed)
    run = 0
    for step in range(len(speed)):
        if valid[step] and float(speed[step]) < SLOW_SPEED_MPS:
            run += 1
            if run >= SLOW_MIN_STEPS:
                return True
        else:
            run = 0
    return False


def _lane_track(scenario: Scenario, subject: int, graph: LaneGraph) -> object | None:
    try:
        return lanes.match_lanes(scenario, subject, graph=graph)
    except Exception:
        return None


def _approach_has_turn(
    track: object | None, graph: LaneGraph, target_turns: set[TurnType]
) -> bool:
    if track is None:
        return False
    lane_ids = getattr(track, "lane_id", None)
    if lane_ids is None:
        return False
    for raw_lid in np.unique(np.asarray(lane_ids)):
        lid = int(raw_lid)
        if lid < 0:
            continue
        try:
            if graph.turn_type(lid) in target_turns:
                return True
            if graph.approach_exits(lid) & target_turns:
                return True
        except (KeyError, ValueError):
            continue
    return False


def _is_intersection_lane(graph: LaneGraph, lane_id: int) -> bool:
    try:
        return bool(graph.is_intersection_lane(lane_id))
    except KeyError:
        return False


def _sequence_lanes(track: object | None) -> list[tuple[int, int, int]]:
    if track is None:
        return []
    seq = getattr(track, "sequence", None)
    out: list[tuple[int, int, int]] = []
    if seq:
        for item in seq:
            try:
                lid, start, end = item
            except (TypeError, ValueError):
                continue
            if int(lid) >= 0:
                out.append((int(lid), int(start), int(end)))
        return out
    lane_ids = getattr(track, "lane_id", None)
    if lane_ids is None:
        return []
    arr = np.asarray(lane_ids).reshape(-1)
    start = None
    prev = None
    for step, value in enumerate(arr):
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
        out.append((prev, start, len(arr) - 1))
    return out


@register_population("A1")
def population_a1(scenario: Scenario, subject: int, graph: LaneGraph) -> bool:
    """A1 broad population: turned left >=45 deg or waited in a left approach."""
    max_left, _max_abs = _heading_turns_rad(scenario, subject)
    if max_left >= np.deg2rad(TURN_MIN_DEG):
        return True
    if not _has_slow_interval(scenario, subject):
        return False
    track = _lane_track(scenario, subject, graph)
    return _approach_has_turn(track, graph, {TurnType.LEFT})


@register_population("A3")
def population_a3(scenario: Scenario, subject: int, graph: LaneGraph) -> bool:
    """A3 broad population: turned left/right >=45 deg or waited at such approach."""
    _max_left, max_abs = _heading_turns_rad(scenario, subject)
    deg = float(np.rad2deg(max_abs))
    if TURN_MIN_DEG <= deg < UTURN_MIN_DEG:
        return True
    if not _has_slow_interval(scenario, subject):
        return False
    track = _lane_track(scenario, subject, graph)
    return _approach_has_turn(track, graph, {TurnType.LEFT, TurnType.RIGHT})


@register_population("B1")
def population_b1(scenario: Scenario, subject: int, graph: LaneGraph) -> bool:
    """B1 broad population: moving subject whose nearest lane may shift laterally.

    A lane with an adjacent (left/right) neighbor outside an intersection, or a
    recorded transition to such a neighboring lane, counts as possible lateral
    movement.  Intersection-only branch changes are excluded.
    """
    if _max_speed(scenario, subject) < MOVING_MIN_SPEED_MPS:
        return False
    track = _lane_track(scenario, subject, graph)
    seq = _sequence_lanes(track)
    lanes_map = scenario.map.lanes
    for lid, _start, _end in seq:
        if _is_intersection_lane(graph, lid):
            continue
        lane = lanes_map.get(lid)
        if lane is not None and (lane.left_neighbors or lane.right_neighbors):
            return True
    for i in range(len(seq) - 1):
        lid1 = seq[i][0]
        lid2 = seq[i + 1][0]
        if lid1 == lid2:
            continue
        if _is_intersection_lane(graph, lid1) and _is_intersection_lane(graph, lid2):
            continue
        lane1 = lanes_map.get(lid1)
        if lane1 is None:
            continue
        neighbors = [int(n.lane_id) for n in (*lane1.left_neighbors, *lane1.right_neighbors)]
        if lid2 in neighbors:
            return True
    return False


@register_population("B2")
def population_b2(scenario: Scenario, subject: int, graph: LaneGraph) -> bool:
    """B2 broad population: subject's path has an off-intersection merge point."""
    merge_points = graph.merge_points()
    if not merge_points:
        return False
    targets = {int(mp.lane_id) for mp in merge_points}
    targets.update(int(a) for mp in merge_points for a in mp.approach_lane_ids)
    track = _lane_track(scenario, subject, graph)
    if track is None:
        return False
    seen = {
        int(lid)
        for lid in np.unique(np.asarray(getattr(track, "lane_id", np.zeros(0, dtype=np.int64))))
        if int(lid) >= 0
    }
    if seen & targets:
        return True
    t = int(scenario.current_time_index)
    t = min(max(t, 0), 90)
    try:
        paths = lanes.future_paths(scenario, graph, track, subject, t)
    except Exception:
        paths = []
    merge_xys = [np.asarray(mp.xy, dtype=np.float64).reshape(2) for mp in merge_points]
    for path in paths:
        path_lanes = {int(lid) for lid in getattr(path, "lane_ids", [])}
        if path_lanes & targets:
            return True
        pts = np.asarray(getattr(path, "points", np.zeros((0, 2))), dtype=np.float64)
        if pts.ndim == 2 and pts.shape[0] and pts.shape[1] == 2:
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts):
                for xy in merge_xys:
                    if float(np.min(np.linalg.norm(pts - xy[None, :], axis=1))) <= 2.0:
                        return True
    return False



# ---------------------------------------------------------------------------
# Loose likely-interaction rules (rand_likely vs rand_rest)

NEAR_TIME_WINDOW_STEPS = 60  # 6 s at 10 Hz
A1_PATH_NEAR_M = 5.0
A1_OPPOSITE_MIN_DEG = 135.0
A3_PATH_NEAR_M = 3.0
A3_TOWARD_NEAR_M = 10.0
A3_TOWARD_MIN_COS = 0.5
B1_LATERAL_SHIFT_M = 1.0
B1_SIDE_MIN_M = 0.5
B1_VEHICLE_RANGE_M = 40.0
B2_MIN_APPROACH_DIST_M = 70.0
B2_LANE_NEAR_M = 4.0


def _points_and_times(scenario: Scenario, idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (valid times, xy points) for an agent's observed trajectory."""
    agents = scenario.agents
    valid = np.asarray(agents.valid[idx], dtype=bool)
    xy = np.asarray(agents.xy[idx], dtype=np.float64)
    good = valid & np.isfinite(xy).all(axis=1)
    times = np.flatnonzero(good)
    return times, xy[good]


def _headings(scenario: Scenario, idx: int, times: np.ndarray) -> np.ndarray:
    raw = np.asarray(scenario.agents.heading[idx], dtype=np.float64)
    h = raw[times] if len(times) else np.zeros(0, dtype=np.float64)
    # Fill missing headings from the trajectory tangent where possible.
    finite = np.isfinite(h)
    if not np.all(finite):
        xy = np.asarray(scenario.agents.xy[idx], dtype=np.float64)[times]
        if len(xy) >= 2:
            diffs = np.diff(xy, axis=0)
            seg_h = np.arctan2(diffs[:, 1], diffs[:, 0])
            for i in range(len(h)):
                if not np.isfinite(h[i]):
                    if i < len(seg_h) and np.linalg.norm(diffs[i]) > 1e-6:
                        h[i] = seg_h[i]
                    elif i > 0 and np.linalg.norm(diffs[i - 1]) > 1e-6:
                        h[i] = seg_h[i - 1]
    return h


def _reference_heading(scenario: Scenario, idx: int) -> float | None:
    times, _xy = _points_and_times(scenario, idx)
    if len(times) == 0:
        return None
    h = _headings(scenario, idx, times)
    finite = h[np.isfinite(h)]
    if len(finite) == 0:
        return None
    # Circular mean of the first few valid headings gives a stable approach
    # direction even if the agent later turns.
    first = finite[:5]
    return float(np.arctan2(np.mean(np.sin(first)), np.mean(np.cos(first))))


def _polyline_headings(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    seg = np.diff(pts, axis=0)
    seg_h = np.arctan2(seg[:, 1], seg[:, 0])
    out = np.empty(n, dtype=np.float64)
    out[:-1] = seg_h
    out[-1] = seg_h[-1]
    for i in range(n - 1):
        if np.linalg.norm(seg[i]) <= 1e-9:
            if i > 0:
                out[i] = out[i - 1]
            else:
                out[i] = seg_h[i + 1] if i + 1 < len(seg_h) else 0.0
    return out


def _cumulative_heading_change(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    seg = np.diff(pts, axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    good = lengths > 1e-9
    if np.count_nonzero(good) < 2:
        return 0.0
    seg = seg[good]
    h = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
    return float(h[-1] - h[0])


def _path_is_turn(path: object, graph: LaneGraph, turns: set[TurnType]) -> bool:
    lane_ids = getattr(path, "lane_ids", []) or []
    for raw in lane_ids:
        try:
            if graph.turn_type(int(raw)) in turns:
                return True
        except (KeyError, ValueError):
            continue
    points = np.asarray(getattr(path, "points", np.zeros((0, 2))), dtype=np.float64)
    angle = _cumulative_heading_change(points)
    if TurnType.LEFT in turns and angle >= np.deg2rad(35.0):
        return True
    return bool(TurnType.RIGHT in turns and angle <= -np.deg2rad(35.0))


def _subject_paths(
    scenario: Scenario,
    subject: int,
    graph: LaneGraph,
    turns: set[TurnType],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return (points, times_steps, headings) for observed + turning paths."""
    paths: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    times, xy = _points_and_times(scenario, subject)
    if len(times):
        paths.append((xy, times.astype(np.float64), _headings(scenario, subject, times)))
    track = _lane_track(scenario, subject, graph)
    if track is None:
        return paths
    t0 = int(scenario.current_time_index)
    t0 = min(max(t0, 0), 90)
    try:
        candidates = lanes.future_paths(scenario, graph, track, subject, t0)
    except Exception:
        candidates = []
    speed = _speed(scenario, subject)
    valid_speed = speed[np.isfinite(speed)]
    median_speed = float(np.median(valid_speed)) if len(valid_speed) else 2.0
    speed_ref = max(2.0, median_speed)
    for cand in candidates:
        if not _path_is_turn(cand, graph, turns):
            continue
        pts = np.asarray(getattr(cand, "points", np.zeros((0, 2))), dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 2:
            continue
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) == 0:
            continue
        if len(pts) >= 2:
            seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        else:
            cum = np.zeros(1, dtype=np.float64)
        path_times = t0 + cum / speed_ref * 10.0
        paths.append((pts, path_times, _polyline_headings(pts)))
    return paths


def _near_time_paths(
    trajectory_times: np.ndarray,
    trajectory_xy: np.ndarray,
    path_points: np.ndarray,
    path_times: np.ndarray,
    max_dist_m: float,
    max_dt_steps: float = NEAR_TIME_WINDOW_STEPS,
) -> bool:
    if len(trajectory_times) == 0 or len(path_points) == 0:
        return False
    dxy = trajectory_xy[:, None, :] - path_points[None, :, :]
    d2 = np.sum(dxy * dxy, axis=-1)
    dt = np.abs(trajectory_times[:, None] - path_times[None, :])
    return bool(np.any((d2 <= max_dist_m * max_dist_m) & (dt <= max_dt_steps)))


@register_likely("A1")
def likely_a1(scenario: Scenario, subject: int, graph: LaneGraph) -> bool:
    """A1 likely: an opposing vehicle passes near the subject's left-turn path."""
    if not population_a1(scenario, subject, graph):
        return False
    subject_heading = _reference_heading(scenario, subject)
    if subject_heading is None:
        return False
    subject_paths = _subject_paths(scenario, subject, graph, {TurnType.LEFT})
    if not subject_paths:
        return False
    agents = scenario.agents
    for other in range(len(agents.ids)):
        if other == subject:
            continue
        if int(agents.types[other]) != int(AgentType.VEHICLE):
            continue
        other_heading = _reference_heading(scenario, other)
        if other_heading is None:
            continue
        diff = abs(float(_wrap_angle(other_heading - subject_heading)))
        if diff < np.deg2rad(A1_OPPOSITE_MIN_DEG):
            continue
        other_times, other_xy = _points_and_times(scenario, other)
        if len(other_times) == 0:
            continue
        for pts, times, _headings_p in subject_paths:
            if _near_time_paths(
                other_times.astype(np.float64),
                other_xy,
                pts,
                times,
                A1_PATH_NEAR_M,
            ):
                return True
    return False


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


@register_likely("A3")
def likely_a3(scenario: Scenario, subject: int, graph: LaneGraph) -> bool:
    """A3 likely: pedestrian/cyclist passes near or heads toward the turning path."""
    if not population_a3(scenario, subject, graph):
        return False
    subject_paths = _subject_paths(
        scenario, subject, graph, {TurnType.LEFT, TurnType.RIGHT}
    )
    if not subject_paths:
        return False
    agents = scenario.agents
    for other in range(len(agents.ids)):
        if other == subject:
            continue
        if int(agents.types[other]) not in (
            int(AgentType.PEDESTRIAN),
            int(AgentType.CYCLIST),
        ):
            continue
        other_times, other_xy = _points_and_times(scenario, other)
        if len(other_times) == 0:
            continue
        other_h = _headings(scenario, other, other_times)
        for pts, times, _headings_p in subject_paths:
            if len(pts) == 0:
                continue
            if _near_time_paths(
                other_times.astype(np.float64), other_xy, pts, times, A3_PATH_NEAR_M
            ):
                return True
            # Heading toward the turning path (e.g. waiting at the crosswalk
            # facing it, or approaching it beyond the 3 m pass band).
            for i in range(len(other_times)):
                h = other_h[i]
                if not np.isfinite(h):
                    continue
                dxy = pts - other_xy[i][None, :]
                d2 = np.sum(dxy * dxy, axis=1)
                j = int(np.argmin(d2))
                dist = float(np.sqrt(d2[j]))
                if dist > A3_TOWARD_NEAR_M or dist <= 1e-6:
                    continue
                if abs(float(other_times[i]) - float(times[j])) > NEAR_TIME_WINDOW_STEPS:
                    continue
                direction = dxy[j] / dist
                cos_to = float(
                    np.cos(h) * direction[0] + np.sin(h) * direction[1]
                )
                if cos_to >= A3_TOWARD_MIN_COS:
                    return True
    return False


@register_likely("B1")
def likely_b1(scenario: Scenario, subject: int, graph: LaneGraph) -> bool:
    """B1 likely: lateral movement/offset and a vehicle on that side within 40 m."""
    if not population_b1(scenario, subject, graph):
        return False
    # Turning subjects shift laterally inside junctions; they are not lane changes.
    if _heading_turns_rad(scenario, subject)[1] >= np.deg2rad(TURN_MIN_DEG):
        return False
    track = _lane_track(scenario, subject, graph)
    if track is None:
        return False
    lanes_map = scenario.map.lanes
    seq = _sequence_lanes(track)
    sides: set[int] = set()  # +1 left, -1 right
    for i in range(len(seq) - 1):
        lid1, lid2 = seq[i][0], seq[i + 1][0]
        if lid1 == lid2:
            continue
        if _is_intersection_lane(graph, lid1) or _is_intersection_lane(graph, lid2):
            continue
        lane1 = lanes_map.get(lid1)
        if lane1 is None:
            continue
        if lid2 in {int(n.lane_id) for n in lane1.left_neighbors}:
            sides.add(1)
        if lid2 in {int(n.lane_id) for n in lane1.right_neighbors}:
            sides.add(-1)
    d = np.asarray(getattr(track, "d", np.zeros(0)), dtype=np.float64)
    lane_ids = np.asarray(getattr(track, "lane_id", np.zeros(0)), dtype=np.int64)
    for step in range(min(len(d), len(lane_ids))):
        if not np.isfinite(d[step]):
            continue
        lid = int(lane_ids[step])
        if lid < 0 or _is_intersection_lane(graph, lid):
            continue
        if d[step] >= B1_LATERAL_SHIFT_M:
            sides.add(1)
        elif d[step] <= -B1_LATERAL_SHIFT_M:
            sides.add(-1)
    if not sides:
        return False

    subj_times, subj_xy = _points_and_times(scenario, subject)
    if len(subj_times) == 0:
        return False
    subj_h = _headings(scenario, subject, subj_times)
    agents = scenario.agents
    for other in range(len(agents.ids)):
        if other == subject:
            continue
        if int(agents.types[other]) != int(AgentType.VEHICLE):
            continue
        other_times, other_xy = _points_and_times(scenario, other)
        if len(other_times) == 0:
            continue
        # Match the two agents at the same step where both are observed.
        common, si, oi = np.intersect1d(
            subj_times, other_times, assume_unique=True, return_indices=True
        )
        if len(common) == 0:
            continue
        rel = other_xy[oi] - subj_xy[si]
        dist = np.linalg.norm(rel, axis=1)
        h = subj_h[si]
        left = np.stack([-np.sin(h), np.cos(h)], axis=-1)
        lat = np.sum(rel * left, axis=1)
        for side in sides:
            if np.any((dist <= B1_VEHICLE_RANGE_M) & (side * lat >= B1_SIDE_MIN_M)):
                return True
    return False


def _merge_points_for_subject(
    scenario: Scenario,
    subject: int,
    graph: LaneGraph,
    track: object | None,
) -> list[tuple[object, set[int]]]:
    """Return (merge_point, subject_approach_lanes) relevant to the subject."""
    merge_points = graph.merge_points()
    if not merge_points or track is None:
        return []
    seen: set[int] = set()
    lane_ids = getattr(track, "lane_id", np.zeros(0, dtype=np.int64))
    for raw in np.unique(np.asarray(lane_ids)):
        lid = int(raw)
        if lid >= 0:
            seen.add(lid)
    t = int(scenario.current_time_index)
    t = min(max(t, 0), 90)
    try:
        paths = lanes.future_paths(scenario, graph, track, subject, t)
    except Exception:
        paths = []
    path_lane_sets: list[set[int]] = []
    for path in paths:
        path_lane_sets.append({int(v) for v in getattr(path, "lane_ids", []) or []})
        seen.update(path_lane_sets[-1])
    out: list[tuple[object, set[int]]] = []
    for mp in merge_points:
        approaches = {int(v) for v in mp.approach_lane_ids}
        subj_approaches = seen & approaches
        if subj_approaches:
            out.append((mp, subj_approaches))
            continue
        # A future path may pass geometrically through the merge point even
        # without naming the approach lane.
        target = np.asarray(mp.xy, dtype=np.float64).reshape(2)
        for path in paths:
            pts = np.asarray(getattr(path, "points", np.zeros((0, 2))), dtype=np.float64)
            if pts.ndim == 2 and len(pts) and np.min(
                np.linalg.norm(pts - target[None, :], axis=1)
            ) <= 2.0:
                out.append((mp, set()))
                break
    return out


def _arrival_time_steps(
    scenario: Scenario, idx: int, target_xy: np.ndarray
) -> float | None:
    times, xy = _points_and_times(scenario, idx)
    if len(times) == 0:
        return None
    target = np.asarray(target_xy, dtype=np.float64).reshape(2)
    dists = np.linalg.norm(xy - target[None, :], axis=1)
    closest = int(np.argmin(dists))
    if float(dists[closest]) <= 8.0:
        return float(times[closest])
    agents = scenario.agents
    vel = np.asarray(agents.vel[idx], dtype=np.float64)[times]
    speed = np.linalg.norm(vel, axis=1)
    best: float | None = None
    for i in range(len(times)):
        sp = float(speed[i])
        if not np.isfinite(sp) or sp < 0.5:
            continue
        delta = target - xy[i]
        d = float(np.linalg.norm(delta))
        if d <= 1e-6:
            return float(times[i])
        cos_to = float(np.sum(vel[i] * delta) / (sp * d))
        if cos_to <= 0.3:
            continue
        eta = float(times[i]) + d / sp * 10.0
        if best is None or eta < best:
            best = eta
    if best is not None:
        return best
    # Fallback for a stopped or slowly moving subject: assume 2 m/s.
    return float(times[closest]) + float(dists[closest]) / 2.0 * 10.0


def _on_any_approach_lane(
    scenario: Scenario, idx: int, graph: LaneGraph, lane_ids: set[int]
) -> bool:
    if not lane_ids:
        return False
    times, xy = _points_and_times(scenario, idx)
    if len(times) == 0:
        return False
    for lid in lane_ids:
        if lid not in scenario.map.lanes:
            continue
        for point in xy:
            try:
                _s, d = graph.project(lid, point)
            except (KeyError, ValueError):
                continue
            if np.isfinite(d) and abs(float(d)) <= B2_LANE_NEAR_M:
                return True
    return False


@register_likely("B2")
def likely_b2(scenario: Scenario, subject: int, graph: LaneGraph) -> bool:
    """B2 likely: a vehicle approaches the merge from another lane within 6 s."""
    if not population_b2(scenario, subject, graph):
        return False
    track = _lane_track(scenario, subject, graph)
    relevant = _merge_points_for_subject(scenario, subject, graph, track)
    if not relevant:
        return False
    agents = scenario.agents
    for mp, subj_approaches in relevant:
        target = np.asarray(mp.xy, dtype=np.float64).reshape(2)
        t_subj = _arrival_time_steps(scenario, subject, target)
        if t_subj is None:
            continue
        other_approaches = {
            int(v) for v in mp.approach_lane_ids if int(v) not in subj_approaches
        }
        for other in range(len(agents.ids)):
            if other == subject:
                continue
            if int(agents.types[other]) != int(AgentType.VEHICLE):
                continue
            other_times, other_xy = _points_and_times(scenario, other)
            if len(other_times) == 0:
                continue
            min_dist = float(
                np.min(np.linalg.norm(other_xy - target[None, :], axis=1))
            )
            if min_dist > B2_MIN_APPROACH_DIST_M:
                continue
            if not _on_any_approach_lane(scenario, other, graph, other_approaches):
                continue
            t_other = _arrival_time_steps(scenario, other, target)
            if t_other is None:
                continue
            if abs(float(t_subj) - float(t_other)) <= NEAR_TIME_WINDOW_STEPS:
                return True
    return False


__all__ = [
    "LIKELY_RULES",
    "POPULATION_RULES",
    "LikelyRule",
    "PopulationRule",
    "available_likely_types",
    "available_population_types",
    "get_likely_rule",
    "get_population_rule",
    "likely_a1",
    "likely_a3",
    "likely_b1",
    "likely_b2",
    "register_likely",
    "register_population",
]
