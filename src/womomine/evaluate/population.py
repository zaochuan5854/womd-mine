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
from womomine.types import Scenario

PopulationRule = Callable[[Scenario, int, LaneGraph], bool]

POPULATION_RULES: dict[str, PopulationRule] = {}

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


__all__ = [
    "POPULATION_RULES",
    "PopulationRule",
    "available_population_types",
    "get_population_rule",
    "register_population",
]
