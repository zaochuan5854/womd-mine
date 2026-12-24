"""Shared facts about turning routes, approaches, exit lanes and regions.

A1 (left turn) and A2 (right turn) both need to answer the same geometric
questions about a route: which way did an agent approach the junction, which
lanes does a turn leave into, which side of the joint is the exit lane, and is
the overlap near the subject's junction.  Those answers live here once so the
two detectors do not copy each other; event-specific conditions (opposite
versus crossing approach, signal control, which approach enters a right-turn
exit road) stay in each detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from womomine import geometry, regions
from womomine.context import ScenarioContext
from womomine.lanes import TurnType
from womomine.maneuvers.turns import Turn


@dataclass(frozen=True)
class RouteOption:
    points: np.ndarray
    observed_length: float
    kind: str  # "straight", "left", "right" or "uturn"
    lane_ids: tuple[int, ...] = ()
    turn: Turn | None = None


def wrap_angle(value: float | np.ndarray) -> float | np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def angle_difference_deg(a: float, b: float) -> float:
    return float(abs(np.degrees(wrap_angle(float(a) - float(b)))))


def lane_end_heading(ctx: ScenarioContext, lane_id: int) -> float | None:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return None
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    for k in range(len(pts) - 2, -1, -1):
        seg = pts[k + 1] - pts[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def lane_start_heading(ctx: ScenarioContext, lane_id: int) -> float | None:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return None
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    for k in range(len(pts) - 1):
        seg = pts[k + 1] - pts[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def _observed_heading(ctx: ScenarioContext, agent: int) -> float | None:
    interp = ctx.interp
    h = geometry.first_moving_heading(
        interp.valid[agent],
        interp.xy[agent],
        interp.vel[agent],
        interp.heading[agent],
        0.3,
    )
    return float(h) if np.isfinite(h) else None


def _compute_base_approach_heading(ctx: ScenarioContext, agent: int) -> float | None:
    observed = _observed_heading(ctx, agent)
    track = ctx.lane_track(agent)
    graph = ctx.lane_graph
    sequence = [
        (int(lid), int(start), int(end))
        for lid, start, end in (getattr(track, "sequence", []) or [])
        if int(lid) >= 0 and int(lid) in ctx.scenario.map.lanes
    ]
    starts_in_intersection = False
    if sequence:
        try:
            starts_in_intersection = bool(graph.is_intersection_lane(sequence[0][0]))
        except (KeyError, ValueError):
            starts_in_intersection = False
    if observed is not None and not starts_in_intersection:
        return observed
    for lid, _start, _end in sequence:
        try:
            if graph.is_intersection_lane(lid):
                continue
        except (KeyError, ValueError):
            continue
        h = lane_end_heading(ctx, lid)
        if h is not None and np.isfinite(h):
            return h
    return observed


def base_approach_heading(ctx: ScenarioContext, agent: int) -> float | None:
    idx = int(agent)
    return ctx.memo(
        ("turn_routes.approach_heading", idx),
        lambda: _compute_base_approach_heading(ctx, idx),
    )


def approach_heading(
    ctx: ScenarioContext, agent: int, turns: list[Turn] | None = None
) -> float | None:
    """Travel direction before entering the junction.

    A clear turn's own approach heading wins.  Otherwise the first moving
    observed heading is used, unless the first lane in the lane track is
    already an intersection connector: then that heading may already be in
    the turn, so the first non-intersection lane's end heading is used.
    The base heading is computed once per agent in a scene.
    """
    if turns:
        return float(turns[0].approach_heading)
    return base_approach_heading(ctx, agent)


def turn_connector_points(ctx: ScenarioContext, turn: Turn) -> np.ndarray:
    parts: list[np.ndarray] = []
    for raw_lid in turn.connector_lanes:
        lane = ctx.scenario.map.lanes.get(int(raw_lid))
        if lane is None:
            continue
        pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
        if len(pts):
            parts.append(pts)
    if not parts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(parts)


def _build_connector_line(ctx: ScenarioContext, turn: Turn) -> LineString | Any | None:
    connector = turn_connector_points(ctx, turn)
    if connector.shape[0] == 0:
        return None
    if connector.shape[0] >= 2:
        return LineString(connector)
    return Point(float(connector[0, 0]), float(connector[0, 1]))


def connector_line(ctx: ScenarioContext, turn: Turn) -> LineString | Any | None:
    key = ("turn_routes.connector_line", tuple(int(v) for v in turn.connector_lanes))
    return ctx.memo(key, lambda: _build_connector_line(ctx, turn))


def _build_region_polygon(region: np.ndarray) -> Polygon:
    pts = np.asarray(region, dtype=np.float64).reshape(-1, 2)
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def region_polygon(ctx: ScenarioContext, region: np.ndarray) -> Polygon:
    return ctx.memo(
        ("turn_routes.region_polygon", region),
        lambda: _build_region_polygon(region),
    )


def region_near_subject_junction(
    ctx: ScenarioContext, turn: Turn, region: np.ndarray, max_distance_m: float
) -> bool:
    line = connector_line(ctx, turn)
    if line is None:
        return True
    poly = region_polygon(ctx, region)
    if poly.is_empty:
        return False
    return float(poly.distance(line)) <= max_distance_m + 1e-9


def turn_exit_lanes(ctx: ScenarioContext, turn: Turn) -> set[int]:
    lanes = ctx.scenario.map.lanes
    out: set[int] = set()
    if turn.exit_lane is not None and int(turn.exit_lane) in lanes:
        out.add(int(turn.exit_lane))
    if turn.connector_lanes:
        last = lanes.get(int(turn.connector_lanes[-1]))
        if last is not None:
            out.update(int(v) for v in last.exit_lanes if int(v) in lanes)
    return out


def route_destination_lanes(
    ctx: ScenarioContext, lane_ids: tuple[int, ...]
) -> tuple[set[int], bool]:
    """Non-intersection lanes a route enters after its last connector.

    Returns ``(lanes, known)``.  ``known`` is false when no non-intersection
    exit lane is present after a connector (or no connector was assigned at
    all), so the caller can treat the destination as undecided rather than
    silently using an approach lane.
    """
    graph = ctx.lane_graph
    valid: list[int] = []
    for raw_lid in lane_ids:
        lid = int(raw_lid)
        if lid < 0 or lid not in ctx.scenario.map.lanes:
            continue
        valid.append(lid)
    if not valid:
        return set(), False
    last_connector = -1
    for i, lid in enumerate(valid):
        try:
            if graph.is_intersection_lane(lid):
                last_connector = i
        except (KeyError, ValueError):
            continue
    if last_connector < 0:
        return set(), False
    exits = set(valid[last_connector + 1 :])
    if not exits:
        return set(), False
    return exits, True


def route_kind(ctx: ScenarioContext, lane_ids: tuple[int, ...]) -> str:
    graph = ctx.lane_graph
    has_right = False
    has_left = False
    has_uturn = False
    for raw_lid in lane_ids:
        lid = int(raw_lid)
        if lid < 0 or lid not in ctx.scenario.map.lanes:
            continue
        try:
            if not graph.is_intersection_lane(lid):
                continue
            kind = graph.turn_type(lid)
        except (KeyError, ValueError):
            continue
        if kind is TurnType.LEFT:
            has_left = True
        elif kind is TurnType.RIGHT:
            has_right = True
        elif kind is TurnType.UTURN:
            has_uturn = True
    if has_left and not has_right:
        return "left"
    if has_right:
        return "right"
    if has_uturn:
        return "uturn"
    return "straight"


def same_exit_lane(ctx: ScenarioContext, subject_turn: Turn, option: RouteOption) -> bool:
    subject_exits = turn_exit_lanes(ctx, subject_turn)
    if not subject_exits:
        return False
    if option.turn is not None:
        return bool(subject_exits & turn_exit_lanes(ctx, option.turn))
    return bool(subject_exits & {int(v) for v in option.lane_ids})


def region_for_option(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    subject_turn: Turn,
    opponent: int,
    option: RouteOption,
) -> np.ndarray | None:
    if option.kind == "right" and same_exit_lane(ctx, subject_turn, option):
        # Opposite approaches into one exit lane: a join by construction.
        return regions.joining_region(
            ctx, subject, subject_route, opponent, option.points, known_join=True
        )
    return regions.crossing_region(ctx, subject, subject_route, opponent, option.points)


def _observed_sweep(
    ctx: ScenarioContext,
    opponent: int,
    points: np.ndarray,
    length: float,
) -> Polygon | None:
    sample_step = 0.5
    count = max(2, int(np.ceil(length / sample_step)) + 1)
    ss = np.linspace(0.0, length, count)
    sample_points = geometry.polyline_sample_positions(points, ss)
    sample_points = geometry.polyline_dedupe(sample_points, 1e-9)
    if sample_points.shape[0] < 2:
        return None
    length_m, width_m = geometry.agent_size(ctx.scenario.agents, int(opponent))
    return geometry.swept_path(sample_points, 0.5 * length_m, 0.5 * width_m)


def observed_part_reaches_region(
    ctx: ScenarioContext,
    opponent: int,
    option: RouteOption,
    region: np.ndarray,
) -> bool:
    length = float(
        np.clip(option.observed_length, 0.0, geometry.polyline_length(option.points))
    )
    if length <= 1e-6:
        return False
    sweep = ctx.memo(
        (
            "turn_routes.observed_sweep",
            int(opponent),
            option.points,
            length,
        ),
        lambda: _observed_sweep(ctx, int(opponent), option.points, length),
    )
    if sweep is None:
        return False
    poly = region_polygon(ctx, region)
    if poly.is_empty:
        return False
    return float(sweep.intersection(poly).area) > 1e-3


def region_progress(
    ctx: ScenarioContext, subject_route: np.ndarray, region: np.ndarray
) -> float:
    pts = np.asarray(region, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return float("inf")
    poly = region_polygon(ctx, region)
    if poly.is_empty:
        return float("inf")
    centroid = poly.centroid
    s, _distance = geometry.polyline_project(
        subject_route, np.array([centroid.x, centroid.y], dtype=np.float64)
    )
    return float(s)


__all__ = [
    "RouteOption",
    "angle_difference_deg",
    "approach_heading",
    "base_approach_heading",
    "connector_line",
    "lane_end_heading",
    "lane_start_heading",
    "observed_part_reaches_region",
    "region_for_option",
    "region_near_subject_junction",
    "region_polygon",
    "region_progress",
    "route_destination_lanes",
    "route_kind",
    "same_exit_lane",
    "turn_connector_points",
    "turn_exit_lanes",
    "wrap_angle",
]
