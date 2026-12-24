"""Left and right turns at intersections (used by A1, A2, A3 and A5).

Turn recognition combines the map's intersection connectors with the observed
heading change, so a bend in a road, a straight pass or a lane change is not a
turn.  Every plausible turn is kept: a small set of conditions that can fall
slightly short is reported in ``Turn.doubts`` instead of dropping the maneuver.

Doubt names (all documented in :class:`TurnConfig`):

``intent_unknown``
    The vehicle waited until the end of the observation in a lane that can go
    to more than one turn direction.  One doubtful turn is returned per
    possible direction (spec ch. 4 keeps these out of events).
``turn_angle_small``
    A matching connector was observed and left, but the observed heading
    change was only 30-45 degrees (within ``near_turn_margin_deg`` below
    ``min_turn_deg``).
``turn_angle_large``
    A matching connector was observed, but the heading change was 150-165
    degrees (within ``near_turn_margin_deg`` above ``max_turn_deg``); larger
    changes are U-turns and are not returned.
``connector_missing``
    The observed heading turned 30-165 degrees along a map turn connector
    (within ``connector_proximity_m`` of its centerline), but the lane matcher
    never assigned that connector to the vehicle.

Curves, straight-through vehicles, lane changes, driveway movements and
U-turns are outside the near-miss band and are not returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from shapely.geometry import Point, Polygon

from womomine import geometry, kinematics
from womomine.context import ScenarioContext
from womomine.events import IntentSource
from womomine.lanes import TurnType
from womomine.types import AgentType, Scenario


class TurnDirection(StrEnum):
    LEFT = "left"
    RIGHT = "right"


class TurnStage(StrEnum):
    COMPLETED = "completed"  # left the junction on the exit road
    IN_PROGRESS = "in_progress"  # observation ended after the turn had begun
    ABORTED = "aborted"  # began to turn, then gave up and went another way or back
    WAITING = "waiting"  # never began to turn; only from a dedicated turn lane


@dataclass(frozen=True)
class TurnConfig:
    """Thresholds for turn recognition and near-miss ("doubts") bands.

    Angles in degrees, distances in metres, speeds in m/s, time at 10 Hz.
    Initial values are based on the shared geometry conventions and the
    first-version detectors' 45-degree left/right threshold.
    """

    # Clear left/right turn range.  Lane-speed noise and corner cutting can
    # move a nominal 90-degree turn by roughly 15 degrees; a U-turn is above
    # near_turn_max_deg.
    min_turn_deg: float = 45.0
    max_turn_deg: float = 150.0
    # "Slightly failed" band around the above range (15 degrees = the same
    # order as lane-width / corner-cutting noise, well below a 90-degree
    # straight/turn ambiguity).
    near_turn_margin_deg: float = 15.0
    # A turn has visibly begun once heading has moved this far from the
    # approach direction.
    begun_turn_deg: float = 10.0
    # t_turn_start: heading leaves the approach heading by this much.
    turn_start_deg: float = 10.0
    # Aborted turn: progress reached this far, then returned by this much.
    abort_min_progress_deg: float = 25.0
    abort_reversal_deg: float = 20.0
    # After reversing, the vehicle must actually travel this far in the new
    # direction; heading flips while nearly stopped are noise, not an abort.
    abort_min_travel_m: float = 2.0
    # Missing-connector fallback: observed path must pass this close to a
    # map turn connector (lane half-width plus lateral tolerance).
    connector_proximity_m: float = 3.0
    connector_heading_tol_deg: float = 45.0
    # Route extension after the end of the connector.
    route_past_turn_m: float = 15.0
    # Waiting at the end of observation.
    wait_speed_mps: float = 2.0
    wait_min_s: float = 0.5
    # A vehicle centre this far inside a connector has left the stop line
    # boundary (used to tell approach waiting from waiting in the connector).
    connector_progress_margin_m: float = 1.0
    # Driveway check radius around the turn connector.
    driveway_check_radius_m: float = 10.0


DEFAULT_CONFIG = TurnConfig()
DT = kinematics.DT
N_STEPS = kinematics.N_STEPS


@dataclass(frozen=True)
class Turn:
    """One turn of one agent. Steps are 0..90; ``None`` means not observed."""

    agent: int
    direction: TurnDirection
    stage: TurnStage
    intent_source: IntentSource
    approach_lane: int | None
    connector_lanes: tuple[int, ...]
    exit_lane: int | None
    stop_line_xy: np.ndarray | None  # end of the approach lane
    approach_heading: float  # travel direction before the turn (rad)
    t_first: int  # first step of the observed run containing the turn
    t_enter: int | None  # front of the body crosses the stop line
    t_turn_start: int | None  # heading starts to leave approach_heading
    t_exit: int | None  # body has left the connector
    # Observed path from t_first, extended along lanes to 15 m past the turn.
    route: np.ndarray
    observed_length: float  # arclength of the observed part of ``route``
    # Names of checks that fell slightly short; empty for a clear case.
    doubts: tuple[str, ...]


# ---------------------------------------------------------------------------
# Geometry / lane helpers


def _wrap_angle(value: np.ndarray | float) -> np.ndarray | float:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def _valid_steps(ctx: ScenarioContext, agent: int) -> np.ndarray:
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool)
    finite = np.isfinite(interp.xy[agent]).all(axis=1) & np.isfinite(interp.heading[agent])
    return np.flatnonzero(valid & finite)


def _valid_runs(steps: np.ndarray) -> list[tuple[int, int]]:
    if steps.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = int(steps[0])
    prev = start
    for value in steps[1:].tolist():
        value = int(value)
        if value != prev + 1:
            runs.append((start, prev))
            start = value
        prev = value
    runs.append((start, prev))
    return runs


def _lane_points(scenario: Scenario, lane_id: int) -> np.ndarray:
    lane = scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)


def _polyline_end_heading(points: np.ndarray) -> float | None:
    if len(points) < 2:
        return None
    for k in range(len(points) - 2, -1, -1):
        seg = points[k + 1] - points[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def _polyline_start_heading(points: np.ndarray) -> float | None:
    if len(points) < 2:
        return None
    for k in range(len(points) - 1):
        seg = points[k + 1] - points[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def _lane_end_heading(scenario: Scenario, lane_id: int | None) -> float | None:
    if lane_id is None:
        return None
    return _polyline_end_heading(_lane_points(scenario, int(lane_id)))


def _lane_start_heading(scenario: Scenario, lane_id: int | None) -> float | None:
    if lane_id is None:
        return None
    return _polyline_start_heading(_lane_points(scenario, int(lane_id)))


def _matching_turn_type(direction: TurnDirection) -> TurnType:
    return TurnType.LEFT if direction is TurnDirection.LEFT else TurnType.RIGHT


def _connector_direction(ctx: ScenarioContext, lane_id: int) -> TurnDirection | None:
    graph = ctx.lane_graph
    try:
        if not graph.is_intersection_lane(int(lane_id)):
            return None
        turn_type = graph.turn_type(int(lane_id))
    except (KeyError, ValueError):
        return None
    if turn_type is TurnType.LEFT:
        return TurnDirection.LEFT
    if turn_type is TurnType.RIGHT:
        return TurnDirection.RIGHT
    return None


def _dedupe_points(points: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] == 0:
        return arr
    keep = [0]
    for i in range(1, arr.shape[0]):
        if not np.isfinite(arr[i]).all():
            continue
        if float(np.linalg.norm(arr[i] - arr[keep[-1]])) > tol:
            keep.append(i)
    return arr[keep]


def _polyline_length(points: np.ndarray) -> float:
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(arr) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)))


def _project_polyline(points: np.ndarray, xy: np.ndarray) -> tuple[float, float]:
    """Return (arclength s, distance) of nearest point on a polyline."""
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(xy, dtype=np.float64).reshape(2)
    if arr.shape[0] == 0:
        return 0.0, float("inf")
    if arr.shape[0] == 1:
        return 0.0, float(np.linalg.norm(target - arr[0]))
    seg = np.diff(arr, axis=0)
    l2 = np.sum(seg * seg, axis=1)
    delta = target[None, :] - arr[:-1]
    t = np.sum(delta * seg, axis=1) / np.maximum(l2, 1e-18)
    t = np.clip(t, 0.0, 1.0)
    closest = arr[:-1] + t[:, None] * seg
    dist2 = np.sum((target[None, :] - closest) ** 2, axis=1)
    j = int(np.argmin(dist2))
    return float(np.sum(np.sqrt(l2[:j])) + t[j] * np.sqrt(l2[j])), float(np.sqrt(dist2[j]))


def _point_along_polyline(points: np.ndarray, s: float) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] == 0:
        return np.zeros(2, dtype=np.float64)
    if arr.shape[0] == 1:
        return arr[0].copy()
    seg = np.diff(arr, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = float(cum[-1])
    s_val = float(np.clip(s, 0.0, total))
    if total <= 1e-12:
        return arr[0].copy()
    idx = int(np.searchsorted(cum, s_val, side="right") - 1)
    idx = min(max(idx, 0), len(seg_len) - 1)
    if seg_len[idx] <= 1e-12:
        return arr[idx].copy()
    tau = (s_val - float(cum[idx])) / float(seg_len[idx])
    return arr[idx] * (1.0 - tau) + arr[idx + 1] * tau


def _polyline_cumulative(points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(arr) < 2:
        return np.zeros(len(arr), dtype=np.float64)
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(seg)))


def _connector_points(scenario: Scenario, connector_lanes: tuple[int, ...]) -> np.ndarray:
    parts: list[np.ndarray] = []
    for lid in connector_lanes:
        pts = _lane_points(scenario, int(lid))
        if len(pts):
            parts.append(pts)
    if not parts:
        return np.zeros((0, 2), dtype=np.float64)
    return _dedupe_points(np.concatenate(parts, axis=0))


def _connector_chain(
    ctx: ScenarioContext, first_lane: int, direction: TurnDirection
) -> tuple[int, ...]:
    """One same-direction connector plus any chained connector pieces."""
    graph = ctx.lane_graph
    first = int(first_lane)
    chain = [first]
    seen = {first}
    group = graph.intersection_of(first)
    cur = first
    while True:
        lane = ctx.scenario.map.lanes.get(cur)
        if lane is None:
            break
        nxt_choices: list[int] = []
        for nxt in lane.exit_lanes:
            nxt = int(nxt)
            if nxt in seen or nxt not in ctx.scenario.map.lanes:
                continue
            if not graph.is_intersection_lane(nxt):
                continue
            if graph.intersection_of(nxt) != group:
                continue
            if _connector_direction(ctx, nxt) is not direction:
                continue
            nxt_choices.append(nxt)
        if len(nxt_choices) != 1:
            break
        cur = nxt_choices[0]
        chain.append(cur)
        seen.add(cur)
    return tuple(chain)


def _reachable_connector_chains(
    ctx: ScenarioContext, lane_id: int, direction: TurnDirection
) -> list[tuple[int, ...]]:
    """Map connectors of ``direction`` reachable from an approach lane."""
    graph = ctx.lane_graph
    scenario = ctx.scenario
    seen: set[int] = set()
    stack = [int(lane_id)]
    firsts: list[int] = []
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        lane = scenario.map.lanes.get(cur)
        if lane is None:
            continue
        if cur != int(lane_id) and graph.is_intersection_lane(cur):
            if _connector_direction(ctx, cur) is direction:
                firsts.append(cur)
            continue
        for nxt in lane.exit_lanes:
            nxt = int(nxt)
            if nxt in scenario.map.lanes and nxt not in seen:
                if graph.is_intersection_lane(nxt):
                    if _connector_direction(ctx, nxt) is direction:
                        firsts.append(nxt)
                else:
                    stack.append(nxt)
    chains: list[tuple[int, ...]] = []
    for first in sorted(set(firsts)):
        chain = _connector_chain(ctx, first, direction)
        if chain not in chains:
            chains.append(chain)
    return chains


def _is_dedicated_for(ctx: ScenarioContext, lane_id: int, direction: TurnDirection) -> bool:
    graph = ctx.lane_graph
    try:
        if direction is TurnDirection.LEFT:
            return bool(graph.is_dedicated_left(int(lane_id)))
        exits = graph.approach_exits(int(lane_id))
    except (KeyError, ValueError):
        return False
    return exits == {TurnType.RIGHT}


def _driveway_polygons(scenario: Scenario) -> list[Polygon]:
    polys: list[Polygon] = []
    for verts in scenario.map.driveways.values():
        arr = np.asarray(verts, dtype=np.float64).reshape(-1, 2)
        if arr.shape[0] < 3 or not np.isfinite(arr).all():
            continue
        poly = Polygon(arr)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            polys.append(poly)
    return polys


def _in_driveway(polys: list[Polygon], points: np.ndarray) -> bool:
    if not polys or len(points) == 0:
        return False
    for xy in points:
        if not np.isfinite(xy).all():
            continue
        pt = Point(float(xy[0]), float(xy[1]))
        if any(poly.covers(pt) for poly in polys):
            return True
    return False


def _body_front_back(
    scenario: Scenario, agent: int, xy: np.ndarray, heading: float
) -> tuple[np.ndarray, np.ndarray]:
    length, _width = geometry.agent_size(scenario.agents, int(agent))
    half = 0.5 * float(length)
    direction = np.array([np.cos(float(heading)), np.sin(float(heading))], dtype=np.float64)
    center = np.asarray(xy, dtype=np.float64).reshape(2)
    return center + half * direction, center - half * direction


def _first_positive_crossing(steps: list[int], values: list[float]) -> int | None:
    """First step where a series is >= 0 having been < 0 on the previous step.

    If the series starts at/after zero the crossing was not observed -> None.
    """
    if len(steps) != len(values) or not steps:
        return None
    if values[0] >= 0.0:
        return None
    for i in range(1, len(steps)):
        if values[i] >= 0.0:
            return int(steps[i])
    return None


# ---------------------------------------------------------------------------
# Route construction


def _successors(scenario: Scenario, lane_id: int) -> list[int]:
    lane = scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return []
    return [int(v) for v in lane.exit_lanes if int(v) in scenario.map.lanes]


def _path_to_connector(
    scenario: Scenario, start_lane: int, target_lanes: set[int]
) -> list[int] | None:
    """Shortest successor path from start_lane into target_lanes (inclusive)."""
    start = int(start_lane)
    if start in target_lanes:
        return [start]
    from collections import deque

    queue: deque[list[int]] = deque([[start]])
    seen = {start}
    while queue:
        path = queue.popleft()
        cur = path[-1]
        for nxt in _successors(scenario, cur):
            if nxt in seen:
                continue
            new_path = path + [nxt]
            if nxt in target_lanes:
                return new_path
            seen.add(nxt)
            if len(new_path) < 40:
                queue.append(new_path)
    return None


def _choose_exit_lane(
    ctx: ScenarioContext, connector_lanes: tuple[int, ...], observed_exit: int | None
) -> int | None:
    scenario = ctx.scenario
    if observed_exit is not None and int(observed_exit) in scenario.map.lanes:
        return int(observed_exit)
    if not connector_lanes:
        return None
    last = int(connector_lanes[-1])
    lane = scenario.map.lanes.get(last)
    if lane is None:
        return None
    exits = [int(v) for v in lane.exit_lanes if int(v) in scenario.map.lanes]
    if not exits:
        return None
    connector_pts = _connector_points(scenario, connector_lanes)
    conn_end_heading = _polyline_end_heading(connector_pts)
    if len(exits) == 1 or conn_end_heading is None:
        return sorted(exits)[0]
    best = None
    for lid in exits:
        h = _lane_start_heading(scenario, lid)
        if h is None:
            continue
        diff = abs(float(_wrap_angle(h - conn_end_heading)))
        if best is None or diff < best[0]:
            best = (diff, lid)
    return sorted(exits)[0] if best is None else best[1]


def _capture_route(
    ctx: ScenarioContext,
    agent: int,
    t_first: int,
    run_end: int,
    approach_lane: int | None,
    connector_lanes: tuple[int, ...],
    exit_lane: int | None,
    config: TurnConfig,
) -> tuple[np.ndarray, float]:
    scenario = ctx.scenario
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool)
    finite = np.isfinite(interp.xy[agent]).all(axis=1)
    obs_pts: list[np.ndarray] = []
    for t in range(int(t_first), int(run_end) + 1):
        if bool(valid[t]) and bool(finite[t]):
            obs_pts.append(np.asarray(interp.xy[agent, t], dtype=np.float64))
    if obs_pts:
        observed = _dedupe_points(np.asarray(obs_pts, dtype=np.float64))
        # Keep track's last observed lane if the points collapse to one point.
        if observed.shape[0] == 0:
            observed = np.asarray([obs_pts[0]], dtype=np.float64)
    else:
        observed = np.zeros((0, 2), dtype=np.float64)
    observed_length = _polyline_length(observed)

    # Attach the lane path of the turn: [upstream ... connector chain exit ...]
    lanes_path: list[int] = []
    if connector_lanes:
        first_connector = int(connector_lanes[0])
        last_xy = observed[-1] if observed.shape[0] else None
        last_lane = -1
        if last_xy is not None:
            for t in range(int(run_end), int(t_first) - 1, -1):
                if bool(valid[t]) and bool(finite[t]):
                    lid = int(ctx.lane_track(agent).lane_id[t])
                    if lid >= 0 and lid in scenario.map.lanes:
                        last_lane = lid
                    break
        prefix: list[int] = []
        if (
            last_lane >= 0
            and last_lane not in connector_lanes
            and not ctx.lane_graph.is_intersection_lane(last_lane)
        ):
            path = _path_to_connector(scenario, last_lane, {first_connector})
            if path is not None and path and path[-1] == first_connector:
                prefix = path[:-1]
        if not prefix and approach_lane is not None and int(approach_lane) not in connector_lanes:
            path = _path_to_connector(scenario, int(approach_lane), {first_connector})
            if path is not None and path and path[-1] == first_connector:
                prefix = path[:-1]
        lanes_path = list(prefix)
        for lid in connector_lanes:
            if int(lid) not in lanes_path:
                lanes_path.append(int(lid))
    else:
        if approach_lane is not None:
            lanes_path.append(int(approach_lane))

    chosen_exit = _choose_exit_lane(ctx, connector_lanes, exit_lane)
    if chosen_exit is not None and (not lanes_path or lanes_path[-1] != chosen_exit):
        # Avoid duplicating the connector exit inside lanes_path.
        lanes_path.append(chosen_exit)
    # Follow the exit road further if the exit lane is shorter than needed.
    after_lanes = 0.0
    if connector_lanes and chosen_exit is not None:
        exit_pts = _lane_points(scenario, chosen_exit)
        after_lanes += _polyline_length(exit_pts)
        cur = chosen_exit
        seen_ext = {cur}
        while after_lanes < config.route_past_turn_m:
            succ = [v for v in _successors(scenario, cur) if v not in seen_ext]
            if not succ:
                break
            # Prefer a successor continuing the exit heading.
            exit_pts_all = _lane_points(scenario, cur)
            cur_h = _polyline_end_heading(exit_pts_all)
            best = None
            for sid in succ:
                h = _lane_start_heading(scenario, sid)
                diff = 0.0 if h is None or cur_h is None else abs(float(_wrap_angle(h - cur_h)))
                if best is None or diff < best[0]:
                    best = (diff, sid)
            if best is None:
                break
            cur = best[1]
            lanes_path.append(cur)
            seen_ext.add(cur)
            after_lanes += _polyline_length(_lane_points(scenario, cur))

    if not lanes_path:
        return observed, observed_length

    # Merge the chosen lanes' centerlines into one polyline.
    lane_parts: list[np.ndarray] = []
    for lid in lanes_path:
        pts = _lane_points(scenario, int(lid))
        if len(pts) == 0:
            continue
        lane_parts.append(pts)
    if not lane_parts:
        return observed, observed_length
    lane_poly = _dedupe_points(np.concatenate(lane_parts, axis=0))
    if lane_poly.shape[0] < 2:
        return observed, observed_length
    lane_cum = _polyline_cumulative(lane_poly)
    lane_total = float(lane_cum[-1])
    # Connector end arclength in merged lane path (sum of lane lengths up to
    # the last connector lane, but lane dedupe can remove duplicated joins;
    # approximate by projecting the exact connector end point).
    connector_pts = (
        _connector_points(scenario, connector_lanes) if connector_lanes else np.zeros((0, 2))
    )
    connector_end_s = 0.0
    if connector_pts.shape[0] >= 1:
        end_xy = connector_pts[-1]
        connector_end_s, _d = _project_polyline(lane_poly, end_xy)
        # Prefer the connectivity arclength if projection is near the end.
        if not np.isfinite(connector_end_s):
            connector_end_s = 0.0
    target_s = connector_end_s + float(config.route_past_turn_m)
    if not connector_lanes:
        # No connector: extend 15 m past the last observed point along lanes.
        if observed.shape[0]:
            s_now, _ = _project_polyline(lane_poly, observed[-1])
        else:
            s_now = 0.0
        target_s = min(lane_total, s_now + float(config.route_past_turn_m))
    if target_s > lane_total:
        # Use a straight extension along the last lane heading if the map ends.
        last_h = _polyline_end_heading(lane_poly)
        if last_h is None:
            last_h = 0.0
        needed = target_s - lane_total
        extra = np.asarray(
            [
                lane_poly[-1] + np.array([np.cos(last_h), np.sin(last_h)], dtype=np.float64) * d
                for d in np.linspace(0.0, needed, max(2, int(np.ceil(needed / 2.0)) + 1))[1:]
            ],
            dtype=np.float64,
        )
        lane_poly = np.vstack([lane_poly, extra])
        lane_cum = _polyline_cumulative(lane_poly)
        lane_total = float(lane_cum[-1])

    if observed.shape[0] == 0:
        ext = np.asarray([_point_along_polyline(lane_poly, 0.0)], dtype=np.float64)
        for s_val in np.linspace(
            0.0,
            min(target_s, lane_total),
            max(2, int(np.ceil(min(target_s, lane_total) / 2.0)) + 1),
        ):
            ext = np.vstack([ext, _point_along_polyline(lane_poly, float(s_val))])
        ext = _dedupe_points(ext)
        return ext, 0.0

    last_xy = observed[-1]
    s_now, dist_now = _project_polyline(lane_poly, last_xy)
    # If the observed point is far from the lane path (e.g. off-lane trajectory
    # beyond the map), only append when the projection lies on the forward path.
    if not np.isfinite(s_now) or (dist_now > 8.0 and connector_lanes):
        return observed, observed_length
    if target_s <= s_now + 1e-6:
        return observed, observed_length

    ext_pts: list[np.ndarray] = []
    # Pull out lane vertices strictly ahead of the current projection and up to
    # the target arclength.
    for idx_vertex in range(1, len(lane_poly)):
        c = float(lane_cum[idx_vertex])
        if c <= s_now + 1e-6:
            continue
        if c >= target_s - 1e-6:
            break
        ext_pts.append(lane_poly[idx_vertex].copy())
    ext_pts.append(_point_along_polyline(lane_poly, target_s))
    route = _dedupe_points(np.vstack([observed, np.asarray(ext_pts, dtype=np.float64)]))
    return route, observed_length


# ---------------------------------------------------------------------------
# Heading / timing helpers


def _heading_series(ctx: ScenarioContext, agent: int, steps: list[int]) -> np.ndarray:
    if not steps:
        return np.zeros(0, dtype=np.float64)
    interp = ctx.interp
    return np.asarray(interp.heading[agent, steps], dtype=np.float64)


def _relative_progress(
    ctx: ScenarioContext, agent: int, approach_heading: float, steps: list[int]
) -> np.ndarray:
    headings = _heading_series(ctx, agent, steps)
    if headings.size == 0:
        return np.zeros(0, dtype=np.float64)
    wrapped = _wrap_angle(headings - float(approach_heading))
    return np.degrees(np.unwrap(wrapped))


def _approach_heading_outside(
    ctx: ScenarioContext, agent: int, run_steps: list[int]
) -> float | None:
    """Observed travel direction at the first moving step of the run."""
    interp = ctx.interp
    if not run_steps:
        return None
    valid = np.asarray(interp.valid[agent], dtype=bool)
    speeds = kinematics.speed(interp.vel[agent], valid)
    for t in run_steps:
        h = float(interp.heading[agent, t])
        if not np.isfinite(h):
            continue
        sp = float(speeds[t]) if np.isfinite(speeds[t]) else 0.0
        if sp >= 0.3:
            return h
    for t in run_steps:
        h = float(interp.heading[agent, t])
        if np.isfinite(h):
            return h
    return None


def _approach_lane_for_interval(
    ctx: ScenarioContext,
    agent: int,
    run_steps: list[int],
    interval_start: int,
    connector_lanes: tuple[int, ...],
) -> tuple[int | None, bool]:
    """Return (approach_lane, observed_approaching_lane)."""
    scenario = ctx.scenario
    track = ctx.lane_track(agent)
    prior_steps = [t for t in run_steps if t < int(interval_start)]
    for t in reversed(prior_steps):
        lid = int(track.lane_id[t])
        if lid < 0 or lid not in scenario.map.lanes:
            continue
        if not ctx.lane_graph.is_intersection_lane(lid):
            return lid, True
        # If the prior observed lane is itself a connector, keep looking a
        # little earlier; if none, fall through to map entries.
    if connector_lanes:
        first = int(connector_lanes[0])
        lane = scenario.map.lanes.get(first)
        if lane is not None:
            entries = [
                int(e)
                for e in lane.entry_lanes
                if int(e) in scenario.map.lanes and not ctx.lane_graph.is_intersection_lane(int(e))
            ]
            unique_entries = sorted(set(entries))
            if len(unique_entries) == 1:
                return unique_entries[0], False
    return None, False


def _approach_heading_for_interval(
    ctx: ScenarioContext,
    agent: int,
    run_steps: list[int],
    interval_start: int,
    approach_lane: int | None,
    observed_approach: bool,
    connector_lanes: tuple[int, ...],
) -> float:
    scenario = ctx.scenario
    prior_steps = [t for t in run_steps if t < interval_start]
    if prior_steps:
        # Any prior observation gives the actual travel direction before the
        # connector; do not let an overlapping connector overwrite it with
        # a map entry lane heading (straight traffic can be mis-assigned a
        # turn connector near the shared exit).
        h = _approach_heading_outside(ctx, agent, prior_steps)
        if h is not None:
            return h
    if observed_approach and not prior_steps:
        h = _approach_heading_outside(ctx, agent, run_steps)
        if h is not None:
            return h
    if approach_lane is not None:
        h = _lane_end_heading(scenario, approach_lane)
        if h is not None:
            return h
    if connector_lanes:
        pts = _connector_points(scenario, connector_lanes)
        h = _polyline_start_heading(pts)
        if h is not None:
            return h
    h = _approach_heading_outside(ctx, agent, run_steps)
    return float(h) if h is not None else 0.0


def _turn_start_step(
    steps: list[int],
    progress: np.ndarray,
    direction_sign: float,
    threshold_deg: float,
) -> int | None:
    if len(steps) < 2 or progress.size == 0:
        return None
    signed = direction_sign * progress
    if signed[0] >= threshold_deg:
        return None
    for i in range(1, len(signed)):
        if signed[i] >= threshold_deg:
            return int(steps[i])
    return None


def _travel_distance(ctx: ScenarioContext, agent: int, steps: list[int], start_idx: int) -> float:
    pts: list[np.ndarray] = []
    for t in steps[int(start_idx) :]:
        xy = np.asarray(ctx.interp.xy[agent, int(t)], dtype=np.float64)
        if np.isfinite(xy).all():
            pts.append(xy)
    if len(pts) < 2:
        return 0.0
    return _polyline_length(_dedupe_points(np.asarray(pts, dtype=np.float64)))


def _crossing_times(
    ctx: ScenarioContext,
    agent: int,
    run_steps: list[int],
    approach_lane: int | None,
    approach_heading: float,
    connector_lanes: tuple[int, ...],
) -> tuple[int | None, int | None]:
    """(t_enter, t_exit) from body front/rear crossing stop-line/connector-end."""
    scenario = ctx.scenario
    interp = ctx.interp
    t_enter: int | None = None
    t_exit: int | None = None
    if approach_lane is not None:
        pts = _lane_points(scenario, approach_lane)
        if len(pts) >= 1:
            stop_line = pts[-1]
            approach_h = _lane_end_heading(scenario, approach_lane)
            if approach_h is None:
                approach_h = approach_heading
            fwd = np.array([np.cos(approach_h), np.sin(approach_h)], dtype=np.float64)
            ent_steps: list[int] = []
            ent_vals: list[float] = []
            for t in run_steps:
                h = float(interp.heading[agent, t])
                if not np.isfinite(h):
                    continue
                front, _back = _body_front_back(scenario, agent, interp.xy[agent, t], h)
                ent_steps.append(int(t))
                ent_vals.append(float(np.dot(front - stop_line, fwd)))
            t_enter = _first_positive_crossing(ent_steps, ent_vals)
    if connector_lanes:
        cpts = _connector_points(scenario, connector_lanes)
        if cpts.shape[0] >= 2:
            conn_end = cpts[-1]
            exit_h = _polyline_end_heading(cpts)
            if exit_h is not None:
                fwd = np.array([np.cos(exit_h), np.sin(exit_h)], dtype=np.float64)
                ex_steps: list[int] = []
                ex_vals: list[float] = []
                for t in run_steps:
                    h = float(interp.heading[agent, t])
                    if not np.isfinite(h):
                        continue
                    _front, rear = _body_front_back(scenario, agent, interp.xy[agent, t], h)
                    ex_steps.append(int(t))
                    ex_vals.append(float(np.dot(rear - conn_end, fwd)))
                t_exit = _first_positive_crossing(ex_steps, ex_vals)
    return t_enter, t_exit


def _exit_lane_observed(
    ctx: ScenarioContext, agent: int, run_steps: list[int], interval_end: int
) -> int | None:
    scenario = ctx.scenario
    track = ctx.lane_track(agent)
    for t in run_steps:
        if t <= int(interval_end):
            continue
        lid = int(track.lane_id[t])
        if lid < 0 or lid not in scenario.map.lanes:
            continue
        if ctx.lane_graph.is_intersection_lane(lid):
            continue
        return lid
    return None


# ---------------------------------------------------------------------------
# Near-miss (connector missing) detection


def _connector_geometry_near_path(
    ctx: ScenarioContext,
    turn_points: np.ndarray,
    direction: TurnDirection,
    config: TurnConfig,
) -> tuple[int, ...] | None:
    scenario = ctx.scenario
    graph = ctx.lane_graph
    if len(turn_points) == 0:
        return None
    best: tuple[float, int] | None = None
    for lid, lane in scenario.map.lanes.items():
        lid = int(lid)
        try:
            if not graph.is_intersection_lane(lid):
                continue
            if graph.turn_type(lid) is not _matching_turn_type(direction):
                continue
        except (KeyError, ValueError):
            continue
        pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] < 2:
            continue
        min_d = float("inf")
        for xy in turn_points:
            _s, d = _project_polyline(pts, xy)
            if d < min_d:
                min_d = d
        if min_d > config.connector_proximity_m:
            continue
        # Heading agreement at the closest approach prevents matching the
        # opposite connector across the intersection.
        heading_ok = False
        trial_pts = turn_points
        for xy in trial_pts:
            _s, d = _project_polyline(pts, xy)
            if d <= config.connector_proximity_m:
                heading_ok = True
                break
        if not heading_ok:
            continue
        if best is None or min_d < best[0]:
            best = (min_d, lid)
    if best is None:
        return None
    return _connector_chain(ctx, best[1], direction)


# ---------------------------------------------------------------------------
# Main turn extraction


def _observed_candidate(
    ctx: ScenarioContext,
    agent: int,
    direction: TurnDirection,
    connector_lanes: tuple[int, ...],
    interval_start: int,
    interval_end: int,
    run: tuple[int, int],
    run_steps: list[int],
    next_start: int | None,
    config: TurnConfig,
) -> Turn | None:
    scenario = ctx.scenario
    sign = 1.0 if direction is TurnDirection.LEFT else -1.0
    approach_lane, observed_approach = _approach_lane_for_interval(
        ctx, agent, run_steps, interval_start, connector_lanes
    )
    approach_heading = _approach_heading_for_interval(
        ctx,
        agent,
        run_steps,
        interval_start,
        approach_lane,
        observed_approach,
        connector_lanes,
    )
    # Progress over the run up to the next turn interval (if any).
    segment_end = int(run[1]) if next_start is None else min(int(run[1]), int(next_start) - 1)
    seg_steps = [t for t in run_steps if int(run[0]) <= t <= segment_end]
    if not seg_steps:
        return None
    progress = _relative_progress(ctx, agent, approach_heading, seg_steps)
    signed = sign * progress
    peak = float(np.max(signed)) if signed.size else 0.0
    if peak < config.begun_turn_deg:
        return None
    t_first = int(run[0])
    t_enter, t_exit = _crossing_times(
        ctx,
        agent,
        run_steps,
        approach_lane,
        approach_heading,
        connector_lanes,
    )
    # A completed turn is judged only up to the point the body leaves the
    # connector; a curving exit road afterwards is not a reversal.
    if t_exit is not None:
        keep_i = [i for i, st in enumerate(seg_steps) if st <= int(t_exit)]
        if not keep_i:
            keep_i = [0]
        turn_signed = signed[keep_i]
        final_i = keep_i[-1]
    else:
        turn_signed = signed
        final_i = len(signed) - 1
    peak = float(np.max(turn_signed)) if turn_signed.size else 0.0
    peak_i = int(np.argmax(turn_signed)) if turn_signed.size else 0
    # Aborted if progress peaked then backed off before leaving the connector
    # and the vehicle did not end up continuing in the new direction.
    aborted = False
    if peak >= config.abort_min_progress_deg:
        after = turn_signed[peak_i:]
        final_turn = float(turn_signed[final_i])
        reversed_enough = after.size and float(np.min(after)) <= peak - config.abort_reversal_deg
        if (
            reversed_enough
            and final_turn < config.min_turn_deg
            and _travel_distance(
                ctx,
                agent,
                seg_steps,
                keep_i[peak_i] if t_exit is not None else peak_i,
            )
            >= config.abort_min_travel_m
        ):
            aborted = True
    if float(np.max(np.abs(turn_signed))) > 180.0:
        return None
    # Points for driveway check: near the connector / turn interval.
    cpts = _connector_points(scenario, connector_lanes)
    check_pts: list[np.ndarray] = []
    for t in seg_steps:
        xy = np.asarray(ctx.interp.xy[agent, t], dtype=np.float64)
        if interval_start <= t <= interval_end:
            check_pts.append(xy)
            continue
        if cpts.shape[0] >= 2:
            _s, d = _project_polyline(cpts, xy)
            if d <= config.driveway_check_radius_m:
                check_pts.append(xy)
    if check_pts:
        drive_polys = _driveway_polygons(scenario)
        if _in_driveway(drive_polys, np.asarray(check_pts, dtype=np.float64)):
            return None

    t_turn_start = _turn_start_step(seg_steps, progress, sign, config.turn_start_deg)
    exit_lane = _exit_lane_observed(ctx, agent, run_steps, interval_end)
    doubts: list[str] = []

    if aborted:
        stage = TurnStage.ABORTED
    elif t_exit is not None:
        stage = TurnStage.COMPLETED
    else:
        stage = TurnStage.IN_PROGRESS

    # Angle checks: a completed turn must be clearly left/right.  An
    # in-progress turn is allowed to be partial because the stage says the
    # observation ended while it was still turning.
    angle_for_check = float(turn_signed[final_i]) if stage is TurnStage.COMPLETED else peak
    if stage is TurnStage.COMPLETED:
        if angle_for_check < config.min_turn_deg:
            if angle_for_check >= config.min_turn_deg - config.near_turn_margin_deg:
                doubts.append("turn_angle_small")
            else:
                return None
        if angle_for_check > config.max_turn_deg:
            if angle_for_check <= config.max_turn_deg + config.near_turn_margin_deg:
                doubts.append("turn_angle_large")
            else:
                return None
    elif stage is TurnStage.IN_PROGRESS:
        if peak > config.max_turn_deg + config.near_turn_margin_deg:
            return None
        if peak > config.max_turn_deg:
            doubts.append("turn_angle_large")
    elif stage is TurnStage.ABORTED:
        if peak > config.max_turn_deg + config.near_turn_margin_deg:
            return None
    else:  # pragma: no cover
        return None

    stop_line_xy = None
    if approach_lane is not None:
        pts = _lane_points(scenario, approach_lane)
        if len(pts):
            stop_line_xy = pts[-1].copy()
    route, observed_length = _capture_route(
        ctx,
        agent,
        t_first,
        int(run[1]),
        approach_lane,
        connector_lanes,
        exit_lane,
        config,
    )
    return Turn(
        agent=int(agent),
        direction=direction,
        stage=stage,
        intent_source=IntentSource.OBSERVED,
        approach_lane=approach_lane,
        connector_lanes=tuple(int(v) for v in connector_lanes),
        exit_lane=exit_lane,
        stop_line_xy=stop_line_xy,
        approach_heading=float(approach_heading),
        t_first=t_first,
        t_enter=t_enter,
        t_turn_start=t_turn_start,
        t_exit=t_exit,
        route=route,
        observed_length=float(observed_length),
        doubts=tuple(doubts),
    )


def _waiting_turns(
    ctx: ScenarioContext,
    agent: int,
    run: tuple[int, int],
    run_steps: list[int],
    config: TurnConfig,
) -> list[Turn]:
    scenario = ctx.scenario
    graph = ctx.lane_graph
    track = ctx.lane_track(agent)
    interp = ctx.interp
    if not run_steps:
        return []
    last_t = int(run_steps[-1])
    valid = np.asarray(interp.valid[agent], dtype=bool)
    speeds = kinematics.speed(interp.vel[agent], valid)
    last_speed = float(speeds[last_t]) if np.isfinite(speeds[last_t]) else None
    if last_speed is None or last_speed >= config.wait_speed_mps:
        return []
    # Require a short slow/stop run ending at the last observed step (or a
    # full stop at the very last step).
    slow_count = 0
    for t in reversed(run_steps):
        sp = float(speeds[t]) if np.isfinite(speeds[t]) else config.wait_speed_mps
        if sp < config.wait_speed_mps:
            slow_count += 1
        else:
            break
    duration_s = max(0, slow_count - 1) * DT
    if duration_s < config.wait_min_s and last_speed >= 0.2:
        return []

    last_lane_raw = int(track.lane_id[last_t])
    last_xy = np.asarray(interp.xy[agent, last_t], dtype=np.float64)
    approach_lane: int | None = None
    observed_connectors: tuple[int, ...] = ()
    in_connector_direction: TurnDirection | None = None
    if last_lane_raw >= 0 and last_lane_raw in scenario.map.lanes:
        if graph.is_intersection_lane(last_lane_raw):
            direction_here = _connector_direction(ctx, last_lane_raw)
            if direction_here is not None:
                # Locate observed chain around the last step.
                chain_ids: list[int] = []
                for t in reversed(run_steps):
                    lid = int(track.lane_id[t])
                    if lid >= 0 and _connector_direction(ctx, lid) is direction_here:
                        if lid not in chain_ids:
                            chain_ids.append(lid)
                    elif chain_ids and lid != last_lane_raw:
                        break
                chain_ids = list(reversed(chain_ids))
                chain = (
                    tuple(chain_ids)
                    if chain_ids
                    else _connector_chain(ctx, last_lane_raw, direction_here)
                )
                cpts = _connector_points(scenario, chain)
                s_conn, _d = _project_polyline(cpts, last_xy) if cpts.shape[0] >= 2 else (0.0, 0.0)
                if s_conn > config.connector_progress_margin_m:
                    in_connector_direction = direction_here
                    observed_connectors = chain
                else:
                    observed_connectors = chain
        else:
            approach_lane = last_lane_raw
    if approach_lane is None:
        # Recover the approach lane from the last non-intersection lane in the
        # run, or from the first connector's entry_lanes.
        for t in reversed(run_steps):
            lid = int(track.lane_id[t])
            if lid >= 0 and lid in scenario.map.lanes and not graph.is_intersection_lane(lid):
                approach_lane = lid
                break
        if approach_lane is None and observed_connectors:
            first = observed_connectors[0]
            lane = scenario.map.lanes.get(first)
            if lane is not None:
                entries = [
                    int(e)
                    for e in lane.entry_lanes
                    if int(e) in scenario.map.lanes and not graph.is_intersection_lane(int(e))
                ]
                if len(set(entries)) == 1:
                    approach_lane = sorted(set(entries))[0]

    approach_heading = None
    if approach_lane is not None:
        h0 = _approach_heading_outside(ctx, agent, run_steps)
        approach_heading = h0 if h0 is not None else _lane_end_heading(scenario, approach_lane)
    if approach_heading is None and observed_connectors:
        cpts = _connector_points(scenario, observed_connectors)
        h = _polyline_start_heading(cpts)
        if h is not None:
            approach_heading = h
    if approach_heading is None:
        h = _approach_heading_outside(ctx, agent, run_steps)
        if h is None:
            return []
        approach_heading = h

    t_first = int(run[0])
    stop_line_xy = None
    if approach_lane is not None:
        pts = _lane_points(scenario, approach_lane)
        if len(pts):
            stop_line_xy = pts[-1].copy()

    results: list[Turn] = []
    if in_connector_direction is not None:
        # Waiting inside a turn connector (past its first metre) without having
        # begun the heading change: the connector is direction-specific.
        direction = in_connector_direction
        connectors = observed_connectors
        route, observed_length = _capture_route(
            ctx,
            agent,
            t_first,
            int(run[1]),
            approach_lane,
            connectors,
            None,
            config,
        )
        t_enter, _t_exit = _crossing_times(
            ctx,
            agent,
            run_steps,
            approach_lane,
            approach_heading,
            connectors,
        )
        return [
            Turn(
                agent=int(agent),
                direction=direction,
                stage=TurnStage.WAITING,
                intent_source=IntentSource.DEDICATED_LANE,
                approach_lane=approach_lane,
                connector_lanes=tuple(int(v) for v in connectors),
                exit_lane=None,
                stop_line_xy=stop_line_xy,
                approach_heading=float(approach_heading),
                t_first=t_first,
                t_enter=t_enter,
                t_turn_start=None,
                t_exit=None,
                route=route,
                observed_length=float(observed_length),
                doubts=(),
            )
        ]

    if approach_lane is None:
        return []
    try:
        exits = graph.approach_exits(int(approach_lane))
    except (KeyError, ValueError):
        return []
    directions: list[TurnDirection] = []
    if TurnType.LEFT in exits:
        directions.append(TurnDirection.LEFT)
    if TurnType.RIGHT in exits:
        directions.append(TurnDirection.RIGHT)
    if not directions:
        return []
    for direction in directions:
        chains = _reachable_connector_chains(ctx, int(approach_lane), direction)
        connector_lanes: tuple[int, ...] = chains[0] if chains else ()
        dedicated = _is_dedicated_for(ctx, int(approach_lane), direction)
        doubts = () if dedicated else ("intent_unknown",)
        route, observed_length = _capture_route(
            ctx,
            agent,
            t_first,
            int(run[1]),
            approach_lane,
            connector_lanes,
            None,
            config,
        )
        t_enter, _t_exit = _crossing_times(
            ctx,
            agent,
            run_steps,
            approach_lane,
            approach_heading,
            connector_lanes,
        )
        results.append(
            Turn(
                agent=int(agent),
                direction=direction,
                stage=TurnStage.WAITING,
                intent_source=(IntentSource.DEDICATED_LANE if dedicated else IntentSource.INFERRED),
                approach_lane=int(approach_lane),
                connector_lanes=tuple(int(v) for v in connector_lanes),
                exit_lane=None,
                stop_line_xy=stop_line_xy,
                approach_heading=float(approach_heading),
                t_first=t_first,
                t_enter=t_enter,
                t_turn_start=None,
                t_exit=None,
                route=route,
                observed_length=float(observed_length),
                doubts=doubts,
            )
        )
    return results


def _fallback_turns(
    ctx: ScenarioContext,
    agent: int,
    run: tuple[int, int],
    run_steps: list[int],
    config: TurnConfig,
) -> list[Turn]:
    """Heading turn near a map connector that the lane matcher did not assign."""
    scenario = ctx.scenario
    track = ctx.lane_track(agent)
    if len(run_steps) < 2:
        return []
    base_heading = _approach_heading_outside(ctx, agent, run_steps)
    if base_heading is None:
        return []
    progress = _relative_progress(ctx, agent, base_heading, run_steps)
    if progress.size == 0:
        return []
    peak_i = int(np.argmax(np.abs(progress)))
    peak = float(progress[peak_i])
    abs_peak = abs(peak)
    if abs_peak < config.min_turn_deg - config.near_turn_margin_deg:
        return []
    if abs_peak > config.max_turn_deg + config.near_turn_margin_deg:
        return []
    direction = TurnDirection.LEFT if peak > 0.0 else TurnDirection.RIGHT
    sign = 1.0 if direction is TurnDirection.LEFT else -1.0
    signed = sign * progress
    if float(np.max(signed)) < config.begun_turn_deg:
        return []
    # Require the turn to be at an actual intersection connector geometrically
    # close to the turning part of the path (curved roads have none nearby).
    turn_pts = np.asarray(
        [ctx.interp.xy[agent, run_steps[i]] for i, val in enumerate(signed) if val >= 5.0],
        dtype=np.float64,
    )
    if turn_pts.shape[0] == 0:
        return []
    connectors = _connector_geometry_near_path(ctx, turn_pts, direction, config)
    if not connectors:
        return []
    # Approach lane from track/map.
    first_conn_step = None
    for i, val in enumerate(signed):
        if val >= config.begun_turn_deg:
            first_conn_step = int(run_steps[i])
            break
    if first_conn_step is None:
        first_conn_step = int(run_steps[peak_i])
    approach_lane, observed_approach = _approach_lane_for_interval(
        ctx, agent, run_steps, first_conn_step, connectors
    )
    approach_heading = float(base_heading)
    if not observed_approach:
        h = _lane_end_heading(scenario, approach_lane)
        if h is not None:
            approach_heading = h
    # Recompute progress relative to the chosen approach heading.
    progress = _relative_progress(ctx, agent, approach_heading, run_steps)
    signed = sign * progress
    t_enter, t_exit = _crossing_times(
        ctx, agent, run_steps, approach_lane, approach_heading, connectors
    )
    if t_exit is not None:
        keep_i = [i for i, st in enumerate(run_steps) if st <= int(t_exit)]
        if not keep_i:
            keep_i = [0]
        turn_signed = signed[keep_i]
        final_i = keep_i[-1]
    else:
        turn_signed = signed
        final_i = len(signed) - 1
    peak = float(np.max(turn_signed)) if turn_signed.size else 0.0
    full_peak = float(np.max(signed)) if signed.size else 0.0
    full_peak_i = int(np.argmax(signed)) if signed.size else 0
    aborted = False
    if full_peak >= config.abort_min_progress_deg:
        after = signed[full_peak_i:]
        final_full = float(signed[-1])
        if (
            after.size
            and float(np.min(after)) <= full_peak - config.abort_reversal_deg
            and final_full < config.min_turn_deg
            and _travel_distance(ctx, agent, run_steps, full_peak_i) >= config.abort_min_travel_m
        ):
            aborted = True
    cpts = _connector_points(scenario, connectors)
    check_pts = [
        np.asarray(ctx.interp.xy[agent, t], dtype=np.float64)
        for t in run_steps
        if float(np.linalg.norm(np.asarray(ctx.interp.xy[agent, t]) - cpts[0])) <= 50.0
    ]
    if _in_driveway(_driveway_polygons(scenario), np.asarray(check_pts, dtype=np.float64)):
        return []
    if aborted:
        stage = TurnStage.ABORTED
    elif t_exit is not None:
        stage = TurnStage.COMPLETED
    else:
        stage = TurnStage.IN_PROGRESS
    doubts: list[str] = ["connector_missing"]
    check_val = float(turn_signed[final_i]) if stage is TurnStage.COMPLETED else peak
    if stage is TurnStage.COMPLETED:
        if check_val < config.min_turn_deg:
            if check_val >= config.min_turn_deg - config.near_turn_margin_deg:
                doubts.append("turn_angle_small")
            else:
                return []
        if check_val > config.max_turn_deg:
            if check_val <= config.max_turn_deg + config.near_turn_margin_deg:
                doubts.append("turn_angle_large")
            else:
                return []
    else:
        if peak > config.max_turn_deg + config.near_turn_margin_deg:
            return []
        if peak > config.max_turn_deg:
            doubts.append("turn_angle_large")
    exit_lane = None
    for t in run_steps:
        if t <= int(run_steps[peak_i]):
            continue
        lid = int(track.lane_id[t])
        if lid >= 0 and lid in scenario.map.lanes and not ctx.lane_graph.is_intersection_lane(lid):
            exit_lane = lid
            break
    t_first = int(run[0])
    t_turn_start = _turn_start_step(run_steps, progress, sign, config.turn_start_deg)
    stop_line_xy = None
    if approach_lane is not None:
        pts = _lane_points(scenario, approach_lane)
        if len(pts):
            stop_line_xy = pts[-1].copy()
    route, observed_length = _capture_route(
        ctx,
        agent,
        t_first,
        int(run[1]),
        approach_lane,
        connectors,
        exit_lane,
        config,
    )
    return [
        Turn(
            agent=int(agent),
            direction=direction,
            stage=stage,
            intent_source=IntentSource.OBSERVED,
            approach_lane=approach_lane,
            connector_lanes=tuple(int(v) for v in connectors),
            exit_lane=exit_lane,
            stop_line_xy=stop_line_xy,
            approach_heading=float(approach_heading),
            t_first=t_first,
            t_enter=t_enter,
            t_turn_start=t_turn_start,
            t_exit=t_exit,
            route=route,
            observed_length=float(observed_length),
            doubts=tuple(doubts),
        )
    ]


def find_turns(ctx: ScenarioContext, agent: int, config: TurnConfig | None = None) -> list[Turn]:
    """Turns of ``agent`` in time order, for subjects and opponents alike.

    A turn needs both a matching connector lane and an actual heading change;
    curved roads, lane changes and driveway exits are not turns. An agent that
    waits in a lane with several possible exits is returned once per possible
    turn with the doubt ``"intent_unknown"`` (spec ch. 4 keeps it out of events).
    """
    cfg = DEFAULT_CONFIG if config is None else config
    scenario = ctx.scenario
    idx = int(agent)
    agents = scenario.agents
    if not (0 <= idx < len(agents.ids)):
        return []
    if int(agents.types[idx]) != int(AgentType.VEHICLE):
        return []
    steps = _valid_steps(ctx, idx)
    if steps.size == 0:
        return []
    valid_runs = _valid_runs(steps)
    if not valid_runs:
        return []
    cap_agent = np.asarray(agents.valid[idx], dtype=bool)
    if not np.any(cap_agent):
        return []
    # Fast exit: a vehicle with no heading change and no slow end cannot turn.
    if float(np.max(kinematics.speed(ctx.interp.vel[idx], ctx.interp.valid[idx]))) < 1.0:
        return []
    track = ctx.lane_track(idx)
    lane_ids = np.asarray(track.lane_id, dtype=np.int64)
    # Per-step connector direction label.
    step_dir: list[TurnDirection | None] = [None] * N_STEPS
    for t in steps.tolist():
        lid = int(lane_ids[t])
        if lid < 0:
            continue
        step_dir[int(t)] = _connector_direction(ctx, lid)
    # Contiguous intervals (within a valid run) of the same connector direction.
    intervals: list[tuple[TurnDirection, int, int, tuple[int, ...]]] = []
    for run in valid_runs:
        t = int(run[0])
        run_end = int(run[1])
        while t <= run_end:
            d = step_dir[t]
            if d is None:
                t += 1
                continue
            a = t
            connectors: list[int] = []
            while t <= run_end and step_dir[t] is d:
                lid = int(lane_ids[t])
                if lid not in connectors:
                    connectors.append(lid)
                t += 1
            b = t - 1
            intervals.append((d, a, b, tuple(connectors)))

    results: list[Turn] = []
    for r_index, run in enumerate(valid_runs):
        run_steps = [int(s) for s in steps.tolist() if run[0] <= int(s) <= run[1]]
        run_intervals = [
            (i, item) for i, item in enumerate(intervals) if run[0] <= item[1] <= run[1]
        ]
        run_observed: list[Turn] = []
        for pos, (_global_i, (direction, a, b, connectors)) in enumerate(run_intervals):
            next_start = None
            if pos + 1 < len(run_intervals):
                next_start = run_intervals[pos + 1][1][1]
            cand = _observed_candidate(
                ctx,
                idx,
                direction,
                connectors,
                a,
                b,
                run,
                run_steps,
                next_start,
                cfg,
            )
            if cand is not None:
                run_observed.append(cand)
        if run_observed:
            results.extend(run_observed)
            continue
        # No observed matching connector in this run.  First try a heading
        # turn near a map connector (lane matcher missed the connector).
        fallback = _fallback_turns(ctx, idx, run, run_steps, cfg)
        if fallback:
            results.extend(fallback)
            continue
        # Finally, a vehicle still waiting at the end of the observation.
        if r_index == len(valid_runs) - 1:
            waiting = _waiting_turns(ctx, idx, run, run_steps, cfg)
            if waiting:
                results.extend(waiting)
    # Merge duplicate candidates for the same physical turn (lane matching can
    # flap between overlapping connectors inside a large intersection).
    deduped: list[Turn] = []
    seen_keys: set[tuple[object, ...]] = set()
    for tr in results:
        key = (
            tr.direction,
            tr.connector_lanes,
            tr.approach_lane,
            tr.t_first,
            tr.t_enter,
            tr.t_turn_start,
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(tr)
    deduped.sort(key=lambda tr: tr.t_first)
    return deduped
