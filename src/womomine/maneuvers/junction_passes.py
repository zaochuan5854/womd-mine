"""How one vehicle passes one intersection (used by A4 and A5).

This module answers only a fact about one vehicle and one junction: which
approach lane it came from, which connectors and exit lane it used, which way
it went (left / straight / right / U-turn), where the stop line is, the
extended route, arrival / departure / entry / exit steps, and what control
(signal, stop sign or none) applies to that approach.  It never chooses an
opponent and never judges whether motion changed because of somebody else.

The answers follow the shared layers:

* Left and right turns come from ``maneuvers.turns.find_turns``; this module
  does not re-judge turn angles.  A straight pass needs both straight
  connectors and a small observed heading change.  A waiting vehicle in a
  shared lane is returned once per possible route with ``intent_unknown``.
* Stop signs are searched on the approach lane and on connector lanes
  (in WOMD most stop signs target connector lanes).  A stop sign's position is
  used as the stop line when no approach lane is available.
* Signals are read through the scenario signal view (recorded and imputed
  values); a lane counts as controlled when it has a known signal state at any
  observed step.
* ``t_arrive`` is when the vehicle reaches the stop line as the head of its
  queue.  While it is stopped behind another vehicle in the same approach it
  has not arrived yet.
"""

from __future__ import annotations

import contextlib
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from womomine import geometry, kinematics, route_extension
from womomine.context import ScenarioContext
from womomine.events import IntentSource
from womomine.lanes import TurnType
from womomine.maneuvers.turns import (
    Turn,
    TurnDirection,
    TurnStage,
    find_turns,
)
from womomine.types import AgentType

N_STEPS = kinematics.N_STEPS
DT = kinematics.DT


class ApproachControl(StrEnum):
    """Control that applies to the approach of one junction pass."""

    SIGNAL = "signal"
    STOP_SIGN = "stop_sign"
    NONE = "none"


@dataclass(frozen=True)
class JunctionPassConfig:
    """Thresholds for ``junction_passes`` with units and rationale.

    All lengths are metres, speeds m/s, angles degrees, times steps at 10 Hz
    (``DT = 0.1 s``) unless a name says otherwise.

    * ``near_intersection_m=20.0``: vehicles whose observed bounding box does
      not come this close to any intersection connector lane are skipped
      before lane matching.  Connector lanes themselves already span the
      junction box, and 20 m around them covers a queued approach of about
      four car lengths while dropping road users on nearby unrelated streets.
    * ``min_moving_speed_mps=1.0``: a vehicle that never reaches this speed is
      parked/standing and has no junction pass.
    * ``straight_max_heading_change_deg=30.0``: matches the lane graph's
      straight threshold; a vehicle assigned to a straight connector must also
      change its observed heading by at most this much.
    * ``uturn_min_heading_change_deg=135.0``: U-turn connectors are accepted
      when the observed heading change is near opposite (150 degree lane
      threshold minus a 15 degree margin, as in ``turns``).
    * ``heading_window_pad_steps=10``: one second before and after the
      connector interval is included in the heading change, so a turn that
      starts just before or ends just after the connector is measured.
    * ``wait_speed_mps=2.0`` and ``wait_min_s=0.5``: matching the spec's low
      speed state and ``turns`` waiting rule.
    * ``stop_speed_mps=0.5``: below this fitted/observed speed a vehicle is
      stopped (measurement noise of a standing vehicle is below about 0.2 m/s).
    * ``arrival_before_line_m=4.0``: the vehicle front must stop at most this far
      before the stop line to count as arriving.  In training data 90% of the
      last stops before a stop line are within 3.9 m.  A second vehicle in a
      queue is at least one car length further back, and the head-of-queue
      check excludes it as well.
    * ``arrival_after_line_m=2.5``: the vehicle centre may be at most this far
      past the line (vehicles often creep over it before stopping).
    * ``queue_min_gap_m=0.5`` / ``queue_lateral_m=2.0`` / ``queue_heading_cos=0.5``
      / ``queue_past_line_m=1.0``: another vehicle blocks the head-of-queue
      check while it is closer to the stop line by more than the minimum gap,
      laterally within 2 m of the approach centre line, aligned within 60
      degrees, and not more than 1 m past the stop line.
    * ``route_past_turn_m=15.0``: extension past the connector end (same value
      as ``turns``).
    * ``approach_recover_hops=6``: number of map successor hops searched to
      find the approach lane or the connectors reachable from it.
    * ``max_observed_heading_distance_m=8.0``: if the last observed position is
      farther than this from the lane path, the route is not extended (off
      lane trajectory).
    * ``waiting_connector_progress_m=1.0``: a vehicle assigned to a connector
      lane while stopping at its very start (lane-matcher boundary) is still
      waiting before the junction, not passing through it.
    """

    near_intersection_m: float = 20.0
    min_moving_speed_mps: float = 1.0
    straight_max_heading_change_deg: float = 30.0
    uturn_min_heading_change_deg: float = 135.0
    heading_window_pad_steps: int = 10
    wait_speed_mps: float = 2.0
    wait_min_s: float = 0.5
    stop_speed_mps: float = 0.5
    arrival_before_line_m: float = 4.0
    arrival_after_line_m: float = 2.5
    queue_min_gap_m: float = 0.5
    queue_lateral_m: float = 2.0
    queue_heading_cos: float = 0.5
    queue_past_line_m: float = 1.0
    route_past_turn_m: float = 15.0
    approach_recover_hops: int = 6
    max_observed_heading_distance_m: float = 8.0
    waiting_connector_progress_m: float = 1.0


DEFAULT_CONFIG = JunctionPassConfig()


@dataclass(frozen=True)
class JunctionPass:
    """One vehicle's passage (or waiting approach) at one intersection.

    ``control`` is the control on this approach: a signal if any lane of the
    approach (or its reachable connectors) has a recorded/imputed state, else
    a stop sign if the approach or its connectors are targeted by a stop sign,
    else none.  ``intersection_has_signal`` also covers other lanes of the same
    intersection group, which lets callers tell an uncontrolled junction from
    a partially recorded one (``signal_partial``).

    ``t_arrive``, ``t_depart``, ``t_enter`` and ``t_exit`` are step indices
    (0..90); ``None`` means not observed / not applicable.

    ``arrive_bounds`` is the step range that contains the arrival.  Both ends
    equal ``t_arrive`` when it was observed.  A vehicle first seen past the
    line arrived no later than that step; one that never got there arrives
    after its last observed step.
    """

    agent: int
    intersection: int | None
    approach_lane: int | None
    connector_lanes: tuple[int, ...]
    exit_lane: int | None
    direction: TurnType
    approach_heading: float | None
    stop_line_xy: np.ndarray | None
    intent_source: IntentSource
    route: np.ndarray
    observed_length: float
    t_first: int
    t_arrive: int | None
    t_depart: int | None
    t_enter: int | None
    t_exit: int | None
    control: ApproachControl
    has_stop_sign: bool
    has_signal: bool
    intersection_has_signal: bool
    doubts: tuple[str, ...] = ()
    arrived_by_stop: bool = False
    arrive_bounds: tuple[float, float] = (float("-inf"), float("inf"))

    @property
    def signal_partial(self) -> bool:
        """The intersection has signal records, but not on this approach."""
        return bool(self.intersection_has_signal and not self.has_signal)


# ---------------------------------------------------------------------------
# Small geometry / lane helpers


def _wrap_angle(value: np.ndarray | float) -> np.ndarray | float:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def _angle_diff_deg(a: float, b: float) -> float:
    return float(abs(np.degrees(_wrap_angle(float(a) - float(b)))))


def _cache_dict(ctx: ScenarioContext, name: str) -> dict[Any, Any]:
    cache = getattr(ctx, name, None)
    if cache is None:
        cache = {}
        with contextlib.suppress(Exception):
            setattr(ctx, name, cache)
    return cache


def _lane_points(ctx: ScenarioContext, lane_id: int | None) -> np.ndarray:
    if lane_id is None:
        return np.zeros((0, 2), dtype=np.float64)
    lid = int(lane_id)
    cache = _cache_dict(ctx, "_junction_lane_points_cache")
    pts = cache.get(lid)
    if pts is not None:
        return pts
    lane = ctx.scenario.map.lanes.get(lid)
    if lane is None:
        pts = np.zeros((0, 2), dtype=np.float64)
    else:
        pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    pts.setflags(write=False)
    cache[lid] = pts
    return pts


def _polyline_heading(points: np.ndarray, *, at_end: bool) -> float | None:
    if len(points) < 2:
        return None
    order = range(len(points) - 2, -1, -1) if at_end else range(len(points) - 1)
    for k in order:
        seg = points[k + 1] - points[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def _lane_end_heading(ctx: ScenarioContext, lane_id: int | None) -> float | None:
    return _polyline_heading(_lane_points(ctx, lane_id), at_end=True)


def _lane_start_heading(ctx: ScenarioContext, lane_id: int | None) -> float | None:
    return _polyline_heading(_lane_points(ctx, lane_id), at_end=False)


def _dedupe_points(points: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    return geometry.polyline_dedupe(points, tol)


def _is_connector(ctx: ScenarioContext, lane_id: int) -> bool:
    return int(lane_id) in _layout(ctx).lane_gid


def _connector_direction(ctx: ScenarioContext, lane_id: int) -> TurnType | None:
    layout = _layout(ctx)
    lid = int(lane_id)
    if lid not in layout.lane_gid:
        return None
    if lid in layout.lane_turn:
        return layout.lane_turn[lid]
    try:
        direction = ctx.lane_graph.turn_type(lid)
    except (KeyError, ValueError):
        return None
    layout.lane_turn[lid] = direction
    return direction


def _connector_chain(
    ctx: ScenarioContext, first_lane: int, direction: TurnType | None = None
) -> tuple[int, ...]:
    """One connector plus same-group, same-direction continuations."""
    scenario = ctx.scenario
    graph = ctx.lane_graph
    first = int(first_lane)
    group = graph.intersection_of(first)
    if direction is None:
        direction = _connector_direction(ctx, first)
    chain = [first]
    seen = {first}
    cur = first
    while True:
        lane = scenario.map.lanes.get(cur)
        if lane is None:
            break
        choices: list[int] = []
        for raw in lane.exit_lanes:
            nxt = int(raw)
            if nxt in seen or nxt not in scenario.map.lanes:
                continue
            if not _is_connector(ctx, nxt):
                continue
            if graph.intersection_of(nxt) != group:
                continue
            if direction is not None and _connector_direction(ctx, nxt) is not direction:
                continue
            choices.append(nxt)
        if len(choices) != 1:
            break
        cur = choices[0]
        chain.append(cur)
        seen.add(cur)
    return tuple(chain)


def _reachable_chains(
    ctx: ScenarioContext, lane_id: int, direction: TurnType, config: JunctionPassConfig
) -> list[tuple[int, ...]]:
    """Connector chains of ``direction`` reachable from an approach lane."""
    scenario = ctx.scenario
    lanes = scenario.map.lanes
    start = int(lane_id)
    if start not in lanes:
        return []
    seen: set[int] = set()
    stack: list[tuple[int, int]] = [(start, 0)]
    firsts: list[int] = []
    while stack:
        cur, hops = stack.pop()
        if cur in seen or cur not in lanes or hops > config.approach_recover_hops:
            continue
        seen.add(cur)
        lane = lanes[cur]
        for raw in lane.exit_lanes:
            nxt = int(raw)
            if nxt not in lanes:
                continue
            if _is_connector(ctx, nxt):
                if _connector_direction(ctx, nxt) is direction and nxt not in firsts:
                    firsts.append(nxt)
            else:
                stack.append((nxt, hops + 1))
    chains: list[tuple[int, ...]] = []
    for first in sorted(firsts):
        chain = _connector_chain(ctx, first, direction)
        if chain not in chains:
            chains.append(chain)
    return chains


def _all_reachable_connectors(
    ctx: ScenarioContext, lane_id: int, config: JunctionPassConfig
) -> tuple[int, ...]:
    """All connector lanes directly reachable from an approach lane."""
    cache = _cache_dict(ctx, "_junction_reachable_cache")
    key = (int(lane_id), config)
    result = cache.get(key)
    if result is None:
        result = _compute_reachable_connectors(ctx, int(lane_id), config)
        cache[key] = result
    return result


def _compute_reachable_connectors(
    ctx: ScenarioContext, lane_id: int, config: JunctionPassConfig
) -> tuple[int, ...]:
    scenario = ctx.scenario
    lanes = scenario.map.lanes
    if lane_id not in lanes:
        return ()
    seen: set[int] = set()
    queue: deque[tuple[int, int]] = deque([(lane_id, 0)])
    found: list[int] = []
    while queue:
        cur, hops = queue.popleft()
        if cur in seen or cur not in lanes or hops > config.approach_recover_hops:
            continue
        seen.add(cur)
        for raw in lanes[cur].exit_lanes:
            nxt = int(raw)
            if nxt not in lanes:
                continue
            if _is_connector(ctx, nxt):
                if nxt not in found:
                    found.append(nxt)
            else:
                queue.append((nxt, hops + 1))
    return tuple(found)


def _directions_from_lane(
    ctx: ScenarioContext, lane_id: int, config: JunctionPassConfig
) -> list[TurnType]:
    connectors = _all_reachable_connectors(ctx, lane_id, config)
    order = {
        TurnType.LEFT: 0,
        TurnType.STRAIGHT: 1,
        TurnType.RIGHT: 2,
        TurnType.UTURN: 3,
    }
    found = {d for lid in connectors if (d := _connector_direction(ctx, lid)) is not None}
    return sorted(found, key=lambda d: (order.get(d, 9), d.value))


# ---------------------------------------------------------------------------
# Intersection layout and signal / stop-sign lookup


@dataclass(frozen=True)
class _Layout:
    groups: dict[int, tuple[int, ...]]
    approach_lanes: dict[int, tuple[int, ...]]
    bboxes: dict[int, tuple[float, float, float, float]]
    connector_bboxes: np.ndarray  # (K,4) minx,miny,maxx,maxy of connector lanes
    lane_gid: dict[int, int]
    lane_turn: dict[int, TurnType]
    agent_bboxes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _layout(ctx: ScenarioContext) -> _Layout:
    graph = ctx.lane_graph
    cached = getattr(ctx, "_junction_layout_obj", None)
    if (
        cached is not None
        and cached[0] is ctx.scenario.map
        and cached[1] is graph
    ):
        return cached[2]
    layout = ctx.memo(("junction_passes.layout",), lambda: _build_layout(ctx))
    with contextlib.suppress(Exception):
        ctx._junction_layout_obj = (ctx.scenario.map, graph, layout)
    return layout


def _build_layout(ctx: ScenarioContext) -> _Layout:
    scenario = ctx.scenario
    graph = ctx.lane_graph
    groups: dict[int, list[int]] = {}
    lanes = scenario.map.lanes
    lane_gid: dict[int, int] = {}
    connector_bbox_list: list[tuple[float, float, float, float]] = []
    for raw_lid, lane in lanes.items():
        lid = int(raw_lid)
        try:
            gid = graph.intersection_of(lid)
        except (KeyError, ValueError):
            gid = None
        if gid is None:
            continue
        gid_i = int(gid)
        lane_gid[lid] = gid_i
        groups.setdefault(gid_i, []).append(lid)
        pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0]:
            finite = np.isfinite(pts).all(axis=1)
            if np.any(finite):
                fpts = pts[finite]
                connector_bbox_list.append(
                    (
                        float(fpts[:, 0].min()),
                        float(fpts[:, 1].min()),
                        float(fpts[:, 0].max()),
                        float(fpts[:, 1].max()),
                    )
                )
    out_groups: dict[int, tuple[int, ...]] = {}
    approach: dict[int, set[int]] = {}
    bboxes: dict[int, tuple[float, float, float, float]] = {}
    for gid, lids in groups.items():
        lids_sorted = tuple(sorted(lids))
        out_groups[gid] = lids_sorted
        entries: set[int] = set()
        xs: list[float] = []
        ys: list[float] = []
        for lid in lids_sorted:
            lane = lanes.get(lid)
            if lane is None:
                continue
            pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
            if pts.shape[0]:
                finite = np.isfinite(pts).all(axis=1)
                if np.any(finite):
                    fpts = pts[finite]
                    xs.extend([float(fpts[:, 0].min()), float(fpts[:, 0].max())])
                    ys.extend([float(fpts[:, 1].min()), float(fpts[:, 1].max())])
            for raw_e in lane.entry_lanes:
                eid = int(raw_e)
                if eid in lanes:
                    entries.add(eid)
        approach[gid] = entries
        if xs and ys:
            bboxes[gid] = (min(xs), min(ys), max(xs), max(ys))
    lane_turn: dict[int, TurnType] = {}
    connector_bboxes = (
        np.asarray(connector_bbox_list, dtype=np.float64)
        if connector_bbox_list
        else np.zeros((0, 4), dtype=np.float64)
    )
    interp = ctx.interp
    agents_xy = np.asarray(interp.xy, dtype=np.float64)
    valid_xy = np.asarray(interp.valid, dtype=bool) & np.isfinite(agents_xy).all(axis=-1)
    if agents_xy.ndim == 3 and agents_xy.shape[0] > 0:
        inf = np.inf
        x = np.where(valid_xy, agents_xy[..., 0], inf)
        y = np.where(valid_xy, agents_xy[..., 1], inf)
        minx = x.min(axis=1)
        maxx = np.where(valid_xy, agents_xy[..., 0], -inf).max(axis=1)
        miny = y.min(axis=1)
        maxy = np.where(valid_xy, agents_xy[..., 1], -inf).max(axis=1)
    else:
        empty = np.zeros((0,), dtype=np.float64)
        minx = maxx = miny = maxy = empty
    return _Layout(
        groups=out_groups,
        approach_lanes={gid: tuple(sorted(v)) for gid, v in approach.items()},
        bboxes=bboxes,
        connector_bboxes=connector_bboxes,
        lane_gid=lane_gid,
        lane_turn=lane_turn,
        agent_bboxes=(minx, miny, maxx, maxy),
    )


def _signal_lanes(ctx: ScenarioContext) -> frozenset[int]:
    cache = _cache_dict(ctx, "_junction_signal_cache")
    result = cache.get("lanes")
    if isinstance(result, frozenset):
        return result
    scenario = ctx.scenario
    lanes: set[int] = set()
    signals = scenario.signals
    for row, raw_lid in enumerate(np.asarray(signals.lane_ids).reshape(-1).tolist()):
        lid = int(raw_lid)
        if np.any(np.asarray(signals.state[row]) > 0):
            lanes.add(lid)
    try:
        imputed = ctx.signal_view.imputed_scenario
    except Exception:
        imputed = None
    if imputed is not None:
        raw_lanes = getattr(imputed, "lanes", None)
        if isinstance(raw_lanes, dict):
            for raw_lid, arr in raw_lanes.items():
                if np.any(np.asarray(arr) > 0):
                    lanes.add(int(raw_lid))
    result = frozenset(lanes)
    cache["lanes"] = result
    return result


def _lane_has_signal(ctx: ScenarioContext, lane_id: int) -> bool:
    return int(lane_id) in _signal_lanes(ctx)


def _group_has_signal(ctx: ScenarioContext, gid: int | None) -> bool:
    if gid is None:
        return False
    cache = _cache_dict(ctx, "_junction_group_signal_cache")
    key = int(gid)
    result = cache.get(key)
    if isinstance(result, bool):
        return result
    layout = _layout(ctx)
    lanes = layout.groups.get(key, ())
    signal_lanes = _signal_lanes(ctx)
    result = any(int(lid) in signal_lanes for lid in lanes) or any(
        int(lid) in signal_lanes
        for lid in layout.approach_lanes.get(key, ())
    )
    cache[key] = result
    return result


def _stop_sign_index(ctx: ScenarioContext) -> dict[int, list[tuple[float, float]]]:
    def compute() -> dict[int, list[tuple[float, float]]]:
        out: dict[int, list[tuple[float, float]]] = {}
        for sign in ctx.scenario.map.stop_signs:
            pos = np.asarray(sign.position, dtype=np.float64).reshape(-1)
            if pos.shape[0] >= 2 and np.isfinite(pos[:2]).all():
                xy = (float(pos[0]), float(pos[1]))
            else:
                xy = (float("nan"), float("nan"))
            for raw_lid in sign.lane_ids:
                lid = int(raw_lid)
                out.setdefault(lid, []).append(xy)
        return out

    cache = _cache_dict(ctx, "_junction_stop_sign_cache")
    result = cache.get("index")
    if result is None:
        result = compute()
        cache["index"] = result
    return result


def _stop_sign_info(
    ctx: ScenarioContext,
    approach_lane: int | None,
    connector_lanes: tuple[int, ...],
    config: JunctionPassConfig,
) -> tuple[bool, np.ndarray | None]:
    """(has_stop_sign, sign_position) for an approach and its connectors."""
    candidate_lanes: set[int] = set()
    if approach_lane is not None:
        lid = int(approach_lane)
        candidate_lanes.add(lid)
        candidate_lanes.update(_all_reachable_connectors(ctx, lid, config))
    candidate_lanes.update(int(v) for v in connector_lanes)
    index = _stop_sign_index(ctx)
    positions: list[np.ndarray] = []
    for lid in candidate_lanes:
        for x, y in index.get(int(lid), ()):
            if np.isfinite(x) and np.isfinite(y):
                positions.append(np.array([x, y], dtype=np.float64))
    if not positions and approach_lane is None and connector_lanes:
        # Geometry fallback: a stop sign located near the connector start of
        # this junction also substitutes for the missing lane link.
        first_pts = _lane_points(ctx, int(connector_lanes[0]))
        if first_pts.shape[0]:
            start = first_pts[0]
            for signs in index.values():
                for x, y in signs:
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    pt = np.array([x, y], dtype=np.float64)
                    if float(np.linalg.norm(pt - start)) <= 12.0:
                        positions.append(pt)
    if not positions:
        return False, None
    return True, positions[0]


def _approach_signal(
    ctx: ScenarioContext,
    approach_lane: int | None,
    connector_lanes: tuple[int, ...],
    config: JunctionPassConfig,
) -> bool:
    candidate: set[int] = set()
    if approach_lane is not None:
        lid = int(approach_lane)
        candidate.add(lid)
        candidate.update(_all_reachable_connectors(ctx, lid, config))
    candidate.update(int(v) for v in connector_lanes)
    return any(_lane_has_signal(ctx, lid) for lid in candidate)


# ---------------------------------------------------------------------------
# Trajectory / route / timing helpers


@dataclass(frozen=True)
class _ObservedRun:
    start: int
    end: int
    points: np.ndarray
    length: float


def _valid_finite(ctx: ScenarioContext, agent: int) -> np.ndarray:
    interp = ctx.interp
    idx = int(agent)
    cached = getattr(ctx, "_junction_valid_cache", None)
    if cached is None or cached[0] is not interp:
        cache: dict[int, np.ndarray] = {}
        cached = (interp, cache)
        with contextlib.suppress(Exception):
            ctx._junction_valid_cache = cached
        cached = cached or (interp, {})
    arr = cached[1].get(idx)
    if arr is None:
        valid = np.asarray(interp.valid[idx], dtype=bool)
        finite = np.isfinite(interp.xy[idx]).all(axis=-1)
        arr = np.ascontiguousarray(valid & finite)
        arr.setflags(write=False)
        cached[1][idx] = arr
    return arr


def _observed_run(ctx: ScenarioContext, agent: int) -> _ObservedRun | None:
    idx = int(agent)
    cache = getattr(ctx, "_junction_observed_cache", None)
    if cache is None:
        cache = {}
        with contextlib.suppress(Exception):
            ctx._junction_observed_cache = cache
    key = (id(ctx.interp), idx)
    if key in cache:
        return cache[key]
    mask = _valid_finite(ctx, idx)
    runs = geometry.true_runs(mask)
    if not runs:
        cache[key] = None
        return None
    run = max(runs, key=lambda ab: (ab[1] - ab[0], ab[1]))
    a, b = int(run[0]), int(run[1])
    pts = np.asarray(ctx.interp.xy[idx, a : b + 1], dtype=np.float64).reshape(-1, 2)
    if len(pts) >= 2:
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9
        pts = pts[keep]
    length = geometry.polyline_length(pts) if len(pts) >= 2 else 0.0
    result = _ObservedRun(a, b, pts, float(length))
    cache[key] = result
    return result


def _speeds(ctx: ScenarioContext, agent: int) -> np.ndarray:
    key = ("junction_passes.speeds", int(agent))

    def compute() -> np.ndarray:
        interp = ctx.interp
        valid = np.asarray(interp.valid[agent], dtype=bool)
        return np.asarray(
            kinematics.speed(interp.vel[agent], valid), dtype=np.float64
        )

    return ctx.memo(key, compute)


def _choose_exit_lane(
    ctx: ScenarioContext,
    connector_lanes: tuple[int, ...],
    observed_exit: int | None,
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
    if len(exits) == 1:
        return exits[0]
    conn_pts = _connector_points(ctx, connector_lanes)
    end_h = _polyline_heading(conn_pts, at_end=True)
    if end_h is None:
        return sorted(exits)[0]
    best: tuple[float, int] | None = None
    for lid in exits:
        h = _lane_start_heading(ctx, lid)
        if h is None:
            continue
        diff = abs(float(_wrap_angle(h - end_h)))
        if best is None or diff < best[0]:
            best = (diff, lid)
    return sorted(exits)[0] if best is None else best[1]


def _connector_points(
    ctx: ScenarioContext, connector_lanes: tuple[int, ...]
) -> np.ndarray:
    parts: list[np.ndarray] = []
    for lid in connector_lanes:
        pts = _lane_points(ctx, int(lid))
        if len(pts):
            parts.append(pts)
    if not parts:
        return np.zeros((0, 2), dtype=np.float64)
    return _dedupe_points(np.concatenate(parts, axis=0))


def _route_from_lanes(
    ctx: ScenarioContext,
    agent: int,
    observed: _ObservedRun | None,
    approach_lane: int | None,
    connector_lanes: tuple[int, ...],
    exit_lane: int | None,
    config: JunctionPassConfig,
) -> tuple[np.ndarray, float]:
    scenario = ctx.scenario
    if observed is None:
        return np.zeros((0, 2), dtype=np.float64), 0.0
    obs = observed.points
    if len(obs) < 2 or not connector_lanes:
        return obs.copy(), observed.length
    lanes: list[int] = []
    if approach_lane is not None and int(approach_lane) in scenario.map.lanes:
        lanes.append(int(approach_lane))
    for lid in connector_lanes:
        lid = int(lid)
        if lid in scenario.map.lanes and (not lanes or lanes[-1] != lid):
            lanes.append(lid)
    chosen_exit = _choose_exit_lane(ctx, connector_lanes, exit_lane)
    if chosen_exit is not None and (not lanes or lanes[-1] != chosen_exit):
        lanes.append(chosen_exit)
    # Continue along the exit road until the route reaches the connector end
    # plus the extension length.
    if chosen_exit is not None:
        cur = chosen_exit
        seen = {cur}
        exit_len = float(
            geometry.polyline_length(_lane_points(ctx, cur))
        )
        needed = max(config.route_past_turn_m, 1.0)
        while exit_len < needed + 30.0:
            lane = scenario.map.lanes.get(cur)
            if lane is None:
                break
            succ = [
                int(v)
                for v in lane.exit_lanes
                if int(v) in scenario.map.lanes and int(v) not in seen
            ]
            if not succ:
                break
            cur_pts = _lane_points(ctx, cur)
            cur_h = _polyline_heading(cur_pts, at_end=True)
            best = None
            for sid in succ:
                sh = _lane_start_heading(ctx, sid)
                diff = 0.0 if sh is None or cur_h is None else abs(float(_wrap_angle(sh - cur_h)))
                if best is None or diff < best[0]:
                    best = (diff, sid)
            if best is None:
                break
            cur = best[1]
            seen.add(cur)
            lanes.append(cur)
            exit_len += float(geometry.polyline_length(_lane_points(ctx, cur)))
    parts = [_lane_points(ctx, int(lid)) for lid in lanes]
    parts = [pts for pts in parts if len(pts)]
    if not parts:
        return obs.copy(), observed.length
    lane_poly = _dedupe_points(np.concatenate(parts, axis=0))
    if lane_poly.shape[0] < 2:
        return obs.copy(), observed.length
    conn_pts = _connector_points(ctx, connector_lanes)
    if conn_pts.shape[0] == 0:
        return obs.copy(), observed.length
    conn_end = conn_pts[-1]
    conn_end_s, _d = geometry.polyline_project(lane_poly, conn_end)
    if not np.isfinite(conn_end_s):
        return obs.copy(), observed.length
    target_s = float(conn_end_s) + float(config.route_past_turn_m)
    last_xy = obs[-1]
    s_now, dist_now = geometry.polyline_project(lane_poly, last_xy)
    if (
        not np.isfinite(s_now)
        or float(dist_now) > float(config.max_observed_heading_distance_m)
    ):
        return obs.copy(), observed.length
    if target_s <= float(s_now) + 1e-6:
        return obs.copy(), observed.length
    heading = float("nan")
    if observed.end < N_STEPS:
        heading = float(ctx.interp.heading[agent, observed.end])
    if not np.isfinite(heading) and len(obs) >= 2:
        delta = obs[-1] - obs[-2]
        if float(np.linalg.norm(delta)) > 1e-9:
            heading = float(np.arctan2(delta[1], delta[0]))
    if not np.isfinite(heading):
        heading = _polyline_heading(obs, at_end=True) or 0.0
    route = route_extension.extend_along(
        obs, heading, lane_poly, max(target_s - float(s_now), 0.0)
    )
    return _dedupe_points(route), observed.length


def _first_crossing(steps: np.ndarray, values: np.ndarray) -> int | None:
    if steps.size == 0 or values.size != steps.size:
        return None
    if values[0] >= 0.0:
        return None
    hits = np.flatnonzero(values[1:] >= 0.0)
    if hits.size == 0:
        return None
    return int(steps[int(hits[0]) + 1])


def _crossing_times(
    ctx: ScenarioContext,
    agent: int,
    approach_lane: int | None,
    connector_lanes: tuple[int, ...],
    stop_line_xy: np.ndarray | None,
    approach_heading: float | None,
) -> tuple[int | None, int | None]:
    interp = ctx.interp
    mask = _valid_finite(ctx, agent)
    steps = np.flatnonzero(mask)
    if steps.size == 0:
        return None, None
    xy = np.asarray(interp.xy[agent, steps], dtype=np.float64).reshape(-1, 2)
    heading = np.asarray(interp.heading[agent, steps], dtype=np.float64)
    finite_h = np.isfinite(heading)
    half = 0.5 * float(geometry.agent_size(ctx.scenario.agents, int(agent))[0])
    t_enter: int | None = None
    t_exit: int | None = None
    if stop_line_xy is not None and approach_heading is not None and np.any(finite_h):
        stop = np.asarray(stop_line_xy, dtype=np.float64).reshape(2)
        fwd = np.array(
            [np.cos(float(approach_heading)), np.sin(float(approach_heading))],
            dtype=np.float64,
        )
        h = heading[finite_h]
        xy_h = xy[finite_h]
        direction = np.stack([np.cos(h), np.sin(h)], axis=1)
        front = xy_h + half * direction
        vals = (front - stop) @ fwd
        t_enter = _first_crossing(steps[finite_h], vals)
    if connector_lanes and np.any(finite_h):
        cpts = _connector_points(ctx, connector_lanes)
        if cpts.shape[0] >= 2:
            conn_end = cpts[-1]
            exit_h = _polyline_heading(cpts, at_end=True)
            if exit_h is not None:
                fwd = np.array(
                    [np.cos(exit_h), np.sin(exit_h)], dtype=np.float64
                )
                h = heading[finite_h]
                xy_h = xy[finite_h]
                direction = np.stack([np.cos(h), np.sin(h)], axis=1)
                rear = xy_h - half * direction
                vals = (rear - conn_end) @ fwd
                t_exit = _first_crossing(steps[finite_h], vals)
    return t_enter, t_exit


def _blocked_by_ahead(
    ctx: ScenarioContext,
    subject: int,
    step: int,
    stop_line: np.ndarray,
    fwd: np.ndarray,
    d_subject: float,
    config: JunctionPassConfig,
) -> bool:
    interp = ctx.interp
    agents = ctx.scenario.agents
    valid = np.asarray(interp.valid[:, step], dtype=bool)
    if not np.any(valid):
        return False
    types = np.asarray(agents.types)
    idxs = np.flatnonzero(valid & (types == int(AgentType.VEHICLE)))
    if idxs.size == 0:
        return False
    idxs = idxs[idxs != int(subject)]
    if idxs.size == 0:
        return False
    xy = np.asarray(interp.xy[idxs, step], dtype=np.float64).reshape(-1, 2)
    keep = np.isfinite(xy).all(axis=1)
    if not np.any(keep):
        return False
    idxs = idxs[keep]
    xy = xy[keep]
    left = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    rel = xy - stop_line[None, :]
    lateral = np.abs(rel @ left)
    keep = lateral <= config.queue_lateral_m
    if not np.any(keep):
        return False
    idxs = idxs[keep]
    rel = rel[keep]
    heading = np.asarray(interp.heading[idxs, step], dtype=np.float64)
    keep = np.isfinite(heading)
    if not np.any(keep):
        return False
    heading = heading[keep]
    rel = rel[keep]
    cos = np.cos(heading) * fwd[0] + np.sin(heading) * fwd[1]
    keep = cos >= config.queue_heading_cos
    if not np.any(keep):
        return False
    rel = rel[keep]
    d_other = -(rel @ fwd)
    keep = (d_other >= -config.queue_past_line_m) & (
        d_other < d_subject - config.queue_min_gap_m
    )
    return bool(np.any(keep))


def _arrival_and_departure(
    ctx: ScenarioContext,
    agent: int,
    speed: np.ndarray,
    stop_line_xy: np.ndarray | None,
    approach_heading: float | None,
    t_enter: int | None,
    config: JunctionPassConfig,
) -> tuple[int | None, int | None, bool]:
    if stop_line_xy is None or approach_heading is None:
        return None, None, False
    interp = ctx.interp
    mask = _valid_finite(ctx, agent)
    steps = np.flatnonzero(mask)
    if steps.size == 0:
        return None, None, False
    stop = np.asarray(stop_line_xy, dtype=np.float64).reshape(2)
    fwd = np.array(
        [np.cos(float(approach_heading)), np.sin(float(approach_heading))],
        dtype=np.float64,
    )
    xy = np.asarray(interp.xy[agent, steps], dtype=np.float64).reshape(-1, 2)
    # Longitudinal coordinate: positive before the stop line, negative past it.
    d_center = (stop[None, :] - xy) @ fwd
    half = 0.5 * float(geometry.agent_size(ctx.scenario.agents, int(agent))[0])
    before_line_m = half + config.arrival_before_line_m
    speeds = speed[steps]
    finite_speed = np.isfinite(speeds)
    near = (
        finite_speed
        & (d_center <= before_line_m)
        & (d_center >= -config.arrival_after_line_m)
    )
    stopped = near & finite_speed & (speeds < config.stop_speed_mps)
    t_arrive: int | None = None
    for a_idx, b_idx in geometry.true_runs(stopped):
        for k in range(int(a_idx), int(b_idx) + 1):
            step = int(steps[k])
            if _blocked_by_ahead(
                ctx,
                agent,
                step,
                stop,
                fwd,
                float(d_center[k]),
                config,
            ):
                continue
            t_arrive = step
            break
        if t_arrive is not None:
            break
    if t_arrive is not None:
        # Departure: end of the last stop at the line.  Creeping forward and
        # stopping again is still waiting.
        last_stop = int(np.flatnonzero(stopped)[-1])
        moves_on = last_stop + 1 < len(steps)
        return t_arrive, int(steps[last_stop]) if moves_on else None, True

    # Rolling pass without a full stop: the slowest moment before the line,
    # or the front crossing the line when there was no slowdown.
    if t_enter is None:
        return None, None, False
    eligible: list[int] = []
    for k, step in enumerate(steps.tolist()):
        if not bool(finite_speed[k]):
            continue
        if float(d_center[k]) < 0.0 or float(d_center[k]) > before_line_m:
            continue
        if _blocked_by_ahead(
            ctx,
            agent,
            int(step),
            stop,
            fwd,
            float(d_center[k]),
            config,
        ):
            continue
        eligible.append(k)
    if not eligible:
        return int(t_enter), None, False
    vals = speeds[eligible]
    min_val = float(np.min(vals))
    max_val = float(np.max(vals))
    min_k = eligible[int(np.argmin(vals))]
    min_step = int(steps[min_k])
    if (max_val - min_val) >= max(0.5, config.stop_speed_mps) or min_val < config.wait_speed_mps - 0.5:
        return min_step, None, False
    return int(t_enter), None, False


def _arrive_bounds(
    ctx: ScenarioContext,
    agent: int,
    stop_line_xy: np.ndarray | None,
    approach_heading: float | None,
    t_arrive: int | None,
) -> tuple[float, float]:
    """Step range that contains the arrival (see ``JunctionPass``)."""
    if t_arrive is not None:
        return float(t_arrive), float(t_arrive)
    steps = np.flatnonzero(_valid_finite(ctx, agent))
    if steps.size == 0 or stop_line_xy is None or approach_heading is None:
        return float("-inf"), float("inf")
    first, last = int(steps[0]), int(steps[-1])
    half = 0.5 * float(geometry.agent_size(ctx.scenario.agents, int(agent))[0])
    fwd = np.array([np.cos(approach_heading), np.sin(approach_heading)])
    to_line = float((np.asarray(stop_line_xy) - ctx.interp.xy[agent, first]) @ fwd)
    if to_line - half <= 0.0:
        return float("-inf"), float(first)
    return float(last + 1), float("inf")


def _heading_change_deg(
    ctx: ScenarioContext,
    agent: int,
    start_step: int,
    end_step: int,
    config: JunctionPassConfig,
) -> float:
    interp = ctx.interp
    lo = max(0, int(start_step) - int(config.heading_window_pad_steps))
    hi = min(N_STEPS - 1, int(end_step) + int(config.heading_window_pad_steps))
    valid = _valid_finite(ctx, agent)
    heading = np.asarray(interp.heading[agent, lo : hi + 1], dtype=np.float64)
    mask = valid[lo : hi + 1] & np.isfinite(heading)
    h = heading[mask]
    if h.size < 2:
        return 0.0
    unwrapped = np.unwrap(h)
    net = abs(float(unwrapped[-1] - unwrapped[0]))
    excursion = float(np.max(np.abs(unwrapped - unwrapped[0])))
    return float(np.degrees(max(net, excursion)))


def _recover_approach_lane(
    ctx: ScenarioContext,
    agent: int,
    start_step: int,
    connector_lanes: tuple[int, ...],
) -> int | None:
    scenario = ctx.scenario
    track = ctx.lane_track(agent)
    lane_arr = np.asarray(getattr(track, "lane_id", []), dtype=np.int64).reshape(-1)
    for step in range(min(int(start_step), len(lane_arr)) - 1, -1, -1):
        lid = int(lane_arr[step])
        if lid < 0 or lid not in scenario.map.lanes:
            continue
        if not _is_connector(ctx, lid):
            return lid
    if not connector_lanes:
        return None
    first = int(connector_lanes[0])
    lane = scenario.map.lanes.get(first)
    if lane is None:
        return None
    entries = [
        int(v)
        for v in lane.entry_lanes
        if int(v) in scenario.map.lanes and not _is_connector(ctx, int(v))
    ]
    entries = sorted(set(entries))
    if len(entries) == 1:
        return entries[0]
    if not entries:
        return None
    first_pts = _lane_points(ctx, first)
    if first_pts.shape[0] == 0:
        return entries[0]
    start_pt = first_pts[0]
    start_h = _lane_start_heading(ctx, first)
    best: tuple[float, int] | None = None
    for lid in entries:
        pts = _lane_points(ctx, lid)
        if pts.shape[0] == 0:
            continue
        dist = float(np.linalg.norm(pts[-1] - start_pt))
        h = _lane_end_heading(ctx, lid)
        hdiff = 0.0 if h is None or start_h is None else abs(float(_wrap_angle(h - start_h)))
        score = dist + 4.0 * hdiff
        if best is None or score < best[0]:
            best = (score, lid)
    return None if best is None else best[1]


def _recover_exit_lane(
    ctx: ScenarioContext,
    agent: int,
    end_step: int,
    connector_lanes: tuple[int, ...],
) -> int | None:
    scenario = ctx.scenario
    track = ctx.lane_track(agent)
    lane_arr = np.asarray(getattr(track, "lane_id", []), dtype=np.int64).reshape(-1)
    for step in range(max(0, int(end_step) + 1), len(lane_arr)):
        lid = int(lane_arr[step])
        if lid < 0 or lid not in scenario.map.lanes:
            continue
        if not _is_connector(ctx, lid):
            return lid
    return _choose_exit_lane(ctx, connector_lanes, None)


def _direction_of_turn(turn: Turn) -> TurnType:
    return TurnType.LEFT if turn.direction is TurnDirection.LEFT else TurnType.RIGHT


# ---------------------------------------------------------------------------
# Pass construction


def _turn_group(ctx: ScenarioContext, turn: Turn) -> int | None:
    layout = _layout(ctx)
    for lid in turn.connector_lanes:
        gid = layout.lane_gid.get(int(lid))
        if gid is not None:
            return int(gid)
    return None


def _make_pass(
    ctx: ScenarioContext,
    agent: int,
    *,
    intersection: int | None,
    approach_lane: int | None,
    connector_lanes: tuple[int, ...],
    exit_lane: int | None,
    direction: TurnType,
    intent_source: IntentSource,
    route: np.ndarray,
    observed_length: float,
    t_first: int,
    approach_heading: float | None = None,
    stop_line_xy: np.ndarray | None = None,
    t_enter_override: int | None = None,
    t_exit_override: int | None = None,
    use_turn_times: bool = False,
    doubts: tuple[str, ...] = (),
    config: JunctionPassConfig,
) -> JunctionPass:
    if approach_heading is None:
        approach_heading = _lane_end_heading(ctx, approach_lane)
    if approach_heading is None and connector_lanes:
        pts = _connector_points(ctx, connector_lanes)
        approach_heading = _polyline_heading(pts, at_end=False)
    control_key = (
        None if approach_lane is None else int(approach_lane),
        tuple(int(v) for v in connector_lanes),
        intersection,
    )
    control_cache = _cache_dict(ctx, "_junction_control_cache")
    cached_control = control_cache.get(control_key)
    if cached_control is None:
        has_stop_sign, sign_pos = _stop_sign_info(
            ctx, approach_lane, connector_lanes, config
        )
        has_signal = _approach_signal(ctx, approach_lane, connector_lanes, config)
        intersection_has_signal = _group_has_signal(ctx, intersection)
        cached_control = (
            bool(has_stop_sign),
            sign_pos,
            bool(has_signal),
            bool(intersection_has_signal),
        )
        control_cache[control_key] = cached_control
    has_stop_sign, sign_pos, has_signal, intersection_has_signal = cached_control
    if stop_line_xy is None:
        pts = _lane_points(ctx, approach_lane)
        if pts.shape[0]:
            stop_line_xy = pts[-1].copy()
        elif sign_pos is not None:
            stop_line_xy = sign_pos.copy()
        elif connector_lanes:
            cpts = _lane_points(ctx, int(connector_lanes[0]))
            if cpts.shape[0]:
                stop_line_xy = cpts[0].copy()
    if not use_turn_times:
        t_enter, t_exit = _crossing_times(
            ctx,
            agent,
            approach_lane,
            connector_lanes,
            stop_line_xy,
            approach_heading,
        )
    else:
        t_enter, t_exit = t_enter_override, t_exit_override
    speed = _speeds(ctx, agent)
    arrival_key = (
        int(agent),
        None if stop_line_xy is None else (round(float(stop_line_xy[0]), 4), round(float(stop_line_xy[1]), 4)),
        None if approach_heading is None else round(float(approach_heading), 5),
        t_enter,
    )
    arrival_cache = _cache_dict(ctx, "_junction_arrival_cache")
    cached_arrival = arrival_cache.get(arrival_key)
    if cached_arrival is None:
        t_arrive, t_depart, arrived_by_stop = _arrival_and_departure(
            ctx, agent, speed, stop_line_xy, approach_heading, t_enter, config
        )
        cached_arrival = (t_arrive, t_depart, bool(arrived_by_stop))
        arrival_cache[arrival_key] = cached_arrival
    t_arrive, t_depart, arrived_by_stop = cached_arrival
    if has_signal:
        control = ApproachControl.SIGNAL
    elif has_stop_sign:
        control = ApproachControl.STOP_SIGN
    else:
        control = ApproachControl.NONE
    return JunctionPass(
        agent=int(agent),
        intersection=intersection,
        approach_lane=approach_lane,
        connector_lanes=tuple(int(v) for v in connector_lanes),
        exit_lane=exit_lane,
        direction=direction,
        approach_heading=approach_heading,
        stop_line_xy=stop_line_xy,
        intent_source=intent_source,
        route=np.asarray(route, dtype=np.float64),
        observed_length=float(observed_length),
        t_first=int(t_first),
        t_arrive=t_arrive,
        t_depart=t_depart,
        t_enter=t_enter,
        t_exit=t_exit,
        control=control,
        has_stop_sign=bool(has_stop_sign),
        has_signal=bool(has_signal),
        intersection_has_signal=bool(intersection_has_signal),
        doubts=tuple(doubts),
        arrived_by_stop=bool(arrived_by_stop),
        arrive_bounds=_arrive_bounds(
            ctx, int(agent), stop_line_xy, approach_heading, t_arrive
        ),
    )


def _pass_from_turn(
    ctx: ScenarioContext,
    agent: int,
    turn: Turn,
    config: JunctionPassConfig,
    *,
    approach_override: int | None = None,
    connector_override: tuple[int, ...] | None = None,
    exit_override: int | None = None,
    route_override: np.ndarray | None = None,
    observed_length_override: float | None = None,
    stage_override_doubts: tuple[str, ...] | None = None,
) -> JunctionPass | None:
    connector_lanes = tuple(
        int(v) for v in (connector_override or turn.connector_lanes)
    )
    if not connector_lanes:
        return None
    approach_lane = (
        approach_override
        if approach_override is not None
        else (
            int(turn.approach_lane)
            if turn.approach_lane is not None
            else _recover_approach_lane(ctx, agent, max(0, turn.t_first - 1), connector_lanes)
        )
    )
    exit_lane = exit_override
    if exit_lane is None:
        exit_lane = turn.exit_lane
    if exit_lane is None:
        exit_lane = _choose_exit_lane(ctx, connector_lanes, None)
    observed = _observed_run(ctx, agent)
    if route_override is not None:
        route = np.asarray(route_override, dtype=np.float64)
        observed_length = (
            float(observed_length_override)
            if observed_length_override is not None
            else float(turn.observed_length)
        )
    else:
        route = np.asarray(turn.route, dtype=np.float64)
        observed_length = float(turn.observed_length)
    gid = _turn_group(ctx, turn)
    if gid is None and approach_lane is not None:
        gid = _group_of_approach(ctx, approach_lane, config)
    doubts = (
        tuple(stage_override_doubts)
        if stage_override_doubts is not None
        else tuple(turn.doubts)
    )
    return _make_pass(
        ctx,
        agent,
        intersection=gid,
        approach_lane=approach_lane,
        connector_lanes=connector_lanes,
        exit_lane=exit_lane,
        direction=_direction_of_turn(turn),
        intent_source=turn.intent_source,
        route=route,
        observed_length=observed_length,
        t_first=int(turn.t_first) if observed is None else int(min(turn.t_first, observed.start)),
        approach_heading=float(turn.approach_heading),
        stop_line_xy=(
            None
            if turn.stop_line_xy is None
            else np.asarray(turn.stop_line_xy, dtype=np.float64).reshape(2)
        ),
        t_enter_override=turn.t_enter,
        t_exit_override=turn.t_exit,
        use_turn_times=True,
        doubts=doubts,
        config=config,
    )


def _group_of_approach(
    ctx: ScenarioContext, approach_lane: int, config: JunctionPassConfig
) -> int | None:
    layout = _layout(ctx)
    for lid in _all_reachable_connectors(ctx, int(approach_lane), config):
        gid = layout.lane_gid.get(int(lid))
        if gid is not None:
            return int(gid)
    return None


@dataclass
class _ConnectorRun:
    gid: int
    start_step: int
    end_step: int
    connectors: tuple[int, ...]


def _connector_runs(ctx: ScenarioContext, agent: int) -> list[_ConnectorRun]:
    track = ctx.lane_track(agent)
    lane_arr = np.asarray(getattr(track, "lane_id", []), dtype=np.int64).reshape(-1)
    if lane_arr.size == 0:
        return []
    layout = _layout(ctx)
    lane_gid = layout.lane_gid
    valid = _valid_finite(ctx, agent)
    runs: list[_ConnectorRun] = []
    current: list[int] = []
    cur_gid: int | None = None
    start_step: int | None = None
    last_step: int | None = None

    def flush() -> None:
        nonlocal current, cur_gid, start_step, last_step
        if cur_gid is not None and start_step is not None and last_step is not None:
            seen: list[int] = []
            for lid in current:
                if lid not in seen:
                    seen.append(lid)
            runs.append(_ConnectorRun(cur_gid, start_step, last_step, tuple(seen)))
        current = []
        cur_gid = None
        start_step = None
        last_step = None

    for step in range(min(N_STEPS, lane_arr.size)):
        lid = int(lane_arr[step])
        gid_raw = (
            lane_gid.get(lid)
            if bool(valid[step]) and lid >= 0 and lid in layout.lane_gid
            else None
        )
        if gid_raw is None:
            if cur_gid is not None and last_step is not None and step - last_step > 5:
                flush()
            continue
        gid = int(gid_raw)
        if cur_gid is not None and gid != cur_gid:
            flush()
        if cur_gid is None:
            cur_gid = gid
            start_step = step
            current = [lid]
        elif lid not in current:
            current.append(lid)
        last_step = step
    flush()
    return runs


def _waiting_turns_for(
    ctx: ScenarioContext, agent: int, turns: list[Turn]
) -> list[Turn]:
    return [t for t in turns if t.stage is TurnStage.WAITING]


def _waiting_approach_lane(
    ctx: ScenarioContext,
    agent: int,
    speeds: np.ndarray,
    config: JunctionPassConfig,
) -> int | None:
    """Approach lane when the vehicle waits until the end of observation."""
    scenario = ctx.scenario
    valid = _valid_finite(ctx, agent)
    steps = np.flatnonzero(valid)
    if steps.size == 0:
        return None
    last_t = int(steps[-1])
    last_speed = float(speeds[last_t]) if np.isfinite(speeds[last_t]) else None
    if last_speed is None or last_speed >= config.wait_speed_mps:
        return None
    count = 0
    for t in range(last_t, -1, -1):
        if not bool(valid[t]):
            break
        sp = float(speeds[t]) if np.isfinite(speeds[t]) else None
        if sp is None or sp >= config.wait_speed_mps:
            break
        count += 1
    duration_s = max(0, count - 1) * DT
    if duration_s < config.wait_min_s and last_speed >= 0.2:
        return None
    track = ctx.lane_track(agent)
    lane_arr = np.asarray(getattr(track, "lane_id", []), dtype=np.int64).reshape(-1)
    last_lane = -1
    for t in range(min(last_t, lane_arr.size - 1), -1, -1):
        lid = int(lane_arr[t])
        if lid >= 0 and lid in scenario.map.lanes:
            last_lane = lid
            break
    if last_lane < 0:
        return None
    if _is_connector(ctx, last_lane):
        xy = np.asarray(ctx.interp.xy[agent, last_t], dtype=np.float64).reshape(2)
        try:
            s_conn, _d = ctx.lane_graph.project(last_lane, xy)
        except (KeyError, ValueError):
            return None
        if not np.isfinite(s_conn) or float(s_conn) > config.waiting_connector_progress_m:
            return None
        return _recover_approach_lane(ctx, agent, last_t, (last_lane,))
    return last_lane


def _find_impl(
    ctx: ScenarioContext, agent: int, config: JunctionPassConfig
) -> list[JunctionPass]:
    scenario = ctx.scenario
    idx = int(agent)
    agents = scenario.agents
    if idx < 0 or idx >= len(agents.ids):
        return []
    if int(agents.types[idx]) != int(AgentType.VEHICLE):
        return []
    layout = _layout(ctx)
    if not layout.groups:
        return []
    margin = float(config.near_intersection_m)
    bboxes = layout.connector_bboxes
    if bboxes.shape[0] == 0:
        return []
    minxs, minys, maxxs, maxys = layout.agent_bboxes
    if not (0 <= idx < minxs.shape[0]):
        return []
    minx = float(minxs[idx])
    miny = float(minys[idx])
    maxx = float(maxxs[idx])
    maxy = float(maxys[idx])
    if not (np.isfinite(minx) and np.isfinite(miny) and np.isfinite(maxx) and np.isfinite(maxy)):
        return []
    near_mask = ~(
        (maxx < bboxes[:, 0] - margin)
        | (minx > bboxes[:, 2] + margin)
        | (maxy < bboxes[:, 1] - margin)
        | (miny > bboxes[:, 3] + margin)
    )
    if not np.any(near_mask):
        return []
    mask = _valid_finite(ctx, idx)
    if not np.any(mask):
        return []
    speeds = _speeds(ctx, idx)
    finite_speeds = speeds[np.isfinite(speeds)]
    if finite_speeds.size == 0 or float(np.max(finite_speeds)) < config.min_moving_speed_mps:
        return []

    observed = _observed_run(ctx, idx)
    runs = _connector_runs(ctx, idx)
    waiting_approach = _waiting_approach_lane(ctx, idx, speeds, config)
    run_changes = [
        _heading_change_deg(ctx, idx, run.start_step, run.end_step, config)
        for run in runs
    ]
    need_turns = waiting_approach is not None or any(
        any(
            _connector_direction(ctx, lid) in (TurnType.LEFT, TurnType.RIGHT, TurnType.UTURN)
            for lid in run.connectors
        )
        for run in runs
    )
    if not need_turns and runs:
        need_turns = any(
            change > config.straight_max_heading_change_deg
            for change in run_changes
        )
    if not need_turns and not runs and observed is not None and observed.end > observed.start:
        # A turn connector missed by lane matching can still be recovered by
        # find_turns from the observed heading change.
        need_turns = (
            _heading_change_deg(ctx, idx, observed.start, observed.end, config)
            > config.straight_max_heading_change_deg
        )
    turns = find_turns(ctx, idx) if need_turns else []
    passes: list[JunctionPass] = []
    used_turn_ids: set[int] = set()
    waiting_gid = (
        _group_of_approach(ctx, waiting_approach, config)
        if waiting_approach is not None
        else None
    )

    def turn_matches_run(turn: Turn, run: _ConnectorRun) -> bool:
        if turn.stage is TurnStage.WAITING:
            return False
        shared = set(int(v) for v in turn.connector_lanes) & set(run.connectors)
        if shared:
            return True
        gid = _turn_group(ctx, turn)
        if gid != run.gid:
            return False
        last = turn.t_exit if turn.t_exit is not None else (turn.t_first + 20)
        return turn.t_first <= run.end_step + 5 and last >= run.start_step - 5

    for run_index, run in enumerate(runs):
        if (
            waiting_approach is not None
            and waiting_gid == run.gid
            and run.end_step >= len(agents.valid[idx]) - 1
        ):
            continue
        attached_turn: Turn | None = None
        for turn in turns:
            if id(turn) in used_turn_ids:
                continue
            if turn_matches_run(turn, run):
                attached_turn = turn
                break
        approach_lane = _recover_approach_lane(
            ctx, idx, run.start_step, run.connectors
        )
        exit_lane = _recover_exit_lane(
            ctx, idx, run.end_step, run.connectors
        )
        if attached_turn is not None:
            used_turn_ids.add(id(attached_turn))
            if attached_turn.approach_lane is None:
                approach_lane = approach_lane
            else:
                approach_lane = int(attached_turn.approach_lane)
            if attached_turn.exit_lane is not None:
                exit_lane = int(attached_turn.exit_lane)
            p = _pass_from_turn(
                ctx,
                idx,
                attached_turn,
                config,
                approach_override=approach_lane,
                connector_override=(
                    tuple(int(v) for v in attached_turn.connector_lanes)
                    if attached_turn.connector_lanes
                    else run.connectors
                ),
                exit_override=exit_lane,
            )
            if p is not None:
                passes.append(p)
            continue
        # No left/right turn: a straight (or U-turn) needs both the connector
        # type and the observed heading change.
        types = {_connector_direction(ctx, lid) for lid in run.connectors}
        change = run_changes[run_index]
        direction: TurnType | None = None
        if types == {TurnType.STRAIGHT} and change <= config.straight_max_heading_change_deg:
            direction = TurnType.STRAIGHT
        elif types == {TurnType.UTURN} and change >= config.uturn_min_heading_change_deg:
            direction = TurnType.UTURN
        if direction is None:
            continue
        if approach_lane is None:
            approach_lane = _recover_approach_lane(
                ctx, idx, run.start_step, run.connectors
            )
        route, observed_length = _route_from_lanes(
            ctx,
            idx,
            observed,
            approach_lane,
            run.connectors,
            exit_lane,
            config,
        )
        p = _make_pass(
            ctx,
            idx,
            intersection=run.gid,
            approach_lane=approach_lane,
            connector_lanes=run.connectors,
            exit_lane=exit_lane,
            direction=direction,
            intent_source=IntentSource.OBSERVED,
            route=route,
            observed_length=observed_length,
            t_first=observed.start if observed is not None else run.start_step,
            config=config,
        )
        passes.append(p)

    # Turns found by ``turns`` that the lane matcher did not assign to a
    # connector run (e.g. connector_missing fallback).
    for turn in turns:
        if id(turn) in used_turn_ids or turn.stage is TurnStage.WAITING:
            continue
        p = _pass_from_turn(ctx, idx, turn, config)
        if p is not None:
            passes.append(p)
            used_turn_ids.add(id(turn))

    # A vehicle that waited until the end before the stop line.  In a shared
    # lane every possible route is returned, each with ``intent_unknown``.
    if observed is not None and waiting_approach is not None:
        last_lane = waiting_approach
        directions = _directions_from_lane(ctx, last_lane, config)
        if directions:
            waiting_turns = _waiting_turns_for(ctx, idx, turns)
            possible_count = len(directions)
            # One pass per reachable connector chain.
            for direction in directions:
                if direction is TurnType.UTURN and (
                    TurnType.LEFT in directions or TurnType.RIGHT in directions
                ):
                    continue
                chains = _reachable_chains(ctx, last_lane, direction, config)
                if not chains:
                    continue
                if direction in (TurnType.LEFT, TurnType.RIGHT):
                    matching_turn = None
                    for turn in waiting_turns:
                        if (
                            turn.approach_lane is not None
                            and int(turn.approach_lane) == int(last_lane)
                            and _direction_of_turn(turn) is direction
                        ):
                            matching_turn = turn
                            break
                    if matching_turn is not None:
                        p = _pass_from_turn(
                            ctx,
                            idx,
                            matching_turn,
                            config,
                            approach_override=last_lane,
                            connector_override=(
                                tuple(int(v) for v in matching_turn.connector_lanes)
                                if matching_turn.connector_lanes
                                else chains[0]
                            ),
                        )
                        if p is not None:
                            passes.append(p)
                        continue
                for chain in chains:
                    exit_lane = _choose_exit_lane(ctx, chain, None)
                    route, observed_length = _route_from_lanes(
                        ctx,
                        idx,
                        observed,
                        last_lane,
                        chain,
                        exit_lane,
                        config,
                    )
                    doubts = ("intent_unknown",) if possible_count > 1 else ()
                    p = _make_pass(
                        ctx,
                        idx,
                        intersection=_group_of_approach(ctx, last_lane, config),
                        approach_lane=last_lane,
                        connector_lanes=chain,
                        exit_lane=exit_lane,
                        direction=direction,
                        intent_source=IntentSource.INFERRED,
                        route=route,
                        observed_length=observed_length,
                        t_first=observed.start,
                        doubts=doubts,
                        config=config,
                    )
                    passes.append(p)

    # Deterministic order: time, then direction, then connector.
    direction_order = {
        TurnType.LEFT: 0,
        TurnType.STRAIGHT: 1,
        TurnType.RIGHT: 2,
        TurnType.UTURN: 3,
    }
    passes.sort(
        key=lambda p: (
            int(p.t_first),
            direction_order.get(p.direction, 9),
            p.connector_lanes,
        )
    )
    return passes


def find_junction_passes(
    ctx: ScenarioContext,
    agent: int,
    config: JunctionPassConfig | None = None,
) -> list[JunctionPass]:
    """Return all passes of ``agent`` through intersections in this scene."""
    cfg = DEFAULT_CONFIG if config is None else config
    idx = int(agent)
    return list(
        ctx.memo(
            ("junction_passes.find", idx, cfg),
            lambda: _find_impl(ctx, idx, cfg),
        )
    )


def find_passes(
    ctx: ScenarioContext,
    agent: int,
    config: JunctionPassConfig | None = None,
) -> list[JunctionPass]:
    """Alias of :func:`find_junction_passes`."""
    return find_junction_passes(ctx, agent, config)


__all__ = [
    "ApproachControl",
    "DEFAULT_CONFIG",
    "JunctionPass",
    "JunctionPassConfig",
    "find_junction_passes",
    "find_passes",
]
