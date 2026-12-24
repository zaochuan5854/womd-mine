"""Whether people on a crosswalk may walk, inferred from vehicle signals.

WOMD records no pedestrian signals. A person who stands at the kerb and starts
when the light changes did not yield to a turning car, so the light has to be
inferred from the vehicle signals around the crosswalk. This module answers
only "may people walk now"; why one particular person waited is for
``evidence`` to decide.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from womomine import geometry
from womomine.context import ScenarioContext
from womomine.lanes import TurnType
from womomine.signals import (
    SignalSource,
    SignalState,
    _resolve_effective_states,
)

N_STEPS = 91


class WalkState(IntEnum):
    UNKNOWN = 0  # no signal here, or the recorded ones do not settle it
    HELD = 1  # vehicles that people must not walk in front of have the green
    FREE = 2  # those are held, and traffic running along the crosswalk may go


@dataclass(frozen=True)
class CrosswalkSignalConfig:
    """Thresholds for relating crosswalks, lanes and vehicle signals.

    Units: metres, degrees, steps at 10 Hz.  The defaults are deliberately
    generous about lane geometry (turning vehicles cut corners and crosswalks
    sit a little before or after a connector) but conservative about signals:
    a lane only counts as crossing or running along when its travel path
    clearly does so.
    """

    # A lane whose path overlaps a crosswalk by at least this much crosses it.
    min_crossing_overlap_m: float = 0.3
    # Directions within this many degrees of the crosswalk axis run along it.
    parallel_max_deg: float = 30.0
    # Maximum path length extended upstream/downstream around a signal lane to
    # cover the crosswalks crossed by the same movement (e.g. entry and exit).
    movement_upstream_m: float = 35.0
    movement_downstream_m: float = 55.0
    movement_max_branches: int = 12
    movement_max_depth: int = 8
    # Along-crosswalk lanes must belong to the same intersection and lie within
    # this distance of the crosswalk.  Large skewed intersections can put the
    # along lanes 20-30 m from a crosswalk; neighbouring intersections are
    # usually farther, and the intersection-group check is never used alone.
    along_max_distance_m: float = 45.0
    # Imputed colours are used only when they do not contradict another lane of
    # the same group; protected turning arrows always require recorded data.
    # The real-data check of pedestrian crossings showed that an imputed green
    # on one crossing lane while another crossing lane is red frequently holds
    # pedestrians during an all-red/pedestrian phase.


DEFAULT_CONFIG = CrosswalkSignalConfig()


@dataclass
class _Branch:
    lane_id: int
    points: np.ndarray  # (P, 2) full movement path
    line: LineString
    kind: str  # "straight" or "turn"
    groups: frozenset[int]
    direction: np.ndarray | None


@dataclass
class _CrosswalkGeom:
    polygon: Polygon
    axis: np.ndarray  # unit long axis (pedestrian direction)
    centroid: np.ndarray
    length_m: float


def _clean_points(points: Any) -> np.ndarray | None:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
        return None
    keep = np.ones(pts.shape[0], dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6
    pts = pts[keep]
    if pts.shape[0] < 2:
        return None
    return pts


def _join_points(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0:
        return b
    if len(b) == 0:
        return a
    if float(np.linalg.norm(a[-1] - b[0])) <= 1e-6:
        return np.concatenate([a, b[1:]], axis=0)
    return np.concatenate([a, b], axis=0)


def _lane_centerline(ctx: ScenarioContext, lane_id: int) -> np.ndarray | None:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return None
    return _clean_points(lane.centerline)


def _is_intersection_lane(graph: Any, lane_id: int) -> bool:
    try:
        return bool(graph.is_intersection_lane(int(lane_id)))
    except (AttributeError, KeyError, ValueError):
        return False


def _turn_type(graph: Any, lane_id: int) -> TurnType:
    try:
        return graph.turn_type(int(lane_id))
    except (AttributeError, KeyError, ValueError):
        return TurnType.STRAIGHT


def _intersection_group(graph: Any, lane_id: int) -> int | None:
    try:
        value = graph.intersection_of(int(lane_id))
    except (AttributeError, KeyError, ValueError):
        return None
    return None if value is None else int(value)


def _lane_links(ctx: ScenarioContext, lane_id: int, *, backward: bool) -> list[int]:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return []
    raw = lane.entry_lanes if backward else lane.exit_lanes
    out: list[int] = []
    for value in raw:
        nxt = int(value)
        if nxt == int(lane_id) or nxt in out:
            continue
        if nxt in ctx.scenario.map.lanes:
            out.append(nxt)
    return out


def _walk_extensions(
    ctx: ScenarioContext,
    start_lid: int,
    *,
    backward: bool,
    max_dist_m: float,
    max_branches: int,
    max_depth: int,
) -> list[tuple[np.ndarray, frozenset[int], TurnType | None]]:
    """Paths starting at ``start_lid`` extended in one direction.

    Returns ``(points, intersection_groups, first_connector_turn_type)``.
    ``points`` always include the start lane and are ordered in travel
    direction.  The connector turn type is the turn type of the first
    intersection lane encountered (including the start lane).
    """
    own = _lane_centerline(ctx, start_lid)
    if own is None:
        return []
    results: list[tuple[np.ndarray, frozenset[int], TurnType | None]] = []
    start_group = _intersection_group(ctx.lane_graph, start_lid)
    start_groups = frozenset({start_group}) if start_group is not None else frozenset()
    start_turn = (
        _turn_type(ctx.lane_graph, start_lid)
        if _is_intersection_lane(ctx.lane_graph, start_lid)
        else None
    )

    def rec(
        cur_lid: int,
        pts: np.ndarray,
        dist: float,
        visited: frozenset[int],
        groups: frozenset[int],
        turn: TurnType | None,
        links: list[int],
        depth: int,
    ) -> None:
        if len(results) >= max_branches:
            return
        progressed = False
        for nxt in links:
            if len(results) >= max_branches:
                break
            if nxt in visited:
                continue
            npts = _lane_centerline(ctx, nxt)
            if npts is None:
                continue
            progressed = True
            nlen = geometry.polyline_length(npts)
            remaining = max_dist_m - dist
            if remaining <= 1e-6:
                continue
            if nlen > remaining:
                # Trim the extension lane to the configured reach so a long
                # lane cannot pull in a distant, unrelated crosswalk.
                if backward:
                    start_s = max(0.0, nlen - remaining)
                    sample_s = np.linspace(start_s, nlen, max(2, len(npts)))
                    pts_cut = geometry.polyline_sample_positions(npts, sample_s)
                else:
                    sample_s = np.linspace(0.0, remaining, max(2, len(npts)))
                    pts_cut = geometry.polyline_sample_positions(npts, sample_s)
                npts = _clean_points(pts_cut)
                if npts is None:
                    continue
                nlen = min(nlen, remaining)
            new_pts = _join_points(npts, pts) if backward else _join_points(pts, npts)
            g = _intersection_group(ctx.lane_graph, nxt)
            # Keep the first intersection encountered: an extension can pass
            # through a neighbouring intersection without this signal lane
            # belonging to it.
            new_groups = groups if groups else (frozenset({g}) if g is not None else frozenset())
            new_turn = turn
            if new_turn is None and _is_intersection_lane(ctx.lane_graph, nxt):
                new_turn = _turn_type(ctx.lane_graph, nxt)
            if dist + nlen < max_dist_m and depth < max_depth:
                nxt_links = _lane_links(ctx, nxt, backward=backward)
                if nxt_links:
                    rec(
                        nxt,
                        new_pts,
                        dist + nlen,
                        visited | {nxt},
                        new_groups,
                        new_turn,
                        nxt_links,
                        depth + 1,
                    )
                    continue
            results.append((new_pts, new_groups, new_turn))
        if not progressed and len(results) < max_branches:
            results.append((pts, groups, turn))

    start_links = _lane_links(ctx, start_lid, backward=backward)
    rec(
        start_lid,
        own,
        0.0,
        frozenset({start_lid}),
        start_groups,
        start_turn,
        start_links,
        0,
    )
    if not results:
        results.append((own, start_groups, start_turn))
    return results


def _movement_branches(ctx: ScenarioContext, lane_id: int) -> list[_Branch]:
    cfg = DEFAULT_CONFIG
    lid = int(lane_id)
    own = _lane_centerline(ctx, lid)
    if own is None:
        return []
    forward = _walk_extensions(
        ctx,
        lid,
        backward=False,
        max_dist_m=cfg.movement_downstream_m,
        max_branches=cfg.movement_max_branches,
        max_depth=cfg.movement_max_depth,
    )
    backward_paths = _walk_extensions(
        ctx,
        lid,
        backward=True,
        max_dist_m=cfg.movement_upstream_m,
        max_branches=cfg.movement_max_branches,
        max_depth=cfg.movement_max_depth,
    )
    branches: list[_Branch] = []
    seen: set[tuple[str, tuple[tuple[float, float], ...]]] = set()
    for bpts, bgroups, bturn in backward_paths:
        for fpts, fgroups, fturn in forward:
            # Both paths contain the start lane; join by dropping the duplicate
            # copy of the start lane from the forward extension.
            prefix = bpts
            suffix = fpts[len(own) :] if len(fpts) > len(own) else np.zeros((0, 2))
            points = _join_points(prefix, suffix)
            points = _clean_points(points)
            if points is None:
                continue
            turn = bturn if bturn is not None else fturn
            if turn is None:
                turn = _turn_type(ctx.lane_graph, lid)
            kind = "straight" if turn == TurnType.STRAIGHT else "turn"
            groups = bgroups | fgroups
            if _is_intersection_lane(ctx.lane_graph, lid) and not groups:
                g = _intersection_group(ctx.lane_graph, lid)
                if g is not None:
                    groups = frozenset({g})
            key_pts = tuple((round(float(x), 2), round(float(y), 2)) for x, y in points)
            key = (kind, key_pts)
            if key in seen:
                continue
            seen.add(key)
            delta = points[-1] - points[0]
            direction = geometry.unit(delta)
            branches.append(
                _Branch(
                    lane_id=lid,
                    points=points,
                    line=LineString(points),
                    kind=kind,
                    groups=groups,
                    direction=direction,
                )
            )
    return branches


def _crosswalk_geom(ctx: ScenarioContext, crosswalk_id: int) -> _CrosswalkGeom | None:
    raw = ctx.scenario.map.crosswalks.get(int(crosswalk_id))
    if raw is None:
        return None
    coords = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
    if coords.shape[0] < 3 or not np.all(np.isfinite(coords)):
        return None
    poly = shapely.make_valid(Polygon(coords))
    if not isinstance(poly, Polygon) or poly.is_empty or poly.area <= 1e-6:
        poly = geometry.largest_polygon(poly)
        if poly is None:
            return None
    rect = poly.minimum_rotated_rectangle
    rpts = np.asarray(rect.exterior.coords, dtype=np.float64)[:-1]
    if rpts.shape[0] >= 3:
        edges = np.roll(rpts, -1, axis=0) - rpts
        lengths = np.linalg.norm(edges, axis=1)
        axis = geometry.unit(edges[int(np.argmax(lengths))])
        length_m = float(np.max(lengths))
    else:
        axis = None
        length_m = float(poly.length)
    if axis is None:
        pts = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
        centered = pts - pts.mean(axis=0)
        if len(centered) >= 2:
            _, vecs = np.linalg.eigh(centered.T @ centered)
            axis = geometry.unit(vecs[:, -1])
    if axis is None:
        return None
    cxy = poly.centroid
    return _CrosswalkGeom(
        polygon=poly,
        axis=axis,
        centroid=np.asarray([cxy.x, cxy.y], dtype=np.float64),
        length_m=length_m,
    )


class _SceneData:
    """Per-context caches for signal series and lane movement branches."""

    def __init__(self, ctx: ScenarioContext) -> None:
        self.ctx = ctx
        self.view = ctx.signal_view
        self._view_ref = self.view
        self._raw: dict[int, tuple[np.ndarray, list[SignalSource | None]]] = {}
        self._effective: dict[tuple[int, bool], dict[str, np.ndarray]] = {}
        self._branches: dict[int, list[_Branch]] = {}
        self._geom: dict[int, _CrosswalkGeom | None] = {}

    def fresh(self, ctx: ScenarioContext) -> bool:
        return self.ctx is ctx and self.view is ctx.signal_view

    def crosswalk(self, crosswalk_id: int) -> _CrosswalkGeom | None:
        cid = int(crosswalk_id)
        if cid not in self._geom:
            self._geom[cid] = _crosswalk_geom(self.ctx, cid)
        return self._geom[cid]

    def raw_series(self, lane_id: int) -> tuple[np.ndarray, list[SignalSource | None]]:
        lid = int(lane_id)
        cached = self._raw.get(lid)
        if cached is None:
            states = np.empty((N_STEPS,), dtype=np.int8)
            sources: list[SignalSource | None] = []
            for t in range(N_STEPS):
                state, source = self.view.get(lid, t)
                if source is None:
                    states[t] = 0
                    sources.append(None)
                else:
                    states[t] = int(state)
                    sources.append(source)
            cached = (states, sources)
            self._raw[lid] = cached
        return cached

    def signal_series(self, lane_id: int, *, allow_imputed: bool) -> dict[str, np.ndarray]:
        lid = int(lane_id)
        key = (lid, bool(allow_imputed))
        cached = self._effective.get(key)
        if cached is not None:
            return cached
        raw_states, raw_sources = self.raw_series(lid)
        states = raw_states.copy()
        sources = list(raw_sources)
        if not allow_imputed:
            for t, src in enumerate(sources):
                if src is SignalSource.IMPUTED:
                    states[t] = 0
                    sources[t] = None
        # Yellow states are resolved by signals.py into the state they belong
        # to (previous known state, or next one when yellow starts the series).
        effective = _resolve_effective_states(states.tolist(), sources)
        green = np.zeros(N_STEPS, dtype=bool)
        green_recorded = np.zeros(N_STEPS, dtype=bool)
        green_imputed = np.zeros(N_STEPS, dtype=bool)
        red = np.zeros(N_STEPS, dtype=bool)
        protected_arrow = np.zeros(N_STEPS, dtype=bool)
        known = np.zeros(N_STEPS, dtype=bool)
        for t, (value, source, yellow_unresolved) in enumerate(effective):
            if yellow_unresolved or value <= 0 or source is None:
                continue
            known[t] = True
            enum_value = int(value)
            if enum_value in (int(SignalState.GO), int(SignalState.ARROW_GO)):
                green[t] = True
                if source is SignalSource.RECORDED:
                    green_recorded[t] = True
                else:
                    green_imputed[t] = True
                if enum_value == int(SignalState.ARROW_GO) and source is SignalSource.RECORDED:
                    protected_arrow[t] = True
            elif enum_value in (
                int(SignalState.STOP),
                int(SignalState.ARROW_STOP),
            ):
                red[t] = True
        result = {
            "green": green,
            "green_recorded": green_recorded,
            "green_imputed": green_imputed,
            "red": red,
            "protected_arrow": protected_arrow,
            "known": known,
        }
        self._effective[key] = result
        return result

    def has_any_state(self, lane_id: int, *, allow_imputed: bool) -> bool:
        return bool(np.any(self.signal_series(lane_id, allow_imputed=allow_imputed)["known"]))

    def signal_lanes(self, *, allow_imputed: bool) -> list[int]:
        candidates: set[int] = set(int(x) for x in self.view.recorded_lanes)
        if allow_imputed:
            candidates.update(int(x) for x in self.view.imputed_lanes)
        lanes = self.ctx.scenario.map.lanes
        out = [
            lid
            for lid in sorted(candidates)
            if lid in lanes and self.has_any_state(lid, allow_imputed=allow_imputed)
        ]
        return out

    def branch_list(self, lane_id: int) -> list[_Branch]:
        lid = int(lane_id)
        cached = self._branches.get(lid)
        if cached is None:
            cached = _movement_branches(self.ctx, lid)
            self._branches[lid] = cached
        return cached


def _scene_data(ctx: ScenarioContext) -> _SceneData:
    attr = "_crosswalk_signal_cache"
    data = getattr(ctx, attr, None)
    if isinstance(data, _SceneData) and data.fresh(ctx):
        return data
    data = _SceneData(ctx)
    with contextlib.suppress(AttributeError):
        setattr(ctx, attr, data)
    return data


def _overlap_length(geom: _CrosswalkGeom, branch: _Branch) -> float:
    if not geom.polygon.intersects(branch.line):
        return 0.0
    try:
        return float(geom.polygon.intersection(branch.line).length)
    except shapely.errors.GEOSException:  # pragma: no cover - defensive
        return 0.0


def _adjacent_groups(ctx: ScenarioContext, lane_id: int, depth: int = 2) -> set[int]:
    graph = ctx.lane_graph
    found: set[int] = set()
    frontier = [(int(lane_id), 0)]
    seen: set[int] = set()
    while frontier:
        lid, d = frontier.pop()
        if lid in seen:
            continue
        seen.add(lid)
        g = _intersection_group(graph, lid)
        if g is not None:
            found.add(g)
        if d >= depth:
            continue
        lane = ctx.scenario.map.lanes.get(lid)
        if lane is None:
            continue
        for nxt in (*lane.entry_lanes, *lane.exit_lanes):
            nid = int(nxt)
            if nid in ctx.scenario.map.lanes and nid not in seen:
                frontier.append((nid, d + 1))
    return found


def _map_crosswalk_groups(ctx: ScenarioContext, geom: _CrosswalkGeom) -> frozenset[int]:
    cfg = DEFAULT_CONFIG
    groups: set[int] = set()
    bounds = geom.polygon.bounds
    for lid, lane in ctx.scenario.map.lanes.items():
        pts = _clean_points(lane.centerline)
        if pts is None:
            continue
        minx = float(np.min(pts[:, 0]))
        maxx = float(np.max(pts[:, 0]))
        miny = float(np.min(pts[:, 1]))
        maxy = float(np.max(pts[:, 1]))
        if maxx < bounds[0] or minx > bounds[2] or maxy < bounds[1] or miny > bounds[3]:
            continue
        line = LineString(pts)
        if not geom.polygon.intersects(line):
            continue
        try:
            overlap = float(geom.polygon.intersection(line).length)
        except shapely.errors.GEOSException:  # pragma: no cover - defensive
            continue
        if overlap >= cfg.min_crossing_overlap_m:
            groups.update(_adjacent_groups(ctx, int(lid)))
    return frozenset(groups)


def _relevant_lanes(
    ctx: ScenarioContext,
    data: _SceneData,
    geom: _CrosswalkGeom,
    *,
    allow_imputed: bool,
) -> tuple[set[int], set[int], set[int]]:
    """Return (straight crossing, turning crossing, along) signal lane ids."""
    cfg = DEFAULT_CONFIG
    crossing_straight: set[int] = set()
    crossing_turn: set[int] = set()
    crossing_branches: list[_Branch] = []
    all_branches: list[_Branch] = []
    for lid in data.signal_lanes(allow_imputed=allow_imputed):
        for branch in data.branch_list(lid):
            all_branches.append(branch)
            overlap = _overlap_length(geom, branch)
            if overlap >= cfg.min_crossing_overlap_m:
                crossing_branches.append(branch)
                if branch.kind == "straight":
                    crossing_straight.add(lid)
                else:
                    crossing_turn.add(lid)
    crosswalk_groups: set[int] = set()
    for branch in crossing_branches:
        crosswalk_groups.update(branch.groups)
    if not crosswalk_groups:
        crosswalk_groups.update(_map_crosswalk_groups(ctx, geom))
    cos_limit = float(np.cos(np.deg2rad(cfg.parallel_max_deg)))
    along: set[int] = set()
    if crosswalk_groups:
        for branch in all_branches:
            if branch.kind != "straight" or branch.direction is None:
                continue
            if _overlap_length(geom, branch) >= cfg.min_crossing_overlap_m:
                continue
            if not branch.groups & crosswalk_groups:
                continue
            if abs(float(np.dot(branch.direction, geom.axis))) < cos_limit:
                continue
            if branch.line.distance(geom.polygon) > cfg.along_max_distance_m:
                continue
            along.add(branch.lane_id)
    return crossing_straight, crossing_turn, along


def _walk_series_with_options(
    ctx: ScenarioContext,
    crosswalk_id: int,
    *,
    allow_imputed: bool,
) -> np.ndarray:
    out = np.full((N_STEPS,), int(WalkState.UNKNOWN), dtype=np.int8)
    geom = _crosswalk_geom(ctx, crosswalk_id)
    if geom is None:
        return out
    data = _scene_data(ctx)
    cross_straight, cross_turn, along = _relevant_lanes(
        ctx, data, geom, allow_imputed=allow_imputed
    )
    if not (cross_straight or cross_turn or along):
        return out

    straight_series = [
        data.signal_series(lid, allow_imputed=allow_imputed) for lid in cross_straight
    ]
    turn_series = [data.signal_series(lid, allow_imputed=allow_imputed) for lid in cross_turn]
    along_series = [data.signal_series(lid, allow_imputed=allow_imputed) for lid in along]

    for t in range(N_STEPS):
        # A recorded green always holds.  An imputed green on crossing traffic
        # holds only when no lane of that movement shows red: one noisy imputed
        # green among red lanes was a frequent false hold in the real-data
        # check.  Protected arrows need a recorded arrow green (an imputed
        # green cannot tell an arrow from a round green).
        straight_recorded_green = any(s["green_recorded"][t] for s in straight_series)
        straight_imputed_green = any(s["green_imputed"][t] for s in straight_series)
        straight_any_red = any(s["red"][t] for s in straight_series)
        straight_green = straight_recorded_green or (
            straight_imputed_green and not straight_any_red
        )
        ignored_straight_imputed = (
            straight_imputed_green and straight_any_red and not straight_recorded_green
        )
        turn_arrow = any(s["protected_arrow"][t] for s in turn_series)
        if straight_green or turn_arrow:
            out[t] = int(WalkState.HELD)
            continue

        along_recorded_green = any(s["green_recorded"][t] for s in along_series)
        along_imputed_green = any(s["green_imputed"][t] for s in along_series)
        along_green = along_recorded_green or (along_imputed_green and not ignored_straight_imputed)
        if along_green:
            out[t] = int(WalkState.FREE)
            continue

        # Both groups known red: another phase or all-red, which the contract
        # treats as HELD.  If only one group is known red (or the other has
        # unknown/flashing/missing signals), nothing can be concluded.
        cross_red = bool(straight_series) and all(s["red"][t] for s in straight_series)
        along_red = bool(along_series) and all(s["red"][t] for s in along_series)
        if cross_red and along_red:
            out[t] = int(WalkState.HELD)
        else:
            out[t] = int(WalkState.UNKNOWN)
    return out


def walk_series(ctx: ScenarioContext, crosswalk_id: int) -> np.ndarray:
    """(91,) ``WalkState`` of one crosswalk.

    HELD while traffic going straight across it, or turning across it on a
    protected arrow, has the green. Also HELD while both that traffic and the
    traffic running along the crosswalk have red (another phase or all-red).
    A turn that crosses it on a round green says nothing.
    """
    return _walk_series_with_options(ctx, crosswalk_id, allow_imputed=True)
