"""Places where lanes join outside intersections, and vehicles using them (B2).

Doubt names returned in ``Merge.doubts`` (see :class:`MergeConfig` for widths):

- ``entered_downstream_early``: a lane-end merge crossed into the continuing
  lane while the ending lane still had between 10 m and 16 m left.  Beyond
  16 m the move is treated as a voluntary lane change and is not returned.
- ``approach_lane_not_matched``: the approach lane was recovered geometrically
  because the lane matcher never named it (usually a very short connector).
- ``merge_entry_gap``: more than 0.5 s of off-lane/observation gap lies between
  the last approach observation and the first downstream observation.
- ``ended_far_before_merge``: observation ended while still on the approach
  lane between 50 m and 80 m before the merge site (beyond 80 m the action is
  too far upstream to call it a merge in progress and is not returned).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np

from womomine.context import ScenarioContext
from womomine.lanes import LaneGraph, TurnType
from womomine.types import AgentType, LaneType


class MergeKind(StrEnum):
    CONNECTED = "connected"  # several lanes share one successor
    LANE_END = "lane_end"  # a lane ends beside the lane it must join


@dataclass(frozen=True)
class MergeSite:
    """A genuine merge on the map. Map artefacts and junctions are excluded."""

    kind: MergeKind
    xy: np.ndarray
    downstream_lane: int
    approach_lanes: tuple[int, ...]


class MergeStage(StrEnum):
    COMPLETED = "completed"
    IN_PROGRESS = "in_progress"  # observation ended before the lanes had joined


@dataclass(frozen=True)
class Merge:
    """One agent passing (or approaching) one merge site."""

    agent: int
    site: MergeSite
    stage: MergeStage
    approach_lane: int  # which of ``site.approach_lanes`` it came from
    t_first: int  # first step observed on that approach
    t_merge: int | None  # body centre reaches the downstream lane
    entered_by_lane_change: bool  # moved into approach_lane shortly before the merge
    route: np.ndarray  # observed path, extended along the downstream lane
    # Names of checks that fell slightly short; empty for a clear case.
    doubts: tuple[str, ...]


@dataclass(frozen=True)
class MergeConfig:
    """Thresholds for map-topology filtering and approach recognition.

    Lengths are metres and angles radians.  The map-quality values follow the
    initial B2 detector's training-set checks (docs/detectors/b2.md): short
    connectors and dead-end stubs are map artefacts, and merges close to a
    junction or fed by turn connectors are junction movements.
    """

    # Connected candidates (shared successor).
    min_downstream_lane_len_m: float = 10.0  # short open-ended fragment
    min_intersection_lane_distance_m: float = 6.0  # junction artefacts sit 3..5 m away
    upstream_turn_lookback_m: float = 45.0  # junction connectors feed the approach
    split_return_max_span_m: float = 30.0  # same lane briefly split and rejoined
    upstream_turn_max_hops: int = 6  # look-back cap for turn and split searches

    # Lane-end candidates (ending lane beside a continuing lane).
    drop_min_lane_len_m: float = 15.0  # shorter stubs are map artefacts
    drop_max_lateral_m: float = 5.0
    drop_min_lateral_m: float = 0.15
    drop_min_behind_m: float = 3.0
    drop_min_remaining_m: float = 8.0
    drop_max_heading_diff_rad: float = math.radians(25.0)

    # Approach/lane recognition.
    approach_geom_tolerance_m: float = 1.6
    off_lane_bridge_steps: int = 5  # 0.5 s: HMM inserts 1..2 off-lane steps at joins
    connection_max_hops: int = 5
    route_sample_step_m: float = 2.0
    # A move into the approach lane within 25 m or 2.5 s before the merge is
    # "shortly before" (same guard as the initial B2 detector).
    lane_change_guard_m: float = 25.0
    lane_change_guard_s: float = 2.5
    lane_change_lookback_steps: int = 5
    # Lane-end merge versus voluntary lane change.  A vehicle crossing into the
    # continuing lane with <=10 m of ending lane left is a merge; 10..16 m
    # (one vehicle length band) is doubtful; beyond 16 m is a lane change.
    lane_end_early_change_m: float = 10.0
    lane_end_early_change_doubt_m: float = 6.0
    # Observation gap tolerated between approach and downstream before the
    # merge entry itself becomes too uncertain to return.
    merge_entry_max_gap_steps: int = 30
    # In-progress merges must be close to the site. 50 m is the initial B2
    # detector's near-merge range; 30 m beyond that is a narrow doubt band.
    in_progress_near_m: float = 50.0
    in_progress_far_doubt_m: float = 30.0


CONFIG = MergeConfig()


# ---------------------------------------------------------------------------
# Small geometry helpers


def _wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def _polyline_points(points: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape(-1, 2)


def _lane_length(graph: LaneGraph, lane_id: int) -> float:
    geom = graph._get_geom(int(lane_id))
    return float(geom.total_len)


def _lane_polyline(graph: LaneGraph, lane_id: int) -> np.ndarray:
    return _polyline_points(graph._get_geom(int(lane_id)).points)


def _end_heading(points: np.ndarray) -> float | None:
    if len(points) < 2:
        return None
    seg = np.diff(points, axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    good = np.flatnonzero(lengths > 1e-9)
    if good.size == 0:
        return None
    k = int(good[-1])
    return float(math.atan2(seg[k, 1], seg[k, 0]))


def _point_polyline_distance(point: np.ndarray, points: np.ndarray) -> float:
    if len(points) == 0:
        return math.inf
    if len(points) == 1:
        return float(np.linalg.norm(point - points[0]))
    a = points[:-1]
    b = points[1:]
    seg = b - a
    l2 = np.sum(seg * seg, axis=1)
    t = np.sum((point[None, :] - a) * seg, axis=1) / np.maximum(l2, 1e-18)
    t = np.clip(t, 0.0, 1.0)
    closest = a + t[:, None] * seg
    return float(np.min(np.linalg.norm(closest - point[None, :], axis=1)))


def _append_polyline(pts: list[np.ndarray], new_pts: np.ndarray) -> None:
    for p in np.asarray(new_pts, dtype=np.float64).reshape(-1, 2):
        if not np.isfinite(p).all():
            continue
        if not pts or float(np.linalg.norm(p - pts[-1])) > 1e-6:
            pts.append(p)


def _lane_arc_points(graph: LaneGraph, lane_id: int, s0: float, s1: float) -> np.ndarray:
    total = _lane_length(graph, lane_id)
    a = max(0.0, min(float(s0), total))
    b = max(0.0, min(float(s1), total))
    if b < a:
        a, b = b, a
    if b - a <= 1e-6:
        xy, _ = graph.point_at(int(lane_id), a)
        return np.asarray([xy], dtype=np.float64)
    n = max(2, int(math.ceil((b - a) / CONFIG.route_sample_step_m)) + 1)
    ss = np.linspace(a, b, n)
    return np.asarray([graph.point_at(int(lane_id), float(s))[0] for s in ss], dtype=np.float64)


# ---------------------------------------------------------------------------
# Map-topology filtering


def _upstream_has_turn(graph: LaneGraph, scenario: ScenarioContext, start_lane: int) -> bool:
    lanes_map = scenario.scenario.map.lanes
    frontier: list[tuple[int, float]] = [(int(start_lane), 0.0)]
    visited: set[int] = set()
    while frontier:
        cur, dist_end = frontier.pop()
        if cur in visited or dist_end > CONFIG.upstream_turn_lookback_m + 1e-9:
            continue
        visited.add(cur)
        lane = lanes_map.get(cur)
        if lane is None:
            continue
        if graph.turn_type(cur) is not TurnType.STRAIGHT:
            return True
        nd = dist_end + _lane_length(graph, cur)
        if nd > CONFIG.upstream_turn_lookback_m + 1e-9:
            continue
        for ent in lane.entry_lanes:
            e = int(ent)
            if e in lanes_map and e not in visited:
                frontier.append((e, nd))
    return False


def _intersection_geoms(graph: LaneGraph, scenario: ScenarioContext) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for lid, lane in scenario.scenario.map.lanes.items():
        lid_i = int(lid)
        if graph.is_intersection_lane(lid_i):
            pts = _polyline_points(lane.centerline)
            if len(pts) > 0:
                out.append(pts)
    return out


def _nearest_intersection_distance(
    graph: LaneGraph,
    scenario: ScenarioContext,
    xy: np.ndarray,
    geoms: list[np.ndarray],
) -> float:
    if not geoms:
        return math.inf
    point = np.asarray(xy, dtype=np.float64).reshape(2)
    return min(_point_polyline_distance(point, pts) for pts in geoms)


def _is_short_split_return(graph: LaneGraph, downstream: int, approaches: tuple[int, ...]) -> bool:
    """True when approaches are short branches of one lane that rejoins at downstream."""
    if len(approaches) < 2:
        return False
    # anc[approach][lane] = maximum distance from the end of ``lane`` to the
    # merge point along lanes between ``lane`` and ``approach`` (exclusive of lane).
    anc: dict[int, dict[int, float]] = {}
    for a in approaches:
        # dists[lane] = distance from the end of ``lane`` to the merge point
        # along the approach (excluding lane itself).
        dists: dict[int, float] = {}
        frontier: list[tuple[int, int, float]] = [(a, 0, _lane_length(graph, a))]
        visited = {a}
        while frontier:
            cur, depth, cum = frontier.pop()
            if depth >= CONFIG.upstream_turn_max_hops:
                continue
            for pred in graph._pred.get(cur, ()):
                p = int(pred)
                if p == downstream or p in visited:
                    continue
                visited.add(p)
                if p not in dists or cum < dists[p]:
                    dists[p] = cum
                next_cum = cum + _lane_length(graph, p)
                if next_cum <= CONFIG.split_return_max_span_m + 1e-9:
                    frontier.append((p, depth + 1, next_cum))
        anc[a] = dists
    common = set(anc[approaches[0]])
    for a in approaches[1:]:
        common &= set(anc[a])
    common.discard(downstream)
    for lane in approaches:
        common.discard(lane)
    for lane in common:
        if all(anc[a][lane] <= CONFIG.split_return_max_span_m + 1e-9 for a in approaches):
            return True
    return False


def _connected_sites(
    graph: LaneGraph, scenario: ScenarioContext, geoms: list[np.ndarray]
) -> list[MergeSite]:
    lanes_map = scenario.scenario.map.lanes
    out: list[MergeSite] = []
    for mp in graph.merge_points():
        lid = int(mp.lane_id)
        preds = tuple(sorted(int(v) for v in mp.approach_lane_ids))
        if len(preds) < 2 or lid not in lanes_map or any(p not in lanes_map for p in preds):
            continue
        lane_ids = (lid, *preds)
        if any(int(lanes_map[x].type) == int(LaneType.BIKE_LANE) for x in lane_ids):
            continue
        if graph.is_intersection_lane(lid) or any(graph.is_intersection_lane(p) for p in preds):
            continue
        lid_len = _lane_length(graph, lid)
        if not lanes_map[lid].exit_lanes and lid_len < CONFIG.min_downstream_lane_len_m:
            continue
        is_freeway = any(int(lanes_map[x].type) == int(LaneType.FREEWAY) for x in lane_ids)
        if not is_freeway:
            ok = True
            for p in preds:
                if graph.turn_type(p) is not TurnType.STRAIGHT:
                    ok = False
                    break
                if _upstream_has_turn(graph, scenario, p):
                    ok = False
                    break
            if not ok:
                continue
        xy = np.asarray(mp.xy, dtype=np.float64).reshape(2)
        if not np.isfinite(xy).all():
            continue
        if (
            _nearest_intersection_distance(graph, scenario, xy, geoms)
            < CONFIG.min_intersection_lane_distance_m
        ):
            continue
        if _is_short_split_return(graph, lid, preds):
            continue
        out.append(
            MergeSite(
                kind=MergeKind.CONNECTED,
                xy=xy.copy(),
                downstream_lane=lid,
                approach_lanes=preds,
            )
        )
    return out


def _lane_end_sites(
    graph: LaneGraph, scenario: ScenarioContext, geoms: list[np.ndarray]
) -> list[MergeSite]:
    lanes_map = scenario.scenario.map.lanes
    vehicle_types = (int(LaneType.SURFACE_STREET), int(LaneType.FREEWAY))
    tree = getattr(graph, "_sample_tree", None)
    sample_lane = getattr(graph, "_sample_lane", None)

    ending: list[int] = []
    for lid, lane in lanes_map.items():
        lid_i = int(lid)
        if int(lane.type) not in vehicle_types:
            continue
        if lane.exit_lanes:
            continue
        if graph.is_intersection_lane(lid_i):
            continue
        if _lane_length(graph, lid_i) < CONFIG.drop_min_lane_len_m:
            continue
        ending.append(lid_i)

    out: list[MergeSite] = []
    for a in sorted(ending):
        lane_a = lanes_map[a]
        pts_a = _polyline_points(lane_a.centerline)
        if len(pts_a) < 2:
            continue
        pa = pts_a[-1]
        if not np.isfinite(pa).all():
            continue
        h_a = _end_heading(pts_a)
        if h_a is None:
            continue
        if tree is not None and sample_lane is not None:
            hits = tree.query_ball_point(pa, r=CONFIG.drop_max_lateral_m + 1.0)
            cand_b = {int(sample_lane[i]) for i in hits}
        else:
            cand_b = {int(k) for k in lanes_map}
        cand_b.discard(a)
        best: tuple[float, int, float] | None = None
        for b in sorted(cand_b):
            lane_b = lanes_map.get(b)
            if lane_b is None or int(lane_b.type) not in vehicle_types:
                continue
            if graph.is_intersection_lane(b):
                continue
            blen = _lane_length(graph, b)
            if blen < CONFIG.drop_min_behind_m + CONFIG.drop_min_remaining_m:
                continue
            sb, d = graph.project(b, pa)
            if not (math.isfinite(sb) and math.isfinite(d)):
                continue
            dist_lat = abs(float(d))
            if dist_lat < CONFIG.drop_min_lateral_m or dist_lat > CONFIG.drop_max_lateral_m:
                continue
            if sb < CONFIG.drop_min_behind_m or blen - sb < CONFIG.drop_min_remaining_m:
                continue
            pb, h_b = graph.point_at(b, float(sb))
            if not np.isfinite(pb).all() or not math.isfinite(h_b):
                continue
            if abs(_wrap_angle(h_a - float(h_b))) > CONFIG.drop_max_heading_diff_rad:
                continue
            if best is None or dist_lat < best[0]:
                best = (float(dist_lat), b, float(sb))
        if best is None:
            continue
        _lat, b, sb = best
        pb, _hb = graph.point_at(b, max(0.0, float(sb)))
        xy = 0.5 * (pa + pb)
        if (
            _nearest_intersection_distance(graph, scenario, xy, geoms)
            < CONFIG.min_intersection_lane_distance_m
        ):
            continue
        out.append(
            MergeSite(
                kind=MergeKind.LANE_END,
                xy=np.asarray(xy, dtype=np.float64),
                downstream_lane=b,
                approach_lanes=(a,),
            )
        )
    return out


def _compute_sites(ctx: ScenarioContext) -> list[MergeSite]:
    graph: LaneGraph = ctx.lane_graph
    if not ctx.scenario.map.lanes:
        return []
    geoms = _intersection_geoms(graph, ctx)
    cands = _connected_sites(graph, ctx, geoms) + _lane_end_sites(graph, ctx, geoms)
    seen: set[tuple[object, ...]] = set()
    unique: list[MergeSite] = []
    for site in cands:
        key = (
            site.kind,
            site.downstream_lane,
            site.approach_lanes,
            round(float(site.xy[0]), 2),
            round(float(site.xy[1]), 2),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(site)
    unique.sort(
        key=lambda s: (
            round(float(s.xy[0]), 2),
            round(float(s.xy[1]), 2),
            s.kind.value,
            s.downstream_lane,
            s.approach_lanes,
        )
    )
    return unique


def find_merge_sites(ctx: ScenarioContext) -> list[MergeSite]:
    """All merge sites of the scene."""
    graph: LaneGraph = ctx.lane_graph
    key = id(graph)
    cached = getattr(ctx, "_womomine_merge_sites_cache", None)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == key:
        return list(cached[1])
    sites = _compute_sites(ctx)
    with contextlib.suppress(Exception):
        ctx._womomine_merge_sites_cache = (key, sites)  # type: ignore[attr-defined]
    return list(sites)


# ---------------------------------------------------------------------------
# Vehicle motion through a site


def _site_merge_s(graph: LaneGraph, site: MergeSite) -> float:
    if site.kind is MergeKind.CONNECTED or len(site.approach_lanes) != 1:
        return 0.0
    s_down, _d = graph.project(site.downstream_lane, site.xy)
    if not math.isfinite(s_down):
        return 0.0
    return max(0.0, float(s_down))


def _approach_geometric_steps(
    graph: LaneGraph,
    approach: int,
    valid: np.ndarray,
    xy: np.ndarray,
    headings: np.ndarray,
    before_t: int | None = None,
) -> list[int]:
    pts = _lane_polyline(graph, approach)
    steps: list[int] = []
    for t in np.flatnonzero(valid):
        ti = int(t)
        if before_t is not None and ti >= before_t:
            continue
        p = xy[ti]
        if not np.isfinite(p).all():
            continue
        dist = _point_polyline_distance(np.asarray(p, dtype=np.float64), pts)
        if dist > CONFIG.approach_geom_tolerance_m + 1e-9:
            continue
        # A crossing trajectory briefly near the lane is not on the lane.
        h_obs = float(headings[ti])
        if not np.isfinite(h_obs):
            continue
        s_val, _d = graph.project(approach, p)
        _xy_lane, h_lane = graph.point_at(approach, float(s_val))
        if not math.isfinite(h_lane):
            continue
        if abs(_wrap_angle(h_obs - float(h_lane))) <= math.radians(45.0):
            steps.append(ti)
    return steps


def _reachable_from_lane(
    graph: LaneGraph, observed_lane: int, target_approach: int, downstream: int
) -> bool:
    if observed_lane == target_approach:
        return True
    frontier: list[tuple[int, int]] = [(int(observed_lane), 0)]
    visited: set[int] = {int(observed_lane)}
    while frontier:
        cur, depth = frontier.pop()
        if depth >= CONFIG.connection_max_hops:
            continue
        for nxt in graph._succ.get(cur, ()):
            n = int(nxt)
            if n == downstream or n in visited:
                continue
            if n == target_approach:
                return True
            visited.add(n)
            frontier.append((n, depth + 1))
    return False


@dataclass
class _ApproachUse:
    lane: int
    steps: list[int]
    t_first: int
    t_last: int
    source: Literal["lane", "geometry"]


def _find_approach_use(
    graph: LaneGraph,
    site: MergeSite,
    track: object,
    valid: np.ndarray,
    interp_xy: np.ndarray,
    headings: np.ndarray,
) -> _ApproachUse | None:
    lane_arr = np.asarray(track.lane_id, dtype=np.int64)
    active = valid & (lane_arr >= 0)
    down = int(site.downstream_lane)
    down_steps = [int(t) for t in np.flatnonzero(active & (lane_arr == down))]
    first_down = down_steps[0] if down_steps else None
    uses: list[_ApproachUse] = []
    for a in site.approach_lanes:
        a = int(a)
        hard = [int(t) for t in np.flatnonzero(active & (lane_arr == a))]
        if hard:
            uses.append(_ApproachUse(a, hard, min(hard), max(hard), "lane"))
    source: Literal["lane", "geometry"] = "lane"
    if not uses:
        source = "geometry"
        for a in site.approach_lanes:
            a = int(a)
            geo = _approach_geometric_steps(
                graph, a, valid, interp_xy, headings, before_t=first_down
            )
            if geo:
                uses.append(_ApproachUse(a, geo, min(geo), max(geo), "geometry"))
    if not uses:
        # Without a direct observation of an approach lane the vehicle cannot
        # be distinguished from traffic merely continuing on the downstream
        # lane or crossing the junction.
        return None
    # The last approach lane traversed wins: a lane change right before the
    # merge changes the approach lane and the newer lane is the true one.
    # On a tie prefer the longer run (same source).
    uses.sort(key=lambda u: (u.t_last, -u.t_first, u.lane))
    best = uses[-1]
    best.source = source
    return best


def _final_run_start(valid: np.ndarray, lane_arr: np.ndarray, lane_id: int, t_last: int) -> int:
    """Start of the final continuous run on ``lane_id`` ending at ``t_last``."""
    start = int(t_last)
    t = start - 1
    skipped = 0
    while t >= 0:
        if not bool(valid[t]):
            break
        lid = int(lane_arr[t])
        if lid == lane_id:
            start = t
            skipped = 0
        elif lid < 0 and skipped < CONFIG.lane_change_lookback_steps:
            skipped += 1
        else:
            break
        t -= 1
    return start


def _lanes_parallel_adjacent(graph: LaneGraph, a: int, b: int) -> bool:
    if a in graph._adj_set.get(b, ()) or b in graph._adj_set.get(a, ()):
        return True
    da = graph._own_flow_direction(a)
    db = graph._own_flow_direction(b)
    if da is None or db is None:
        return False
    return abs(_wrap_angle(float(da) - float(db))) <= math.radians(45.0)


def _entered_by_lane_change(
    graph: LaneGraph,
    site: MergeSite,
    track: object,
    valid: np.ndarray,
    interp_xy: np.ndarray,
    speeds: np.ndarray,
    use: _ApproachUse,
) -> bool:
    if use.source != "lane":
        return False
    lane_arr = np.asarray(track.lane_id, dtype=np.int64)
    down = int(site.downstream_lane)
    run_start = _final_run_start(valid, lane_arr, use.lane, use.t_last)
    if run_start <= 0:
        return False
    k = run_start - 1
    skipped = 0
    prev_lane: int | None = None
    t_prev: int | None = None
    while k >= 0 and skipped <= CONFIG.lane_change_lookback_steps:
        if bool(valid[k]):
            lid = int(lane_arr[k])
            if lid >= 0:
                prev_lane = lid
                t_prev = k
                break
            skipped += 1
        else:
            break
        k -= 1
    if prev_lane is None or t_prev is None or prev_lane == use.lane:
        return False
    # A junction connector or turn into the approach is not a lane change.
    if graph.is_intersection_lane(prev_lane):
        return False
    # Continuing from a predecessor lane is the normal lane path, not a change.
    if _reachable_from_lane(graph, prev_lane, use.lane, down):
        return False
    # A lane change comes from a parallel neighbouring lane, not from a
    # crossing road.  Use lane geometry when neighbour links are absent.
    if not _lanes_parallel_adjacent(graph, prev_lane, use.lane):
        return False
    p = np.asarray(interp_xy[run_start], dtype=np.float64)
    if np.isfinite(p).all() and (
        _point_polyline_distance(p, _lane_polyline(graph, prev_lane)) > 5.0
        or _point_polyline_distance(p, _lane_polyline(graph, use.lane)) > 5.0
    ):
        return False
    s_arr = np.asarray(track.s, dtype=np.float64)
    s_val = float(s_arr[run_start]) if np.isfinite(s_arr[run_start]) else math.nan
    remaining = _lane_length(graph, use.lane) - s_val if math.isfinite(s_val) else math.inf
    if remaining <= CONFIG.lane_change_guard_m + 1e-9:
        return True
    speed = float(speeds[run_start]) if np.isfinite(speeds[run_start]) else 0.0
    return speed > 0.5 and remaining / speed <= CONFIG.lane_change_guard_s + 1e-9


def _find_downstream_entry(
    graph: LaneGraph,
    site: MergeSite,
    track: object,
    valid: np.ndarray,
    interp_xy: np.ndarray,
    use: _ApproachUse,
) -> tuple[int | None, str | None]:
    """First step on the downstream lane after the approach, and any doubt."""
    lane_arr = np.asarray(track.lane_id, dtype=np.int64)
    down = int(site.downstream_lane)
    down_pts = _lane_polyline(graph, down)
    gap = 0
    for t in range(use.t_last + 1, len(valid)):
        if not bool(valid[t]):
            gap += 1
            if gap > CONFIG.merge_entry_max_gap_steps:
                return None, None
            continue
        lid = int(lane_arr[t])
        if lid == down:
            doubt = "merge_entry_gap" if gap > CONFIG.off_lane_bridge_steps else None
            return int(t), doubt
        if lid >= 0:
            # Another lane before the downstream lane means it left the approach.
            return None, None
        # Off-lane step: geometrically confirm the join.
        gap += 1
        if gap > CONFIG.merge_entry_max_gap_steps:
            return None, None
        p = interp_xy[t]
        if not np.isfinite(p).all():
            continue
        dist = _point_polyline_distance(np.asarray(p, dtype=np.float64), down_pts)
        if dist <= CONFIG.approach_geom_tolerance_m + 1e-9:
            doubt = "merge_entry_gap" if gap > CONFIG.off_lane_bridge_steps else None
            return int(t), doubt
    return None, None


def _exited_approach_without_merge(
    site: MergeSite,
    track: object,
    valid: np.ndarray,
    use: _ApproachUse,
) -> bool:
    """True when observation continues on a different lane instead of merging."""
    lane_arr = np.asarray(track.lane_id, dtype=np.int64)
    down = int(site.downstream_lane)
    for t in range(use.t_last + 1, len(valid)):
        if not bool(valid[t]):
            continue
        lid = int(lane_arr[t])
        if lid < 0 or lid == use.lane or lid == down:
            continue
        return True
    return False


def _observed_points(valid: np.ndarray, interp_xy: np.ndarray, t_first: int) -> list[np.ndarray]:
    pts: list[np.ndarray] = []
    for t in range(int(t_first), len(valid)):
        if not bool(valid[t]):
            continue
        p = np.asarray(interp_xy[t], dtype=np.float64)
        if not np.isfinite(p).all():
            continue
        if not pts or float(np.linalg.norm(p - pts[-1])) > 1e-6:
            pts.append(p.copy())
    return pts


def _build_route(
    graph: LaneGraph,
    site: MergeSite,
    track: object,
    valid: np.ndarray,
    interp_xy: np.ndarray,
    use: _ApproachUse,
    t_merge: int | None,
) -> np.ndarray:
    pts = _observed_points(valid, interp_xy, use.t_first)
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    s_arr = np.asarray(track.s, dtype=np.float64)
    s_merge = _site_merge_s(graph, site)
    down = int(site.downstream_lane)
    down_len = _lane_length(graph, down)
    last_xy = pts[-1]

    if t_merge is not None:
        s_last, d_last = graph.project(down, last_xy)
        if (
            math.isfinite(s_last)
            and math.isfinite(d_last)
            and abs(float(d_last)) <= 4.0
            and s_last < down_len - 1e-6
        ):
            _append_polyline(pts, _lane_arc_points(graph, down, s_last, down_len))
        return np.asarray(pts, dtype=np.float64)

    # In progress: continue along the approach to its end and then along the
    # downstream lane to its end.
    if use.lane in site.approach_lanes:
        s_val = float(s_arr[use.t_last]) if np.isfinite(s_arr[use.t_last]) else math.nan
        if not math.isfinite(s_val):
            s_val, _d = graph.project(use.lane, last_xy)
        a_len = _lane_length(graph, use.lane)
        if math.isfinite(s_val) and s_val < a_len - 1e-6:
            _append_polyline(pts, _lane_arc_points(graph, use.lane, s_val, a_len))
    start_s = s_merge if site.kind is MergeKind.LANE_END else 0.0
    _append_polyline(pts, _lane_arc_points(graph, down, start_s, down_len))
    return np.asarray(pts, dtype=np.float64)


def _merge_for_site(
    graph: LaneGraph,
    site: MergeSite,
    agent: int,
    track: object,
    valid: np.ndarray,
    interp_xy: np.ndarray,
    headings: np.ndarray,
    speeds: np.ndarray,
) -> Merge | None:
    use = _find_approach_use(graph, site, track, valid, interp_xy, headings)
    if use is None:
        return None
    t_merge, entry_doubt = _find_downstream_entry(graph, site, track, valid, interp_xy, use)
    if t_merge is None and _exited_approach_without_merge(site, track, valid, use):
        return None

    doubts: list[str] = []
    if use.source == "geometry":
        doubts.append("approach_lane_not_matched")
    if entry_doubt is not None:
        doubts.append(entry_doubt)

    if t_merge is None:
        valid_steps = np.flatnonzero(valid & np.isfinite(interp_xy).all(axis=-1))
        if valid_steps.size:
            last_xy = interp_xy[int(valid_steps[-1])]
            distance = float(np.linalg.norm(last_xy - site.xy))
            if distance > CONFIG.in_progress_near_m + CONFIG.in_progress_far_doubt_m + 1e-9:
                return None
            if distance > CONFIG.in_progress_near_m + 1e-9:
                doubts.append("ended_far_before_merge")

    if t_merge is not None and site.kind is MergeKind.LANE_END:
        # Reject voluntary early lane changes; a narrow band just beyond the
        # clear threshold is returned with a named doubt.
        s_arr = np.asarray(track.s, dtype=np.float64)
        s_val = float(s_arr[use.t_last]) if np.isfinite(s_arr[use.t_last]) else math.nan
        remaining = _lane_length(graph, use.lane) - s_val if math.isfinite(s_val) else 0.0
        early_limit = CONFIG.lane_end_early_change_m + CONFIG.lane_end_early_change_doubt_m
        if remaining > early_limit + 1e-9:
            return None
        if remaining > CONFIG.lane_end_early_change_m + 1e-9:
            doubts.append("entered_downstream_early")

    stage = MergeStage.COMPLETED if t_merge is not None else MergeStage.IN_PROGRESS
    route = _build_route(graph, site, track, valid, interp_xy, use, t_merge)
    entered_by_change = _entered_by_lane_change(graph, site, track, valid, interp_xy, speeds, use)
    return Merge(
        agent=int(agent),
        site=site,
        stage=stage,
        approach_lane=int(use.lane),
        t_first=int(use.t_first),
        t_merge=None if t_merge is None else int(t_merge),
        entered_by_lane_change=bool(entered_by_change),
        route=route,
        doubts=tuple(dict.fromkeys(doubts)),
    )


def find_merges(ctx: ScenarioContext, agent: int) -> list[Merge]:
    """Merge sites that ``agent`` passes or approaches, in time order.

    Agents whose approach lane was never observed are left out: without it a
    merge cannot be told apart from following.
    """
    scenario = ctx.scenario
    agents = scenario.agents
    idx = int(agent)
    if idx < 0 or idx >= len(agents.ids):
        raise IndexError(f"agent index {idx} out of range")
    if int(agents.types[idx]) != int(AgentType.VEHICLE):
        return []
    sites = find_merge_sites(ctx)
    if not sites:
        return []
    graph: LaneGraph = ctx.lane_graph
    track = ctx.lane_track(idx)
    if track is None:
        return []
    interp = ctx.interp
    valid = np.asarray(interp.valid[idx], dtype=bool) & np.isfinite(interp.xy[idx]).all(axis=-1)
    if not np.any(valid):
        return []
    interp_xy = np.asarray(interp.xy[idx], dtype=np.float64)
    headings = np.asarray(interp.heading[idx], dtype=np.float64)
    speeds = np.linalg.norm(np.asarray(interp.vel[idx], dtype=np.float64), axis=-1)
    merges: list[Merge] = []
    for site in sites:
        merge = _merge_for_site(graph, site, idx, track, valid, interp_xy, headings, speeds)
        if merge is not None:
            merges.append(merge)
    merges.sort(
        key=lambda m: (
            m.t_merge if m.t_merge is not None else m.t_first,
            m.t_first,
            m.site.downstream_lane,
            m.site.kind.value,
            m.site.approach_lanes,
        )
    )
    return merges
