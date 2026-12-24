"""When one vehicle enters or leaves the travel lanes (used by C3).

This module answers only a fact about one vehicle: did it move between a
travel lane and off-road space (a driveway, a parking lot / wide un-laned
area, or a curb-shoulder parking position), in which direction, where, and
when.  It never looks at other agents and never judges whether motion
changed because of somebody else.

Geometry and the decision:

* The vehicle's distance to the nearest non-bike lane centreline is measured
  directly from the lane geometry.  ``lane_track.lane_id == -1`` is not relied
  on: the lane matcher picks up lanes within 5 m (so a car parked at the curb
  can still carry a lane id), while a short matcher miss or a missing
  intersection connector can give ``-1`` on a vehicle that is physically in
  its lane.  Only the lane-centre offset decides whether the body is in a
  travel lane.
* A boundary crossing only becomes an access when the vehicle really leaves
  or comes from off-road.  A brief off-lane excursion bracketed by on-lane
  observations is an intersection pass with a missing connector or a matcher
  gap, not an exit followed by an entry.  It is kept only when it passes a
  driveway polygon, contains a stop/wait, or goes deep off-road.
* The kind is decided from the map and the path: a trajectory through a
  driveway polygon (or an inferred route into one) is ``driveway``; a stopped
  parallel position close to the lane edge is ``curb``; everything else that
  is genuinely off the travel lanes is ``parking_lot``.
* Lane membership has a small hysteresis: a vehicle becomes off-lane above
  ``lane_boundary_m + lane_exit_margin_m`` and returns inside at
  ``lane_boundary_m``, so a stopped vehicle sitting on the boundary does not
  flicker into an exit.  An off-run that remains on a mapped lane strip
  (including a bike/auxiliary lane) is still on the road, not an access.
* A vehicle waiting at the end of the observation (stopped off-road near a
  lane while approaching it, or stopped in a lane angling into a driveway) is
  returned too, with an inferred continuation as its route and
  ``IntentSource.INFERRED`` as the route basis.  A waiting exit needs
  observed lateral or heading intent toward the driveway, so an ordinary
  queue stop beside a driveway is not treated as waiting to turn in.  Purely
  parked vehicles that never move during the whole observation are not access
  maneuvers.

Doubts are names of missed checks or reasons to read the fact with care; they
never drop a detected access.  See :class:`RoadAccessConfig` for the units and
rationale of every threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points

from womomine import geometry, kinematics, route_extension
from womomine.context import ScenarioContext
from womomine.events import IntentSource
from womomine.types import AgentType, LaneType

N_STEPS = 91
DT = 0.1


class RoadAccessDirection(StrEnum):
    """Direction relative to the travel lane."""

    ENTER = "enter"  # off-road -> travel lane
    EXIT = "exit"  # travel lane -> off-road


class RoadAccessKind(StrEnum):
    """Where the off-road side of the access is."""

    DRIVEWAY = "driveway"  # through a map driveway polygon
    PARKING_LOT = "parking_lot"  # un-laned area / parking-lot aisle
    CURB = "curb"  # curbside parking position parallel to the lane


@dataclass(frozen=True)
class RoadAccessConfig:
    """Thresholds with units and rationale (initial values, training tuning).

    All lengths are metres, speeds m/s, angles degrees, durations seconds and
    steps 0.1 s (``DT``).  Lane width is not stored in WOMD lanes; the default
    half-width is 1.75 m (3.5 m lane spacing).  On development training data
    normal moving vehicles were within 0.95 m of the assigned centre at the
    90th percentile; curb-parked vehicles sat about 2.7-3.2 m from the lane
    centre.  ``lane_boundary_m=2.5`` leaves 0.75 m of tolerance around the
    half lane width for lane-centre noise and wide lanes while still leaving
    shoulder parking outside.
    """

    # Lane membership (vehicle centre distance from the nearest lane centre).
    lane_boundary_m: float = 2.5
    # Re-enter the lane at <= lane_boundary_m, leave only above
    # lane_boundary_m + lane_exit_margin_m (0.15 m = 1.5 sample steps),
    # so a stopped vehicle sitting on the boundary (2.5-2.6 m) does not
    # flicker into an exit every time measurement noise crosses it.
    lane_exit_margin_m: float = 0.15
    center_offset_m: float = 0.75  # lateral movement onset / settled in lane
    settled_offset_m: float = 0.75
    max_lane_angle_deg: float = 75.0  # same heading gate as lane matching
    min_alignment_speed_mps: float = 1.5
    # Sampling grid for the cheap lane-distance screen and exact refinement.
    sample_step_m: float = 1.5
    sample_query_k: int = 16
    sample_query_max_m: float = 30.0
    # Short off-lane / on-lane flickers are merged before interpreting runs.
    min_offroad_obs: int = 2
    min_onlane_obs: int = 2
    # Stopped / waiting state (spec 3.1 low-speed threshold is 2 m/s; a
    # standing vehicle's position noise is below 0.2 m/s).
    stop_speed_mps: float = 0.5
    motion_speed_mps: float = 0.5
    stop_min_s: float = 0.5
    min_motion_m: float = 0.5
    wait_speed_mps: float = 1.0
    # Kinds.
    curb_max_offset_m: float = 4.0  # lane half-width + body + shoulder
    curb_max_parallel_deg: float = 35.0
    parking_lot_min_offset_m: float = 4.0
    deep_excursion_m: float = 6.0  # bracketed excursion kept as exit+enter
    outside_edge_margin_m: float = 0.3  # beyond a road edge to count as out
    driveway_min_inside_m: float = 0.2
    # Missing connection / matcher gap discrimination.
    lane_start_margin_m: float = 4.0
    fast_entry_speed_mps: float = 6.0
    # Waiting at the end of the observation.
    waiting_max_lane_distance_m: float = 6.0
    waiting_exit_max_driveway_m: float = 6.5
    waiting_exit_max_angle_deg: float = 75.0
    waiting_exit_min_turn_deg: float = 12.0
    waiting_exit_min_heading_deg: float = 12.0
    waiting_exit_min_offset_m: float = 0.75
    waiting_enter_max_angle_deg: float = 75.0
    waiting_enter_min_approach_m: float = 0.3
    waiting_lead_m: float = 3.0
    # Route extension.
    route_extension_m: float = 30.0


DEFAULT_CONFIG = RoadAccessConfig()


@dataclass(frozen=True)
class RoadAccess:
    """One enter/exit fact of one vehicle.

    Steps are 0..90.  ``t_start`` is the first observed step of the access
    maneuver, ``t_cross`` is the step at which the vehicle body crosses the
    lane boundary (``None`` when the vehicle waited without crossing), and
    ``t_end`` is when the maneuver settles (stopped off-road, settled in the
    lane) or the last observed step.  ``route`` is the observed path of the
    maneuver, extended (with ``route_extension``) along the lane or toward the
    driveway when the observed path stops before the interaction place.
    ``intent_source`` is the route basis: observed, or inferred for a waiting
    vehicle whose continuation was not observed.
    """

    agent: int
    direction: RoadAccessDirection
    kind: RoadAccessKind
    lane_id: int
    t_start: int
    t_cross: int | None
    t_end: int
    route: np.ndarray
    intent_source: IntentSource
    doubts: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Cached map facts (all per-scene arrays via ctx.memo)


@dataclass(frozen=True)
class _Driveway:
    polygon: Polygon
    bounds: tuple[float, float, float, float]


@dataclass
class _RoadIndex:
    tree: cKDTree | None
    sample_lanes: np.ndarray
    sample_tx: np.ndarray
    sample_ty: np.ndarray
    sample_is_bike: np.ndarray
    driveways: tuple[_Driveway, ...]
    lane_coords: dict[int, np.ndarray]


def _build_driveways(map_data: Any) -> tuple[_Driveway, ...]:
    out: list[_Driveway] = []
    for raw in map_data.driveways.values():
        pts = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] < 3 or not np.isfinite(pts).all():
            continue
        try:
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
        except Exception:
            continue
        if poly.is_empty:
            continue
        parts = [poly] if isinstance(poly, Polygon) else [
            g for g in getattr(poly, "geoms", ()) if isinstance(g, Polygon) and not g.is_empty
        ]
        for part in parts:
            if part.area <= 1e-6:
                continue
            out.append(
                _Driveway(
                    polygon=part,
                    bounds=tuple(float(v) for v in part.bounds),
                )
            )
    return tuple(out)


def _build_road_index(ctx: ScenarioContext, config: RoadAccessConfig) -> _RoadIndex:
    lanes = ctx.scenario.map.lanes
    lane_coords: dict[int, np.ndarray] = {}
    s0_list: list[np.ndarray] = []
    s1_list: list[np.ndarray] = []
    lid_list: list[np.ndarray] = []
    bike_list: list[np.ndarray] = []
    for raw_lid, lane in lanes.items():
        pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] < 2 or not np.isfinite(pts).all():
            continue
        lid = int(raw_lid)
        lane_coords[lid] = pts
        s0_list.append(pts[:-1])
        s1_list.append(pts[1:])
        lid_list.append(np.full(pts.shape[0] - 1, lid, dtype=np.int64))
        bike_list.append(
            np.full(
                pts.shape[0] - 1,
                int(lane.type) == int(LaneType.BIKE_LANE),
                dtype=bool,
            )
        )
    driveways = _build_driveways(ctx.scenario.map)
    empty = _RoadIndex(
        None,
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=bool),
        driveways,
        lane_coords,
    )
    if not s0_list:
        return empty
    s0 = np.concatenate(s0_list, axis=0)
    s1 = np.concatenate(s1_list, axis=0)
    lids = np.concatenate(lid_list, axis=0)
    bikes = np.concatenate(bike_list, axis=0)
    vec = s1 - s0
    lens = np.linalg.norm(vec, axis=1)
    keep = lens > 1e-9
    if not np.any(keep):
        return empty
    s0 = s0[keep]
    vec = vec[keep]
    lens = lens[keep]
    lids = lids[keep]
    bikes = bikes[keep]
    n = np.maximum(1, np.ceil(lens / float(config.sample_step_m)).astype(np.int64))
    total = int(n.sum())
    seg_idx = np.repeat(np.arange(len(n), dtype=np.int64), n)
    starts = s0[seg_idx]
    dirs = vec[seg_idx] / lens[seg_idx, None]
    seg_len = lens[seg_idx]
    count = np.repeat(n, n)
    k = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(n) - n, n)
    samples = starts + dirs * (seg_len * (k / count))[:, None]
    sample_lanes = lids[seg_idx]
    tree = cKDTree(samples)
    return _RoadIndex(
        tree=tree,
        sample_lanes=sample_lanes,
        sample_tx=dirs[:, 0].copy(),
        sample_ty=dirs[:, 1].copy(),
        sample_is_bike=bikes[seg_idx].copy(),
        driveways=driveways,
        lane_coords=lane_coords,
    )


def _road_index(ctx: ScenarioContext, config: RoadAccessConfig) -> _RoadIndex:
    return ctx.memo(
        ("maneuvers.road_access.index", float(config.sample_step_m)),
        lambda: _build_road_index(ctx, config),
    )


@dataclass(frozen=True)
class _RoadEdgeGeometry:
    a: np.ndarray  # (M,2)
    seg: np.ndarray  # (M,2)
    l2: np.ndarray  # (M,)


def _road_edges(ctx: ScenarioContext) -> _RoadEdgeGeometry:
    def build() -> _RoadEdgeGeometry:
        aa: list[np.ndarray] = []
        ss: list[np.ndarray] = []
        for raw in ctx.scenario.map.road_edges:
            pts = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
            if pts.shape[0] < 2 or not np.isfinite(pts).all():
                continue
            vec = np.diff(pts, axis=0)
            lens2 = np.sum(vec * vec, axis=1)
            good = lens2 > 1e-12
            if not np.any(good):
                continue
            aa.append(pts[:-1][good])
            ss.append(vec[good])
        if not aa:
            return _RoadEdgeGeometry(
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        a = np.concatenate(aa, axis=0)
        seg = np.concatenate(ss, axis=0)
        l2 = np.sum(seg * seg, axis=1)
        return _RoadEdgeGeometry(a, seg, l2)

    return ctx.memo(("maneuvers.road_access.road_edges",), build)


# ---------------------------------------------------------------------------
# Geometry helpers


def _heading_at(ctx: ScenarioContext, agent: int, step: int) -> float | None:
    heading = float(ctx.interp.heading[agent, int(step)])
    if np.isfinite(heading):
        return heading
    xy = np.asarray(ctx.interp.xy[agent], dtype=np.float64)
    valid = np.asarray(ctx.interp.valid[agent], dtype=bool) & np.isfinite(xy).all(axis=1)
    steps = np.flatnonzero(valid)
    lo = steps[steps <= int(step)]
    hi = steps[steps >= int(step)]
    if lo.size and hi.size and lo[-1] != hi[0]:
        a, b = xy[int(lo[-1])], xy[int(hi[0])]
        d = b - a
        if float(np.linalg.norm(d)) > 1e-9:
            return float(np.arctan2(d[1], d[0]))
    return None


def _outside_road_edge(
    ctx: ScenarioContext,
    index: _RoadIndex,
    lane_id: int,
    points: np.ndarray,
    config: RoadAccessConfig,
) -> bool:
    """Whether any point lies beyond a road edge on the lane's side."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0 or lane_id < 0:
        return False
    lane_pts = ctx.scenario.map.lanes[lane_id].centerline
    lane = np.asarray(lane_pts, dtype=np.float64).reshape(-1, 2)
    if lane.shape[0] < 2:
        return False
    lane_prep = geometry.prepare_polyline(lane)
    edges = _road_edges(ctx)
    if lane_prep is None or edges.a.shape[0] == 0:
        return False
    s_lane, d_lane = geometry.prepared_locate_sd(lane_prep, pts)
    diff = pts[:, None, :] - edges.a[None, :, :]
    tproj = np.clip(
        np.sum(diff * edges.seg[None, :, :], axis=2) / edges.l2[None, :], 0.0, 1.0
    )
    closest = edges.a[None, :, :] + tproj[:, :, None] * edges.seg[None, :, :]
    dist2 = np.sum((closest - pts[:, None, :]) ** 2, axis=2)
    nearest_i = np.argmin(dist2, axis=1)
    edge_pts = closest[np.arange(pts.shape[0]), nearest_i]
    s_e, d_e = geometry.prepared_locate_sd(lane_prep, edge_pts)
    ok = np.isfinite(s_lane) & np.isfinite(d_lane) & np.isfinite(d_e)
    same_side = (d_lane * d_e) > 0.0
    beyond = np.abs(d_lane) > (np.abs(d_e) + config.outside_edge_margin_m)
    return bool(np.any(ok & same_side & beyond))


def _driveway_hit(
    index: _RoadIndex,
    points: np.ndarray,
    config: RoadAccessConfig,
) -> bool:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if pts.shape[0] == 0 or not index.driveways:
        return False
    minx, miny = float(pts[:, 0].min()), float(pts[:, 1].min())
    maxx, maxy = float(pts[:, 0].max()), float(pts[:, 1].max())
    for dw in index.driveways:
        bx0, by0, bx1, by1 = dw.bounds
        if bx1 < minx or bx0 > maxx or by1 < miny or by0 > maxy:
            continue
        if pts.shape[0] >= 1 and bool(
            np.any(shapely.contains_xy(dw.polygon, pts[:, 0], pts[:, 1]))
        ):
            return True
        if pts.shape[0] >= 2:
            line = shapely.LineString(pts)
            if dw.polygon.intersects(line):
                inter = dw.polygon.intersection(line)
                if float(inter.length) >= config.driveway_min_inside_m:
                    return True
    return False


def _nearest_driveway(
    index: _RoadIndex, point: np.ndarray, max_distance_m: float
) -> _Driveway | None:
    p = np.asarray(point, dtype=np.float64).reshape(2)
    if not np.isfinite(p).all():
        return None
    best: tuple[float, _Driveway] | None = None
    for dw in index.driveways:
        bx0, by0, bx1, by1 = dw.bounds
        if (
            p[0] < bx0 - max_distance_m
            or p[0] > bx1 + max_distance_m
            or p[1] < by0 - max_distance_m
            or p[1] > by1 + max_distance_m
        ):
            continue
        dist = float(dw.polygon.distance(Point(float(p[0]), float(p[1]))))
        if dist <= max_distance_m and (best is None or dist < best[0]):
            best = (dist, dw)
    return None if best is None else best[1]


# ---------------------------------------------------------------------------
# Lane distance


def _valid_steps(ctx: ScenarioContext, agent: int) -> tuple[np.ndarray, np.ndarray]:
    interp = ctx.interp
    xy = np.asarray(interp.xy[agent], dtype=np.float64)
    valid = np.asarray(interp.valid[agent], dtype=bool) & np.isfinite(xy).all(axis=1)
    return valid, np.flatnonzero(valid)


def _exact_lane_distances(
    ctx: ScenarioContext,
    agent: int,
    index: _RoadIndex,
    steps: np.ndarray,
    xy: np.ndarray,
    speed: np.ndarray,
    config: RoadAccessConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (aligned_dist, aligned_lane, travel_dist, travel_lane, any_dist).

    Distances are to the nearest lane centreline sample (spacing
    ``sample_step_m``); at the 2.5 m boundary the sampling error is about
    0.05 m.  ``aligned_*`` ignores travel lanes whose tangent is more than
    ``max_lane_angle_deg`` from the vehicle's heading when it moves faster
    than ``min_alignment_speed_mps``.  ``any_dist`` includes bike lanes so an
    excursion staying on a mapped road surface is recognised.
    """
    aligned_dist = np.full(N_STEPS, np.inf, dtype=np.float64)
    aligned_lane = np.full(N_STEPS, -1, dtype=np.int64)
    travel_dist = np.full(N_STEPS, np.inf, dtype=np.float64)
    travel_lane = np.full(N_STEPS, -1, dtype=np.int64)
    any_dist = np.full(N_STEPS, np.inf, dtype=np.float64)
    if steps.size == 0 or index.tree is None or index.sample_lanes.size == 0:
        return aligned_dist, aligned_lane, travel_dist, travel_lane, any_dist
    pts = np.asarray(xy[steps], dtype=np.float64)
    n_pts = pts.shape[0]
    k = min(int(config.sample_query_k), int(index.sample_lanes.size))
    upper = float(config.sample_query_max_m + config.sample_step_m)
    try:
        tree_d, tree_i = index.tree.query(pts, k=k, distance_upper_bound=upper)
    except Exception:
        return aligned_dist, aligned_lane, travel_dist, travel_lane, any_dist
    if k == 1:
        tree_d = tree_d.reshape(-1, 1)
        tree_i = tree_i.reshape(-1, 1)
    n_samples = index.sample_lanes.size
    d_mat = np.asarray(tree_d, dtype=np.float64).reshape(n_pts, k)
    i_mat = np.asarray(tree_i, dtype=np.int64).reshape(n_pts, k)
    valid = np.isfinite(d_mat) & (i_mat >= 0) & (i_mat < n_samples)
    i_safe = np.where(valid, i_mat, 0)
    lid_mat = index.sample_lanes[i_safe]
    bike_mat = index.sample_is_bike[i_safe]
    d_inf = np.where(valid, d_mat, np.inf)
    # Any mapped lane including bike lanes.
    out_any = np.min(d_inf, axis=1)
    # Travel lanes (non-bike), any heading direction.
    d_travel = np.where(valid & ~bike_mat, d_inf, np.inf)
    out_trav = np.min(d_travel, axis=1)
    row_idx = np.arange(n_pts)
    hit_t = d_travel <= (out_trav[:, None] + 1e-12)
    choice_t = np.argmax(hit_t, axis=1)
    out_trav_l = np.where(
        np.isfinite(out_trav), lid_mat[row_idx, choice_t], -1
    ).astype(np.int64)
    # Travel lanes aligned with the vehicle heading (or slow enough that the
    # heading is not meaningful).
    headings = np.asarray(ctx.interp.heading[agent], dtype=np.float64)[steps]
    speeds_pts = np.asarray(speed, dtype=np.float64)[steps]
    hx = np.cos(headings)[:, None]
    hy = np.sin(headings)[:, None]
    cos_gate = float(np.cos(np.deg2rad(config.max_lane_angle_deg)))
    cos_a = np.abs(
        index.sample_tx[i_safe] * hx + index.sample_ty[i_safe] * hy
    )
    slow = (speeds_pts <= float(config.min_alignment_speed_mps) + 1e-9)[:, None]
    aligned = valid & ~bike_mat & (slow | (cos_a >= cos_gate - 1e-9))
    d_align = np.where(aligned, d_inf, np.inf)
    out_align = np.min(d_align, axis=1)
    hit_a = d_align <= (out_align[:, None] + 1e-12)
    choice_a = np.argmax(hit_a, axis=1)
    out_align_l = np.where(
        np.isfinite(out_align), lid_mat[row_idx, choice_a], -1
    ).astype(np.int64)
    aligned_dist[steps] = out_align
    aligned_lane[steps] = out_align_l
    travel_dist[steps] = out_trav
    travel_lane[steps] = out_trav_l
    any_dist[steps] = out_any
    return aligned_dist, aligned_lane, travel_dist, travel_lane, any_dist


def _screen_candidate(
    ctx: ScenarioContext,
    agent: int,
    index: _RoadIndex,
    valid: np.ndarray,
    steps: np.ndarray,
    xy: np.ndarray,
    speed: np.ndarray,
    config: RoadAccessConfig,
) -> bool:
    """Cheap necessary condition before exact lane distances."""
    if steps.size == 0 or index.tree is None or index.sample_lanes.size == 0:
        return False
    if float(np.nanmax(speed[steps])) <= float(config.motion_speed_mps) + 1e-9:
        return False
    pts = np.asarray(xy[steps], dtype=np.float64)
    boundary = float(config.lane_boundary_m)
    upper = float(config.waiting_max_lane_distance_m + 0.5 * config.sample_step_m)
    try:
        dists, _ = index.tree.query(pts, k=1, distance_upper_bound=upper)
    except Exception:
        return False
    approx = np.asarray(dists, dtype=np.float64).reshape(-1)
    finite_mask = np.isfinite(approx)
    if not bool(np.any(finite_mask)):
        return False
    # A point can only be outside the travel-lane band when its distance to
    # the nearest lane sample is above the boundary (sample distance is an
    # upper bound on the true lane distance).  Require a run of at least
    # ``min_offroad_obs`` valid observations so a single noisy sample is not
    # sent to the detailed lane projection.
    offish = np.zeros(N_STEPS, dtype=bool)
    offish[steps[finite_mask]] = approx[finite_mask] > boundary
    need = max(1, int(config.min_offroad_obs))
    off_positions = np.flatnonzero(offish)
    if off_positions.size >= need:
        ts = off_positions.astype(np.int64)
        if bool(np.any(ts[need - 1 :] - ts[: -(need - 1)] == need - 1)):
            return True
    # A vehicle staying in its lane can still be waiting to turn into a
    # driveway if it ends stopped near one.  Check the last stop window and
    # the trajectory bounding box against driveway boxes.
    if not index.driveways:
        return False
    last_t = int(steps[-1])
    win = max(1, int(round(float(config.stop_min_s) / DT)))
    lo_t = max(int(steps[0]), last_t - win + 1)
    recent_steps = steps[steps >= lo_t]
    if recent_steps.size < win:
        return False
    if not bool(np.all(speed[recent_steps] <= float(config.wait_speed_mps) + 1e-9)):
        return False
    minx, miny = float(pts[:, 0].min()), float(pts[:, 1].min())
    maxx, maxy = float(pts[:, 0].max()), float(pts[:, 1].max())
    margin = float(config.waiting_exit_max_driveway_m)
    for dw in index.driveways:
        bx0, by0, bx1, by1 = dw.bounds
        if bx1 < minx - margin or bx0 > maxx + margin or by1 < miny - margin or by0 > maxy + margin:
            continue
        return True
    return False


# ---------------------------------------------------------------------------
# Trajectory facts


def _observed_points(
    xy: np.ndarray, valid: np.ndarray, t0: int, t1: int
) -> np.ndarray:
    lo, hi = max(0, int(t0)), min(N_STEPS - 1, int(t1))
    if hi < lo:
        return np.zeros((0, 2), dtype=np.float64)
    steps = np.arange(lo, hi + 1, dtype=np.int64)
    mask = valid[steps] & np.isfinite(xy[steps]).all(axis=1)
    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.float64)
    pts = np.asarray(xy[steps[mask]], dtype=np.float64)
    keep = np.ones(pts.shape[0], dtype=bool)
    if pts.shape[0] > 1:
        keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6
    return pts[keep]


def _heading_for_extension(
    ctx: ScenarioContext, agent: int, route: np.ndarray, step: int
) -> float | None:
    h = _heading_at(ctx, agent, step)
    if h is not None:
        return h
    if route.shape[0] >= 2:
        d = route[-1] - route[-2]
        if float(np.linalg.norm(d)) > 1e-9:
            return float(np.arctan2(d[1], d[0]))
    return None


def _stop_duration_s(
    steps: list[int], speed: np.ndarray, stop_speed: float
) -> float:
    best = 0
    cur = 0
    prev: int | None = None
    for t in steps:
        v = float(speed[t])
        stopped = np.isfinite(v) and v <= stop_speed + 1e-9
        if stopped and (prev is None or t == prev + 1):
            cur += 1
        elif stopped:
            cur = 1
        else:
            cur = 0
        best = max(best, cur)
        prev = t
    return best * DT


def _trailing_stop_start(
    steps: list[int], speed: np.ndarray, stop_speed: float, min_s: float
) -> int | None:
    """First step of a stopped suffix of ``steps`` if it lasts ``min_s``."""
    need = max(1, int(round(min_s / DT)))
    if len(steps) < need:
        return None
    tail = steps[-need:]
    if not all(
        np.isfinite(float(speed[t])) and float(speed[t]) <= stop_speed + 1e-9
        for t in tail
    ):
        return None
    start_i = len(steps) - need
    while start_i > 0:
        t = steps[start_i - 1]
        if steps[start_i] != t + 1:
            break
        if np.isfinite(float(speed[t])) and float(speed[t]) <= stop_speed + 1e-9:
            start_i -= 1
        else:
            break
    return int(steps[start_i])


def _motion_start(steps: list[int], speed: np.ndarray, motion_speed: float) -> int:
    for t in steps:
        v = float(speed[t])
        if np.isfinite(v) and v > motion_speed + 1e-9:
            return int(t)
    return int(steps[0])


def _smooth_segments(
    steps: np.ndarray, raw_on: np.ndarray, config: RoadAccessConfig
) -> list[tuple[bool, list[int]]]:
    segs: list[list[Any]] = []
    for t in steps.tolist():
        state = bool(raw_on[int(t)])
        if segs and segs[-1][0] == state:
            segs[-1][1].append(int(t))
        else:
            segs.append([state, [int(t)]])
    changed = True
    while changed and len(segs) > 1:
        changed = False
        # Tiny internal segments whose both neighbours share a state.
        i = 1
        while i < len(segs) - 1:
            state, lst = segs[i]
            need = config.min_offroad_obs if not state else config.min_onlane_obs
            if len(lst) < need and segs[i - 1][0] == segs[i + 1][0]:
                segs[i - 1][1].extend(lst)
                segs[i - 1][1].extend(segs[i + 1][1])
                del segs[i : i + 2]
                changed = True
                i = max(1, i - 1)
            else:
                i += 1
        if not changed and len(segs) > 1:
            for edge in (0, -1):
                state, lst = segs[edge]
                need = config.min_offroad_obs if not state else config.min_onlane_obs
                if len(lst) >= need:
                    continue
                if edge == 0:
                    segs[1][1] = lst + segs[1][1]
                    del segs[0]
                else:
                    segs[-2][1] = segs[-2][1] + lst
                    del segs[-1]
                changed = True
                break
    return [(bool(state), list(lst)) for state, lst in segs]


def _parallel_to_lane(
    ctx: ScenarioContext,
    agent: int,
    steps: list[int],
    lane_pts: np.ndarray,
    xy: np.ndarray,
    config: RoadAccessConfig,
) -> bool:
    prep = geometry.prepare_polyline(lane_pts)
    if prep is None:
        return False
    angles: list[float] = []
    for t in steps:
        p = xy[t]
        if not np.isfinite(p).all():
            continue
        h = _heading_at(ctx, agent, t)
        if h is None:
            continue
        s, _d = geometry.prepared_locate_sd(prep, p)
        if not np.isfinite(s):
            continue
        lane_h = geometry.prepared_heading(prep, float(s))
        if lane_h is None:
            continue
        diff = abs(float(np.degrees(((h - lane_h + np.pi) % (2.0 * np.pi)) - np.pi)))
        angles.append(min(diff, 180.0 - diff))
    if not angles:
        return False
    return float(np.median(np.asarray(angles))) <= float(config.curb_max_parallel_deg) + 1e-9


def _observed_route(
    xy: np.ndarray, valid: np.ndarray, t0: int, t1: int
) -> np.ndarray:
    route = _observed_points(xy, valid, t0, t1)
    if route.shape[0] == 1:
        route = np.vstack([route, route])
    return np.asarray(route, dtype=np.float64)


def _extend_route_along_lane(
    route: np.ndarray,
    heading: float | None,
    lane_pts: np.ndarray,
    length_m: float,
) -> np.ndarray:
    if route.shape[0] == 0 or heading is None:
        return route
    ext = route_extension.extend_along(route, float(heading), lane_pts, float(length_m))
    keep = np.ones(ext.shape[0], dtype=bool)
    if ext.shape[0] > 1:
        keep[1:] = np.linalg.norm(np.diff(ext, axis=0), axis=1) > 1e-6
    return np.asarray(ext[keep], dtype=np.float64)


def _inferred_exit_centerline(
    index: _RoadIndex,
    end_xy: np.ndarray,
    heading: float | None,
    driveway: _Driveway,
    config: RoadAccessConfig,
) -> np.ndarray:
    """A short centreline that leaves along the vehicle heading and turns in."""
    p = np.asarray(end_xy, dtype=np.float64).reshape(2)
    if heading is None:
        heading = 0.0
    h = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    lead = p + float(config.waiting_lead_m) * h
    pts = [p, lead]
    entry_pt = nearest_points(Point(float(p[0]), float(p[1])), driveway.polygon)[1]
    entry = np.array([float(entry_pt.x), float(entry_pt.y)], dtype=np.float64)
    rep_pt = driveway.polygon.representative_point()
    inside = np.array([float(rep_pt.x), float(rep_pt.y)], dtype=np.float64)
    if float(np.linalg.norm(entry - p)) > 1e-3:
        pts.append(entry)
    if float(np.linalg.norm(inside - (pts[-1]))) > 1e-3:
        pts.append(inside)
    if len(pts) < 2:
        return np.stack([p, p + h])
    arr = np.asarray(pts, dtype=np.float64)
    keep = [0]
    for i in range(1, len(arr)):
        if float(np.linalg.norm(arr[i] - arr[keep[-1]])) > 1e-6:
            keep.append(i)
    return arr[keep]


# ---------------------------------------------------------------------------
# Per-agent detection


def _lane_geometry(
    ctx: ScenarioContext, lane_id: int
) -> tuple[np.ndarray, Any]:
    lane = ctx.scenario.map.lanes[int(lane_id)]
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    prep = geometry.prepare_polyline(pts)
    return pts, prep


def _entry_near_lane_start(
    ctx: ScenarioContext,
    lane_id: int,
    point: np.ndarray,
    config: RoadAccessConfig,
) -> bool:
    if lane_id < 0 or lane_id not in ctx.scenario.map.lanes:
        return False
    lane = ctx.scenario.map.lanes[int(lane_id)]
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return False
    prep = geometry.prepare_polyline(pts)
    if prep is None:
        return False
    s, _d = geometry.prepared_locate_sd(prep, point)
    if not np.isfinite(s):
        return False
    return (
        len(lane.entry_lanes) > 0
        and float(s) <= float(config.lane_start_margin_m) + 1e-9
    )


def _classify_kind(
    *,
    driveway_hit: bool,
    curb_stop: bool,
    max_offset: float,
    parallel: bool,
    config: RoadAccessConfig,
) -> RoadAccessKind:
    if driveway_hit:
        return RoadAccessKind.DRIVEWAY
    if (
        curb_stop
        and max_offset <= float(config.curb_max_offset_m) + 1e-9
        and parallel
    ):
        return RoadAccessKind.CURB
    return RoadAccessKind.PARKING_LOT


def _make_enter(
    ctx: ScenarioContext,
    agent: int,
    index: _RoadIndex,
    valid: np.ndarray,
    xy: np.ndarray,
    lane_id: int,
    off_steps: list[int],
    t_cross: int,
    t_end: int,
    lane_dist: np.ndarray,
    travel_dist: np.ndarray,
    speed: np.ndarray,
    config: RoadAccessConfig,
    *,
    waiting: bool,
    extra_doubts: tuple[str, ...] = (),
) -> RoadAccess | None:
    if lane_id < 0:
        return None
    lane_pts, _ = _lane_geometry(ctx, lane_id)
    if waiting:
        t_start = _motion_start(off_steps, speed, float(config.motion_speed_mps))
        route = _observed_route(xy, valid, t_start, t_end)
        heading = _heading_for_extension(ctx, agent, route, t_end)
        route = _extend_route_along_lane(route, heading, lane_pts, config.route_extension_m)
        intent = IntentSource.INFERRED
        doubts: list[str] = ["waiting_at_end", "inferred_route", *extra_doubts]
    else:
        t_start = _motion_start(off_steps, speed, float(config.motion_speed_mps))
        t_end = max(int(t_end), int(t_cross))
        route = _observed_route(xy, valid, t_start, t_end)
        heading = _heading_for_extension(ctx, agent, route, t_end)
        route = _extend_route_along_lane(route, heading, lane_pts, config.route_extension_m)
        intent = IntentSource.OBSERVED
        doubts = list(extra_doubts)
        first_valid = int(np.flatnonzero(valid)[0]) if np.any(valid) else 0
        if off_steps and off_steps[0] == first_valid and float(speed[off_steps[0]]) > config.motion_speed_mps:
            doubts.append("start_not_observed")
        for t0, t1 in zip(off_steps, off_steps[1:], strict=False):
            if t1 > t0 + 1:
                doubts.append("observation_gap")
                break
    if route.shape[0] < 2:
        return None
    dwell_s = _stop_duration_s(off_steps, speed, config.stop_speed_mps)
    max_off = (
        float(np.nanmax(travel_dist[off_steps])) if off_steps else 0.0
    )
    return RoadAccess(
        agent=int(agent),
        direction=RoadAccessDirection.ENTER,
        kind=_classify_kind(
            driveway_hit=_driveway_hit(index, xy[off_steps], config),
            curb_stop=dwell_s >= float(config.stop_min_s) - 1e-9,
            max_offset=max_off,
            parallel=_parallel_to_lane(ctx, agent, off_steps, lane_pts, xy, config),
            config=config,
        ),
        lane_id=int(lane_id),
        t_start=int(t_start),
        t_cross=int(t_cross),
        t_end=int(t_end),
        route=route,
        intent_source=intent,
        doubts=tuple(dict.fromkeys(doubts)),
    )


def _make_exit(
    ctx: ScenarioContext,
    agent: int,
    index: _RoadIndex,
    valid: np.ndarray,
    xy: np.ndarray,
    lane_dist: np.ndarray,
    travel_dist: np.ndarray,
    speed: np.ndarray,
    before_on_steps: list[int],
    off_steps: list[int],
    lane_id: int,
    config: RoadAccessConfig,
    *,
    extra_doubts: tuple[str, ...] = (),
) -> RoadAccess | None:
    if lane_id < 0:
        return None
    lane_pts, _ = _lane_geometry(ctx, lane_id)
    t_cross = int(off_steps[0]) if off_steps else int(before_on_steps[-1])
    doubts: list[str] = list(extra_doubts)
    driveway_hit = bool(off_steps) and _driveway_hit(index, xy[off_steps], config)
    max_offset = (
        float(np.nanmax(travel_dist[off_steps])) if off_steps else 0.0
    )
    parallel = _parallel_to_lane(ctx, agent, off_steps, lane_pts, xy, config) if off_steps else False
    stop_start = _trailing_stop_start(
        off_steps, speed, float(config.stop_speed_mps), float(config.stop_min_s)
    ) if off_steps else None
    curb_stop = stop_start is not None
    kind = _classify_kind(
        driveway_hit=driveway_hit,
        curb_stop=curb_stop,
        max_offset=max_offset,
        parallel=parallel,
        config=config,
    )
    # Lateral movement onset: last step still near the lane centre before the
    # boundary crossing.
    t_start = int(before_on_steps[-1])
    for t in reversed(before_on_steps):
        if float(lane_dist[t]) <= float(config.center_offset_m) + 1e-9:
            t_start = int(t)
            break
    if stop_start is not None and stop_start >= t_cross:
        t_end = int(stop_start)
    else:
        t_end = int(off_steps[-1]) if off_steps else t_cross
        last_valid = int(np.flatnonzero(valid)[-1])
        if t_end >= last_valid and float(speed[t_end]) > float(config.stop_speed_mps):
            doubts.append("end_not_observed")
    t_end = max(int(t_end), t_cross)
    route = _observed_route(xy, valid, t_start, t_end)
    heading = _heading_for_extension(ctx, agent, route, t_end)
    if (
        kind is RoadAccessKind.DRIVEWAY
        and curb_stop
        and heading is not None
        and route.shape[0] >= 2
        and stop_start is not None
        and stop_start < int(off_steps[-1])
    ):
        # Stopped before the rest of the exit (for example waiting for a
        # sidewalk pedestrian): continue straight along the last heading.
        route = route_extension.straight_on(
            route, float(heading), float(config.route_extension_m)
        )
    if route.shape[0] < 2:
        return None
    return RoadAccess(
        agent=int(agent),
        direction=RoadAccessDirection.EXIT,
        kind=kind,
        lane_id=int(lane_id),
        t_start=int(t_start),
        t_cross=int(t_cross),
        t_end=int(t_end),
        route=route,
        intent_source=IntentSource.OBSERVED,
        doubts=tuple(dict.fromkeys(doubts)),
    )


def _on_mapped_road(
    off_steps: list[int], any_dist: np.ndarray, boundary: float
) -> bool:
    """True when every off-lane step is still inside a mapped lane strip.

    A car using a mapped bike/auxiliary lane can be outside the vehicle travel
    lane centre band but is still on the mapped road, not in a driveway, lot or
    curb-parking position.
    """
    if not off_steps:
        return True
    vals = any_dist[off_steps]
    return bool(np.isfinite(vals).all() and np.all(vals <= boundary + 1e-9))


def _wait_lane_geometry(
    ctx: ScenarioContext, lane_id: int, point: np.ndarray
) -> tuple[np.ndarray, float, float] | None:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return None
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return None
    prep = geometry.prepare_polyline(pts)
    if prep is None:
        return None
    s, _d, closest, _tangent = geometry.prepared_locate_full_many(
        prep, np.asarray(point, dtype=np.float64).reshape(1, 2)
    )
    if not np.isfinite(s[0]):
        return None
    vec = closest[0] - np.asarray(point, dtype=np.float64).reshape(2)
    return pts, float(np.linalg.norm(vec)), s[0]


def _turn_angle_to_point(
    heading: float | None, point: np.ndarray, target: np.ndarray
) -> float | None:
    if heading is None:
        return None
    vec = np.asarray(target, dtype=np.float64).reshape(2) - np.asarray(point, dtype=np.float64).reshape(2)
    if float(np.linalg.norm(vec)) <= 1e-6:
        return None
    diff = abs(
        float(
            np.degrees(
                ((heading - float(np.arctan2(vec[1], vec[0])) + np.pi) % (2.0 * np.pi))
                - np.pi
            )
        )
    )
    return diff


def _find_accesses(ctx: ScenarioContext, agent: int, config: RoadAccessConfig) -> list[RoadAccess]:
    scenario = ctx.scenario
    n_agents = len(scenario.agents.ids)
    idx = int(agent)
    if idx < 0 or idx >= n_agents:
        return []
    if int(scenario.agents.types[idx]) != int(AgentType.VEHICLE):
        return []
    valid, steps = _valid_steps(ctx, idx)
    if steps.size < 2:
        return []
    interp = ctx.interp
    xy = np.asarray(interp.xy[idx], dtype=np.float64)
    speed = np.asarray(kinematics.speed(interp.vel[idx], valid), dtype=np.float64)
    index = _road_index(ctx, config)
    if not _screen_candidate(ctx, idx, index, valid, steps, xy, speed, config):
        return []
    return _analyze_vehicle(ctx, idx, config)


def _analyze_vehicle(ctx: ScenarioContext, agent: int, config: RoadAccessConfig) -> list[RoadAccess]:
    scenario = ctx.scenario
    n_agents = len(scenario.agents.ids)
    idx = int(agent)
    if idx < 0 or idx >= n_agents:
        return []
    if int(scenario.agents.types[idx]) != int(AgentType.VEHICLE):
        return []
    valid, steps = _valid_steps(ctx, idx)
    if steps.size < 2:
        return []
    interp = ctx.interp
    xy = np.asarray(interp.xy[idx], dtype=np.float64)
    speed = np.asarray(kinematics.speed(interp.vel[idx], valid), dtype=np.float64)
    index = _road_index(ctx, config)
    lane_dist, lane_id, travel_dist, travel_lane, any_dist = _exact_lane_distances(
        ctx, idx, index, steps, xy, speed, config
    )
    boundary = float(config.lane_boundary_m)
    exit_at = boundary + float(config.lane_exit_margin_m)
    # Use the aligned-lane distance when a travel lane is aligned; when the
    # vehicle turns across the map's heading gate (no aligned lane), fall back
    # to the nearest travel-lane distance so a sharp driveway turn still
    # becomes off-lane instead of freezing its state.
    eff_dist = np.where(np.isfinite(lane_dist), lane_dist, travel_dist)
    raw_on = np.zeros(N_STEPS, dtype=bool)
    state = bool(eff_dist[steps[0]] <= exit_at + 1e-9)
    for t in steps.tolist():
        d = float(eff_dist[t])
        if not np.isfinite(d):
            raw_on[t] = state
            continue
        if state:
            if d > exit_at + 1e-9:
                state = False
        else:
            if d <= boundary + 1e-9:
                state = True
        raw_on[t] = state
    segs = _smooth_segments(steps, raw_on, config)
    if not segs:
        return []

    accesses: list[RoadAccess] = []

    def add(access: RoadAccess | None) -> None:
        if access is not None:
            accesses.append(access)

    # Entire observation off-lane: possible waiting to enter.
    if len(segs) == 1 and not segs[0][0]:
        off_steps = segs[0][1]
        if len(off_steps) >= 2 and not _on_mapped_road(
            off_steps, any_dist, float(config.lane_boundary_m)
        ):
            finite_xy = xy[steps]
            disp = float(np.linalg.norm(finite_xy[-1] - finite_xy[0])) if len(finite_xy) >= 2 else 0.0
            if disp >= float(config.min_motion_m) - 1e-9:
                need_stop = max(1, int(round(config.stop_min_s / DT)))
                last_steps = off_steps[-need_stop:]
                stopped = bool(
                    len(last_steps) >= need_stop
                    and all(
                        np.isfinite(float(speed[t]))
                        and float(speed[t]) <= float(config.wait_speed_mps) + 1e-9
                        for t in last_steps
                    )
                )
                last_t = off_steps[-1]
                last_xy = xy[last_t]
                near_dist = float(travel_dist[last_t])
                target_lane = int(travel_lane[last_t])
                if stopped and target_lane >= 0 and near_dist <= float(config.waiting_max_lane_distance_m) + 1e-9:
                    lane_pts, _ = _lane_geometry(ctx, target_lane)
                    parallel = _parallel_to_lane(ctx, idx, off_steps[-10:], lane_pts, xy, config)
                    driveway_hit = _driveway_hit(index, xy[off_steps], config)
                    marker = _nearest_driveway(index, last_xy, config.waiting_exit_max_driveway_m)
                    heading_end = _heading_for_extension(
                        ctx, idx, _observed_points(xy, valid, off_steps[0], last_t), last_t
                    )
                    lane_geo = _wait_lane_geometry(ctx, target_lane, last_xy)
                    angle_to_lane = None
                    if lane_geo is not None:
                        lane_pts2, _lane_d, _s = lane_geo
                        prep = geometry.prepare_polyline(lane_pts2)
                        if prep is not None:
                            s_l, _d_l, closest_l, _tan_l = geometry.prepared_locate_full_many(
                                prep, last_xy.reshape(1, 2)
                            )
                            if np.isfinite(s_l[0]):
                                angle_to_lane = _turn_angle_to_point(
                                    heading_end, last_xy, closest_l[0]
                                )
                    toward = (
                        angle_to_lane is not None
                        and float(angle_to_lane) <= float(config.waiting_enter_max_angle_deg) + 1e-9
                    )
                    curb = (
                        parallel
                        and near_dist <= float(config.curb_max_offset_m) + 1e-9
                    )
                    approached = (
                        float(travel_dist[last_t])
                        <= float(travel_dist[off_steps[0]]) - float(config.waiting_enter_min_approach_m) + 1e-9
                    )
                    if approached and (driveway_hit or marker is not None or toward or curb):
                        dwell_s = _stop_duration_s(off_steps, speed, config.stop_speed_mps)
                        kind = _classify_kind(
                            driveway_hit=driveway_hit or marker is not None,
                            curb_stop=dwell_s >= float(config.stop_min_s) - 1e-9,
                            max_offset=float(np.nanmax(travel_dist[off_steps]))
                            if np.isfinite(travel_dist[off_steps]).any()
                            else 0.0,
                            parallel=parallel,
                            config=config,
                        )
                        route = _observed_route(xy, valid, off_steps[0], last_t)
                        heading = _heading_for_extension(ctx, idx, route, last_t)
                        if marker is not None and heading is not None:
                            centerline = _inferred_exit_centerline(
                                index, last_xy, heading, marker, config
                            )
                            ext = route_extension.extend_along(
                                route, float(heading), centerline, float(config.route_extension_m)
                            )
                            keep = np.ones(ext.shape[0], dtype=bool)
                            if ext.shape[0] > 1:
                                keep[1:] = np.linalg.norm(np.diff(ext, axis=0), axis=1) > 1e-6
                            route = np.asarray(ext[keep], dtype=np.float64)
                        else:
                            route = _extend_route_along_lane(
                                route, heading, lane_pts, config.route_extension_m
                            )
                        t_start = _motion_start(off_steps, speed, float(config.motion_speed_mps))
                        if route.shape[0] >= 2:
                            accesses.append(
                                RoadAccess(
                                    agent=idx,
                                    direction=RoadAccessDirection.ENTER,
                                    kind=kind,
                                    lane_id=target_lane,
                                    t_start=int(t_start),
                                    t_cross=None,
                                    t_end=int(last_t),
                                    route=route,
                                    intent_source=IntentSource.INFERRED,
                                    doubts=("waiting_at_end", "inferred_route"),
                                )
                            )
        return accesses

    # Entire observation on-lane: possible waiting to turn into a driveway.
    if len(segs) == 1 and segs[0][0]:
        on_steps = segs[0][1]
        if len(on_steps) >= 2:
            finite_xy = xy[steps]
            disp = float(np.linalg.norm(finite_xy[-1] - finite_xy[0])) if len(finite_xy) >= 2 else 0.0
            last_t = on_steps[-1]
            last_xy = xy[last_t]
            target_lane = int(lane_id[last_t]) if lane_id[last_t] >= 0 else int(travel_lane[last_t])
            marker = _nearest_driveway(index, last_xy, config.waiting_exit_max_driveway_m)
            if (
                disp >= float(config.min_motion_m) - 1e-9
                and marker is not None
                and target_lane >= 0
            ):
                need = max(1, int(round(config.stop_min_s / DT)))
                tail = on_steps[-need:]
                stopped = len(tail) >= need and all(
                    np.isfinite(float(speed[t]))
                    and float(speed[t]) <= float(config.wait_speed_mps) + 1e-9
                    for t in tail
                )
                if stopped:
                    heading = _heading_for_extension(
                        ctx, idx, _observed_points(xy, valid, on_steps[0], last_t), last_t
                    )
                    entry_pt = nearest_points(
                        Point(float(last_xy[0]), float(last_xy[1])), marker.polygon
                    )[1]
                    entry_xy = np.array([float(entry_pt.x), float(entry_pt.y)], dtype=np.float64)
                    turn_angle = _turn_angle_to_point(heading, last_xy, entry_xy)
                    # Must turn noticeably toward the driveway (not merely be
                    # stopped in the lane with a driveway ahead), and the
                    # driveway must be within reach.
                    angle_ok = (
                        turn_angle is not None
                        and float(config.waiting_exit_min_turn_deg) - 1e-9
                        <= float(turn_angle)
                        <= float(config.waiting_exit_max_angle_deg) + 1e-9
                    )
                    lane_pts_w, _ = _lane_geometry(ctx, target_lane)
                    lane_prep = geometry.prepare_polyline(lane_pts_w)
                    lateral_intent = False
                    if lane_prep is not None:
                        s_end, d_end = geometry.prepared_locate_sd(lane_prep, last_xy)
                        lane_h = geometry.prepared_heading(lane_prep, float(s_end)) if np.isfinite(s_end) else None
                        if np.isfinite(d_end) and abs(float(d_end)) >= float(config.waiting_exit_min_offset_m) - 1e-9:
                            lateral_intent = True
                        if heading is not None and lane_h is not None:
                            diff_h = abs(
                                float(
                                    np.degrees(
                                        ((heading - lane_h + np.pi) % (2.0 * np.pi)) - np.pi
                                    )
                                )
                            )
                            diff_h = min(diff_h, 180.0 - diff_h)
                            if diff_h >= float(config.waiting_exit_min_heading_deg) - 1e-9:
                                lateral_intent = True
                    if angle_ok and lateral_intent:
                        stop_start = _trailing_stop_start(
                            on_steps, speed, float(config.stop_speed_mps), float(config.stop_min_s)
                        )
                        t_start = int(stop_start) if stop_start is not None else int(on_steps[-1])
                        route = _observed_route(xy, valid, t_start, last_t)
                        heading = _heading_for_extension(ctx, idx, route, last_t)
                        centerline = _inferred_exit_centerline(
                            index, last_xy, heading, marker, config
                        )
                        if heading is not None and centerline.shape[0] >= 2:
                            ext = route_extension.extend_along(
                                route, float(heading), centerline, float(config.route_extension_m)
                            )
                            keep = np.ones(ext.shape[0], dtype=bool)
                            if ext.shape[0] > 1:
                                keep[1:] = np.linalg.norm(np.diff(ext, axis=0), axis=1) > 1e-6
                            route = np.asarray(ext[keep], dtype=np.float64)
                        else:
                            route = route_extension.straight_on(
                                route, float(heading or 0.0), float(config.route_extension_m)
                            )
                        if route.shape[0] >= 2:
                            accesses.append(
                                RoadAccess(
                                    agent=idx,
                                    direction=RoadAccessDirection.EXIT,
                                    kind=RoadAccessKind.DRIVEWAY,
                                    lane_id=target_lane,
                                    t_start=int(t_start),
                                    t_cross=None,
                                    t_end=int(last_t),
                                    route=route,
                                    intent_source=IntentSource.INFERRED,
                                    doubts=("waiting_at_end", "inferred_route"),
                                )
                            )
        return accesses

    # Alternating on/off runs.
    n_segs = len(segs)
    for si, (is_on, seg_steps) in enumerate(segs):
        if is_on:
            continue
        before_steps = segs[si - 1][1] if si > 0 else None
        after_steps = segs[si + 1][1] if si + 1 < n_segs else None
        off_steps = seg_steps
        max_dist = (
            float(np.nanmax(travel_dist[off_steps]))
            if np.isfinite(travel_dist[off_steps]).any()
            else float("inf")
        )
        dwell_s = _stop_duration_s(off_steps, speed, float(config.stop_speed_mps))
        full_dw = np.asarray(
            [xy[t] for t in off_steps if np.isfinite(xy[t]).all()], dtype=np.float64
        )
        driveway_hit = _driveway_hit(index, full_dw, config)
        mapped_road = _on_mapped_road(off_steps, any_dist, float(config.lane_boundary_m))
        if mapped_road and not driveway_hit:
            continue
        if before_steps is not None and after_steps is not None:
            # Bracketed excursion: missing connector / matcher gap unless it
            # really left the road (driveway, stop, or deep off-road beyond a
            # road edge).
            before_lane = int(lane_id[before_steps[-1]]) if lane_id[before_steps[-1]] >= 0 else int(travel_lane[before_steps[-1]])
            after_lane = int(lane_id[after_steps[0]]) if lane_id[after_steps[0]] >= 0 else before_lane
            deep_outside = False
            if max_dist >= config.deep_excursion_m:
                late_steps = off_steps[len(off_steps) // 2 :]
                deep_outside = _outside_road_edge(
                    ctx, index, before_lane,
                    np.asarray(
                        [xy[t] for t in late_steps if np.isfinite(xy[t]).all()],
                        dtype=np.float64,
                    ),
                    config,
                )
            if not (driveway_hit or deep_outside):
                continue
            add(
                _make_exit(
                    ctx, idx, index, valid, xy, lane_dist, travel_dist, speed,
                    before_steps, off_steps, before_lane, config,
                    extra_doubts=("reentered_road",),
                )
            )
            enter_end = _settle_step(after_steps, lane_dist, config)
            add(
                _make_enter(
                    ctx, idx, index, valid, xy, after_lane, off_steps,
                    int(after_steps[0]), enter_end, lane_dist, travel_dist, speed, config,
                    waiting=False, extra_doubts=("reentered_road",),
                )
            )
            continue

        if after_steps is not None:
            # Off-road -> lane (entry).
            lane_at_entry = int(lane_id[after_steps[0]]) if lane_id[after_steps[0]] >= 0 else -1
            if lane_at_entry < 0:
                for t in after_steps[:5]:
                    if lane_id[t] >= 0:
                        lane_at_entry = int(lane_id[t])
                        break
            if lane_at_entry < 0:
                lane_at_entry = int(travel_lane[off_steps[-1]])
            near_start = _entry_near_lane_start(ctx, lane_at_entry, xy[after_steps[0]], config)
            first_valid = int(steps[0])
            first_speed = float(speed[first_valid]) if np.isfinite(speed[first_valid]) else 0.0
            fast_start = off_steps[0] == first_valid and first_speed > float(config.fast_entry_speed_mps) + 1e-9
            genuine = (
                driveway_hit
                or dwell_s >= config.stop_min_s - 1e-9
                or (
                    max_dist >= config.parking_lot_min_offset_m - 1e-9
                    and not near_start
                    and not fast_start
                )
            )
            if genuine:
                t_end = _settle_step(after_steps, lane_dist, config)
                add(
                    _make_enter(
                        ctx, idx, index, valid, xy, lane_at_entry, off_steps,
                        int(after_steps[0]), t_end, lane_dist, travel_dist, speed, config,
                        waiting=False,
                    )
                )
            continue

        if before_steps is not None:
            # Lane -> off-road (exit).
            lane_at_exit = int(lane_id[before_steps[-1]]) if lane_id[before_steps[-1]] >= 0 else -1
            if lane_at_exit < 0:
                for t in reversed(before_steps[-5:]):
                    if lane_id[t] >= 0:
                        lane_at_exit = int(lane_id[t])
                        break
            if lane_at_exit < 0:
                lane_at_exit = int(travel_lane[off_steps[0]])
            trailing_stop = _trailing_stop_start(
                off_steps, speed, float(config.stop_speed_mps), float(config.stop_min_s)
            )
            outside = False
            if (
                not (driveway_hit or trailing_stop is not None)
                and max_dist >= config.parking_lot_min_offset_m - 1e-9
            ):
                late_steps = off_steps[len(off_steps) // 2 :]
                outside = _outside_road_edge(
                    ctx, index, lane_at_exit,
                    np.asarray([xy[t] for t in late_steps if np.isfinite(xy[t]).all()], dtype=np.float64),
                    config,
                )
            genuine = (
                driveway_hit
                or trailing_stop is not None
                or (max_dist >= config.parking_lot_min_offset_m - 1e-9 and outside)
            )
            if genuine:
                add(
                    _make_exit(
                        ctx, idx, index, valid, xy, lane_dist, travel_dist, speed,
                        before_steps, off_steps, lane_at_exit, config,
                    )
                )
            continue
    return accesses


def _settle_step(
    on_steps: list[int], lane_dist: np.ndarray, config: RoadAccessConfig
) -> int:
    for t in on_steps:
        if float(lane_dist[t]) <= float(config.settled_offset_m) + 1e-9:
            return int(t)
    return int(on_steps[-1])


def _screen_candidates_all(
    ctx: ScenarioContext, index: _RoadIndex, config: RoadAccessConfig
) -> frozenset[int]:
    """Screen every vehicle in the scene with one batched lane query."""
    interp = ctx.interp
    scenario = ctx.scenario
    agents = scenario.agents
    valid_all = np.asarray(interp.valid, dtype=bool) & np.isfinite(interp.xy).all(axis=-1)
    speed_all = np.asarray(np.linalg.norm(np.asarray(interp.vel, dtype=np.float32), axis=-1), dtype=np.float64)
    boundary = float(config.lane_boundary_m)
    upper = float(config.waiting_max_lane_distance_m + 0.5 * config.sample_step_m)
    need = max(1, int(config.min_offroad_obs))
    entries: list[tuple[int, np.ndarray, int, int]] = []
    chunks: list[np.ndarray] = []
    offset = 0
    for idx in range(len(agents.ids)):
        if int(agents.types[idx]) != int(AgentType.VEHICLE):
            continue
        valid = valid_all[idx]
        steps = np.flatnonzero(valid)
        if steps.size < 2:
            continue
        if float(np.nanmax(speed_all[idx, steps])) <= float(config.motion_speed_mps) + 1e-9:
            continue
        pts = np.asarray(interp.xy[idx, steps], dtype=np.float64)
        chunks.append(pts)
        entries.append((int(idx), steps, offset, offset + pts.shape[0]))
        offset += pts.shape[0]
    if not chunks or index.tree is None or index.sample_lanes.size == 0:
        return frozenset()
    all_pts = np.concatenate(chunks, axis=0)
    try:
        dists, _ = index.tree.query(all_pts, k=1, distance_upper_bound=upper)
    except Exception:
        return frozenset()
    approx_all = np.asarray(dists, dtype=np.float64).reshape(-1)
    candidates: set[int] = set()
    margin = float(config.waiting_exit_max_driveway_m)
    win = max(1, int(round(float(config.stop_min_s) / DT)))
    dw_bounds = [dw.bounds for dw in index.driveways] if index.driveways else []
    for idx, steps, lo, hi in entries:
        approx = approx_all[lo:hi]
        finite_mask = np.isfinite(approx)
        if bool(np.any(finite_mask)):
            offish = np.zeros(N_STEPS, dtype=bool)
            offish[steps[finite_mask]] = approx[finite_mask] > boundary
            off_positions = np.flatnonzero(offish)
            if off_positions.size >= need:
                ts = off_positions.astype(np.int64)
                if bool(np.any(ts[need - 1 :] - ts[: -(need - 1)] == need - 1)):
                    candidates.add(idx)
                    continue
        if not dw_bounds:
            continue
        last_t = int(steps[-1])
        lo_t = max(int(steps[0]), last_t - win + 1)
        recent = steps[steps >= lo_t]
        if recent.size < win:
            continue
        sp = speed_all[idx]
        if not bool(np.all(np.isfinite(sp[recent])) and np.all(sp[recent] <= float(config.wait_speed_mps) + 1e-9)):
            continue
        pts = all_pts[lo:hi]
        minx, miny = float(pts[:, 0].min()), float(pts[:, 1].min())
        maxx, maxy = float(pts[:, 0].max()), float(pts[:, 1].max())
        for bx0, by0, bx1, by1 in dw_bounds:
            if bx1 < minx - margin or bx0 > maxx + margin or by1 < miny - margin or by0 > maxy + margin:
                continue
            candidates.add(idx)
            break
    return frozenset(candidates)


# ---------------------------------------------------------------------------
# Public API


def find_road_accesses(
    ctx: ScenarioContext,
    agent: int,
    config: RoadAccessConfig = DEFAULT_CONFIG,
) -> list[RoadAccess]:
    """Road accesses of one vehicle, in time order (cached per agent)."""
    idx = int(agent)
    cached = ctx.memo(
        ("maneuvers.road_access.agent", idx, config),
        lambda: _find_accesses(ctx, idx, config),
    )
    return list(cached)


def find_all_road_accesses(
    ctx: ScenarioContext,
    config: RoadAccessConfig = DEFAULT_CONFIG,
) -> dict[int, list[RoadAccess]]:
    """Road accesses of every vehicle in the scene (cached)."""

    def build() -> dict[int, list[RoadAccess]]:
        out: dict[int, list[RoadAccess]] = {}
        index = _road_index(ctx, config)
        candidates = _screen_candidates_all(ctx, index, config)
        for idx in sorted(candidates):
            found = _analyze_vehicle(ctx, int(idx), config)
            # Store under the per-agent memo key as well so a later
            # ``find_road_accesses`` call reuses the answer.
            cached = ctx.memo(
                ("maneuvers.road_access.agent", int(idx), config),
                lambda result=tuple(found): result,
            )
            if cached:
                out[int(idx)] = list(cached)
        return out

    cached = ctx.memo(("maneuvers.road_access.all", config), build)
    return {int(k): list(v) for k, v in cached.items()}


__all__ = [
    "DEFAULT_CONFIG",
    "RoadAccess",
    "RoadAccessConfig",
    "RoadAccessDirection",
    "RoadAccessKind",
    "find_all_road_accesses",
    "find_road_accesses",
]
