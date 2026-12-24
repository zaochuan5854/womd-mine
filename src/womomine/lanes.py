"""Lane graph, lane matching (HMM + Viterbi), and future path candidates.

Implements the T2 public interface from ``docs/architecture.md``:

- :class:`LaneGraph`
- :func:`match_lanes` -> :class:`LaneTrack`
- :func:`future_paths` -> list[:class:`CandidatePath`]

Conventions: coordinates are metres in the scenario-local frame, headings are
radians counter-clockwise from +X, and time is step index 0..90 at 10 Hz.

``LaneTrack`` arrays have shape (91,).  Times missing for more than 0.5 s or not
assigned to a lane have ``lane_id = -1`` and NaN for ``s``, ``d`` and
``heading_error``.  ``LaneTrack.sequence`` is the full inclusive run-length
encoding of ``lane_id`` over steps 0..90, including off-lane (``-1``) runs.

``CandidatePath`` keeps the documented fields and adds a defaulted
``truncated`` flag so callers can see when the branching cap cut generation
short.
"""

from __future__ import annotations

import weakref
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from womomine import geometry, kernels, kinematics, route_extension
from womomine.types import AgentType, Lane, LaneType, MapData, Scenario

N_STEPS = 91
# A cyclist at a larger angle to a lane is crossing it, not riding along it.
CYCLIST_ALONG_LANE_MAX_RAD = np.deg2rad(45.0)
DT = 0.1
TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# Public data types


class TurnType(StrEnum):
    STRAIGHT = "STRAIGHT"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UTURN = "UTURN"


@dataclass
class CandidatePath:
    points: np.ndarray  # (P,2) polyline from the current position forward
    lane_ids: list[int]  # lanes traversed; empty for an off-lane straight extension
    source: Literal["observed", "lane", "straight"]
    truncated: bool = False


@dataclass
class MergePoint:
    """A B2 merge candidate outside intersections.

    ``lane_id`` is the downstream lane receiving the approaches, ``xy`` / ``s``
    locate the merge on that lane (its start point), and ``approach_lane_ids``
    are the predecessor lanes whose headings differ by less than the configured
    threshold and which actually approach from laterally separated positions.
    """

    lane_id: int
    approach_lane_ids: tuple[int, ...]
    xy: np.ndarray  # (2,)
    s: float


@dataclass
class LaneTrack:
    lane_id: np.ndarray  # (91,) int64; -1 outside lanes / long gaps
    s: np.ndarray  # (91,) float32; arclength on the assigned lane
    d: np.ndarray  # (91,) float32; signed lateral offset, left positive
    heading_error: np.ndarray  # (91,) float32; agent heading - lane heading
    sequence: list[tuple[int, int, int]]  # (lane_id, start, end), inclusive


@dataclass(frozen=True)
class LaneMatchConfig:
    """Initial values for the HMM lane matcher (tuned on training only)."""

    candidate_radius_m: float = 5.0
    candidate_heading_gate_rad: float = np.deg2rad(75.0)
    sample_step_m: float = 1.5
    max_gap_s: float = 0.5  # kinematics interpolation limit
    # Emission tolerances. Turning lanes allow a wider lateral/heading error:
    # real turning vehicles cut corners and deviate visibly from the centerline.
    sigma_d_straight_m: float = 1.0
    sigma_d_turn_m: float = 2.2
    sigma_h_straight_rad: float = 0.35  # ~20 deg
    sigma_h_turn_rad: float = 0.65  # ~37 deg
    turn_lane_angle_rad: float = np.deg2rad(20.0)
    off_lane_loglike: float = -2.5
    # Transition weights (converted to log weights).
    w_same: float = 1.0
    w_successor: float = 1.0
    w_predecessor: float = 0.5
    w_adjacent: float = 0.3
    w_adjacent_successor: float = 0.25  # successor of an adjacent lane
    w_successor_adjacent: float = 0.25  # adjacent of a successor lane
    w_disconnected: float = 0.001
    w_off_stay: float = 1.0
    w_off_enter: float = 0.05  # lane -> off lane
    w_off_exit: float = 0.10  # off lane -> lane
    # Drop candidate states whose emission is worse than the off-lane state by
    # more than this margin: paying one off-lane entry/exit is cheaper than
    # carrying such a state through Viterbi.  This only removes states that can
    # never improve the best path relative to the off-lane excursion.
    viterbi_prune_margin: float = 15.0
    # Optional penalty when a genuine turning connector has the opposite turn
    # sign to the observed local heading change (e.g. a vehicle turning right
    # while a left-turn connector is geometrically nearby).  0 disables it.
    turn_sign_penalty: float = 3.0
    turn_sign_min_lane_turn_rad: float = np.deg2rad(40.0)
    turn_sign_min_observed_rad: float = np.deg2rad(20.0)
    turn_sign_window_s: float = 1.5


@dataclass(frozen=True)
class LaneGraphConfig:
    """Thresholds with units for map-topology interpretation."""

    straight_max_rad: float = np.deg2rad(30.0)
    uturn_min_rad: float = np.deg2rad(150.0)
    intersection_divergence_rad: float = np.deg2rad(30.0)
    intersection_endpoint_margin_m: float = 0.75
    intersection_chain_max_m: float = 80.0
    # Merge candidates (B2).
    merge_heading_max_rad: float = np.deg2rad(30.0)
    merge_min_lateral_sep_m: float = 2.0
    merge_check_min_m: float = 10.0
    merge_check_max_m: float = 50.0
    merge_check_step_m: float = 5.0
    merge_max_upstream_hops: int = 4
    # Future path branching caps.
    future_max_paths: int = 8
    future_max_depth: int = 40
    future_max_lane_segments: int = 60
    future_sample_step_m: float = 2.0


DEFAULT_MATCH_CONFIG = LaneMatchConfig()
DEFAULT_GRAPH_CONFIG = LaneGraphConfig()


# ---------------------------------------------------------------------------
# Small geometry helpers


def _wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    return (a + np.pi) % TWO_PI - np.pi


def _classify_turn(angle: float, config: LaneGraphConfig) -> TurnType:
    if abs(angle) >= config.uturn_min_rad:
        return TurnType.UTURN
    if abs(angle) < config.straight_max_rad:
        return TurnType.STRAIGHT
    return TurnType.LEFT if angle > 0.0 else TurnType.RIGHT


@dataclass
class _LaneGeom:
    lane_id: int
    points: np.ndarray  # (P,2) float64
    cum: np.ndarray  # (P,)
    seg_vec: np.ndarray  # (S,2)
    seg_len: np.ndarray  # (S,)
    seg_unit: np.ndarray  # (S,2)
    seg_heading: np.ndarray  # (S,)
    l2: np.ndarray  # (S,)
    total_len: float
    own_turn: float
    lane_type: int


def _build_geom(lane_id: int, lane: Lane) -> _LaneGeom:
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    if len(pts) >= 2:
        seg = np.diff(pts, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        good = seg_len > 1e-9
        unit = np.zeros_like(seg)
        unit[good] = seg[good] / seg_len[good, None]
        heading = np.zeros(len(seg), dtype=np.float64)
        heading[good] = np.arctan2(seg[good, 1], seg[good, 0])
        cumulative = np.concatenate(([0.0], np.cumsum(seg_len)))
        total = float(cumulative[-1])
        good_heading = heading[good]
        own_turn = (
            float(np.sum(_wrap_angle(np.diff(good_heading))))
            if len(good_heading) >= 2
            else 0.0
        )
        return _LaneGeom(
            lane_id=lane_id,
            points=pts,
            cum=cumulative,
            seg_vec=seg,
            seg_len=seg_len,
            seg_unit=unit,
            seg_heading=heading,
            l2=seg_len * seg_len,
            total_len=total,
            own_turn=own_turn,
            lane_type=int(lane.type),
        )
    n = len(pts)
    return _LaneGeom(
        lane_id=lane_id,
        points=pts,
        cum=np.zeros(n, dtype=np.float64),
        seg_vec=np.zeros((0, 2), dtype=np.float64),
        seg_len=np.zeros(0, dtype=np.float64),
        seg_unit=np.zeros((0, 2), dtype=np.float64),
        seg_heading=np.zeros(0, dtype=np.float64),
        l2=np.zeros(0, dtype=np.float64),
        total_len=0.0,
        own_turn=0.0,
        lane_type=int(lane.type),
    )


class _UnionFind:
    __slots__ = ("parent",)

    def __init__(self, items: Iterable[int]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: int) -> int:
        parent = self.parent
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != item:
            nxt = parent[item]
            parent[item] = root
            item = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


# ---------------------------------------------------------------------------
# LaneGraph


class LaneGraph:
    def __init__(self, map_data: MapData, config: LaneGraphConfig | None = None) -> None:
        self.map = map_data
        self.config = DEFAULT_GRAPH_CONFIG if config is None else config
        self._lanes: dict[int, Lane] = map_data.lanes
        self._lane_ids = tuple(int(k) for k in self._lanes)
        self._lane_idx = {lid: i for i, lid in enumerate(self._lane_ids)}
        self._dense_lane_ids = np.asarray(self._lane_ids, dtype=np.int64)
        self._dense_is_bike = np.asarray(
            [
                int(lane.type) == int(LaneType.BIKE_LANE)
                for lane in self._lanes.values()
            ],
            dtype=np.bool_,
        )

        # Compact adjacency (tuples + frozensets for fast membership tests).
        succ: dict[int, tuple[int, ...]] = {}
        pred: dict[int, tuple[int, ...]] = {}
        adj: dict[int, tuple[int, ...]] = {}
        lane_types: dict[int, int] = {}
        for lane_id, lane in self._lanes.items():
            lid = int(lane_id)
            lane_types[lid] = int(lane.type)
            succ[lid] = tuple(
                int(v) for v in lane.exit_lanes if int(v) in self._lanes and int(v) != lid
            )
            pred[lid] = tuple(
                int(v) for v in lane.entry_lanes if int(v) in self._lanes and int(v) != lid
            )
            nbrs: list[int] = []
            for nb in (*lane.left_neighbors, *lane.right_neighbors):
                nid = int(nb.lane_id)
                if nid in self._lanes and nid != lid and nid not in nbrs:
                    nbrs.append(nid)
            adj[lid] = tuple(nbrs)
        self._succ = succ
        self._pred = pred
        self._adj = adj
        self._succ_set = {k: frozenset(v) for k, v in succ.items()}
        self._pred_set = {k: frozenset(v) for k, v in pred.items()}
        self._adj_set = {k: frozenset(v) for k, v in adj.items()}
        self._lane_type = lane_types

        # Lazy per-lane geometry and flattened segments.
        self._geom: dict[int, _LaneGeom] = {}
        self._segs_ready = False
        self._seg_s0 = np.zeros((0, 2), dtype=np.float64)
        self._seg_s1 = np.zeros((0, 2), dtype=np.float64)
        self._seg_vec = np.zeros((0, 2), dtype=np.float64)
        self._seg_len = np.zeros(0, dtype=np.float64)
        self._seg_l2 = np.zeros(0, dtype=np.float64)
        self._seg_unit = np.zeros((0, 2), dtype=np.float64)
        self._seg_heading = np.zeros(0, dtype=np.float64)
        self._seg_cum_start = np.zeros(0, dtype=np.float64)
        self._seg_lane_idx = np.zeros(0, dtype=np.int64)
        self._seg_lane_id = np.zeros(0, dtype=np.int64)
        self._lane_seg_start = np.zeros(0, dtype=np.int64)
        self._lane_seg_count = np.zeros(0, dtype=np.int64)
        self._lane_seg_padded = np.zeros((0, 0), dtype=np.int64)
        self._lane_total_len = np.zeros(0, dtype=np.float64)
        self._lane_own_turn = np.zeros(0, dtype=np.float64)
        self._lane_start = np.zeros((0, 2), dtype=np.float64)
        self._lane_end = np.zeros((0, 2), dtype=np.float64)
        self._sample_lane_idx = np.zeros(0, dtype=np.int64)
        self._sample_is_bike = np.zeros(0, dtype=np.bool_)

        # Spatial index built eagerly from raw map centerlines.
        self._build_spatial_index()

        # Lazily computed topology / turn information.
        self._groups_ready = False
        self._intersection_groups: dict[int, int] = {}
        self._turn_cache: dict[int, TurnType] = {}
        self._merge_points_cache: list[MergePoint] | None = None

    # ------------------------------------------------------------------
    # Lazy geometry

    def _get_geom(self, lane_id: int) -> _LaneGeom:
        lid = int(lane_id)
        geom = self._geom.get(lid)
        if geom is None:
            lane = self._lanes.get(lid)
            if lane is None:
                raise KeyError(lane_id)
            geom = _build_geom(lid, lane)
            self._geom[lid] = geom
        return geom

    def _ensure_segments(self) -> None:
        """Build flattened segment tables for all lanes (lazy, cached)."""
        if self._segs_ready:
            return
        K = len(self._lane_ids)
        s0_parts: list[np.ndarray] = []
        s1_parts: list[np.ndarray] = []
        lane_idx_parts: list[np.ndarray] = []
        starts = np.full((K, 2), np.nan, dtype=np.float64)
        ends = np.full((K, 2), np.nan, dtype=np.float64)
        for idx, lid in enumerate(self._lane_ids):
            pts = np.asarray(self._lanes[lid].centerline, dtype=np.float64).reshape(-1, 2)
            if len(pts) == 0:
                continue
            starts[idx] = pts[0]
            ends[idx] = pts[-1]
            if len(pts) >= 2:
                s0_parts.append(pts[:-1])
                s1_parts.append(pts[1:])
                lane_idx_parts.append(np.full(len(pts) - 1, idx, dtype=np.int64))
        self._lane_start = starts
        self._lane_end = ends
        if s0_parts:
            s0 = np.concatenate(s0_parts, axis=0)
            s1 = np.concatenate(s1_parts, axis=0)
            lane_idx_arr = np.concatenate(lane_idx_parts, axis=0)
            vec = s1 - s0
            seg_len = np.linalg.norm(vec, axis=1)
            good = seg_len > 1e-9
            s0 = s0[good]
            s1 = s1[good]
            vec = vec[good]
            seg_len = seg_len[good]
            lane_idx_arr = lane_idx_arr[good]
            seg_counts = np.bincount(lane_idx_arr, minlength=K).astype(np.int64)
            seg_starts = np.zeros(K, dtype=np.int64)
            if K > 1:
                seg_starts[1:] = np.cumsum(seg_counts)[:-1]
        else:
            s0 = np.zeros((0, 2), dtype=np.float64)
            s1 = np.zeros((0, 2), dtype=np.float64)
            vec = np.zeros((0, 2), dtype=np.float64)
            seg_len = np.zeros(0, dtype=np.float64)
            lane_idx_arr = np.zeros(0, dtype=np.int64)
            seg_counts = np.zeros(K, dtype=np.int64)
            seg_starts = np.zeros(K, dtype=np.int64)
        self._lane_seg_start = seg_starts
        self._lane_seg_count = seg_counts
        if len(s0):
            lane_id_arr = np.asarray(self._lane_ids, dtype=np.int64)[lane_idx_arr]
            l2 = seg_len * seg_len
            unit = vec / seg_len[:, None]
            heading = np.arctan2(vec[:, 1], vec[:, 0])
            global_cum = np.concatenate(([0.0], np.cumsum(seg_len)))
            lane_base_cum = global_cum[seg_starts][lane_idx_arr]
            cum_start = global_cum[:-1] - lane_base_cum
            delta = np.zeros(len(s0), dtype=np.float64)
            if len(s0) >= 2:
                delta[1:] = _wrap_angle(np.diff(heading))
            is_first = np.r_[True, lane_idx_arr[1:] != lane_idx_arr[:-1]]
            delta[is_first] = 0.0
            own_turn = np.bincount(lane_idx_arr, weights=delta, minlength=K)
            total_len = np.bincount(lane_idx_arr, weights=seg_len, minlength=K)
            self._seg_s0 = s0
            self._seg_s1 = s1
            self._seg_vec = vec
            self._seg_len = seg_len
            self._seg_l2 = l2
            self._seg_unit = unit
            self._seg_heading = heading
            self._seg_cum_start = cum_start
            self._seg_lane_idx = lane_idx_arr
            self._seg_lane_id = lane_id_arr
            self._lane_total_len = total_len
            self._lane_own_turn = own_turn
        else:
            self._seg_s0 = np.zeros((0, 2), dtype=np.float64)
            self._seg_s1 = np.zeros((0, 2), dtype=np.float64)
            self._seg_vec = np.zeros((0, 2), dtype=np.float64)
            self._seg_len = np.zeros(0, dtype=np.float64)
            self._seg_l2 = np.zeros(0, dtype=np.float64)
            self._seg_unit = np.zeros((0, 2), dtype=np.float64)
            self._seg_heading = np.zeros(0, dtype=np.float64)
            self._seg_cum_start = np.zeros(0, dtype=np.float64)
            self._seg_lane_idx = np.zeros(0, dtype=np.int64)
            self._seg_lane_id = np.zeros(0, dtype=np.int64)
            self._lane_total_len = np.zeros(K, dtype=np.float64)
            self._lane_own_turn = np.zeros(K, dtype=np.float64)
        max_seg = int(seg_counts.max()) if K else 0
        if max_seg > 0:
            cols = np.arange(max_seg, dtype=np.int64)[None, :]
            valid = cols < seg_counts[:, None]
            padded = seg_starts[:, None] + cols
            self._lane_seg_padded = np.where(valid, padded, 0)
        else:
            self._lane_seg_padded = np.zeros((K, 0), dtype=np.int64)
        self._segs_ready = True

    # Back-compat alias used by topology code.
    def _ensure_segment_arrays(self) -> None:
        self._ensure_segments()

    # ------------------------------------------------------------------
    # Spatial index

    def _build_spatial_index(self) -> None:
        step = max(float(DEFAULT_MATCH_CONFIG.sample_step_m), 0.1)
        s0_parts: list[np.ndarray] = []
        s1_parts: list[np.ndarray] = []
        lane_parts: list[np.ndarray] = []
        point_lanes: list[int] = []
        point_xy: list[np.ndarray] = []
        for lane_id, lane in self._lanes.items():
            lid = int(lane_id)
            pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
            if len(pts) >= 2:
                s0_parts.append(pts[:-1])
                s1_parts.append(pts[1:])
                lane_parts.append(np.full(len(pts) - 1, lid, dtype=np.int64))
            elif len(pts) == 1:
                point_lanes.append(lid)
                point_xy.append(pts[0])
        if not s0_parts and not point_xy:
            self._sample_tree = None
            self._sample_lane = np.zeros(0, dtype=np.int64)
            self._sample_lane_idx = np.zeros(0, dtype=np.int64)
            self._sample_is_bike = np.zeros(0, dtype=np.bool_)
            self._sample_heading = np.zeros(0, dtype=np.float64)
            self._sample_step = step
            return
        pts_list: list[np.ndarray] = []
        lanes_list: list[np.ndarray] = []
        headings_list: list[np.ndarray] = []
        if s0_parts:
            s0 = np.concatenate(s0_parts, axis=0)
            s1 = np.concatenate(s1_parts, axis=0)
            lane_arr = np.concatenate(lane_parts, axis=0)
            vec = s1 - s0
            lengths = np.linalg.norm(vec, axis=1)
            seg_heading = np.arctan2(vec[:, 1], vec[:, 0])
            n = np.maximum(1, np.ceil(lengths / step).astype(np.int64))
            total_samples = int(n.sum())
            if total_samples:
                seg_ids = np.repeat(np.arange(len(n), dtype=np.int64), n)
                starts = np.repeat(np.cumsum(n) - n, n)
                ks = np.arange(total_samples, dtype=np.int64) - starts
                order = np.lexsort((seg_ids, ks))
                seg_ids = seg_ids[order]
                ks = ks[order]
                frac = (ks + 0.5) / n[seg_ids]
                a = s0[seg_ids]
                b = s1[seg_ids]
                pts_list.append(a + frac[:, None] * (b - a))
                lanes_list.append(lane_arr[seg_ids])
                headings_list.append(seg_heading[seg_ids])
        if point_xy:
            pts_list.append(np.asarray(point_xy, dtype=np.float64))
            lanes_list.append(np.asarray(point_lanes, dtype=np.int64))
            headings_list.append(np.full(len(point_xy), np.nan, dtype=np.float64))
        if not pts_list:
            self._sample_tree = None
            self._sample_lane = np.zeros(0, dtype=np.int64)
            self._sample_lane_idx = np.zeros(0, dtype=np.int64)
            self._sample_is_bike = np.zeros(0, dtype=np.bool_)
            self._sample_heading = np.zeros(0, dtype=np.float64)
            self._sample_step = step
            return
        samples = np.concatenate(pts_list, axis=0)
        sample_lanes = np.concatenate(lanes_list, axis=0)
        self._sample_tree = cKDTree(samples)
        self._sample_lane = sample_lanes
        dense_order = np.argsort(self._dense_lane_ids)
        dense_sorted_ids = self._dense_lane_ids[dense_order]
        pos = np.searchsorted(dense_sorted_ids, sample_lanes)
        self._sample_lane_idx = dense_order[pos]
        self._sample_is_bike = self._dense_is_bike[self._sample_lane_idx]
        self._sample_heading = np.concatenate(headings_list, axis=0)
        self._sample_step = step

    # ------------------------------------------------------------------
    # Geometry methods

    def project(self, lane_id: int, xy: np.ndarray | Iterable[float]) -> tuple[float, float]:
        geom = self._get_geom(lane_id)
        target = np.asarray(xy, dtype=np.float64).reshape(2)
        if len(geom.points) == 0:
            return float("nan"), float("nan")
        if len(geom.points) == 1:
            return 0.0, 0.0
        delta = target[None, :] - geom.points[:-1]
        t = np.sum(delta * geom.seg_vec, axis=1) / np.maximum(geom.l2, 1e-18)
        t = np.clip(t, 0.0, 1.0)
        closest = geom.points[:-1] + t[:, None] * geom.seg_vec
        diff = target[None, :] - closest
        dist2 = np.sum(diff * diff, axis=1)
        j = int(np.argmin(dist2))
        unit = geom.seg_unit[j]
        d = float(unit[0] * diff[j, 1] - unit[1] * diff[j, 0])
        s = float(geom.cum[j] + t[j] * geom.seg_len[j])
        return s, d

    def point_at(self, lane_id: int, s: float) -> tuple[np.ndarray, float]:
        geom = self._get_geom(lane_id)
        if len(geom.points) == 0:
            return np.full(2, np.nan, dtype=np.float64), float("nan")
        if len(geom.points) == 1:
            return geom.points[0].copy(), 0.0
        s_val = float(s)
        seg_i = int(np.searchsorted(geom.cum, s_val, side="right") - 1)
        seg_i = min(max(seg_i, 0), len(geom.seg_vec) - 1)
        local = s_val - float(geom.cum[seg_i])
        xy = geom.points[seg_i] + local * geom.seg_unit[seg_i]
        heading = float(geom.seg_heading[seg_i])
        if geom.seg_len[seg_i] <= 1e-12:
            good = geom.seg_len > 1e-9
            if np.any(good):
                heading = float(geom.seg_heading[np.flatnonzero(good)[0]])
        return xy, heading

    def _project_subset_to_lane(
        self, geom: _LaneGeom, xy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project points (T,2) onto one lane -> (s, d, dist, heading)."""
        T = len(xy)
        if len(geom.points) == 0:
            nan = np.full(T, np.nan, dtype=np.float64)
            return nan, nan.copy(), np.full(T, np.inf), nan.copy()
        if len(geom.points) == 1:
            dist = np.linalg.norm(xy - geom.points[0], axis=1)
            zeros = np.zeros(T, dtype=np.float64)
            return zeros, zeros.copy(), dist, zeros.copy()
        delta = xy[:, None, :] - geom.points[None, :-1, :]
        t = np.sum(delta * geom.seg_vec[None, :, :], axis=2) / np.maximum(
            geom.l2[None, :], 1e-18
        )
        t = np.clip(t, 0.0, 1.0)
        closest = geom.points[None, :-1, :] + t[:, :, None] * geom.seg_vec[None, :, :]
        diff = xy[:, None, :] - closest
        dist2 = np.sum(diff * diff, axis=2)
        j = np.argmin(dist2, axis=1)
        rows = np.arange(T)
        chosen_diff = diff[rows, j]
        chosen_unit = geom.seg_unit[j]
        d = chosen_unit[:, 0] * chosen_diff[:, 1] - chosen_unit[:, 1] * chosen_diff[:, 0]
        dist = np.sqrt(dist2[rows, j])
        s = geom.cum[j] + t[rows, j] * geom.seg_len[j]
        heading = geom.seg_heading[j]
        return s, d, dist, heading

    # ------------------------------------------------------------------
    # Map topology

    def _own_flow_direction(self, lane_id: int) -> float | None:
        lane = self._lanes.get(int(lane_id))
        if lane is None:
            return None
        pts = lane.centerline
        if len(pts) >= 2:
            d0 = float(pts[-1, 0]) - float(pts[0, 0])
            d1 = float(pts[-1, 1]) - float(pts[0, 1])
            if (d0 * d0 + d1 * d1) > 1e-12:
                return float(np.arctan2(d1, d0))
            for k in range(len(pts) - 1):
                d0 = float(pts[k + 1, 0]) - float(pts[k, 0])
                d1 = float(pts[k + 1, 1]) - float(pts[k, 1])
                if (d0 * d0 + d1 * d1) > 1e-12:
                    return float(np.arctan2(d1, d0))
        return None

    def _max_angle_difference(self, lane_ids: Iterable[int]) -> float:
        dirs = [d for lid in lane_ids if (d := self._own_flow_direction(lid)) is not None]
        if len(dirs) < 2:
            return 0.0
        best = 0.0
        for i in range(len(dirs)):
            for j in range(i + 1, len(dirs)):
                diff = abs(float(_wrap_angle(dirs[i] - dirs[j])))
                best = max(best, diff)
        return best

    def _find_crossing_pairs(self) -> set[tuple[int, int]]:
        """Interior geometric crossings/overlaps of lane centerlines."""
        self._ensure_segment_arrays()
        s0 = self._seg_s0
        s1 = self._seg_s1
        seg_lane_idx = self._seg_lane_idx
        seg_lane_id = self._seg_lane_id
        M = len(s0)
        if M == 0:
            return set()
        minx = np.minimum(s0[:, 0], s1[:, 0])
        maxx = np.maximum(s0[:, 0], s1[:, 0])
        miny = np.minimum(s0[:, 1], s1[:, 1])
        maxy = np.maximum(s0[:, 1], s1[:, 1])

        # Vectorised uniform-grid hashing of segment bboxes.
        cell = 3.0
        cx0 = np.floor(minx / cell).astype(np.int64)
        cx1 = np.floor(maxx / cell).astype(np.int64)
        cy0 = np.floor(miny / cell).astype(np.int64)
        cy1 = np.floor(maxy / cell).astype(np.int64)
        nx = cx1 - cx0 + 1
        ny = cy1 - cy0 + 1
        cnt = nx * ny
        total = int(cnt.sum())
        seg_idx = np.repeat(np.arange(M, dtype=np.int64), cnt)
        offsets = np.repeat(np.cumsum(cnt) - cnt, cnt)
        local = np.arange(total, dtype=np.int64) - offsets
        nx_r = nx[seg_idx]
        dx = local % nx_r
        dy = local // nx_r
        cell_key = (cx0[seg_idx] + dx) * 100000 + (cy0[seg_idx] + dy)
        order = np.argsort(cell_key)
        cell_sorted = cell_key[order]
        seg_sorted = seg_idx[order]
        starts = np.r_[0, np.flatnonzero(np.diff(cell_sorted)) + 1]
        ends = np.r_[starts[1:], total]
        lens = ends - starts
        max_len = int(lens.max())
        group_end_for_pos = np.repeat(ends, lens)
        pos = np.arange(total, dtype=np.int64)
        pi_parts: list[np.ndarray] = []
        pj_parts: list[np.ndarray] = []
        for d in range(1, max_len):
            mask = pos + d < group_end_for_pos
            if not np.any(mask):
                continue
            p = pos[mask]
            pi_parts.append(seg_sorted[mask])
            pj_parts.append(seg_sorted[p + d])
        if not pi_parts:
            return set()
        pi = np.concatenate(pi_parts)
        pj = np.concatenate(pj_parts)
        lo = np.minimum(pi, pj)
        hi = np.maximum(pi, pj)
        key = lo.astype(np.int64) * M + hi
        uniq = np.unique(key)
        lo = (uniq // M).astype(np.int64)
        hi = (uniq % M).astype(np.int64)

        # Different lanes and overlapping bboxes.
        diff_lane = seg_lane_idx[lo] != seg_lane_idx[hi]
        lo = lo[diff_lane]
        hi = hi[diff_lane]
        overlap = (
            (minx[lo] <= maxx[hi] + 1e-9)
            & (minx[hi] <= maxx[lo] + 1e-9)
            & (miny[lo] <= maxy[hi] + 1e-9)
            & (miny[hi] <= maxy[lo] + 1e-9)
        )
        lo = lo[overlap]
        hi = hi[overlap]
        if len(lo) == 0:
            return set()

        p = s0[lo]
        r = s1[lo] - p
        q = s0[hi]
        s = s1[hi] - q
        qmp = q - p
        denom = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
        eps = 1e-10
        nonparallel = np.abs(denom) > eps
        hit = np.zeros(len(lo), dtype=bool)
        t_all = np.zeros(len(lo), dtype=np.float64)
        if np.any(nonparallel):
            idx = np.flatnonzero(nonparallel)
            d = denom[idx]
            t = (qmp[idx, 0] * s[idx, 1] - qmp[idx, 1] * s[idx, 0]) / d
            u = (qmp[idx, 0] * r[idx, 1] - qmp[idx, 1] * r[idx, 0]) / d
            ok = (t >= -1e-9) & (t <= 1.0 + 1e-9) & (u >= -1e-9) & (u <= 1.0 + 1e-9)
            hit[idx[ok]] = True
            t_all[idx] = t
        parallel = ~nonparallel
        if np.any(parallel):
            idx = np.flatnonzero(parallel)
            rlen2 = np.maximum(np.sum(r[idx] * r[idx], axis=1), 1e-18)
            q0 = q[idx] - p[idx]
            q1 = s[idx] + q[idx] - p[idx]
            t0 = np.sum(q0 * r[idx], axis=1) / rlen2
            t1 = np.sum(q1 * r[idx], axis=1) / rlen2
            lo_t = np.maximum(0.0, np.minimum(t0, t1))
            hi_t = np.minimum(1.0, np.maximum(t0, t1))
            overlap_len = (hi_t - lo_t) * np.sqrt(rlen2)
            ok = overlap_len > 1.0
            hit[idx[ok]] = True
            t_all[idx[ok]] = 0.5 * (lo_t[ok] + hi_t[ok])
        if not np.any(hit):
            return set()
        lo = lo[hit]
        hi = hi[hit]
        t_hit = t_all[hit]
        inter = s0[lo] + t_hit[:, None] * (s1[lo] - s0[lo])
        li_idx = seg_lane_idx[lo]
        lj_idx = seg_lane_idx[hi]
        margin = self.config.intersection_endpoint_margin_m
        d_ends = np.minimum.reduce(
            [
                np.linalg.norm(inter - self._lane_start[li_idx], axis=1),
                np.linalg.norm(inter - self._lane_end[li_idx], axis=1),
                np.linalg.norm(inter - self._lane_start[lj_idx], axis=1),
                np.linalg.norm(inter - self._lane_end[lj_idx], axis=1),
            ]
        )
        keep = d_ends > margin
        if not np.any(keep):
            return set()
        li = seg_lane_id[lo[keep]]
        lj = seg_lane_id[hi[keep]]
        a = np.minimum(li, lj)
        b = np.maximum(li, lj)
        pairs = set()
        for aa, bb in zip(a.tolist(), b.tolist(), strict=True):
            if aa != bb:
                pairs.add((int(aa), int(bb)))
        return pairs

    def _ensure_groups(self) -> None:
        if self._groups_ready:
            return
        lane_ids = list(self._lane_ids)
        uf = _UnionFind(lane_ids)
        seeds: set[int] = set()
        for a, b in self._find_crossing_pairs():
            uf.union(a, b)
            seeds.add(a)
            seeds.add(b)

        threshold = self.config.intersection_divergence_rad
        for lid in lane_ids:
            succ = self._succ[lid]
            if len(succ) >= 2 and self._max_angle_difference(succ) >= threshold:
                seeds.update(succ)
                for sid in succ[1:]:
                    uf.union(succ[0], sid)
            pred = self._pred[lid]
            if len(pred) >= 2 and self._max_angle_difference(pred) >= threshold:
                seeds.update(pred)
                for pid in pred[1:]:
                    uf.union(pred[0], pid)

        # Directly adjacent seed connectors and siblings at the same node.
        for lid in list(seeds):
            for nxt in self._succ[lid]:
                if nxt in seeds:
                    uf.union(lid, nxt)
        for lid in lane_ids:
            succ_seed = [s for s in self._succ[lid] if s in seeds]
            if len(succ_seed) >= 2:
                for sid in succ_seed[1:]:
                    uf.union(succ_seed[0], sid)
            pred_seed = [p for p in self._pred[lid] if p in seeds]
            if len(pred_seed) >= 2:
                for pid in pred_seed[1:]:
                    uf.union(pred_seed[0], pid)

        marked: set[int] = set(seeds)
        # Include unmarked internal split/merge or chain lanes only when their
        # upstream and downstream connections already belong to the same local
        # group.  This attaches connector pieces without chaining separate
        # intersections together through ordinary road lanes.
        for _ in range(4):
            changed = False
            for lid in lane_ids:
                if lid in marked:
                    continue
                pred = self._pred[lid]
                succ = self._succ[lid]
                if not pred or not succ:
                    continue
                up = [p for p in pred if p in marked]
                down = [s_ for s_ in succ if s_ in marked]
                if not up or not down:
                    continue
                roots = {uf.find(x) for x in up + down}
                if len(roots) == 1:
                    marked.add(lid)
                    uf.union(lid, up[0])
                    changed = True
            if not changed:
                break

        roots_to_lanes: dict[int, list[int]] = defaultdict(list)
        for lid in marked:
            roots_to_lanes[uf.find(lid)].append(lid)
        group_lane_lists = sorted(roots_to_lanes.values(), key=lambda ls: min(ls))
        self._intersection_groups = {}
        for gid, ls in enumerate(group_lane_lists):
            for lid in ls:
                self._intersection_groups[lid] = gid
        self._groups_ready = True

    def _effective_turn_angle(self, lane_id: int, stack: set[int] | None = None) -> float:
        geometry = self._get_geom(lane_id)
        angle = geometry.own_turn
        if stack is None:
            stack = set()
        if lane_id in stack:
            return angle
        stack.add(lane_id)
        self._ensure_groups()
        gid = self._intersection_groups.get(int(lane_id))
        if gid is not None:
            same_group_succ = [
                s for s in self._succ[int(lane_id)] if self._intersection_groups.get(s) == gid
            ]
            if len(same_group_succ) == 1:
                nxt = same_group_succ[0]
                if (
                    geometry.total_len + self._get_geom(nxt).total_len
                    <= self.config.intersection_chain_max_m
                ):
                    angle += self._effective_turn_angle(nxt, stack)
        stack.discard(lane_id)
        return angle

    def turn_type(self, lane_id: int) -> TurnType:
        lid = int(lane_id)
        cached = self._turn_cache.get(lid)
        if cached is not None:
            return cached
        if lid not in self._lanes:
            raise KeyError(lane_id)
        angle = self._effective_turn_angle(lid)
        result = _classify_turn(angle, self.config)
        self._turn_cache[lid] = result
        return result

    def is_intersection_lane(self, lane_id: int) -> bool:
        self._ensure_groups()
        return int(lane_id) in self._intersection_groups

    def intersection_of(self, lane_id: int) -> int | None:
        self._ensure_groups()
        return self._intersection_groups.get(int(lane_id))

    def _lane_options(self, lane_id: int, visited: set[int]) -> set[TurnType]:
        lid = int(lane_id)
        if lid in visited:
            return set()
        visited.add(lid)
        self._ensure_groups()
        if lid in self._intersection_groups:
            result = {self.turn_type(lid)}
            visited.remove(lid)
            return result
        succ = self._succ[lid]
        if not succ:
            visited.remove(lid)
            return {self.turn_type(lid)}
        result: set[TurnType] = set()
        for sid in succ:
            if sid in self._intersection_groups:
                result.add(self.turn_type(sid))
            else:
                sub = self._lane_options(sid, visited)
                result.update(sub if sub else {self.turn_type(sid)})
        visited.remove(lid)
        return result

    def approach_exits(self, lane_id: int) -> set[TurnType]:
        self._ensure_groups()
        lid = int(lane_id)
        if lid not in self._lanes:
            raise KeyError(lane_id)
        if lid in self._intersection_groups:
            return {self.turn_type(lid)}
        return self._lane_options(lid, set())

    def is_dedicated_left(self, lane_id: int) -> bool:
        self._ensure_groups()
        lid = int(lane_id)
        if lid not in self._lanes:
            raise KeyError(lane_id)
        if lid in self._intersection_groups:
            return self.turn_type(lid) in (TurnType.LEFT, TurnType.UTURN)
        # Follow single-outlet upstream chains until an intersection approach is
        # found; at a branching/approach lane collect all reachable turn types.
        seen: set[int] = set()
        stack = [lid]
        turns: set[TurnType] = set()
        reached_intersection = False
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur in self._intersection_groups:
                reached_intersection = True
                continue
            succ = self._succ[cur]
            if not succ:
                continue
            if len(succ) > 1:
                # Branch outside an intersection: inspect each direct exit.
                for sid in succ:
                    if sid in self._intersection_groups:
                        reached_intersection = True
                        turns.add(self.turn_type(sid))
                    else:
                        stack.append(sid)
            else:
                nxt = succ[0]
                if nxt in self._intersection_groups:
                    reached_intersection = True
                    turns.add(self.turn_type(nxt))
                else:
                    stack.append(nxt)
        if not reached_intersection:
            return False
        return bool(turns) and turns <= {TurnType.LEFT, TurnType.UTURN}

    # ------------------------------------------------------------------
    # Merge candidates (B2)

    def _upstream_point(self, lane_id: int, dist: float) -> tuple[np.ndarray, float] | None:
        lid = int(lane_id)
        remaining = float(dist)
        current = lid
        hops = 0
        while True:
            geom = self._get_geom(current)
            if len(geom.points) == 0:
                return None
            if remaining <= geom.total_len + 1e-9:
                s = geom.total_len - remaining
                return self.point_at(current, s)
            remaining -= geom.total_len
            pred = self._pred.get(current, ())
            if len(pred) != 1:
                return None
            current = pred[0]
            hops += 1
            if hops > self.config.merge_max_upstream_hops:
                return None

    def _compute_merge_points(self) -> list[MergePoint]:
        self._ensure_groups()
        results: list[MergePoint] = []
        seen: set[tuple[int, tuple[int, ...]]] = set()
        max_heading = self.config.merge_heading_max_rad
        min_sep = self.config.merge_min_lateral_sep_m
        distances = np.arange(
            self.config.merge_check_min_m,
            self.config.merge_check_max_m + 1e-9,
            self.config.merge_check_step_m,
        )
        for lid, pred in self._pred.items():
            if len(pred) < 2 or lid in self._intersection_groups:
                continue
            if any(p in self._intersection_groups for p in pred):
                continue
            pred_list = sorted(pred)
            if any(p not in self._lanes for p in pred_list):
                continue
            if self._max_angle_difference(pred_list) >= max_heading:
                continue
            valid_group = False
            for i in range(len(pred_list)):
                for j in range(i + 1, len(pred_list)):
                    pi, pj = pred_list[i], pred_list[j]
                    for dist in distances:
                        up_i = self._upstream_point(pi, float(dist))
                        up_j = self._upstream_point(pj, float(dist))
                        if up_i is None or up_j is None:
                            continue
                        if float(np.linalg.norm(up_i[0] - up_j[0])) >= min_sep:
                            valid_group = True
                            break
                    if valid_group:
                        break
                if valid_group:
                    break
            if not valid_group:
                continue
            key = (lid, tuple(pred_list))
            if key in seen:
                continue
            seen.add(key)
            xy, _ = self.point_at(lid, 0.0)
            results.append(
                MergePoint(
                    lane_id=int(lid),
                    approach_lane_ids=tuple(int(p) for p in pred_list),
                    xy=np.asarray(xy, dtype=np.float64),
                    s=0.0,
                )
            )
        results.sort(key=lambda mp: (mp.lane_id, mp.approach_lane_ids))
        return results

    def merge_points(self) -> list[MergePoint]:
        if self._merge_points_cache is None:
            self._merge_points_cache = self._compute_merge_points()
        return list(self._merge_points_cache)


# ---------------------------------------------------------------------------
# Lazy graph and interpolation caches


_GRAPH_CACHE: dict[int, tuple[weakref.ReferenceType, LaneGraph]] = {}
_INTERP_CACHE: dict[int, tuple[weakref.ReferenceType, float, kinematics.InterpolationResult]] = {}


def _get_graph(scenario: Scenario) -> LaneGraph:
    map_obj = scenario.map
    key = id(map_obj)
    cached = _GRAPH_CACHE.get(key)
    if cached is not None:
        ref, graph = cached
        if ref() is map_obj:
            return graph
    graph = LaneGraph(map_obj)
    try:
        ref = weakref.ref(map_obj, lambda _r, k=key: _GRAPH_CACHE.pop(k, None))
    except TypeError:  # pragma: no cover
        return graph
    _GRAPH_CACHE[key] = (ref, graph)
    return graph


def _get_interp(
    scenario: Scenario, max_gap_s: float
) -> kinematics.InterpolationResult:
    agents_obj = scenario.agents
    key = id(agents_obj)
    cached = _INTERP_CACHE.get(key)
    if cached is not None:
        ref, gap, interp = cached
        if ref() is agents_obj and gap == max_gap_s:
            return interp
    interp = kinematics.interpolate_agents(agents_obj, max_gap_s=max_gap_s, dt=DT)
    try:
        ref = weakref.ref(agents_obj, lambda _r, k=key: _INTERP_CACHE.pop(k, None))
    except TypeError:  # pragma: no cover
        return interp
    if len(_INTERP_CACHE) > 4:
        _INTERP_CACHE.clear()
    _INTERP_CACHE[key] = (ref, float(max_gap_s), interp)
    return interp


# ---------------------------------------------------------------------------
# HMM + Viterbi lane matching


def _empty_track() -> LaneTrack:
    return LaneTrack(
        lane_id=np.full(N_STEPS, -1, dtype=np.int64),
        s=np.full(N_STEPS, np.nan, dtype=np.float32),
        d=np.full(N_STEPS, np.nan, dtype=np.float32),
        heading_error=np.full(N_STEPS, np.nan, dtype=np.float32),
        sequence=[(-1, 0, N_STEPS - 1)],
    )


def _runs(lane_ids: np.ndarray) -> list[tuple[int, int, int]]:
    if len(lane_ids) == 0:
        return []
    out: list[tuple[int, int, int]] = []
    start = 0
    cur = int(lane_ids[0])
    for i in range(1, len(lane_ids)):
        val = int(lane_ids[i])
        if val != cur:
            out.append((cur, start, i - 1))
            start = i
            cur = val
    out.append((cur, start, len(lane_ids) - 1))
    return out


def _transition_matrix(
    union_lanes: list[int], graph: LaneGraph, cfg: LaneMatchConfig, off_index: int
) -> np.ndarray:
    n = len(union_lanes) + 1
    log_w = np.full((n, n), np.log(cfg.w_disconnected), dtype=np.float64)
    log_same = np.log(cfg.w_same)
    log_succ = np.log(cfg.w_successor)
    log_pred = np.log(cfg.w_predecessor)
    log_adj = np.log(cfg.w_adjacent)
    log_adj_succ = np.log(cfg.w_adjacent_successor)
    log_succ_adj = np.log(cfg.w_successor_adjacent)
    log_off_enter = np.log(cfg.w_off_enter)
    log_off_exit = np.log(cfg.w_off_exit)
    set_u = set(union_lanes)
    succ_map = graph._succ_set
    pred_map = graph._pred_set
    adj_map = graph._adj_set
    for i, a in enumerate(union_lanes):
        log_w[i, i] = log_same
        succ = succ_map[a]
        pred = pred_map[a]
        adj = adj_map[a]
        if succ:
            adj_of_succ: set[int] = set()
            for s in succ:
                adj_of_succ.update(adj_map[s])
        else:
            adj_of_succ = set()
        if adj:
            succ_of_adj: set[int] = set()
            for nb in adj:
                succ_of_adj.update(succ_map[nb])
        else:
            succ_of_adj = set()
        for j, b in enumerate(union_lanes):
            if i == j or b not in set_u:
                continue
            if b in succ:
                log_w[i, j] = log_succ
            elif b in pred:
                log_w[i, j] = log_pred
            elif b in adj:
                log_w[i, j] = log_adj
            elif b in adj_of_succ:
                log_w[i, j] = log_succ_adj
            elif b in succ_of_adj:
                log_w[i, j] = log_adj_succ
        log_w[i, off_index] = log_off_enter
    log_w[off_index, off_index] = np.log(cfg.w_off_stay)
    log_w[off_index, : len(union_lanes)] = log_off_exit
    return log_w


def match_lanes(
    scenario: Scenario,
    agent_index: int,
    graph: LaneGraph | None = None,
    config: LaneMatchConfig | None = None,
) -> LaneTrack:
    """Assign lane states to one agent with an HMM and Viterbi decoding."""
    cfg = DEFAULT_MATCH_CONFIG if config is None else config
    agents = scenario.agents
    n = len(agents.ids)
    idx = int(agent_index)
    if not (0 <= idx < n):
        raise IndexError(f"agent index {idx} out of range (0..{n - 1})")
    if graph is None:
        graph = _get_graph(scenario)

    interp = _get_interp(scenario, cfg.max_gap_s)
    valid = interp.valid[idx]
    track = _empty_track()
    if not np.any(valid):
        return track
    xy = interp.xy[idx]
    heading = interp.heading[idx]

    agent_type = int(agents.types[idx])
    exclude_bike = agent_type == int(AgentType.VEHICLE)
    valid_times = np.flatnonzero(valid)
    T_valid = len(valid_times)
    pts_valid = np.asarray(xy[valid_times], dtype=np.float64)
    h_valid = np.asarray(heading[valid_times], dtype=np.float64)
    if cfg.turn_sign_penalty > 0 and T_valid >= 2:
        win_steps = max(1, int(round(cfg.turn_sign_window_s / DT)))
        obs_delta = np.empty(T_valid, dtype=np.float64)
        if np.all(np.isfinite(h_valid)):
            kernels.observed_heading_delta(
                np.ascontiguousarray(h_valid, dtype=np.float64),
                np.ascontiguousarray(valid_times, dtype=np.int64),
                int(win_steps),
                float(np.pi),
                float(TWO_PI),
                obs_delta,
            )
        else:
            h_unwrapped = np.unwrap(h_valid)
            idx_lo = np.searchsorted(valid_times, valid_times - win_steps, side="left")
            idx_hi = np.searchsorted(
                valid_times, valid_times + win_steps, side="right"
            ) - 1
            idx_lo = np.clip(idx_lo, 0, T_valid - 1)
            idx_hi = np.clip(idx_hi, 0, T_valid - 1)
            obs_delta = h_unwrapped[idx_hi] - h_unwrapped[idx_lo]
    else:
        obs_delta = np.zeros(T_valid, dtype=np.float64)

    # Nearby candidate lanes for all valid times via the KD-tree.
    if graph._sample_tree is None:
        cand_mask = np.zeros((T_valid, 0), dtype=bool)
        union_lanes_list: list[int] = []
    else:
        query_r = float(np.hypot(cfg.candidate_radius_m, 0.5 * graph._sample_step)) + 1e-3
        k_query = 64
        dists, idxs = graph._sample_tree.query(
            pts_valid, k=k_query, distance_upper_bound=query_r
        )
        n_samples = len(graph._sample_lane)
        use_gate = n_samples > 0 and cfg.candidate_heading_gate_rad < np.pi
        dense_mask = np.empty(
            (T_valid, len(graph._dense_lane_ids)), dtype=np.bool_
        )
        dense_rows = kernels.lane_candidate_mask(
            np.ascontiguousarray(dists, dtype=np.float64),
            np.ascontiguousarray(idxs, dtype=np.int64),
            np.ascontiguousarray(h_valid, dtype=np.float64),
            graph._sample_heading,
            graph._sample_lane_idx,
            graph._sample_is_bike,
            bool(exclude_bike),
            bool(use_gate),
            float(cfg.candidate_heading_gate_rad),
            int(k_query),
            float(TWO_PI),
            float(np.pi),
            dense_mask,
        )
        # Rare dense spots can have more than k_query samples within query_r.
        if dense_rows:
            hits = graph._sample_tree.query_ball_point(pts_valid, r=query_r)
            counts = np.fromiter((len(h) for h in hits), dtype=np.int64, count=T_valid)
            total_hits = int(counts.sum())
            if total_hits == 0:
                union_lanes_list = []
                cand_mask = np.zeros((T_valid, 0), dtype=bool)
            else:
                flat = np.fromiter(
                    (sample_idx for sub in hits for sample_idx in sub),
                    dtype=np.int64,
                    count=total_hits,
                )
                time_idx = np.repeat(np.arange(T_valid, dtype=np.int64), counts)
                if cfg.candidate_heading_gate_rad < np.pi:
                    sh = graph._sample_heading[flat]
                    dh = np.abs(_wrap_angle(h_valid[time_idx] - sh))
                    keep_h = (~np.isfinite(sh)) | (
                        dh <= cfg.candidate_heading_gate_rad
                    )
                    flat = flat[keep_h]
                    time_idx = time_idx[keep_h]
                lanes_flat = graph._sample_lane[flat]
                union_arr = np.unique(lanes_flat)
                if exclude_bike:
                    keep_bike = np.fromiter(
                        (
                            graph._lane_type[int(lid)] != int(LaneType.BIKE_LANE)
                            for lid in union_arr
                        ),
                        dtype=bool,
                        count=len(union_arr),
                    )
                    union_arr = union_arr[keep_bike]
                union_lanes_list = union_arr.tolist()
                U_tmp = len(union_arr)
                if U_tmp == 0:
                    cand_mask = np.zeros((T_valid, 0), dtype=bool)
                else:
                    ui = np.searchsorted(union_arr, lanes_flat)
                    in_range = ui < U_tmp
                    ui_clipped = np.minimum(ui, U_tmp - 1)
                    valid_hit = in_range & (union_arr[ui_clipped] == lanes_flat)
                    cand_mask = np.zeros((T_valid, U_tmp), dtype=bool)
                    cand_mask[time_idx[valid_hit], ui_clipped[valid_hit]] = True
        else:
            active = np.flatnonzero(np.any(dense_mask, axis=0))
            if active.size == 0:
                union_lanes_list = []
                cand_mask = np.zeros((T_valid, 0), dtype=bool)
            else:
                active_ids = graph._dense_lane_ids[active]
                order = np.argsort(active_ids, kind="stable")
                active = active[order]
                union_lanes_list = [
                    int(v) for v in graph._dense_lane_ids[active].tolist()
                ]
                cand_mask = np.ascontiguousarray(dense_mask[:, active])

    union_lanes = union_lanes_list
    U = len(union_lanes)
    off_index = U
    if U == 0:
        return track

    lane_emit = np.full((U, T_valid), -1e9, dtype=np.float64)
    S_all = np.full((U, T_valid), np.nan, dtype=np.float64)
    D_all = np.full((U, T_valid), np.nan, dtype=np.float64)
    HErr_all = np.full((U, T_valid), np.nan, dtype=np.float64)
    radius = cfg.candidate_radius_m

    if U > 0:
        graph._ensure_segments()
        union_idx_arr = np.asarray(
            [graph._lane_idx.get(lid, -1) for lid in union_lanes], dtype=np.int64
        )
        pair_t, pair_u = np.nonzero(cand_mask)
        P = len(pair_t)
        if P:
            counts = graph._lane_seg_count[union_idx_arr[pair_u]]
            proj_s = np.full(P, np.nan, dtype=np.float64)
            proj_d = np.full(P, np.nan, dtype=np.float64)
            proj_dist = np.full(P, np.inf, dtype=np.float64)
            proj_herr = np.full(P, np.nan, dtype=np.float64)
            has_geom = counts > 0
            if np.any(has_geom):
                pair_sel = np.flatnonzero(has_geom)
                sel_t = pair_t[pair_sel]
                sel_u = pair_u[pair_sel]
                sel_counts = counts[pair_sel]
                n_pairs = len(pair_sel)
                total_rows = int(sel_counts.sum())
                row_pair = np.repeat(
                    np.arange(n_pairs, dtype=np.int64), sel_counts
                )
                starts = np.r_[0, np.cumsum(sel_counts)]
                row_off = np.arange(total_rows, dtype=np.int64) - np.repeat(
                    starts[:-1], sel_counts
                )
                lane_starts = graph._lane_seg_start[union_idx_arr[sel_u]]
                seg_ids = np.repeat(lane_starts, sel_counts) + row_off
                pts_rep = pts_valid[sel_t[row_pair]]
                seg_s0 = graph._seg_s0[seg_ids]
                seg_vec = graph._seg_vec[seg_ids]
                delta = pts_rep - seg_s0
                t = np.sum(delta * seg_vec, axis=1) / np.maximum(
                    graph._seg_l2[seg_ids], 1e-18
                )
                np.clip(t, 0.0, 1.0, out=t)
                closest = seg_s0 + t[:, None] * seg_vec
                diff = pts_rep - closest
                dist2 = np.sum(diff * diff, axis=1)
                min_dist2 = np.minimum.reduceat(dist2, starts[:-1])
                is_min = dist2 == min_dist2[row_pair]
                rows_ok = np.flatnonzero(is_min)
                _, first = np.unique(row_pair[rows_ok], return_index=True)
                best_rows = rows_ok[first]
                best_seg = seg_ids[best_rows]
                best_t = t[best_rows]
                best_diff = diff[best_rows]
                proj_dist[pair_sel] = np.sqrt(dist2[best_rows])
                unit = graph._seg_unit[best_seg]
                proj_d[pair_sel] = (
                    unit[:, 0] * best_diff[:, 1]
                    - unit[:, 1] * best_diff[:, 0]
                )
                proj_s[pair_sel] = (
                    graph._seg_cum_start[best_seg]
                    + best_t * graph._seg_len[best_seg]
                )
                proj_herr[pair_sel] = _wrap_angle(
                    h_valid[sel_t] - graph._seg_heading[best_seg]
                )
            no_geom = np.flatnonzero(~has_geom)
            for p_idx in no_geom:
                ui = int(pair_u[p_idx])
                ti = int(pair_t[p_idx])
                geom = graph._get_geom(union_lanes[ui])
                if len(geom.points) == 1:
                    proj_s[p_idx] = 0.0
                    proj_d[p_idx] = 0.0
                    proj_dist[p_idx] = float(
                        np.linalg.norm(pts_valid[ti] - geom.points[0])
                    )
                    proj_herr[p_idx] = 0.0

            union_own = graph._lane_own_turn[
                np.maximum(union_idx_arr, 0)
            ]
            turning_u = np.abs(union_own) >= cfg.turn_lane_angle_rad
            sigma_d_u = np.where(
                turning_u, cfg.sigma_d_turn_m, cfg.sigma_d_straight_m
            )
            sigma_h_u = np.where(
                turning_u, cfg.sigma_h_turn_rad, cfg.sigma_h_straight_rad
            )
            ok = np.isfinite(proj_dist) & (proj_dist <= radius + 1e-6)
            if np.any(ok):
                ui_ok = pair_u[ok]
                ti_ok = pair_t[ok]
                S_all[ui_ok, ti_ok] = proj_s[ok]
                D_all[ui_ok, ti_ok] = proj_d[ok]
                HErr_all[ui_ok, ti_ok] = proj_herr[ok]
                emit_vals = -0.5 * (
                    (proj_dist[ok] / sigma_d_u[ui_ok]) ** 2
                    + (proj_herr[ok] / sigma_h_u[ui_ok]) ** 2
                )
                if cfg.turn_sign_penalty > 0:
                    own_ok = union_own[ui_ok]
                    delta_ok = obs_delta[ti_ok]
                    conflict = (
                        (np.abs(own_ok) >= cfg.turn_sign_min_lane_turn_rad)
                        & (np.abs(delta_ok) >= cfg.turn_sign_min_observed_rad)
                        & (np.sign(own_ok) != np.sign(delta_ok))
                    )
                    emit_vals = emit_vals - np.where(
                        conflict, cfg.turn_sign_penalty, 0.0
                    )
                lane_emit[ui_ok, ti_ok] = emit_vals

    log_t = _transition_matrix(union_lanes, graph, cfg, off_index)
    emit_all = np.vstack([lane_emit, np.full((1, T_valid), cfg.off_lane_loglike)])
    all_states = np.full(N_STEPS, -1, dtype=np.int64)
    all_s = np.full(N_STEPS, np.nan, dtype=np.float64)
    all_d = np.full(N_STEPS, np.nan, dtype=np.float64)
    all_herr = np.full(N_STEPS, np.nan, dtype=np.float64)

    # Split into contiguous valid runs (long gaps reset the HMM).
    run_breaks = np.flatnonzero(np.diff(valid_times) != 1) + 1
    run_starts = np.asarray(np.r_[0, run_breaks], dtype=np.int64)
    run_ends = np.asarray(np.r_[run_breaks, T_valid], dtype=np.int64)
    chosen_states = np.empty(T_valid, dtype=np.int64)
    floor = cfg.off_lane_loglike - cfg.viterbi_prune_margin
    kernels.viterbi_runs(
        np.ascontiguousarray(emit_all, dtype=np.float64),
        np.ascontiguousarray(log_t, dtype=np.float64),
        run_starts,
        run_ends,
        off_index,
        float(floor),
        chosen_states,
    )
    chosen_mask = chosen_states >= 0
    if np.any(chosen_mask):
        ks = np.flatnonzero(chosen_mask)
        chosen_idx = chosen_states[ks]
        global_steps = valid_times[ks]
        union_arr = np.asarray(union_lanes, dtype=np.int64)
        all_states[global_steps] = union_arr[chosen_idx]
        all_s[global_steps] = S_all[chosen_idx, ks]
        all_d[global_steps] = D_all[chosen_idx, ks]
        all_herr[global_steps] = HErr_all[chosen_idx, ks]

    track.lane_id = all_states
    track.s = all_s.astype(np.float32)
    track.d = all_d.astype(np.float32)
    track.heading_error = all_herr.astype(np.float32)
    track.sequence = _runs(track.lane_id)
    return track


# ---------------------------------------------------------------------------
# Future path candidates


def _trim_to_length(points: np.ndarray, length: float) -> np.ndarray:
    if len(points) < 2 or length <= 0:
        return points[:1].copy()
    seg = np.diff(points, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    if cum[-1] <= length + 1e-9:
        return points.copy()
    idx = int(np.searchsorted(cum, length, side="right") - 1)
    idx = min(max(idx, 0), len(seg_len) - 1)
    rem = length - cum[idx]
    if seg_len[idx] <= 1e-12:
        return points[: idx + 1].copy()
    end = points[idx] + (rem / seg_len[idx]) * seg[idx]
    return np.vstack([points[: idx + 1], end]).astype(points.dtype)


def _straight_line(
    p0: np.ndarray, heading: float, length: float, step: float = 2.0
) -> np.ndarray:
    if length <= 0:
        return np.asarray([p0], dtype=np.float64)
    n = max(1, int(np.ceil(length / step)))
    ts = np.linspace(0.0, length, n + 1)
    direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    return p0[None, :] + ts[:, None] * direction[None, :]


def _observed_sequence(interp_xy: np.ndarray, interp_valid: np.ndarray, t0: int) -> np.ndarray:
    pts: list[np.ndarray] = []
    if t0 < 0 or t0 >= len(interp_xy) or not interp_valid[t0]:
        return np.zeros((0, 2), dtype=np.float64)
    for t in range(t0, len(interp_xy)):
        if not interp_valid[t]:
            break
        pts.append(np.asarray(interp_xy[t], dtype=np.float64))
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    keep = [0]
    for i in range(1, len(arr)):
        if np.linalg.norm(arr[i] - arr[keep[-1]]) > 1e-9:
            keep.append(i)
    return arr[keep]


def _recent_direction(xy: np.ndarray, valid: np.ndarray, t: int) -> float | None:
    """Direction of the last second of movement, or None when nearly standing."""
    first = t
    while first > max(0, t - 10) and valid[first - 1]:
        first -= 1
    delta = np.asarray(xy[t], dtype=np.float64) - np.asarray(xy[first], dtype=np.float64)
    if not np.linalg.norm(delta) >= 0.5:
        return None
    return float(np.arctan2(delta[1], delta[0]))


def _travels_along(
    graph: LaneGraph, lane_id: int, xy: np.ndarray, heading: float, agent_type: int
) -> bool:
    """Whether a pedestrian or cyclist uses the lane; pedestrians never do."""
    if agent_type != AgentType.CYCLIST:
        return False
    s, _offset = graph.project(lane_id, xy)
    _xy, lane_heading = graph.point_at(lane_id, float(s))
    return bool(np.cos(heading - lane_heading) >= np.cos(CYCLIST_ALONG_LANE_MAX_RAD))


def _lane_ids_in_span(track: LaneTrack, t0: int, count: int) -> list[int]:
    out: list[int] = []
    for t in range(t0, min(N_STEPS, t0 + count)):
        lid = int(track.lane_id[t])
        if lid >= 0 and (not out or out[-1] != lid):
            out.append(lid)
    return out


def future_paths(
    scenario: Scenario,
    graph: LaneGraph,
    track: LaneTrack,
    agent: int,
    t: int,
    horizon_m: float = 60.0,
) -> list[CandidatePath]:
    """Generate future candidate paths from time ``t`` up to ``horizon_m``."""
    cfg = graph.config
    t0 = int(t)
    horizon = float(horizon_m)
    if not (0 <= t0 < N_STEPS):
        return []
    agents = scenario.agents
    idx = int(agent)
    if not (0 <= idx < len(agents.ids)):
        return []
    interp = _get_interp(scenario, DEFAULT_MATCH_CONFIG.max_gap_s)
    obs = _observed_sequence(interp.xy[idx], interp.valid[idx], t0)
    if len(obs) == 0:
        if not np.isfinite(agents.xy[idx, t0]).all():
            return []
        obs = np.asarray([agents.xy[idx, t0]], dtype=np.float64)
    obs_len = geometry.polyline_length(obs)
    if obs_len >= horizon - 1e-9:
        pts = _trim_to_length(obs, horizon).astype(np.float32)
        count = max(1, int(np.ceil(horizon / max(1e-6, obs_len) * (len(obs) - 1))))
        lane_ids = _lane_ids_in_span(track, t0, count + 1)
        return [CandidatePath(points=pts, lane_ids=lane_ids, source="observed")]

    remaining = horizon - obs_len
    last_xy = obs[-1]
    obs_end_t = t0
    for step in range(t0 + 1, N_STEPS):
        if not interp.valid[idx, step]:
            break
        obs_end_t = step
    head_heading: float | None = None
    if 0 <= obs_end_t < N_STEPS:
        h_end = float(interp.heading[idx, obs_end_t])
        if np.isfinite(h_end):
            head_heading = h_end
    if head_heading is None and len(obs) >= 2:
        delta = obs[-1] - obs[-2]
        if np.linalg.norm(delta) > 1e-9:
            head_heading = float(np.arctan2(delta[1], delta[0]))
    if head_heading is None:
        for tt in range(obs_end_t, t0 - 1, -1):
            h = interp.heading[idx, tt]
            if np.isfinite(h):
                head_heading = float(h)
                break
    if head_heading is None:
        head_heading = 0.0

    start_lane = int(track.lane_id[obs_end_t]) if 0 <= obs_end_t < N_STEPS else -1
    if start_lane < 0:
        for tt in range(obs_end_t, t0 - 1, -1):
            if int(track.lane_id[tt]) >= 0:
                start_lane = int(track.lane_id[tt])
                break

    if int(agents.types[idx]) != AgentType.VEHICLE:
        # Someone crossing the road is near a lane without following it.
        moved = _recent_direction(interp.xy[idx], interp.valid[idx], obs_end_t)
        if moved is not None:
            head_heading = moved
        if start_lane >= 0 and not _travels_along(
            graph, start_lane, last_xy, head_heading, int(agents.types[idx])
        ):
            start_lane = -1

    leaves: list[tuple[list[np.ndarray], list[int], bool]] = []
    leaves_truncated = False
    used_lane_extension = False
    if start_lane >= 0 and start_lane in graph._lanes:
        geom = graph._get_geom(start_lane)
        s_start, _d = graph.project(start_lane, last_xy)
        s_start = float(np.clip(s_start, 0.0, geom.total_len))
        if geom.total_len - s_start <= 1e-6:
            initial_states = [(lid, 0.0) for lid in graph._succ.get(start_lane, ())]
        else:
            initial_states = [(start_lane, s_start)]
        if initial_states:
            used_lane_extension = True
            stack: list[
                tuple[list[np.ndarray], list[int], list[tuple[int, float]], float, int]
            ] = []
            for lid, s0 in initial_states:
                stack.append(([], [lid], [(lid, s0)], 0.0, 1))
            while stack:
                pts_parts, lids, state_stack, dist_done, depth = stack.pop()
                if len(leaves) >= cfg.future_max_paths:
                    leaves_truncated = True
                    break
                if depth > cfg.future_max_depth:
                    leaves_truncated = True
                    leaves.append((pts_parts, lids, True))
                    continue
                lid, s_cur = state_stack[-1]
                g = graph._get_geom(lid)
                remaining_here = max(0.0, g.total_len - s_cur)
                take = min(remaining_here, remaining - dist_done)
                if take > 1e-9:
                    step = cfg.future_sample_step_m
                    n = max(1, int(np.ceil(take / step)))
                    ss = s_cur + np.linspace(0.0, take, n + 1)
                    seg_i = np.searchsorted(g.cum, ss, side="right") - 1
                    seg_i = np.clip(seg_i, 0, len(g.seg_vec) - 1)
                    local = ss - g.cum[seg_i]
                    seg_pts = g.points[seg_i] + local[:, None] * g.seg_unit[seg_i]
                    pts_parts.append(seg_pts)
                    dist_done += take
                if dist_done >= remaining - 1e-9:
                    leaves.append((pts_parts, lids, False))
                    continue
                if take < remaining_here - 1e-9:
                    leaves.append((pts_parts, lids, True))
                    leaves_truncated = True
                    continue
                succ = list(graph._succ.get(lid, ()))
                if not succ:
                    leaves.append(
                        (pts_parts, lids, dist_done < remaining - 1e-9)
                    )
                    continue
                for sid in reversed(succ):
                    nxt_lids = lids + ([sid] if not lids or lids[-1] != sid else [])
                    stack.append(
                        (
                            list(pts_parts),
                            nxt_lids,
                            state_stack + [(sid, 0.0)],
                            dist_done,
                            depth + 1,
                        )
                    )
            if stack:
                leaves_truncated = True
        else:
            used_lane_extension = False

    out: list[CandidatePath] = []
    if not used_lane_extension or not leaves:
        tail = _straight_line(last_xy, head_heading, remaining) if remaining > 0 else obs[:0]
        full = np.concatenate([obs, tail[1:]], axis=0) if len(tail) > 1 else obs
        lane_ids = _lane_ids_in_span(track, t0, obs_end_t - t0 + 1)
        if start_lane < 0:
            lane_ids = []
        return [
            CandidatePath(
                points=full.astype(np.float32),
                lane_ids=lane_ids,
                source="straight",
                truncated=False,
            )
        ]

    for pts_parts, lids, was_truncated in leaves:
        if pts_parts:
            centre = np.concatenate(pts_parts, axis=0)
            full = route_extension.extend_along(
                obs, head_heading, centre, max(remaining, 0.0)
            )
            source: Literal["observed", "lane", "straight"] = "lane"
            lane_ids = _lane_ids_in_span(track, t0, obs_end_t - t0 + 1)
            for lid in lids:
                if not lane_ids or lane_ids[-1] != lid:
                    lane_ids.append(int(lid))
            truncated = was_truncated or leaves_truncated
        else:
            tail = _straight_line(last_xy, head_heading, remaining)
            full = np.concatenate([obs, tail[1:]], axis=0) if len(tail) > 1 else obs
            source = "straight"
            lane_ids = _lane_ids_in_span(track, t0, obs_end_t - t0 + 1)
            truncated = was_truncated or leaves_truncated
        out.append(
            CandidatePath(
                points=full.astype(np.float32),
                lane_ids=lane_ids,
                source=source,
                truncated=bool(truncated),
            )
        )
    return out
