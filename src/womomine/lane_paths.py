"""One continuous centreline through a lane, and the lanes that run beside it.

WOMD cuts a lane into short pieces at every topology change. Measuring a
lateral position against a single piece, or against its straight extension past
the end, turns the end of a piece or a kink in its centreline into sideways
motion of the vehicle. Every question of the form "how far is this body from
that lane" is therefore asked of a :class:`LanePath`, never of a lane id.

This module describes the road only. What a vehicle did (``maneuvers``) and who
is next to it (``lane_order``) are decided by its callers.
"""

from __future__ import annotations

import contextlib
import math
import weakref
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from womomine import geometry
from womomine.context import ScenarioContext
from womomine.geometry import wrap_angle

# Geometric tolerances for deciding which lane is beside a path.  They describe
# road geometry (metres and radians), not vehicle behaviour.
_MIN_SEPARATION_M = 0.5
_MAX_SEPARATION_M = 8.0
_SAME_DIRECTION_RAD = np.deg2rad(45.0)
_TIE_TOL_M = 0.10
_FOLLOW_MAX_JUNCTION_DIST_M = 20.0
_FOLLOW_MIN_REACH_M = 1.0


@dataclass(frozen=True)
class LanePath:
    """Connected lanes joined into one polyline, in driving order."""

    lane_ids: tuple[int, ...]
    points: np.ndarray  # (P,2)
    lane_start_s: tuple[float, ...]  # arclength at which each lane begins

    def _prepared(self) -> geometry.PreparedPolyline:
        prep = getattr(self, "_prep_geometry", None)
        if prep is None:
            prep = geometry.prepare_polyline(self.points)
            object.__setattr__(self, "_prep_geometry", prep)
        return prep

    def locate(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(s, d)`` of each point; left is positive.

        Both are NaN for a point beyond either end: a path that ends says
        nothing about positions after it, and the caller must not guess.
        """
        prep = self._prepared()
        if prep.finite:
            return geometry.prepared_locate_sd(prep, xy)
        return self._locate_reference(xy)

    def _locate_reference(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Original implementation for non-finite point arrays."""
        pts = np.asarray(self.points, dtype=np.float64).reshape(-1, 2)
        q = np.asarray(xy, dtype=np.float64)
        single = q.ndim == 1
        q = q.reshape(-1, 2)
        n = q.shape[0]
        s_out = np.full(n, np.nan, dtype=np.float64)
        d_out = np.full(n, np.nan, dtype=np.float64)
        if n == 0 or pts.shape[0] < 2:
            return (s_out[0], d_out[0]) if single else (s_out, d_out)
        seg = np.diff(pts, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        good = seg_len > 1e-9
        if not np.any(good):
            return (s_out[0], d_out[0]) if single else (s_out, d_out)
        cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        total = float(cum[-1])
        if not np.isfinite(total) or total <= 1e-9:
            return (s_out[0], d_out[0]) if single else (s_out, d_out)
        s_vals, _dist = geometry.polyline_arclengths(pts, q)
        closest = geometry.polyline_sample_positions(pts, s_vals)
        seg_ids = np.searchsorted(cum, np.clip(s_vals, 0.0, total), side="right") - 1
        seg_ids = np.clip(seg_ids, 0, len(seg) - 1)
        good_ids = np.flatnonzero(good)
        next_good = np.empty(len(seg), dtype=np.int64)
        last_good = int(good_ids[-1])
        for i in range(len(seg) - 1, -1, -1):
            if good[i]:
                last_good = i
            next_good[i] = last_good
        chosen_seg = next_good[seg_ids]
        tangents = seg[chosen_seg] / seg_len[chosen_seg, None]
        first_idx = int(good_ids[0])
        last_idx = int(good_ids[-1])
        first_tan = seg[first_idx] / seg_len[first_idx]
        last_tan = seg[last_idx] / seg_len[last_idx]
        first_pos = pts[first_idx]
        last_pos = pts[last_idx + 1]
        finite_q = np.isfinite(q).all(axis=1)
        ahead_start = np.einsum("ij,ij->i", q - first_pos[None, :], first_tan[None, :])
        ahead_end = np.einsum("ij,ij->i", q - last_pos[None, :], last_tan[None, :])
        keep = (
            finite_q
            & np.isfinite(s_vals)
            & ~((s_vals <= 1e-9) & (ahead_start < -1e-7))
            & ~((s_vals >= total - 1e-9) & (ahead_end > 1e-7))
        )
        delta = q - closest
        d_vals = tangents[:, 0] * delta[:, 1] - tangents[:, 1] * delta[:, 0]
        keep &= np.isfinite(d_vals)
        s_out[keep] = s_vals[keep]
        d_out[keep] = d_vals[keep]
        if single:
            return s_out[0], d_out[0]
        return s_out, d_out

    def lane_at(self, s: float) -> int:
        """Lane id at arclength ``s`` (within the path)."""
        if not self.lane_ids or len(self.lane_start_s) != len(self.lane_ids):
            return -1
        prep = self._prepared()
        if prep.points.shape[0] < 2:
            return -1
        total = prep.total
        sf = float(s)
        if not np.isfinite(sf) or sf < -1e-6 or sf > total + 1e-6:
            return -1
        k = bisect_right(self.lane_start_s, sf) - 1
        k = min(max(k, 0), len(self.lane_ids) - 1)
        return int(self.lane_ids[k])


class _LaneData:
    """Lazy prepared geometry for map lanes (one cache per scenario context)."""

    __slots__ = (
        "_lanes",
        "_cache",
        "_reverse",
        "_single",
        "_entries",
        "_exits",
        "_joined",
        "_paths",
        "_branchless",
        "_beside",
        "_follow_preps",
        "_follow_s",
        "_branches",
        "_branch_scores",
        "_follow_slices",
        "_succ",
        "_pred",
        "_raw",
        "_len",
        "_ranges",
        "_lane_set",
        "_chains",
        "_listed",
        "_ctx",
    )

    def __init__(self, lanes: dict[int, object], ctx: ScenarioContext | None = None) -> None:
        self._lanes = lanes
        self._ctx = ctx
        self._cache: dict[int, geometry.PreparedPolyline | None] = {}
        self._reverse: dict[int, geometry.PreparedPolyline | None] = {}
        self._single: dict[int, LanePath | None] = {}
        self._entries: dict[int, frozenset[int]] = {}
        self._exits: dict[int, frozenset[int]] = {}
        self._joined: dict[tuple[int, ...], LanePath] = {}
        self._paths: dict[tuple[int, float, float, Any], LanePath] = {}
        self._branchless: dict[tuple[int, float, float], LanePath] = {}
        self._beside: dict[tuple[Any, ...], Beside | None] = {}
        self._follow_preps: dict[bytes, geometry.PreparedPolyline | None] = {}
        self._follow_s: dict[bytes, np.ndarray | None] = {}
        self._branches: dict[tuple[Any, ...], int | None] = {}
        self._branch_scores: dict[tuple[Any, ...], float | None] = {}
        self._follow_slices: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}
        self._succ: dict[int, tuple[int, ...]] = {}
        self._pred: dict[int, tuple[int, ...]] = {}
        self._raw: dict[int, np.ndarray | None] = {}
        self._len: dict[int, float] = {}
        self._ranges: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._lane_set = frozenset(lanes)
        self._chains: dict[tuple[int, ...], tuple[np.ndarray, geometry.PreparedPolyline]] = {}
        self._listed: dict[tuple[int, str], np.ndarray] = {}

    def raw_points(self, lane_id: int) -> np.ndarray | None:
        lid = int(lane_id)
        if lid in self._raw:
            return self._raw[lid]
        pts: np.ndarray | None = None
        if self._ctx is not None:
            graph = getattr(self._ctx, "_lane_graph", None)
            if graph is not None:
                bboxes = getattr(graph, "_lane_bboxes", None)
                if bboxes is not None and lid in bboxes:
                    cand = graph._lane_points_cache.get(lid)
                    if cand is not None and cand.shape[0] >= 2:
                        pts = (
                            cand
                            if cand.flags.c_contiguous
                            else np.ascontiguousarray(cand)
                        )
        if pts is None:
            lane = self._lanes.get(lid)
            if lane is not None:
                arr = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
                if arr.shape[0] >= 2 and np.isfinite(arr).all():
                    pts = np.ascontiguousarray(arr)
        self._raw[lid] = pts
        return pts

    def length(self, lane_id: int) -> float:
        lid = int(lane_id)
        cached = self._len.get(lid)
        if cached is not None:
            return cached
        pts = self.raw_points(lid)
        total = 0.0 if pts is None else geometry.polyline_total_length(pts)
        self._len[lid] = total
        return total

    def get(self, lane_id: int) -> geometry.PreparedPolyline | None:
        lid = lane_id if type(lane_id) is int else int(lane_id)
        try:
            return self._cache[lid]
        except KeyError:
            pass
        pts = self.raw_points(lid)
        prep: geometry.PreparedPolyline | None = None
        if pts is not None:
            prep = geometry.prepare_polyline(pts, assume_finite=True)
        self._cache[lid] = prep
        return prep

    def single_path(self, lane_id: int) -> LanePath | None:
        lid = int(lane_id)
        if lid in self._single:
            return self._single[lid]
        prep = self.get(lid)
        path: LanePath | None = None
        if prep is not None:
            path = LanePath((lid,), prep.points, (0.0,))
            object.__setattr__(path, "_prep_geometry", prep)
        self._single[lid] = path
        return path

    def reversed(self, lane_id: int) -> geometry.PreparedPolyline | None:
        lid = int(lane_id)
        if lid in self._reverse:
            return self._reverse[lid]
        prep = self.get(lid)
        rev: geometry.PreparedPolyline | None = None
        if prep is not None:
            rev = geometry.prepare_polyline(prep.points[::-1], assume_finite=True, need_bounds=False, need_headings=False)
        self._reverse[lid] = rev
        return rev

    def entries(self, lane_id: int) -> frozenset[int]:
        lid = int(lane_id)
        cached = self._entries.get(lid)
        if cached is not None:
            return cached
        lane = self._lanes.get(lid)
        if lane is None:
            result: frozenset[int] = frozenset()
        else:
            result = frozenset(lane.entry_lanes) & self._lane_set
        self._entries[lid] = result
        return result

    def exits(self, lane_id: int) -> frozenset[int]:
        lid = int(lane_id)
        cached = self._exits.get(lid)
        if cached is not None:
            return cached
        lane = self._lanes.get(lid)
        if lane is None:
            result: frozenset[int] = frozenset()
        else:
            result = frozenset(lane.exit_lanes) & self._lane_set
        self._exits[lid] = result
        return result

    def successors(self, lane_id: int) -> tuple[int, ...]:
        lid = int(lane_id)
        cached = self._succ.get(lid)
        if cached is not None:
            return cached
        lane = self._lanes.get(lid)
        if lane is None:
            result: tuple[int, ...] = ()
        else:
            result = tuple(
                int(v) for v in lane.exit_lanes if int(v) in self._lanes
            )
        self._succ[lid] = result
        return result

    def predecessors(self, lane_id: int) -> tuple[int, ...]:
        lid = int(lane_id)
        cached = self._pred.get(lid)
        if cached is not None:
            return cached
        lane = self._lanes.get(lid)
        if lane is None:
            result: tuple[int, ...] = ()
        else:
            result = tuple(
                int(v) for v in lane.entry_lanes if int(v) in self._lanes
            )
        self._pred[lid] = result
        return result


class _LaneIndex:
    """Bounding boxes and lazily shared single-lane paths for screening."""

    __slots__ = (
        "ids",
        "paths",
        "minx",
        "maxx",
        "miny",
        "maxy",
        "_lane_data",
        "by_id",
        "_flat",
        "_flat_prepared",
        "ids_arr",
        "beside_cand",
        "beside_sep",
    )

    def __init__(
        self,
        ids: list[int],
        minx: np.ndarray,
        maxx: np.ndarray,
        miny: np.ndarray,
        maxy: np.ndarray,
        lane_data: _LaneData,
        flat: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.ids = ids
        self.paths: list[LanePath | None] = [None] * len(ids)
        self.minx = minx
        self.maxx = maxx
        self.miny = miny
        self.maxy = maxy
        self._lane_data = lane_data
        self.by_id = {int(lid): i for i, lid in enumerate(ids)}
        self._flat: tuple[np.ndarray, np.ndarray] | None = flat
        self._flat_prepared: tuple[Any, ...] | None = None
        self.ids_arr = np.asarray(ids, dtype=np.int64)
        self.beside_cand = np.empty(len(ids), dtype=np.int64)
        self.beside_sep = np.empty(len(ids), dtype=np.float64)

    def find(self, lane_id: int) -> int | None:
        return self.by_id.get(int(lane_id))

    def path(self, index: int) -> LanePath | None:
        cached = self.paths[index]
        if cached is not None:
            return cached
        lid = self.ids[index]
        prep = self._lane_data.get(lid)
        if prep is None:
            return None
        single = LanePath((int(lid),), prep.points, (0.0,))
        object.__setattr__(single, "_prep_geometry", prep)
        self.paths[index] = single
        return single

    def candidates(self, qx: float, qy: float, pad: float) -> np.ndarray:
        return geometry.lane_index_candidates(
            self.minx, self.maxx, self.miny, self.maxy, qx, qy, pad
        )

    def flat_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        cached = self._flat
        if cached is not None:
            return cached
        chunks: list[np.ndarray] = []
        offsets = np.zeros(len(self.ids) + 1, dtype=np.int64)
        count = 0
        for i, lid in enumerate(self.ids):
            pts = self._lane_data.raw_points(int(lid))
            if pts is None:
                offsets[i + 1] = count
                continue
            chunks.append(pts)
            count += pts.shape[0]
            offsets[i + 1] = count
        if chunks:
            flat = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float64)
        else:
            flat = np.zeros((0, 2), dtype=np.float64)
        result = (flat, offsets)
        self._flat = result
        return result

    def flat_prepared(self) -> tuple[Any, ...]:
        cached = self._flat_prepared
        if cached is not None:
            return cached
        pts, offsets = self.flat_geometry()
        tables = geometry.prepare_lane_index_flat(pts, offsets)
        result = (pts, offsets, *tables)
        self._flat_prepared = result
        total = tables[7]
        lengths = self._lane_data._len
        for i, lid in enumerate(self.ids):
            lengths.setdefault(int(lid), float(total[i]))
        return result


def _lane_data(ctx: ScenarioContext) -> _LaneData:
    cached = getattr(ctx, "_lane_paths_data", None)
    if cached is not None:
        return cached
    data = ctx.memo(
        ("lane_paths.lane_data",),
        lambda: _LaneData(ctx.scenario.map.lanes, ctx),
    )
    with contextlib.suppress(Exception):
        ctx._lane_paths_data = data  # type: ignore[attr-defined]
    return data


_ARRAY_KEY_CACHE: dict[int, tuple[weakref.ref[Any], bytes, bytes, tuple[int, ...]]] = {}
_ARRAY_KEY_LIMIT = 512


def _array_content_key(value: Any) -> bytes:
    """Single bytes key for a float64 array, cached while contents match."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        arr = arr.reshape(-1, 2)
    cacheable = isinstance(value, np.ndarray) and arr is value
    if cacheable:
        key = id(value)
        hit = _ARRAY_KEY_CACHE.get(key)
        if hit is not None and hit[0]() is value and hit[3] == value.shape:
            ref, payload, raw, _shape = hit
            if not value.flags.writeable:
                return payload
            if value.flags.c_contiguous:
                try:
                    if memoryview(value).cast("B") == raw:
                        return payload
                except (TypeError, ValueError):
                    pass
    contig = np.ascontiguousarray(arr)
    raw = contig.tobytes()
    payload = (
        contig.dtype.str.encode()
        + b"\x00"
        + repr(contig.shape).encode()
        + b"\x00"
        + raw
    )
    if cacheable:
        if len(_ARRAY_KEY_CACHE) >= _ARRAY_KEY_LIMIT:
            _ARRAY_KEY_CACHE.clear()
        try:
            ref = weakref.ref(value)
        except TypeError:
            return payload
        _ARRAY_KEY_CACHE[key] = (ref, payload, raw, value.shape)
    return payload


def _path_key_parts(path: LanePath) -> tuple[Any, ...]:
    """Content key of a ``LanePath`` with cached array bytes."""
    cached = getattr(path, "_path_key_parts_cache", None)
    if cached is None:
        cached = (
            path.lane_ids,
            path.lane_start_s,
            _array_content_key(path.points),
        )
        object.__setattr__(path, "_path_key_parts_cache", cached)
    return cached


def _follow_prepared(
    ctx: ScenarioContext,
    follow_pts: np.ndarray | None,
    follow_key: bytes | None = None,
) -> geometry.PreparedPolyline | None:
    if follow_pts is None:
        return None
    if follow_key is None:
        follow_key = _array_content_key(follow_pts)
    cache = _lane_data(ctx)._follow_preps
    if follow_key in cache:
        return cache[follow_key]
    result = geometry.prepare_polyline(
        follow_pts, assume_finite=True, need_bounds=False, need_headings=False
    )
    cache[follow_key] = result
    return result


def _clean_follow(follow: np.ndarray | None) -> np.ndarray | None:
    if follow is None:
        return None
    pts = geometry.route_points(follow)
    if pts is None:
        return None
    return pts


def _follow_slice(
    follow_pts: np.ndarray | None,
    junction: np.ndarray,
    direction: int,
    follow_prep: geometry.PreparedPolyline | None = None,
    follow_s: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Portion of ``follow`` leaving ``junction`` in ``direction``.

    Returns the ordered polyline (starting at the junction) and its length.
    Empty when ``follow`` does not reach the junction.
    """
    if follow_pts is None or len(follow_pts) < 2:
        return np.zeros((0, 2), dtype=np.float64), 0.0
    prep = follow_prep if follow_prep is not None else geometry.prepare_polyline(follow_pts)
    ordered, length = geometry.follow_slice_prepared(
        prep, junction, int(direction), float(_FOLLOW_MAX_JUNCTION_DIST_M)
    )
    if len(ordered) < 2 or length < _FOLLOW_MIN_REACH_M:
        return np.zeros((0, 2), dtype=np.float64), 0.0
    return ordered, length


def _choose_branch(
    ctx: ScenarioContext,
    candidates: list[int],
    junction: np.ndarray,
    direction: int,
    current_lane: int,
    follow_pts: np.ndarray | None,
    follow_prep: geometry.PreparedPolyline | None,
    follow_s: np.ndarray | None,
    lane_data: _LaneData,
    follow_key: bytes | None = None,
) -> int | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return int(candidates[0])
    jx, jy = float(junction[0]), float(junction[1])
    if follow_key is None and follow_pts is not None:
        follow_key = _array_content_key(follow_pts)
    key = (
        follow_key,
        tuple(int(c) for c in candidates),
        jx,
        jy,
        int(direction),
        int(current_lane),
    )
    cache = lane_data._branches
    if key in cache:
        return cache[key]
    result = _choose_branch_impl(
        ctx,
        candidates,
        junction,
        direction,
        current_lane,
        follow_pts,
        follow_prep,
        follow_s,
        lane_data,
        follow_key,
    )
    cache[key] = result
    return result


def _choose_branch_impl(
    ctx: ScenarioContext,
    candidates: list[int],
    junction: np.ndarray,
    direction: int,
    current_lane: int,
    follow_pts: np.ndarray | None,
    follow_prep: geometry.PreparedPolyline | None,
    follow_s: np.ndarray | None,
    lane_data: _LaneData,
    follow_key: bytes | None = None,
) -> int | None:
    jx, jy = float(junction[0]), float(junction[1])
    slice_key = (
        None
        if follow_key is None or follow_pts is None
        else (follow_key, jx, jy, int(direction))
    )
    if slice_key is not None:
        cached_slice = lane_data._follow_slices.get(slice_key)
        if cached_slice is not None:
            follow_slice, reach = cached_slice
        else:
            if follow_prep is None and follow_pts is not None:
                follow_prep = _follow_prepared(ctx, follow_pts, follow_key)
            follow_slice, reach = _follow_slice(
                follow_pts, junction, direction, follow_prep, follow_s
            )
            lane_data._follow_slices[slice_key] = (follow_slice, reach)
    else:
        if follow_prep is None and follow_pts is not None:
            follow_prep = _follow_prepared(ctx, follow_pts, follow_key)
        follow_slice, reach = _follow_slice(
            follow_pts, junction, direction, follow_prep, follow_s
        )
    scores: dict[int, float] = {}
    if len(follow_slice) >= 2 and reach >= _FOLLOW_MIN_REACH_M:
        for lid in candidates:
            if direction > 0:
                oriented_prep = lane_data.get(int(lid))
            else:
                oriented_prep = lane_data.reversed(int(lid))
            if oriented_prep is None:
                continue
            cand_len = oriented_prep.total
            if cand_len <= 1e-9:
                continue
            upto = min(reach, cand_len)
            score_key = (
                (slice_key, int(lid), float(upto)) if slice_key is not None else None
            )
            if score_key is not None and score_key in lane_data._branch_scores:
                score = lane_data._branch_scores[score_key]
            else:
                score = geometry.prepared_branch_score(
                    oriented_prep, upto, follow_slice
                )
                if score_key is not None:
                    lane_data._branch_scores[score_key] = score
            if score is not None:
                scores[int(lid)] = float(score)
    if scores:
        best_score = min(scores.values())
        near = [lid for lid, sc in scores.items() if sc <= best_score + 0.25]
        if len(near) == 1:
            return near[0]
        return min(near, key=lambda lid: (scores[lid], lid))

    # Fall back to the straightest continuation through the junction.
    cur_prep = lane_data.get(int(current_lane))
    if cur_prep is None:
        return min(int(c) for c in candidates)
    incoming = cur_prep.heading_end if direction > 0 else cur_prep.heading_end_rev
    if not math.isfinite(incoming):
        return min(int(c) for c in candidates)
    best: tuple[float, int] | None = None
    for lid in candidates:
        prep = lane_data.get(int(lid))
        if prep is None:
            continue
        out_heading = prep.heading_start if direction > 0 else prep.heading_start_rev
        if not math.isfinite(out_heading):
            continue
        bend = abs(float(wrap_angle(out_heading - incoming)))
        score = (bend, int(lid))
        if best is None or score < best:
            best = score
    return None if best is None else best[1]


def lane_chain_polyline(
    ctx: ScenarioContext, lane_ids: Any
) -> tuple[np.ndarray, geometry.PreparedPolyline]:
    """Merged, deduped points and prepared geometry for one lane sequence."""
    data = _lane_data(ctx)
    key = tuple(int(v) for v in lane_ids)
    cached = data._chains.get(key)
    if cached is not None:
        return cached
    parts: list[np.ndarray] = []
    raw_points = data.raw_points
    for lid in key:
        pts = data._raw.get(lid)
        if pts is None:
            pts = raw_points(lid)
        if pts is not None and len(pts):
            parts.append(pts)
    if not parts:
        points = np.zeros((0, 2), dtype=np.float64)
    else:
        points = geometry.polyline_dedupe(np.concatenate(parts, axis=0))
    if points.shape[0] >= 1:
        points.setflags(write=False)
    prep = geometry.prepare_polyline(
        points, assume_finite=True, need_bounds=False, need_headings=False
    )
    result = (points, prep)
    data._chains[key] = result
    return result


def _joined_path(
    ctx: ScenarioContext,
    lane_ids: list[int],
    lane_data: _LaneData | None = None,
) -> LanePath:
    data = lane_data if lane_data is not None else _lane_data(ctx)
    key = tuple(int(v) for v in lane_ids)
    cached = data._joined.get(key)
    if cached is not None:
        return cached
    result = _joined_path_compute(ctx, lane_ids, data)
    data._joined[key] = result
    return result


def _joined_path_compute(
    ctx: ScenarioContext,
    lane_ids: list[int],
    lane_data: _LaneData | None = None,
) -> LanePath:
    data = lane_data if lane_data is not None else _lane_data(ctx)
    chunks: list[np.ndarray] = []
    ids: list[int] = []
    start_indices: list[int] = []
    count = 0
    last_pt: np.ndarray | None = None
    raw_cache = data._raw
    raw_points = data.raw_points
    for lid in lane_ids:
        lid_i = int(lid)
        pts = raw_cache.get(lid_i)
        if pts is None:
            pts = raw_points(lid_i)
        if pts is None:
            continue
        if not chunks:
            ids.append(int(lid))
            start_indices.append(0)
            chunks.append(pts)
            count = len(pts)
            last_pt = pts[-1]
            continue
        if last_pt is not None:
            ddx = float(pts[0, 0]) - float(last_pt[0])
            ddy = float(pts[0, 1]) - float(last_pt[1])
        else:
            ddx = 1.0
            ddy = 1.0
        if ddx * ddx + ddy * ddy <= 1e-12:
            ids.append(int(lid))
            start_indices.append(count - 1)
            if len(pts) > 1:
                chunks.append(pts[1:])
                count += len(pts) - 1
                last_pt = pts[-1]
        else:
            ids.append(int(lid))
            start_indices.append(count)
            chunks.append(pts)
            count += len(pts)
            last_pt = pts[-1]
    if not chunks:
        return LanePath(lane_ids=(), points=np.zeros((0, 2), dtype=np.float64), lane_start_s=())
    points = (
        chunks[0].copy() if len(chunks) == 1 else np.concatenate(chunks, axis=0)
    )
    points.setflags(write=False)
    prep = geometry.prepare_polyline(
        points, assume_finite=True, need_bounds=False, need_headings=False
    )
    starts = tuple(prep.cum[start_indices].tolist())
    path = LanePath(lane_ids=tuple(ids), points=points, lane_start_s=starts)
    object.__setattr__(path, "_prep_geometry", prep)
    return path


def lane_path(
    ctx: ScenarioContext,
    lane_id: int,
    *,
    follow: np.ndarray | None = None,
    back_m: float = 120.0,
    ahead_m: float = 120.0,
    follow_key: bytes | None = None,
) -> LanePath:
    """The path through ``lane_id``, continued both ways.

    Where the lane forks or is joined, the branch nearest to ``follow`` (a
    polyline, normally an observed trajectory) is taken as far as ``follow``
    reaches; beyond it, or without it, the branch that bends least.
    """
    lanes = ctx.scenario.map.lanes
    start = int(lane_id)
    lane_data = _lane_data(ctx)
    if start not in lanes or lane_data.raw_points(start) is None:
        return LanePath(lane_ids=(), points=np.zeros((0, 2), dtype=np.float64), lane_start_s=())
    back_val = float(back_m)
    ahead_val = float(ahead_m)
    base_key = (start, back_val, ahead_val)
    branchless = lane_data._branchless.get(base_key)
    if branchless is not None:
        return branchless
    if follow_key is not None and follow is not None:
        follow_pts = follow if isinstance(follow, np.ndarray) else np.asarray(follow, dtype=np.float64)
    else:
        follow_pts = _clean_follow(follow)
        follow_key = _array_content_key(follow_pts) if follow_pts is not None else None
    key = (start, back_val, ahead_val, follow_key)
    cached = lane_data._paths.get(key)
    if cached is not None:
        return cached
    result, used_follow = _lane_path_impl(
        ctx, lane_data, start, follow_pts, back_val, ahead_val, follow_key
    )
    result.points.setflags(write=False)
    lane_data._paths[key] = result
    if not used_follow:
        lane_data._branchless[base_key] = result
    return result


def _lane_path_impl(
    ctx: ScenarioContext,
    lane_data: _LaneData,
    start: int,
    follow_pts: np.ndarray | None,
    back_m: float,
    ahead_m: float,
    follow_key: bytes | None = None,
) -> tuple[LanePath, bool]:
    follow_prep: geometry.PreparedPolyline | None = None
    follow_s: np.ndarray | None = None
    visited: set[int] = {start}
    successors = lane_data.successors
    predecessors = lane_data.predecessors
    raw_points = lane_data.raw_points
    lane_length = lane_data.length
    raw_cache = lane_data._raw
    len_cache = lane_data._len
    succ_cache = lane_data._succ
    pred_cache = lane_data._pred

    used_follow = False
    # Forward continuation.
    fwd: list[int] = []
    cur = start
    remaining = max(0.0, float(ahead_m))
    while remaining > 1e-6:
        succ_all = succ_cache.get(cur)
        if succ_all is None:
            succ_all = successors(cur)
        if not succ_all:
            break
        if len(succ_all) == 1:
            nxt: int | None = succ_all[0]
            if nxt in visited:
                break
        else:
            succ = [v for v in succ_all if v not in visited]
            if not succ:
                break
            if len(succ) == 1:
                nxt = succ[0]
            else:
                used_follow = True
                cur_pts = raw_cache.get(cur)
                if cur_pts is None:
                    cur_pts = raw_points(cur)
                lane_end = cur_pts[-1] if cur_pts is not None else np.zeros(2)
                nxt = _choose_branch(
                    ctx, succ, lane_end, +1, cur, follow_pts, follow_prep, follow_s, lane_data, follow_key
                )
        if nxt is None:
            break
        nlen = len_cache.get(nxt)
        if nlen is None:
            nlen = lane_length(nxt)
        fwd.append(nxt)
        visited.add(nxt)
        remaining -= nlen
        cur = nxt

    # Backward continuation.
    back: list[int] = []
    cur = start
    remaining = max(0.0, float(back_m))
    while remaining > 1e-6:
        pred_all = pred_cache.get(cur)
        if pred_all is None:
            pred_all = predecessors(cur)
        if not pred_all:
            break
        if len(pred_all) == 1:
            nxt = pred_all[0]
            if nxt in visited:
                break
        else:
            pred = [v for v in pred_all if v not in visited]
            if not pred:
                break
            if len(pred) == 1:
                nxt = pred[0]
            else:
                used_follow = True
                cur_pts = raw_cache.get(cur)
                if cur_pts is None:
                    cur_pts = raw_points(cur)
                lane_start = cur_pts[0] if cur_pts is not None else np.zeros(2)
                nxt = _choose_branch(
                    ctx, pred, lane_start, -1, cur, follow_pts, follow_prep, follow_s, lane_data, follow_key
                )
        if nxt is None:
            break
        nlen = len_cache.get(nxt)
        if nlen is None:
            nlen = lane_length(nxt)
        back.append(nxt)
        visited.add(nxt)
        remaining -= nlen
        cur = nxt

    seq = list(reversed(back)) + [start] + fwd
    return _joined_path(ctx, seq, lane_data), used_follow


class _BesideRange:
    __slots__ = ("ctx", "base", "neighbor", "sf", "side_sign", "_span", "_invalid")

    def __init__(
        self,
        ctx: ScenarioContext,
        base: LanePath,
        neighbor: LanePath,
        sf: float,
        side_sign: float,
    ) -> None:
        self.ctx = ctx
        self.base = base
        self.neighbor = neighbor
        self.sf = sf
        self.side_sign = side_sign
        self._span: tuple[float, float] | None = None
        self._invalid = False

    def compute(self) -> tuple[float, float]:
        if self._span is None:
            s_from, s_to, valid = _beside_span(
                self.ctx, self.base, self.neighbor, self.sf, self.side_sign
            )
            self._span = (s_from, s_to)
            self._invalid = not valid
        return self._span

    def compute_reasons(self) -> tuple[str, str]:
        self.compute()
        if self._invalid:
            return "horizon", "horizon"
        assert self._span is not None
        return _beside_reasons(
            self.ctx,
            self.base,
            self.neighbor,
            self.sf,
            self.side_sign,
            self._span[0],
            self._span[1],
        )


@dataclass(frozen=True)
class Beside:
    """A same-direction path next to another one.

    The separate-lane arclength range is computed lazily: callers looking only
    for the neighbour path and its separation avoid the range scan.
    """

    path: LanePath
    separation_m: float  # centre to centre at the queried position
    _lazy: Any = field(default=None, repr=False, compare=False)
    _span: tuple[float, float] | None = field(default=None, repr=False, compare=False)
    _reasons: tuple[str, str] | None = field(default=None, repr=False, compare=False)

    def _span_values(self) -> tuple[float, float]:
        if self._span is None:
            if self._lazy is None:
                raise RuntimeError("Beside has no lazy range")
            object.__setattr__(self, "_span", self._lazy.compute())
        return self._span  # type: ignore[return-value]

    def _reason_values(self) -> tuple[str, str]:
        if self._reasons is None:
            if self._lazy is None:
                raise RuntimeError("Beside has no lazy range")
            object.__setattr__(self, "_reasons", self._lazy.compute_reasons())
        return self._reasons  # type: ignore[return-value]

    @property
    def s_from(self) -> float:  # Range of arclength on the *base* path over which
        return self._span_values()[0]  # the two are separate lanes.

    @property
    def s_to(self) -> float:
        return self._span_values()[1]

    # What bounds that range: "fork" (they part from one lane), "join" (they
    # become one lane), "opens"/"ends" (the neighbour begins or stops without
    # a connection), or "horizon" (still separate where the path was cut off).
    @property
    def from_reason(self) -> str:
        return self._reason_values()[0]

    @property
    def to_reason(self) -> str:
        return self._reason_values()[1]


def _beside_span(
    ctx: ScenarioContext,
    base: LanePath,
    neighbor: LanePath,
    sf: float,
    side_sign: float,
) -> tuple[float, float, bool]:
    base_prep = base._prepared()
    total = base_prep.total
    neighbor_pts = np.asarray(neighbor.points, dtype=np.float64)
    lane_data = _lane_data(ctx)
    range_key = (
        _path_key_parts(base),
        _path_key_parts(neighbor),
        float(side_sign),
    )
    cached = lane_data._ranges.get(range_key)
    if cached is None:
        events: list[float] = [0.0, total]
        for v in base.lane_start_s:
            if np.isfinite(v):
                events.append(float(v))
        event_points: list[np.ndarray] = []
        for lid in neighbor.lane_ids:
            prep_l = lane_data.get(int(lid))
            if prep_l is None:
                continue
            event_points.extend([prep_l.points[0], prep_l.points[-1]])
        neighbor_start = neighbor_pts[0]
        neighbor_end = neighbor_pts[-1]
        event_points.extend([neighbor_start, neighbor_end])
        if event_points:
            events.extend(_event_s_on_base(base, event_points))
        clipped_events = [
            min(max(v, 0.0), total)
            for v in events
            if np.isfinite(v) and -1e-6 <= v <= total + 1e-6
        ]
        clipped_events.sort()
        uniq: list[float] = []
        for v in clipped_events:
            if not uniq or abs(v - uniq[-1]) > 1e-4:
                uniq.append(v)
        pairs = [(a, b) for a, b in zip(uniq[:-1], uniq[1:], strict=True) if b - a > 1e-6]
        mids = np.asarray([0.5 * (a + b) for a, b in pairs], dtype=np.float64)
        valid_flags = geometry.prepared_relation_check_many(
            base_prep,
            mids,
            neighbor._prepared(),
            float(side_sign),
            float(_SAME_DIRECTION_RAD),
            float(_MIN_SEPARATION_M),
            float(_MAX_SEPARATION_M),
        )
        intervals: list[tuple[float, float]] = []
        for (a, b), is_valid in zip(pairs, valid_flags.tolist(), strict=True):
            if not is_valid:
                continue
            if intervals and abs(intervals[-1][1] - a) <= 1e-6:
                intervals[-1] = (intervals[-1][0], b)
            else:
                intervals.append((a, b))
        cached = tuple(intervals)
        lane_data._ranges[range_key] = cached
    intervals = list(cached)
    chosen: tuple[float, float] | None = None
    for a, b in intervals:
        if a - 1e-4 <= sf <= b + 1e-4:
            chosen = (a, b)
            break
    if chosen is None:
        # A query exactly at a boundary can still be inside a tiny interval
        # not sampled above; require the exact position itself to be valid.
        valid_now, _ = _relation_at(base, neighbor, sf, side_sign)
        if not valid_now:
            return (sf, sf, False)
        chosen = (sf, sf)
    return (float(chosen[0]), float(chosen[1]), True)


def _beside_reasons(
    ctx: ScenarioContext,
    base: LanePath,
    neighbor: LanePath,
    sf: float,
    side_sign: float,
    s_from: float,
    s_to: float,
) -> tuple[str, str]:
    base_prep = base._prepared()
    total = base_prep.total
    neighbor_pts = np.asarray(neighbor.points, dtype=np.float64)
    lane_data = _lane_data(ctx)
    base_lane_set = {int(v) for v in base.lane_ids}
    neighbor_lane_set = {int(v) for v in neighbor.lane_ids}
    from_reason = _range_reason(
        ctx,
        base,
        neighbor,
        s_from,
        total,
        is_start=True,
        neighbor_pts=neighbor_pts,
        lane_data=lane_data,
        base_lane_set=base_lane_set,
        neighbor_lane_set=neighbor_lane_set,
    )
    to_reason = _range_reason(
        ctx,
        base,
        neighbor,
        s_to,
        total,
        is_start=False,
        neighbor_pts=neighbor_pts,
        lane_data=lane_data,
        base_lane_set=base_lane_set,
        neighbor_lane_set=neighbor_lane_set,
    )
    return (from_reason, to_reason)


def _lane_index(ctx: ScenarioContext) -> _LaneIndex:
    graph = getattr(ctx, "_lane_graph", None)
    cached = getattr(ctx, "_lane_paths_index_cache", None)
    if cached is not None and cached[0] is ctx.scenario.map and cached[1] is graph:
        return cached[2]

    def build() -> _LaneIndex:
        ids: list[int] = []
        minx_l: list[float] = []
        maxx_l: list[float] = []
        miny_l: list[float] = []
        maxy_l: list[float] = []
        chunks: list[np.ndarray] = []
        offsets = [0]
        count = 0
        lane_data = _lane_data(ctx)
        raw_cache = lane_data._raw
        graph = getattr(ctx, "_lane_graph", None)
        graph_pts = (
            getattr(graph, "_lane_points_cache", None) if graph is not None else None
        )
        graph_bboxes = (
            graph.lane_bboxes()
            if graph is not None and hasattr(graph, "lane_bboxes")
            else None
        )
        for lid, lane in ctx.scenario.map.lanes.items():
            lid_i = int(lid)
            pts = graph_pts.get(lid_i) if graph_pts is not None else None
            finite_known = (
                pts is not None
                and graph_bboxes is not None
                and lid_i in graph_bboxes
            )
            if pts is None:
                raw = lane.centerline
                pts = np.asarray(raw, dtype=np.float64)
                if pts.ndim != 2 or pts.shape[1] != 2:
                    pts = pts.reshape(-1, 2)
            if pts.shape[0] < 2:
                continue
            if not finite_known and not np.isfinite(pts).all():
                continue
            if not pts.flags.c_contiguous:
                pts = np.ascontiguousarray(pts)
            bbox = graph_bboxes.get(lid_i) if graph_bboxes is not None else None
            if bbox is not None:
                mnx, mny, mxx, mxy = bbox
            else:
                mins = pts.min(axis=0)
                maxs = pts.max(axis=0)
                mnx, mny, mxx, mxy = (
                    float(mins[0]),
                    float(mins[1]),
                    float(maxs[0]),
                    float(maxs[1]),
                )
            ids.append(lid_i)
            raw_cache[lid_i] = pts
            minx_l.append(mnx)
            maxx_l.append(mxx)
            miny_l.append(mny)
            maxy_l.append(mxy)
            chunks.append(pts)
            count += pts.shape[0]
            offsets.append(count)
        flat_pts = (
            np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float64)
            if chunks
            else np.zeros((0, 2), dtype=np.float64)
        )
        flat = (flat_pts, np.asarray(offsets, dtype=np.int64))
        return _LaneIndex(
            ids,
            np.asarray(minx_l, dtype=np.float64),
            np.asarray(maxx_l, dtype=np.float64),
            np.asarray(miny_l, dtype=np.float64),
            np.asarray(maxy_l, dtype=np.float64),
            lane_data,
            flat,
        )

    result = ctx.memo(("lane_paths.lane_index",), build)
    with contextlib.suppress(Exception):
        ctx._lane_paths_index_cache = (ctx.scenario.map, graph, result)
    return result


def _point_and_tangent_values(
    path: LanePath, s: float
) -> tuple[float, float, float, float] | None:
    return geometry.prepared_point_tangent(path._prepared(), float(s))


def _relation_at(
    base: LanePath,
    other: LanePath,
    s_base: float,
    side_sign: float,
) -> tuple[bool, float]:
    """Whether ``other`` runs beside ``base`` at ``s_base``; (ok, separation)."""
    return geometry.prepared_relation_check(
        base._prepared(),
        float(s_base),
        other._prepared(),
        float(side_sign),
        float(_SAME_DIRECTION_RAD),
        float(_MIN_SEPARATION_M),
        float(_MAX_SEPARATION_M),
    )


def _event_s_on_base(base: LanePath, points: list[np.ndarray]) -> list[float]:
    if not points:
        return []
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    s_vals, _d = geometry.prepared_locate_sd(base._prepared(), arr)
    return [float(s) for s in s_vals if np.isfinite(s)]


def path_beside(
    ctx: ScenarioContext,
    base: LanePath,
    s: float,
    side: str,
    *,
    follow: np.ndarray | None = None,
) -> Beside | None:
    """The nearest same-direction lane on ``side`` ("left"/"right") at ``s``.

    Decided from geometry; WOMD neighbour lists are incomplete and only break
    ties. ``None`` when no separate lane is there, e.g. before a fork.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    if base.lane_ids is None or len(base.points) < 2:
        return None
    follow_pts = _clean_follow(follow)
    follow_key = _array_content_key(follow_pts) if follow_pts is not None else None
    key = (
        "lane_paths.path_beside",
        _path_key_parts(base),
        float(s),
        side,
        follow_key,
    )
    return ctx.memo(key, lambda: _path_beside_impl(ctx, base, float(s), side, follow_pts))


def _path_beside_fact(
    ctx: ScenarioContext,
    base: LanePath,
    s: float,
    side: str,
    follow: np.ndarray | None = None,
) -> Beside | None:
    """Uncached path_beside used when the caller has its own fact cache."""
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    if base.lane_ids is None or len(base.points) < 2:
        return None
    return _path_beside_impl(ctx, base, float(s), side, _clean_follow(follow))


def _path_beside_rounded(
    ctx: ScenarioContext,
    base: LanePath,
    s: float,
    rounded_s: int,
    side: str,
    follow_pts: np.ndarray | None,
    follow_key: bytes | None,
    follow_len: float | None = None,
) -> Beside | None:
    """Scene-cached beside fact keyed by the detector's rounded position."""
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    if base.lane_ids is None or len(base.points) < 2:
        return None
    cache = _lane_data(ctx)._beside
    key = (_path_key_parts(base), int(rounded_s), side, follow_key)
    cached = cache.get(key)
    if cached is not None or key in cache:
        return cached
    result = _path_beside_impl(
        ctx, base, float(s), side, follow_pts, follow_key, follow_len
    )
    cache[key] = result
    return result


def _path_beside_impl(
    ctx: ScenarioContext,
    base: LanePath,
    s: float,
    side: str,
    follow_pts: np.ndarray | None,
    follow_key: bytes | None = None,
    follow_len: float | None = None,
) -> Beside | None:
    side_sign = 1.0 if side == "left" else -1.0
    base_prep = base._prepared()
    total = base_prep.total
    sf = float(s)
    if not np.isfinite(sf) or sf < -1e-6 or sf > total + 1e-6:
        return None
    sf = min(max(sf, 0.0), total)

    # --- find candidate lanes alongside the queried position ------------
    lane_index = _lane_index(ctx)
    lane_index_lane_data = _lane_data(ctx)
    lane_ids = base.lane_ids
    lane_starts = base.lane_start_s
    if not lane_ids or len(lane_starts) != len(lane_ids):
        base_lane = -1
    else:
        k = bisect_right(lane_starts, sf) - 1
        if k < 0:
            k = 0
        elif k > len(lane_ids) - 1:
            k = len(lane_ids) - 1
        base_lane = int(lane_ids[k])
    base_lane_obj = ctx.scenario.map.lanes.get(int(base_lane))
    listed_key = (int(base_lane), side)
    listed_arr = lane_index_lane_data._listed.get(listed_key)
    if listed_arr is None:
        neighbor_entries = (
            (
                base_lane_obj.left_neighbors
                if side == "left"
                else base_lane_obj.right_neighbors
            )
            if base_lane_obj is not None
            else ()
        )
        listed_arr = np.fromiter(
            (int(n.lane_id) for n in neighbor_entries),
            dtype=np.int64,
            count=len(neighbor_entries),
        )
        lane_index_lane_data._listed[listed_key] = listed_arr
    base_ids_arr = getattr(base, "_lane_ids_arr", None)
    if base_ids_arr is None:
        base_ids_arr = np.asarray(base.lane_ids, dtype=np.int64)
        object.__setattr__(base, "_lane_ids_arr", base_ids_arr)
    chosen_lid = geometry.beside_lane_at_point(
        base_prep,
        sf,
        lane_index,
        base_ids_arr,
        listed_arr,
        side_sign,
        float(_SAME_DIRECTION_RAD),
        float(_MIN_SEPARATION_M),
        float(_MAX_SEPARATION_M),
        float(_TIE_TOL_M),
    )
    if chosen_lid < 0:
        return None

    if follow_pts is not None:
        neighbor = lane_path(
            ctx, chosen_lid, follow=follow_pts, follow_key=follow_key
        )
    else:
        neighbor = lane_path(ctx, chosen_lid, follow=base_prep.points)
    if neighbor.lane_ids is None or len(neighbor.points) < 2:
        return None
    ok, sep_at_query = _relation_at(base, neighbor, sf, side_sign)
    if not ok:
        return None
    return Beside(
        path=neighbor,
        separation_m=float(sep_at_query),
        _lazy=_BesideRange(ctx, base, neighbor, float(sf), float(side_sign)),
    )


def _path_lane_inside(path: LanePath, s: float, total: float, *, after: bool) -> int:
    eps = min(0.05, max(1e-4, total * 1e-4))
    if after:
        probe = min(total, s + eps) if s < total - 1e-9 else s
    else:
        probe = max(0.0, s - eps) if s > 1e-9 else s
    return path.lane_at(probe)


def _range_reason(
    ctx: ScenarioContext,
    base: LanePath,
    neighbor: LanePath,
    s_boundary: float,
    base_total: float,
    *,
    is_start: bool,
    neighbor_pts: np.ndarray,
    lane_data: _LaneData | None = None,
    base_lane_set: set[int] | None = None,
    neighbor_lane_set: set[int] | None = None,
) -> str:
    """Name what bounds a beside range at one end."""
    s_in = min(max(s_boundary + (0.05 if is_start else -0.05), 0.0), base_total)
    base_in_lane = _path_lane_inside(base, s_in, base_total, after=is_start)
    # Neighbor lane at the same place.
    base_prep = base._prepared()
    bx_in, by_in, _btx, _bty, base_valid = geometry.prepared_sample_values(
        base_prep, s_in
    )
    neighbor_in_lane = -1
    sn_at_in = np.nan
    neighbor_prep = neighbor._prepared()
    neighbor_total = neighbor_prep.total
    if base_valid and np.isfinite(bx_in) and np.isfinite(by_in):
        sn, _dn, _px, _py, _tx, _ty = geometry.prepared_locate_xy(
            neighbor_prep, bx_in, by_in
        )
        if np.isfinite(sn):
            sn_at_in = float(sn)
            neighbor_in_lane = _path_lane_inside(
                neighbor, sn_at_in, neighbor_total, after=is_start
            )

    if lane_data is None:
        lane_data = _lane_data(ctx)
    ent_b = lane_data.entries(base_in_lane)
    ent_n = lane_data.entries(neighbor_in_lane)
    if base_lane_set is None:
        base_lane_set = {int(v) for v in base.lane_ids}
    if neighbor_lane_set is None:
        neighbor_lane_set = {int(v) for v in neighbor.lane_ids}
    ext_b_map = lane_data.exits(base_in_lane)
    ext_n_map = lane_data.exits(neighbor_in_lane)

    def is_fork() -> bool:
        if base_in_lane >= 0 and neighbor_in_lane >= 0 and base_in_lane == neighbor_in_lane:
            return False
        common_pred = (ent_b & ent_n) - base_lane_set
        if common_pred:
            return True
        # A sibling branch of the lane immediately before on the base path.
        if ent_n & base_lane_set:
            for p in ent_n & base_lane_set:
                if base_in_lane in lane_data.exits(p):
                    return True
        if ent_b & neighbor_lane_set:
            for p in ent_b & neighbor_lane_set:
                if neighbor_in_lane in lane_data.exits(p):
                    return True
        # Both are exits of one predecessor lane.
        for p in ent_b | ent_n:
            lifts = lane_data.exits(p)
            if (
                base_in_lane in lifts
                and neighbor_in_lane in lifts
                and base_in_lane != neighbor_in_lane
            ):
                return True
        return False

    def is_join() -> bool:
        if base_in_lane >= 0 and neighbor_in_lane >= 0 and base_in_lane == neighbor_in_lane:
            return True
        # Both lead into the same downstream lane (or neighbor directly enters
        # a lane on the base path).
        if ext_b_map & ext_n_map:
            return True
        if ext_n_map & base_lane_set:
            return True
        if ext_b_map & neighbor_lane_set:
            return True
        if ent_b & neighbor_lane_set and base_in_lane in ext_n_map:
            return True
        return bool(ent_n & base_lane_set and neighbor_in_lane in ext_b_map)

    def neighbor_end_is_cut() -> bool:
        if not neighbor.lane_ids:
            return False
        edge = neighbor.lane_ids[0] if is_start else neighbor.lane_ids[-1]
        rel = lane_data.entries(edge) if is_start else lane_data.exits(edge)
        return bool(rel - neighbor_lane_set)

    def base_end_is_cut() -> bool:
        if not base.lane_ids:
            return False
        edge = base.lane_ids[0] if is_start else base.lane_ids[-1]
        rel = lane_data.entries(edge) if is_start else lane_data.exits(edge)
        return bool(rel - base_lane_set)

    at_base_end = abs(s_boundary - (0.0 if is_start else base_prep.total)) <= 0.15
    # Map boundary to neighbor path arclength to see whether neighbor starts/ends.
    at_neighbor_edge = False
    n_edge_kind_cut = False
    if np.isfinite(sn_at_in):
        at_neighbor_edge = (
            sn_at_in <= 0.15 if is_start else sn_at_in >= neighbor_total - 0.15
        )
    if at_neighbor_edge:
        n_edge_kind_cut = neighbor_end_is_cut()

    if is_start:
        if is_fork():
            return "fork"
        if is_join() and not at_base_end:
            return "join"
        if at_neighbor_edge and not at_base_end:
            if n_edge_kind_cut:
                return "horizon"
            return "opens"
        if at_neighbor_edge and at_base_end:
            if n_edge_kind_cut or base_end_is_cut():
                return "horizon"
            # Both paths begin here without a connection.
            return "opens"
        if at_base_end:
            if base_end_is_cut() or n_edge_kind_cut:
                return "horizon"
            return "opens"
        return "horizon"
    else:
        if is_join():
            return "join"
        if is_fork() and not at_base_end:
            return "fork"
        if at_neighbor_edge and not at_base_end:
            if n_edge_kind_cut:
                return "horizon"
            return "ends"
        if at_neighbor_edge and at_base_end:
            if n_edge_kind_cut or base_end_is_cut():
                return "horizon"
            return "ends"
        if at_base_end:
            if base_end_is_cut() or n_edge_kind_cut:
                return "horizon"
            return "ends"
        return "horizon"


@dataclass(frozen=True)
class _NearestTable:
    lane_ids: np.ndarray
    starts: np.ndarray
    vecs: np.ndarray
    l2: np.ndarray
    dirx: np.ndarray
    diry: np.ndarray


def _nearest_table(ctx: ScenarioContext) -> _NearestTable:
    def build() -> _NearestTable:
        point_parts: list[np.ndarray] = []
        lane_parts: list[np.ndarray] = []
        for raw_lid, lane in ctx.scenario.map.lanes.items():
            pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
            if pts.shape[0] < 2 or not np.isfinite(pts).all():
                continue
            point_parts.append(np.ascontiguousarray(pts))
            lane_parts.append(
                np.full(pts.shape[0], int(raw_lid), dtype=np.int64)
            )
        if not point_parts:
            empty = np.zeros((0, 2), dtype=np.float64)
            return _NearestTable(
                np.zeros(0, dtype=np.int64),
                empty,
                empty,
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        flat = np.concatenate(point_parts, axis=0)
        point_lane = np.concatenate(lane_parts, axis=0)
        a = flat[:-1]
        b = flat[1:]
        vec_all = b - a
        l2_all = np.sum(vec_all * vec_all, axis=1)
        good = (point_lane[:-1] == point_lane[1:]) & (l2_all > 1e-18)
        starts = np.ascontiguousarray(a[good], dtype=np.float64)
        vec = np.ascontiguousarray(vec_all[good], dtype=np.float64)
        l2 = np.ascontiguousarray(l2_all[good], dtype=np.float64)
        lane_ids = np.ascontiguousarray(point_lane[:-1][good], dtype=np.int64)
        lens = np.sqrt(l2)
        return _NearestTable(
            lane_ids,
            starts,
            vec,
            l2,
            vec[:, 0] / lens,
            vec[:, 1] / lens,
        )

    return ctx.memo(("lane_paths.nearest_table.v3",), build)


def nearest_lane_geometry(
    ctx: ScenarioContext,
    point: np.ndarray,
    heading: float | None,
    *,
    max_distance_m: float = 8.0,
    max_angle_rad: float = np.deg2rad(75.0),
) -> tuple[int, float, float, float]:
    """Nearest compatible lane id, centreline distance, and lane tangent."""
    table = _nearest_table(ctx)
    if table.lane_ids.size == 0:
        return -1, float("inf"), float("nan"), float("nan")
    p = np.asarray(point, dtype=np.float64).reshape(2)
    if not np.isfinite(p).all():
        return -1, float("inf"), float("nan"), float("nan")
    delta = p[None, :] - table.starts
    t = np.clip(
        (delta[:, 0] * table.vecs[:, 0] + delta[:, 1] * table.vecs[:, 1])
        / table.l2,
        0.0,
        1.0,
    )
    diff = delta - t[:, None] * table.vecs
    dist2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
    if heading is not None and np.isfinite(heading):
        hx = float(np.cos(float(heading)))
        hy = float(np.sin(float(heading)))
        gate = float(np.cos(float(max_angle_rad))) - 1e-9
        compat = table.dirx * hx + table.diry * hy >= gate
        if not bool(np.any(compat)):
            return -1, float("inf"), float("nan"), float("nan")
        dist2 = np.where(compat, dist2, np.inf)
    best = int(np.argmin(dist2))
    best_d2 = float(dist2[best])
    if not np.isfinite(best_d2) or best_d2 > float(max_distance_m) ** 2 + 1e-9:
        return -1, float("inf"), float("nan"), float("nan")
    return (
        int(table.lane_ids[best]),
        float(np.sqrt(max(0.0, best_d2))),
        float(table.dirx[best]),
        float(table.diry[best]),
    )


def nearest_lane_geometry_many(
    ctx: ScenarioContext,
    points: np.ndarray,
    headings: np.ndarray | None = None,
    *,
    max_distance_m: float = 8.0,
    max_angle_rad: float = np.deg2rad(75.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch nearest-lane geometry for many points (and optional headings)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = pts.shape[0]
    lid_out = np.full(n, -1, dtype=np.int64)
    dist_out = np.full(n, float("inf"), dtype=np.float64)
    tx_out = np.full(n, np.nan, dtype=np.float64)
    ty_out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return lid_out, dist_out, tx_out, ty_out
    table = _nearest_table(ctx)
    if table.lane_ids.size == 0:
        return lid_out, dist_out, tx_out, ty_out
    if headings is None:
        compat = np.ones((n, table.lane_ids.shape[0]), dtype=bool)
    else:
        h = np.asarray(headings, dtype=np.float64).reshape(-1)
        compat = np.zeros((n, table.lane_ids.shape[0]), dtype=bool)
        ok_h = np.isfinite(h)
        if np.any(ok_h):
            hx = np.cos(h[ok_h])[:, None]
            hy = np.sin(h[ok_h])[:, None]
            compat[ok_h] = (
                table.dirx[None, :] * hx + table.diry[None, :] * hy
                >= float(np.cos(float(max_angle_rad))) - 1e-9
            )
    # process in chunks to keep memory bounded
    chunk = max(1, int(2_000_000 // max(1, table.lane_ids.shape[0])))
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        p = pts[lo:hi]
        finite_p = np.isfinite(p).all(axis=1)
        if not bool(np.any(finite_p)):
            continue
        starts = table.starts[None, :, :]
        vecs = table.vecs[None, :, :]
        l2 = table.l2[None, :]
        delta = p[:, None, :] - starts
        t = np.clip(
            (delta[:, :, 0] * vecs[:, :, 0] + delta[:, :, 1] * vecs[:, :, 1])
            / l2,
            0.0,
            1.0,
        )
        closest = starts + t[:, :, None] * vecs
        diff = p[:, None, :] - closest
        dist2 = diff[:, :, 0] * diff[:, :, 0] + diff[:, :, 1] * diff[:, :, 1]
        allowed = compat[lo:hi] & finite_p[:, None]
        dist2 = np.where(allowed, dist2, np.inf)
        best = np.argmin(dist2, axis=1)
        rows = np.arange(hi - lo)
        best_d2 = dist2[rows, best]
        ok = np.isfinite(best_d2) & (
            best_d2 <= float(max_distance_m) ** 2 + 1e-9
        )
        if bool(np.any(ok)):
            r_idx = rows[ok]
            c_idx = best[ok]
            lid_out[lo + r_idx] = table.lane_ids[c_idx]
            dist_out[lo + r_idx] = np.sqrt(
                np.maximum(0.0, best_d2[ok])
            )
            tx_out[lo + r_idx] = table.dirx[c_idx]
            ty_out[lo + r_idx] = table.diry[c_idx]
    return lid_out, dist_out, tx_out, ty_out


def nearest_lane_match(
    ctx: ScenarioContext,
    point: np.ndarray,
    heading: float | None,
    *,
    max_distance_m: float = 8.0,
    max_angle_rad: float = np.deg2rad(75.0),
) -> tuple[int, float]:
    """Nearest compatible lane id and its centreline distance."""
    lid, dist, _tx, _ty = nearest_lane_geometry(
        ctx,
        point,
        heading,
        max_distance_m=max_distance_m,
        max_angle_rad=max_angle_rad,
    )
    return lid, dist


def nearest_lane_id(
    ctx: ScenarioContext,
    point: np.ndarray,
    heading: float | None,
    *,
    max_distance_m: float = 8.0,
    max_angle_rad: float = np.deg2rad(75.0),
) -> int:
    """Nearest map lane with a compatible travel direction (lightweight)."""
    lid, _dist = nearest_lane_match(
        ctx,
        point,
        heading,
        max_distance_m=max_distance_m,
        max_angle_rad=max_angle_rad,
    )
    return lid


__all__ = ["Beside", "LanePath", "lane_path", "nearest_lane_geometry", "nearest_lane_id", "nearest_lane_match", "path_beside"]
