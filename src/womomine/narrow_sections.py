"""Narrow road sections along a route.

For a route, at about one-metre spacing, cast rays perpendicular to the route
to the left and to the right.  On each side the nearest boundary is either a
road edge (``map.road_edges``) or a vehicle that stayed stationary for the
whole observation (parked cars, including vehicles partly on the carriageway).
The left and right distances add up to the road width there.  The boundary
points themselves are returned too: a section on the far side of a median or
barrier must not be matched to a vehicle whose path never enters the corridor
between these boundaries.

This module answers only where the road is narrow and where its two boundaries
run.  Whether two particular vehicles are too wide for it, whether they travel
in opposite directions and who waits are decided in the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine import agent_facts, geometry, stationary
from womomine.context import ScenarioContext
from womomine.stationary import DEFAULT_CONFIG as STATIONARY_CONFIG
from womomine.stationary import StationaryConfig, stationary_mask

N_STEPS = 91


@dataclass(frozen=True)
class NarrowSectionConfig:
    """Thresholds with units for measuring the width along a route.

    ``sample_step_m=1.0`` follows design 11.8 ("about every 1 m").
    ``max_boundary_distance_m=15.0`` caps a ray; a side without a boundary
    inside that distance is treated as open (not a narrow section).  A 15 m
    half-width already exceeds every C1 narrow width by far, while keeping the
    ray search local.  The
    stationary range defaults to the whole 91-step observation because a
    parked vehicle must stay stopped for the whole time it borders the route.
    """

    sample_step_m: float = 1.0
    max_boundary_distance_m: float = 15.0
    stationary_start: int = 0
    stationary_end: int = N_STEPS - 1
    stationary: StationaryConfig = STATIONARY_CONFIG


DEFAULT_CONFIG = NarrowSectionConfig()


@dataclass(frozen=True)
class WidthProfile:
    """Width measurements along a route, one row per sampled position."""

    s: np.ndarray
    xy: np.ndarray
    tangent: np.ndarray
    width_m: np.ndarray
    left_distance_m: np.ndarray
    right_distance_m: np.ndarray
    left_boundary: np.ndarray
    right_boundary: np.ndarray


@dataclass(frozen=True)
class NarrowSection:
    """A contiguous stretch whose width is below the requested limit."""

    s_from: float
    s_to: float
    min_width_m: float
    s: np.ndarray
    width_m: np.ndarray
    centerline: np.ndarray
    left_boundary: np.ndarray
    right_boundary: np.ndarray


class _RoadGeometry:
    __slots__ = ("edge_min", "edge_max", "starts", "ends", "owner")

    def __init__(
        self,
        edge_min: np.ndarray,
        edge_max: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        owner: np.ndarray,
    ) -> None:
        self.edge_min = edge_min
        self.edge_max = edge_max
        self.starts = starts
        self.ends = ends
        self.owner = owner


def _road_geometry(ctx: ScenarioContext) -> _RoadGeometry:
    def build() -> _RoadGeometry:
        chunks: list[np.ndarray] = []
        lengths: list[int] = []
        for raw in ctx.scenario.map.road_edges:
            pts = np.asarray(raw)
            if pts.ndim != 2 or pts.shape[1] != 2:
                pts = pts.reshape(-1, 2)
            if pts.shape[0] < 2:
                continue
            chunks.append(np.ascontiguousarray(pts))
            lengths.append(pts.shape[0])
        if not chunks:
            return _RoadGeometry(
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
            )
        lengths_arr = np.asarray(lengths, dtype=np.int64)
        offsets = np.zeros(len(chunks) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths_arr)
        flat = np.asarray(np.vstack(chunks), dtype=np.float64)
        if not np.isfinite(flat).all():
            bad = ~np.isfinite(flat).all(axis=1)
            bad_per = np.add.reduceat(bad.astype(np.int64), offsets[:-1])
            keep = [i for i, n in enumerate(bad_per.tolist()) if n == 0]
            chunks = [chunks[i] for i in keep]
            if not chunks:
                return _RoadGeometry(
                    np.zeros((0, 2), dtype=np.float64),
                    np.zeros((0, 2), dtype=np.float64),
                    np.zeros((0, 2), dtype=np.float64),
                    np.zeros((0, 2), dtype=np.float64),
                    np.zeros(0, dtype=np.int64),
                )
            lengths_arr = np.asarray([c.shape[0] for c in chunks], dtype=np.int64)
            offsets = np.zeros(len(chunks) + 1, dtype=np.int64)
            offsets[1:] = np.cumsum(lengths_arr)
            flat = np.asarray(np.vstack(chunks), dtype=np.float64)
        starts_idx = offsets[:-1]
        edge_min = np.minimum.reduceat(flat, starts_idx)
        edge_max = np.maximum.reduceat(flat, starts_idx)
        seg = flat[1:] - flat[:-1]
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        boundary = np.zeros(seg_len.shape[0], dtype=bool)
        if offsets.shape[0] > 2:
            boundary[offsets[1:-1] - 1] = True
        good = (~boundary) & (seg_len > 1e-9)
        owner_pts = np.repeat(
            np.arange(len(chunks), dtype=np.int64), lengths_arr
        )
        owner = owner_pts[:-1][good]
        return _RoadGeometry(
            np.asarray(edge_min, dtype=np.float64),
            np.asarray(edge_max, dtype=np.float64),
            np.ascontiguousarray(flat[:-1][good]),
            np.ascontiguousarray(flat[1:][good]),
            np.ascontiguousarray(owner),
        )

    return ctx.memo(("narrow_sections.road_geometry.v1",), build)


def _road_segments(ctx: ScenarioContext) -> tuple[np.ndarray, np.ndarray]:
    geom = _road_geometry(ctx)
    return geom.starts, geom.ends


def _stationary_boxes(
    ctx: ScenarioContext,
    start: int,
    end: int,
    config: StationaryConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Edge segments of stationary vehicle bodies with centres and owners."""

    def build() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mask = stationary_mask(ctx, start, end, config)
        agents = ctx.scenario.agents
        interp = ctx.interp
        xy_all = np.asarray(interp.xy, dtype=np.float64)
        valid_all = np.asarray(interp.valid, dtype=bool)
        steps = np.arange(
            max(0, int(start)), min(N_STEPS - 1, int(end)) + 1, dtype=np.int64
        )
        owners_idx = np.flatnonzero(mask)
        if owners_idx.size == 0 or steps.size == 0:
            return (
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
            )
        pts_all = xy_all[owners_idx][:, steps, :]
        keep = valid_all[owners_idx][:, steps] & np.isfinite(pts_all).all(axis=-1)
        counts = np.count_nonzero(keep, axis=1)
        keep_rows = counts > 0
        owners_idx = owners_idx[keep_rows]
        pts_all = pts_all[keep_rows]
        keep = keep[keep_rows]
        counts = counts[keep_rows]
        centers = np.sum(
            np.where(keep[:, :, None], pts_all, 0.0), axis=1
        ) / np.maximum(counts[:, None], 1.0)
        facts = agent_facts.agent_facts(ctx)
        headings = facts.heading[owners_idx]
        headings = np.where(np.isfinite(headings), headings, 0.0)
        size = np.asarray(agents.size, dtype=np.float64)
        types = np.asarray(agents.types, dtype=np.int64)
        default_l = np.array([4.5, 4.5, 0.6, 1.8, 4.5], dtype=np.float64)
        default_w = np.array([1.9, 1.9, 0.6, 0.8, 1.9], dtype=np.float64)
        def_l = default_l[np.clip(types[owners_idx], 0, 4)]
        def_w = default_w[np.clip(types[owners_idx], 0, 4)]
        lengths = size[owners_idx, 0]
        widths = size[owners_idx, 1]
        lengths = np.where(np.isfinite(lengths) & (lengths > 0.0), lengths, def_l)
        widths = np.where(np.isfinite(widths) & (widths > 0.0), widths, def_w)
        u = np.column_stack([np.cos(headings), np.sin(headings)])
        v = np.column_stack([-np.sin(headings), np.cos(headings)])
        corners = geometry.box_corners(
            centers,
            u,
            v,
            (0.5 * lengths)[:, None],
            (0.5 * widths)[:, None],
        )
        nxt = np.roll(corners, -1, axis=1)
        starts = np.ascontiguousarray(corners.reshape(-1, 2), dtype=np.float64)
        ends = np.ascontiguousarray(nxt.reshape(-1, 2), dtype=np.float64)
        owner_edges = np.repeat(owners_idx, 4).astype(np.int64)
        return starts, ends, owner_edges, centers, owners_idx.astype(np.int64)

    return ctx.memo(
        ("narrow_sections.stationary_boxes.v2", int(start), int(end), config),
        build,
    )


def _ray_min_batch(
    points: np.ndarray,
    directions: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    max_distance: float,
) -> np.ndarray:
    """Nearest positive ray/segment intersection distance for each row."""
    n = points.shape[0]
    out = np.full(n, np.inf, dtype=np.float64)
    if n == 0 or starts.shape[0] == 0:
        return out
    seg_minx = np.minimum(starts[:, 0], ends[:, 0])
    seg_maxx = np.maximum(starts[:, 0], ends[:, 0])
    seg_miny = np.minimum(starts[:, 1], ends[:, 1])
    seg_maxy = np.maximum(starts[:, 1], ends[:, 1])
    cap = float(max_distance)
    chunk = 64 if starts.shape[0] > 64 else n
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        pts = points[lo:hi]
        if starts.shape[0] > 64:
            bx0 = float(np.min(pts[:, 0])) - cap
            bx1 = float(np.max(pts[:, 0])) + cap
            by0 = float(np.min(pts[:, 1])) - cap
            by1 = float(np.max(pts[:, 1])) + cap
            keep = (
                (seg_minx <= bx1)
                & (seg_maxx >= bx0)
                & (seg_miny <= by1)
                & (seg_maxy >= by0)
            )
            if not np.any(keep):
                continue
            a = starts[keep]
            b = ends[keep]
        else:
            a = starts
            b = ends
        ex = b[:, 0] - a[:, 0]
        ey = b[:, 1] - a[:, 1]
        sx = a[:, 0]
        sy = a[:, 1]
        px = pts[:, 0][:, None]
        py = pts[:, 1][:, None]
        rx = directions[lo:hi, 0][:, None]
        ry = directions[lo:hi, 1][:, None]
        denom = rx * ey[None, :] - ry * ex[None, :]
        ax = sx[None, :] - px
        ay = sy[None, :] - py
        good = np.abs(denom) > 1e-12
        safe = np.where(good, denom, 1.0)
        u = (ax * ey[None, :] - ay * ex[None, :]) / safe
        v = (ax * ry - ay * rx) / safe
        hit = (
            good
            & (u > 1e-6)
            & (u <= cap + 1e-9)
            & (v >= -1e-6)
            & (v <= 1.0 + 1e-6)
        )
        masked = np.where(hit, u, np.inf)
        out[lo:hi] = np.min(masked, axis=1)
    return out


def _ray_both_min_batch(
    points: np.ndarray,
    left_dirs: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    max_distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Left and right nearest ray/segment hits, sharing the segment filter."""
    n = points.shape[0]
    left_out = np.full(n, np.inf, dtype=np.float64)
    right_out = np.full(n, np.inf, dtype=np.float64)
    if n == 0 or starts.shape[0] == 0:
        return left_out, right_out
    seg_minx = np.minimum(starts[:, 0], ends[:, 0])
    seg_maxx = np.maximum(starts[:, 0], ends[:, 0])
    seg_miny = np.minimum(starts[:, 1], ends[:, 1])
    seg_maxy = np.maximum(starts[:, 1], ends[:, 1])
    cap = float(max_distance)
    chunk = 64 if starts.shape[0] > 64 else n
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        pts = points[lo:hi]
        if starts.shape[0] > 64:
            bx0 = float(np.min(pts[:, 0])) - cap
            bx1 = float(np.max(pts[:, 0])) + cap
            by0 = float(np.min(pts[:, 1])) - cap
            by1 = float(np.max(pts[:, 1])) + cap
            keep = (
                (seg_minx <= bx1)
                & (seg_maxx >= bx0)
                & (seg_miny <= by1)
                & (seg_maxy >= by0)
            )
            if not np.any(keep):
                continue
            a = starts[keep]
            b = ends[keep]
        else:
            a = starts
            b = ends
        ex = b[:, 0] - a[:, 0]
        ey = b[:, 1] - a[:, 1]
        sx = a[:, 0]
        sy = a[:, 1]
        px = pts[:, 0][:, None]
        py = pts[:, 1][:, None]
        ax = sx[None, :] - px
        ay = sy[None, :] - py
        for sign, out in ((1.0, left_out), (-1.0, right_out)):
            rx = sign * left_dirs[lo:hi, 0][:, None]
            ry = sign * left_dirs[lo:hi, 1][:, None]
            denom = rx * ey[None, :] - ry * ex[None, :]
            good = np.abs(denom) > 1e-12
            safe = np.where(good, denom, 1.0)
            u = (ax * ey[None, :] - ay * ex[None, :]) / safe
            v = (ax * ry - ay * rx) / safe
            hit = (
                good
                & (u > 1e-6)
                & (u <= cap + 1e-9)
                & (v >= -1e-6)
                & (v <= 1.0 + 1e-6)
            )
            out[lo:hi] = np.min(np.where(hit, u, np.inf), axis=1)
    return left_out, right_out


def road_edge_distances(
    ctx: ScenarioContext,
    point: np.ndarray,
    tangent: np.ndarray,
    max_distance_m: float = DEFAULT_CONFIG.max_boundary_distance_m,
) -> tuple[float, float]:
    """Distances to the nearest road edge left and right of a heading."""
    p = np.asarray(point, dtype=np.float64).reshape(2)
    t = np.asarray(tangent, dtype=np.float64).reshape(2)
    norm = float(np.hypot(t[0], t[1]))
    if not np.isfinite(norm) or norm <= 1e-12:
        return float("inf"), float("inf")
    t = t / norm
    left_dir = np.array([-t[1], t[0]], dtype=np.float64)
    right_dir = -left_dir
    starts, ends = _road_segments(ctx)
    dirs = np.vstack([left_dir, right_dir])
    points = np.vstack([p, p])
    vals = _ray_min_batch(points, dirs, starts, ends, float(max_distance_m))
    return float(vals[0]), float(vals[1])


def _route_samples(
    route: object, step_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pts = geometry.route_points(route)
    if pts is None or pts.shape[0] < 2:
        empty = np.zeros((0, 2), dtype=np.float64)
        return (
            np.zeros(0, dtype=np.float64),
            empty,
            empty,
            np.zeros(0, dtype=np.bool_),
        )
    prep = geometry.prepare_polyline(
        pts, assume_finite=True, need_bounds=False, need_headings=False
    )
    total = float(prep.total)
    if not np.isfinite(total) or total <= 1e-9:
        empty = np.zeros((0, 2), dtype=np.float64)
        return (
            np.zeros(0, dtype=np.float64),
            empty,
            empty,
            np.zeros(0, dtype=np.bool_),
        )
    step = max(0.1, float(step_m))
    if total < step:
        ss = np.array([0.0, total], dtype=np.float64)
    else:
        ss = np.arange(0.0, total + 1e-9, step, dtype=np.float64)
        if total - float(ss[-1]) >= 0.5 * step:
            ss = np.append(ss, total)
        else:
            ss[-1] = total
    xy = geometry.prepared_sample_positions(prep, ss)
    tx, ty, ok = geometry.prepared_tangents(prep, ss)
    tangents = np.column_stack([tx, ty]).astype(np.float64, copy=False)
    return ss, np.ascontiguousarray(xy, dtype=np.float64), tangents, ok


def _stationary_boundary_segments(
    ctx: ScenarioContext,
    route_pts: np.ndarray,
    cap: float,
    exclude_agent: int | None,
    config: NarrowSectionConfig,
    exclude_queue: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Stationary vehicle edges near the route, excluding queued cars.

    A stopped car in a signal or stop-line queue is ordinary traffic, not the
    wall of a narrow road section (design 11.8: C1).  ``stationary.is_in_queue``
    owns that distinction for both B4 and C1.
    """
    car_a, car_b, car_owner, car_centers, car_owner_ids = _stationary_boxes(
        ctx,
        config.stationary_start,
        config.stationary_end,
        config.stationary,
    )
    if car_centers.shape[0] == 0 or route_pts.shape[0] < 2:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )
    route_min = np.min(route_pts, axis=0)
    route_max = np.max(route_pts, axis=0)
    pad = cap + 5.0
    keep_owner = (
        (car_centers[:, 0] >= route_min[0] - pad)
        & (car_centers[:, 0] <= route_max[0] + pad)
        & (car_centers[:, 1] >= route_min[1] - pad)
        & (car_centers[:, 1] <= route_max[1] + pad)
    )
    if exclude_agent is not None:
        keep_owner &= car_owner_ids != int(exclude_agent)
    if not bool(np.any(keep_owner)):
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )
    owners = [int(owner) for owner in car_owner_ids[keep_owner].tolist()]
    if exclude_queue:
        unique_owners = tuple(sorted(set(owners)))
        queued = stationary.queued_stationary_mask(
            ctx,
            config.stationary_start,
            config.stationary_end,
            config.stationary,
            stationary.DEFAULT_QUEUE_CONFIG,
            agents=unique_owners,
        )
        kept_ids = [oid for oid in owners if not bool(queued[oid])]
    else:
        kept_ids = owners
    if not kept_ids:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )
    keep_edges = np.isin(car_owner, np.asarray(kept_ids, dtype=np.int64))
    return np.ascontiguousarray(car_a[keep_edges]), np.ascontiguousarray(car_b[keep_edges])


def screen_widths(
    ctx: ScenarioContext,
    route: object,
    *,
    exclude_agent: int | None = None,
    config: NarrowSectionConfig = DEFAULT_CONFIG,
    sample_step_m: float = 2.5,
    exclude_queue: bool = True,
) -> np.ndarray:
    """Coarse width samples used as a cheap screen before the 1 m profile."""

    def compute() -> np.ndarray:
        ss, xy, tangents, ok = _route_samples(route, sample_step_m)
        n = ss.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        cap = float(config.max_boundary_distance_m)
        route_pts = geometry.route_points(route)
        route_pts = (
            route_pts
            if route_pts is not None
            else np.asarray(route, dtype=np.float64).reshape(-1, 2)
        )
        route_min = np.min(route_pts, axis=0)
        route_max = np.max(route_pts, axis=0)
        road_geom = _road_geometry(ctx)
        if road_geom.edge_min.shape[0] and route_pts.shape[0] >= 2:
            edge_keep = (
                (road_geom.edge_max[:, 0] >= route_min[0] - cap)
                & (road_geom.edge_min[:, 0] <= route_max[0] + cap)
                & (road_geom.edge_max[:, 1] >= route_min[1] - cap)
                & (road_geom.edge_min[:, 1] <= route_max[1] + cap)
            )
            seg_keep = (
                edge_keep[road_geom.owner]
                if np.any(edge_keep)
                else np.zeros(0, dtype=bool)
            )
            road_a = road_geom.starts[seg_keep]
            road_b = road_geom.ends[seg_keep]
        else:
            road_a = np.zeros((0, 2), dtype=np.float64)
            road_b = np.zeros((0, 2), dtype=np.float64)
        car_a, car_b = _stationary_boundary_segments(
            ctx,
            route_pts,
            cap,
            exclude_agent,
            config,
            exclude_queue=exclude_queue,
        )
        if road_a.shape[0] and car_a.shape[0]:
            starts = np.ascontiguousarray(np.vstack([road_a, car_a]))
            ends = np.ascontiguousarray(np.vstack([road_b, car_b]))
        elif road_a.shape[0]:
            starts, ends = road_a, road_b
        else:
            starts, ends = car_a, car_b
        norms = np.hypot(tangents[:, 0], tangents[:, 1])
        good_t = ok & np.isfinite(norms) & (norms > 1e-12)
        dirs = np.zeros((n, 2), dtype=np.float64)
        dirs[good_t, 0] = -tangents[good_t, 1] / norms[good_t]
        dirs[good_t, 1] = tangents[good_t, 0] / norms[good_t]
        widths = np.full(n, np.nan, dtype=np.float64)
        if np.any(good_t):
            dl, dr = _ray_both_min_batch(
                xy[good_t], dirs[good_t], starts, ends, cap
            )
            both = np.isfinite(dl) & np.isfinite(dr)
            idx = np.flatnonzero(good_t)[both]
            widths[idx] = dl[both] + dr[both]
        return widths

    return ctx.memo(
        (
            "narrow_sections.screen_widths",
            route,
            None if exclude_agent is None else int(exclude_agent),
            config,
            float(sample_step_m),
            bool(exclude_queue),
        ),
        compute,
    )


def width_profile(
    ctx: ScenarioContext,
    route: object,
    *,
    exclude_agent: int | None = None,
    config: NarrowSectionConfig = DEFAULT_CONFIG,
) -> WidthProfile:
    """Measure road width at about ``sample_step_m`` along ``route``."""

    def compute() -> WidthProfile:
        ss, xy, tangents, ok = _route_samples(route, config.sample_step_m)
        n = ss.shape[0]
        width = np.full(n, np.nan, dtype=np.float64)
        left_dist = np.full(n, np.nan, dtype=np.float64)
        right_dist = np.full(n, np.nan, dtype=np.float64)
        left_b = np.full((n, 2), np.nan, dtype=np.float64)
        right_b = np.full((n, 2), np.nan, dtype=np.float64)
        if n == 0:
            return WidthProfile(ss, xy, tangents, width, left_dist, right_dist, left_b, right_b)
        cap = float(config.max_boundary_distance_m)
        route_pts = geometry.route_points(route)
        route_pts = (
            route_pts
            if route_pts is not None
            else np.asarray(route, dtype=np.float64).reshape(-1, 2)
        )
        route_min = np.min(route_pts, axis=0)
        route_max = np.max(route_pts, axis=0)
        road_geom = _road_geometry(ctx)
        if road_geom.edge_min.shape[0] and route_pts.shape[0] >= 2:
            edge_keep = (
                (road_geom.edge_max[:, 0] >= route_min[0] - cap)
                & (road_geom.edge_min[:, 0] <= route_max[0] + cap)
                & (road_geom.edge_max[:, 1] >= route_min[1] - cap)
                & (road_geom.edge_min[:, 1] <= route_max[1] + cap)
            )
            seg_keep = (
                edge_keep[road_geom.owner]
                if np.any(edge_keep)
                else np.zeros(0, dtype=bool)
            )
            road_a = road_geom.starts[seg_keep]
            road_b = road_geom.ends[seg_keep]
        else:
            road_a = np.zeros((0, 2), dtype=np.float64)
            road_b = np.zeros((0, 2), dtype=np.float64)

        car_a, car_b = _stationary_boundary_segments(
            ctx, route_pts, cap, exclude_agent, config
        )
        if road_a.shape[0] and car_a.shape[0]:
            starts = np.ascontiguousarray(np.vstack([road_a, car_a]))
            ends = np.ascontiguousarray(np.vstack([road_b, car_b]))
        elif road_a.shape[0]:
            starts, ends = road_a, road_b
        else:
            starts, ends = car_a, car_b
        norms = np.hypot(tangents[:, 0], tangents[:, 1])
        good_t = ok & np.isfinite(norms) & (norms > 1e-12)
        dirs = np.zeros((n, 2), dtype=np.float64)
        dirs[good_t, 0] = -tangents[good_t, 1] / norms[good_t]
        dirs[good_t, 1] = tangents[good_t, 0] / norms[good_t]
        if np.any(good_t):
            pts = xy[good_t]
            left_dirs = dirs[good_t]
            right_dirs = -left_dirs
            dl_vals, dr_vals = _ray_both_min_batch(
                pts, left_dirs, starts, ends, cap
            )
            del right_dirs
            both = np.isfinite(dl_vals) & np.isfinite(dr_vals)
            idx = np.flatnonzero(good_t)[both]
            dl = dl_vals[both]
            dr = dr_vals[both]
            left_dist[idx] = dl
            right_dist[idx] = dr
            width[idx] = dl + dr
            p_sel = xy[idx]
            l_dir = np.column_stack([-tangents[idx, 1], tangents[idx, 0]])
            l_dir = l_dir / np.hypot(l_dir[:, 0], l_dir[:, 1])[:, None]
            left_b[idx] = p_sel + l_dir * dl[:, None]
            right_b[idx] = p_sel - l_dir * dr[:, None]
        return WidthProfile(
            s=ss,
            xy=xy,
            tangent=tangents,
            width_m=width,
            left_distance_m=left_dist,
            right_distance_m=right_dist,
            left_boundary=left_b,
            right_boundary=right_b,
        )

    return ctx.memo(
        (
            "narrow_sections.width_profile",
            route,
            None if exclude_agent is None else int(exclude_agent),
            config,
        ),
        compute,
    )


def narrow_sections(
    profile: WidthProfile,
    max_width_m: float,
    *,
    config: NarrowSectionConfig = DEFAULT_CONFIG,
) -> list[NarrowSection]:
    """Contiguous runs of ``profile`` narrower than ``max_width_m``."""
    del config
    if profile.width_m.shape[0] == 0:
        return []
    threshold = float(max_width_m)
    mask = np.isfinite(profile.width_m) & (profile.width_m < threshold - 1e-9)
    out: list[NarrowSection] = []
    for a, b in geometry.true_runs(mask):
        if b < a:
            continue
        idx = slice(int(a), int(b) + 1)
        widths = np.asarray(profile.width_m[idx], dtype=np.float64)
        out.append(
            NarrowSection(
                s_from=float(profile.s[a]),
                s_to=float(profile.s[b]),
                min_width_m=float(np.min(widths)),
                s=np.asarray(profile.s[idx], dtype=np.float64),
                width_m=widths,
                centerline=np.asarray(profile.xy[idx], dtype=np.float64),
                left_boundary=np.asarray(profile.left_boundary[idx], dtype=np.float64),
                right_boundary=np.asarray(profile.right_boundary[idx], dtype=np.float64),
            )
        )
    return out


__all__ = [
    "DEFAULT_CONFIG",
    "NarrowSection",
    "NarrowSectionConfig",
    "WidthProfile",
    "narrow_sections",
    "road_edge_distances",
    "width_profile",
]
