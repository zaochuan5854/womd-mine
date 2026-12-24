"""Conflict region passage timing: entry/exit, same-place PET, order and abort."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from womomine import free_motion, geometry, kinematics
from womomine.geometry import agent_size, box_polygon, largest_polygon, route_points, true_runs

from .types import N_STEPS, EvidenceConfig, PassageInterval


def region_polygon(region: Any) -> Polygon:
    if isinstance(region, Polygon):
        poly = region
    else:
        poly = Polygon(np.asarray(region, dtype=np.float64).reshape(-1, 2))
    if not poly.is_valid:
        poly = poly.buffer(0)
    largest = largest_polygon(poly)
    return largest if largest is not None else Polygon()


def extract_points(route: Any) -> np.ndarray | None:
    if route is None:
        return None
    try:
        pts = route_points(route)
    except (TypeError, ValueError):
        return None
    if pts is None:
        return None
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return arr if arr.shape[0] >= 2 else None


def _region_key(region: Polygon) -> bytes:
    return bytes(shapely.to_wkb(region))


def _memo(ctx: Any, key: Any, compute: Any) -> Any:
    memo = getattr(ctx, "memo", None)
    if callable(memo):
        try:
            return memo(key, compute)
        except TypeError:
            pass
    return compute()


def _prepared_region(ctx: Any, region: Polygon) -> Any:
    return _memo(
        ctx,
        ("evidence.prepared_region", _region_key(region)),
        lambda: geometry.prepare_polygon(region),
    )


def agent_route(ctx: Any, agent: int, supplied: Any = None) -> np.ndarray | None:
    """Agent path: supplied route, otherwise observation extended by lane paths."""
    supplied_pts = extract_points(supplied)
    if supplied_pts is not None and supplied_pts.shape[0] >= 2:
        return supplied_pts
    key = ("evidence.agent_route", int(agent))

    def compute() -> np.ndarray | None:
        interp = ctx.interp
        valid = np.asarray(interp.valid[agent], dtype=bool)
        finite = valid & np.isfinite(interp.xy[agent]).all(axis=-1)
        steps = np.flatnonzero(finite)
        if steps.size == 0:
            return None
        parts: list[np.ndarray] = []
        pts = np.asarray(interp.xy[agent, steps], dtype=np.float64)
        keep = np.ones(pts.shape[0], dtype=bool)
        if pts.shape[0] > 1:
            keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6
        if np.any(keep):
            parts.append(pts[keep])
        future = getattr(ctx, "future_paths", None)
        if callable(future):
            try:
                candidates = future(int(agent), int(steps[-1])) or []
            except Exception:
                candidates = []
            for cand in candidates:
                cpts = extract_points(cand)
                if cpts is None:
                    continue
                if parts and np.linalg.norm(cpts[0] - parts[-1][-1]) <= 1e-3:
                    cpts = cpts[1:]
                if cpts.shape[0]:
                    parts.append(cpts)
                break
        if not parts:
            return None
        route = np.vstack(parts)
        keep = np.ones(route.shape[0], dtype=bool)
        if route.shape[0] > 1:
            keep[1:] = np.linalg.norm(np.diff(route, axis=0), axis=1) > 1e-6
        route = route[keep]
        return route if route.shape[0] >= 2 else None

    return _memo(ctx, key, compute)


def overlap_area(box: Polygon, region: Polygon, cfg: EvidenceConfig) -> float:
    if box.is_empty or not box.intersects(region):
        return 0.0
    return float(box.intersection(region).area)


def _agent_poses(
    interp: kinematics.InterpolationResult, agent: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.asarray(interp.valid[agent], dtype=bool)
    valid_steps = np.flatnonzero(valid)
    if valid_steps.size == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    xy = np.asarray(interp.xy[agent, valid_steps], dtype=np.float64)
    heading = np.asarray(interp.heading[agent, valid_steps], dtype=np.float64)
    finite = np.isfinite(xy).all(axis=1) & np.isfinite(heading)
    steps = valid_steps[finite].astype(np.int64)
    return steps, xy[finite], heading[finite]


def agent_geometry(
    ctx: Any,
    agent: int,
    region: Polygon,
    cfg: EvidenceConfig,
    *,
    is_subject: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Body-box occupancy of the region and distance from it at each step."""
    interp = ctx.interp
    agents = ctx.scenario.agents
    length, width = agent_size(agents, int(agent))
    key = (
        "evidence.geometry",
        int(agent),
        _region_key(region),
        float(length),
        float(width),
        float(cfg.area_eps_m2),
        float(cfg.max_gap_s),
        bool(is_subject),
    )

    def compute() -> tuple[np.ndarray, np.ndarray]:
        inside = np.zeros(N_STEPS, dtype=bool)
        dist = np.full(N_STEPS, np.inf, dtype=np.float64)
        steps, xy, heading = _agent_poses(interp, int(agent))
        if steps.size == 0:
            return (inside, dist)
        rings = _prepared_region(ctx, region)
        if rings is None:
            vertices = kinematics.oriented_box_vertices(xy, heading, length, width)
            boxes = np.asarray(shapely.polygons(vertices), dtype=object)
            intersects = np.asarray(shapely.intersects(boxes, region), dtype=bool)
            dist_mask = ~intersects
            inter_idx = np.flatnonzero(intersects)
            if inter_idx.size:
                areas = np.asarray(
                    shapely.area(shapely.intersection(boxes[inter_idx], region)),
                    dtype=np.float64,
                )
                hit_mask = areas > cfg.area_eps_m2
                inside[steps[inter_idx[hit_mask]]] = True
                dist[steps[inter_idx[hit_mask]]] = 0.0
                dist_mask[inter_idx[~hit_mask]] = True
            if np.any(dist_mask):
                dist[steps[dist_mask]] = np.asarray(
                    shapely.distance(boxes[dist_mask], region), dtype=np.float64
                )
            return (inside, dist)
        speeds = _fitted_speed_series(ctx, int(agent))[steps]
        max_eta = cfg.subject_eta_s if is_subject else cfg.opponent_eta_s
        safe_speed = np.where(np.isfinite(speeds), np.maximum(speeds, 0.0), 0.0)
        cutoffs = max_eta * safe_speed + 1.0
        if is_subject:
            cutoffs = np.maximum(cutoffs, float(cfg.subject_near_m) + 1.0)
        areas, dists = geometry.polygon_boxes_geometry_limited(
            rings, xy, heading, 0.5 * length, 0.5 * width, cutoffs
        )
        hit_mask = areas > cfg.area_eps_m2
        inside[steps[hit_mask]] = True
        dist[steps] = dists
        return (inside, dist)

    return _memo(ctx, key, compute)


def _pose_at(
    interp: kinematics.InterpolationResult, agent: int, t0: int, t1: int, frac: float
) -> tuple[np.ndarray, float] | None:
    xy0 = np.asarray(interp.xy[agent, t0], dtype=np.float64)
    xy1 = np.asarray(interp.xy[agent, t1], dtype=np.float64)
    h0 = float(interp.heading[agent, t0])
    h1 = float(interp.heading[agent, t1])
    if not (
        np.isfinite(xy0).all() and np.isfinite(xy1).all() and np.isfinite(h0) and np.isfinite(h1)
    ):
        return None
    delta = (h1 - h0 + np.pi) % (2.0 * np.pi) - np.pi
    return (xy0 * (1.0 - frac) + xy1 * frac, h0 + frac * delta)


def _boundary_fraction(
    interp: kinematics.InterpolationResult,
    agent: int,
    t_out: int,
    t_in: int,
    region: Polygon,
    length: float,
    width: float,
    cfg: EvidenceConfig,
    *,
    entering: bool,
    rings: Any = None,
) -> float:
    if rings is None:
        rings = geometry.prepare_polygon(region)
    if rings is not None:
        return geometry.boundary_fraction(
            interp.xy[agent],
            interp.heading[agent],
            t_out,
            t_in,
            rings,
            0.5 * length,
            0.5 * width,
            cfg.area_eps_m2,
            entering,
        )
    lo, hi = (0.0, 1.0)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        pose = _pose_at(interp, agent, t_out, t_in, mid)
        hit = False
        if pose is not None:
            if rings is not None:
                area = geometry.polygon_box_area(
                    rings, pose[0], pose[1], 0.5 * length, 0.5 * width
                )
                hit = area > cfg.area_eps_m2
            else:
                hit = (
                    overlap_area(box_polygon(pose[0], pose[1], length, width), region, cfg)
                    > cfg.area_eps_m2
                )
        if entering:
            if hit:
                hi = mid
            else:
                lo = mid
        elif hit:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) if entering else lo


def _travel_time(distance: float, speed: float) -> float:
    d = max(0.0, float(distance))
    if d <= 1e-09:
        return 0.0
    v = max(0.0, float(speed)) if np.isfinite(speed) else 0.0
    if v >= free_motion.CONFIG.moving_speed_mps:
        return d / v
    a = free_motion.CONFIG.launch_accel_mps2
    cap = max(free_motion.CONFIG.usual_speed_mps, v)
    d_cap = (cap * cap - v * v) / (2.0 * a)
    if d <= d_cap:
        return (-v + float(np.sqrt(max(0.0, v * v + 2.0 * a * d)))) / a
    return (cap - v) / a + (d - d_cap) / cap


def _fitted_speed_series(ctx: Any, agent: int) -> np.ndarray:
    from .motion import phase_profile

    return np.asarray(phase_profile(ctx, int(agent)).speed, dtype=np.float64)


def _fitted_speed_at(ctx: Any, agent: int, step: int) -> float:
    speeds = _fitted_speed_series(ctx, agent)
    valid = np.flatnonzero(np.isfinite(speeds))
    if valid.size == 0:
        return 0.0
    if 0 <= step < speeds.size and np.isfinite(speeds[step]):
        return float(speeds[step])
    nearest = int(valid[np.argmin(np.abs(valid - int(step)))])
    return float(speeds[nearest])


def _route_boxes_overlap(
    route_pts: np.ndarray,
    s0: float,
    s1: float,
    region: Polygon,
    length: float,
    width: float,
    cfg: EvidenceConfig,
    *,
    rings: Any = None,
) -> list[tuple[float, bool]]:
    total = geometry.polyline_length(route_pts)
    lo = max(0.0, min(s0, s1))
    hi = min(total, max(s0, s1))
    if hi - lo <= 1e-09:
        return []
    n = max(2, int(np.ceil((hi - lo) / cfg.route_sample_m)) + 1)
    ss = np.linspace(lo, hi, n)
    if rings is None:
        rings = geometry.prepare_polygon(region)
    if rings is None:
        line = LineString(route_pts)
        out: list[tuple[float, bool]] = []
        for s in ss:
            s_f = float(s)
            p = line.interpolate(s_f)
            p2 = line.interpolate(min(total, s_f + 0.15))
            p1 = line.interpolate(max(0.0, s_f - 0.15))
            d = np.array([p2.x - p1.x, p2.y - p1.y], dtype=np.float64)
            if np.linalg.norm(d) <= 1e-09:
                continue
            h = float(np.arctan2(d[1], d[0]))
            hit = (
                overlap_area(box_polygon(np.array([p.x, p.y]), h, length, width), region, cfg)
                > cfg.area_eps_m2
            )
            out.append((s_f, hit))
        return out
    p = geometry.polyline_sample_positions(route_pts, ss)
    p2 = geometry.polyline_sample_positions(route_pts, np.minimum(total, ss + 0.15))
    p1 = geometry.polyline_sample_positions(route_pts, np.maximum(0.0, ss - 0.15))
    d = p2 - p1
    norms = np.linalg.norm(d, axis=1)
    valid_dir = norms > 1e-09
    headings = np.arctan2(d[:, 1], d[:, 0])
    xmin, ymin, xmax, ymax = rings.bounds
    radius = float(np.hypot(0.5 * length, 0.5 * width)) + 1e-6
    candidate = (
        valid_dir
        & (p[:, 0] >= xmin - radius)
        & (p[:, 0] <= xmax + radius)
        & (p[:, 1] >= ymin - radius)
        & (p[:, 1] <= ymax + radius)
    )
    hits = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(candidate)
    if idx.size:
        areas = geometry.polygon_boxes_area(
            rings, p[idx], headings[idx], 0.5 * length, 0.5 * width
        )
        hits[idx] = areas > cfg.area_eps_m2
    return [(float(ss[k]), bool(hits[k])) for k in range(n) if valid_dir[k]]


@dataclass(frozen=True)
class RouteRegionProfile:
    """Where a body swept along a route first/last overlaps the region."""

    s_enter: float | None
    s_exit: float | None
    total_length: float


def route_region_profile(
    ctx: Any,
    agent: int,
    route_pts: np.ndarray | None,
    region: Polygon,
    cfg: EvidenceConfig,
) -> RouteRegionProfile | None:
    if route_pts is None or route_pts.shape[0] < 2:
        return None
    length, width = agent_size(ctx.scenario.agents, int(agent))
    key = (
        "evidence.route_region",
        int(agent),
        route_pts,
        _region_key(region),
        float(length),
        float(width),
        float(cfg.route_sample_m),
        float(cfg.area_eps_m2),
    )

    def compute() -> RouteRegionProfile | None:
        rings = _prepared_region(ctx, region)
        if rings is not None:
            s_enter, s_exit, total = geometry.route_region_span(
                route_pts,
                0.0,
                geometry.polyline_length(route_pts),
                rings,
                0.5 * length,
                0.5 * width,
                cfg.route_sample_m,
                cfg.area_eps_m2,
            )
            return RouteRegionProfile(s_enter, s_exit, total)
        total = geometry.polyline_length(route_pts)
        samples = _route_boxes_overlap(
            route_pts,
            0.0,
            total,
            region,
            length,
            width,
            cfg,
            rings=rings,
        )
        hits = [s for s, hit in samples if hit]
        if not hits:
            return RouteRegionProfile(None, None, total)
        return RouteRegionProfile(min(hits), max(hits), total)

    return _memo(ctx, key, compute)


def route_projection(
    ctx: Any, agent: int, route_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Arc length along ``route_pts`` and lateral distance of observed positions."""
    key = ("evidence.route_projection", int(agent), route_pts)

    def compute() -> tuple[np.ndarray, np.ndarray]:
        interp = ctx.interp
        xy = np.asarray(interp.xy[agent], dtype=np.float64)
        valid = np.asarray(interp.valid[agent], dtype=bool) & np.isfinite(xy).all(axis=1)
        s_arr = np.full(N_STEPS, np.nan, dtype=np.float64)
        d_arr = np.full(N_STEPS, np.inf, dtype=np.float64)
        idx = np.flatnonzero(valid)
        if idx.size:
            s, d, _seg = geometry.project_polyline_many(route_pts, xy[idx])
            s_arr[idx] = s
            d_arr[idx] = d
        return (s_arr, d_arr)

    return _memo(ctx, key, compute)


def _infer_route_passage(
    ctx: Any,
    agent: int,
    route_pts: np.ndarray,
    region: Polygon,
    cfg: EvidenceConfig,
) -> PassageInterval | None:
    interp = ctx.interp
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    last = int(valid[-1])
    pos = np.asarray(interp.xy[agent, last], dtype=np.float64)
    speed = _fitted_speed_at(ctx, agent, last)
    s0, dist0 = geometry.polyline_project(route_pts, pos)
    if float(dist0) > 3.0:
        return None
    profile = route_region_profile(ctx, agent, route_pts, region, cfg)
    if profile is None or profile.s_enter is None or profile.s_exit is None:
        return None
    enter_s, exit_s = profile.s_enter, profile.s_exit
    if exit_s < s0:
        return None
    t_enter = float(last) + _travel_time(max(0.0, enter_s - s0), speed) / cfg.dt
    t_exit = float(last) + _travel_time(max(0.0, exit_s - s0), speed) / cfg.dt
    return PassageInterval(
        start=max(float(last), t_enter),
        end=max(t_enter, t_exit),
        start_basis="predicted",
        end_basis="predicted",
        actual=False,
    )


def _infer_route_exit(
    ctx: Any,
    agent: int,
    last_inside: int,
    route_pts: np.ndarray,
    region: Polygon,
    cfg: EvidenceConfig,
) -> float | None:
    interp = ctx.interp
    pos = np.asarray(interp.xy[agent, last_inside], dtype=np.float64)
    if not np.isfinite(pos).all():
        return None
    speed = _fitted_speed_at(ctx, agent, last_inside)
    s0, dist0 = geometry.polyline_project(route_pts, pos)
    if float(dist0) > 3.0:
        return None
    profile = route_region_profile(ctx, agent, route_pts, region, cfg)
    if profile is None or profile.s_exit is None or profile.s_exit <= s0 + 1e-6:
        return None
    return float(last_inside) + _travel_time(profile.s_exit - s0, speed) / cfg.dt


def passage_interval(
    ctx: Any,
    agent: int,
    region: Polygon,
    inside: np.ndarray,
    route_pts: np.ndarray | None,
    cfg: EvidenceConfig,
) -> PassageInterval | None:
    interp = ctx.interp
    agent = int(agent)
    inside_arr = np.asarray(inside, dtype=bool)
    key = (
        "evidence.passage",
        agent,
        _region_key(region),
        route_pts,
        inside_arr.tobytes(),
        float(cfg.area_eps_m2),
        float(cfg.dt),
    )

    def compute() -> PassageInterval | None:
        valid = np.asarray(interp.valid[agent], dtype=bool)
        runs = true_runs(inside_arr & valid)
        length, width = agent_size(ctx.scenario.agents, agent)
        rings = _prepared_region(ctx, region)
        if runs:
            a, b = runs[0]
            before = np.flatnonzero(valid[:a])
            if a == 0 or before.size == 0:
                start = float(a)
            else:
                p = int(before[-1])
                frac = _boundary_fraction(
                    interp,
                    agent,
                    p,
                    a,
                    region,
                    length,
                    width,
                    cfg,
                    entering=True,
                    rings=rings,
                )
                start = p + frac * (a - p)
            after = np.flatnonzero(valid[b + 1 :])
            end: float | None = None
            end_basis: Literal["observed", "predicted"] | None = None
            if after.size:
                n = b + 1 + int(after[0])
                frac = _boundary_fraction(
                    interp,
                    agent,
                    n,
                    b,
                    region,
                    length,
                    width,
                    cfg,
                    entering=False,
                    rings=rings,
                )
                end = b + frac * (n - b)
                end_basis = "observed"
            elif route_pts is not None:
                inf_end = _infer_route_exit(ctx, agent, b, route_pts, region, cfg)
                if inf_end is not None and inf_end >= start:
                    end = max(start, inf_end)
                    end_basis = "predicted"
            return PassageInterval(start, end, "observed", end_basis, actual=True)
        if route_pts is not None:
            return _infer_route_passage(ctx, agent, route_pts, region, cfg)
        return None

    return _memo(ctx, key, compute)


def condition_mask(
    ctx: Any,
    agent: int,
    inside: np.ndarray,
    dist: np.ndarray,
    passage: PassageInterval | None,
    region: Polygon,
    cfg: EvidenceConfig,
    *,
    is_subject: bool,
) -> np.ndarray:
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool)
    max_eta = cfg.subject_eta_s if is_subject else cfg.opponent_eta_s
    centroid = region.centroid
    cx, cy = (float(centroid.x), float(centroid.y))
    has_end = passage is not None and passage.end is not None
    end = float(passage.end) if has_end else 0.0
    has_start = (
        passage is not None and passage.start_basis == "observed"
    )
    start_obs = float(passage.start) if has_start else 0.0
    return geometry.condition_mask_series(
        valid,
        inside,
        dist,
        _fitted_speed_series(ctx, int(agent)),
        interp.xy[agent],
        interp.vel[agent],
        has_end,
        end,
        has_start,
        start_obs,
        cx,
        cy,
        cfg.subject_near_m,
        max_eta,
        cfg.eta_min_speed_mps,
        cfg.dt,
        is_subject,
    )


def _route_body_polygon(
    ctx: Any, points: np.ndarray, half_width: float
) -> Any:
    """Cached swept corridor for a route, or ``None`` for a degenerate path."""
    if ctx is None:
        return geometry.swept_path(points, 0.0, half_width, quad_segs=16)
    key = ("evidence.path_polygon", points, float(half_width))
    return _memo(
        ctx,
        key,
        lambda: geometry.swept_path(points, 0.0, half_width, quad_segs=16),
    )


def paths_overlap(
    agents: Any,
    subject: int,
    opponent: int,
    subject_route: np.ndarray | None,
    opponent_route: np.ndarray | None,
    cfg: EvidenceConfig,
    *,
    ctx: Any = None,
) -> bool | None:
    if subject_route is None or opponent_route is None:
        return None
    _, ws = agent_size(agents, subject)
    _, wo = agent_size(agents, opponent)
    a_pts = np.asarray(subject_route, dtype=np.float64).reshape(-1, 2)
    b_pts = np.asarray(opponent_route, dtype=np.float64).reshape(-1, 2)
    if a_pts.shape[0] and b_pts.shape[0]:
        ha = 0.5 * ws
        hb = 0.5 * wo
        if (
            float(np.max(a_pts[:, 0])) + ha < float(np.min(b_pts[:, 0])) - hb
            or float(np.max(b_pts[:, 0])) + hb < float(np.min(a_pts[:, 0])) - ha
            or float(np.max(a_pts[:, 1])) + ha < float(np.min(b_pts[:, 1])) - hb
            or float(np.max(b_pts[:, 1])) + hb < float(np.min(a_pts[:, 1])) - ha
        ):
            return False
        la = LineString(a_pts)
        lb = LineString(b_pts)
        if la.distance(lb) > 0.5 * (ws + wo) + 1e-9:
            return False
        # A proper interior crossing lies at least one body half-width from
        # every path end: both buffers then contain the same disk around the
        # crossing, whose area is far above the overlap threshold.
        r_safe = 0.99 * min(ha, hb)
        if r_safe >= 0.02 and math.pi * r_safe * r_safe > cfg.path_overlap_min_area_m2:
            inter = la.intersection(lb)
            if not inter.is_empty and inter.geom_type in ("Point", "MultiPoint"):
                pts = [inter] if inter.geom_type == "Point" else list(inter.geoms)
                margin = min(ha, hb) + 1e-3
                la_len = float(la.length)
                lb_len = float(lb.length)
                for pt in pts:
                    da = float(la.project(pt))
                    db = float(lb.project(pt))
                    if (
                        margin < da < la_len - margin
                        and margin < db < lb_len - margin
                    ):
                        return True
    a = _route_body_polygon(ctx, a_pts, 0.5 * ws)
    b = _route_body_polygon(ctx, b_pts, 0.5 * wo)
    if a is None:
        a = LineString(a_pts).buffer(0.5 * ws, cap_style="flat")
    if b is None:
        b = LineString(b_pts).buffer(0.5 * wo, cap_style="flat")
    return float(a.intersection(b).area) > cfg.path_overlap_min_area_m2


def order_from_passage(
    subj: PassageInterval | None, opp: PassageInterval | None
) -> bool | None:
    """Whether the opponent actually passed the region before the subject."""
    s_enter = subj.actual_enter if subj is not None else None
    s_exit = subj.actual_exit if subj is not None else None
    o_enter = opp.actual_enter if opp is not None else None
    o_exit = opp.actual_exit if opp is not None else None
    if o_enter is None:
        return False if s_enter is not None else None
    if s_enter is None:
        return True if o_exit is not None else None
    if o_exit is not None and o_exit <= s_enter + 1e-09:
        return True
    if s_exit is not None and s_exit <= o_enter + 1e-09:
        return False
    if o_enter < s_enter - 1e-09:
        return True
    if s_enter < o_enter - 1e-09:
        return False
    return bool(s_exit is not None and o_exit is not None and o_exit < s_exit)


def same_place_pet(
    ctx: Any,
    subject: int,
    opponent: int,
    region: Polygon,
    cfg: EvidenceConfig,
) -> tuple[float | None, bool | None]:
    """PET at shared places inside the region, using only observed samples.

    Returns ``(pet_seconds, opponent_first)``.  Returns ``(None, None)`` unless
    both bodies were actually observed inside the region.
    """
    key = (
        "evidence.same_place_pet",
        int(subject),
        int(opponent),
        _region_key(region),
        float(cfg.pet_grid_m),
        float(cfg.area_eps_m2),
        float(cfg.dt),
    )

    def compute() -> tuple[float | None, bool | None]:
        interp = ctx.interp
        agents = ctx.scenario.agents
        valid_s = (
            np.asarray(interp.valid[subject], dtype=bool)
            & np.isfinite(interp.xy[subject]).all(axis=-1)
            & np.isfinite(interp.heading[subject])
        )
        valid_o = (
            np.asarray(interp.valid[opponent], dtype=bool)
            & np.isfinite(interp.xy[opponent]).all(axis=-1)
            & np.isfinite(interp.heading[opponent])
        )
        if not np.any(valid_s) or not np.any(valid_o):
            return (None, None)
        # Sample on a grid aligned with the region's principal axes and
        # centred on its centroid, so rotations/reflections give the same set.
        minx, miny, maxx, maxy = region.bounds
        if not (np.isfinite([minx, miny, maxx, maxy]).all()):
            return (None, None)
        coords = np.asarray(region.exterior.coords, dtype=np.float64)[:-1]
        if coords.shape[0] < 3:
            return (None, None)
        centroid = np.asarray(
            [float(region.centroid.x), float(region.centroid.y)], dtype=np.float64
        )
        centered = coords - centroid[None, :]
        cov = centered.T @ centered
        vals, vecs = np.linalg.eigh(cov)
        axis1 = vecs[:, -1]
        axis2 = np.array([-axis1[1], axis1[0]], dtype=np.float64)
        local1 = centered @ axis1
        local2 = centered @ axis2
        step = max(0.1, float(cfg.pet_grid_m))
        n1 = max(1, int(np.ceil(float(np.max(np.abs(local1))) / step)))
        n2 = max(1, int(np.ceil(float(np.max(np.abs(local2))) / step)))
        g1, g2 = np.meshgrid(
            np.arange(-n1, n1 + 1, dtype=np.float64) * step,
            np.arange(-n2, n2 + 1, dtype=np.float64) * step,
        )
        pts = (
            centroid[None, :]
            + g1.ravel()[:, None] * axis1[None, :]
            + g2.ravel()[:, None] * axis2[None, :]
        )
        if pts.shape[0] == 0:
            return (None, None)
        inside_region = shapely.contains_xy(region, pts[:, 0], pts[:, 1])
        pts = pts[inside_region]
        if pts.shape[0] == 0:
            return (None, None)

        def cover_mask(agent: int, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            length, width = agent_size(agents, agent)
            steps = np.flatnonzero(valid_mask)
            xy = np.asarray(interp.xy[agent, steps], dtype=np.float64)
            heading = np.asarray(interp.heading[agent, steps], dtype=np.float64)
            cos_h = np.cos(heading)[:, None]
            sin_h = np.sin(heading)[:, None]
            rel = pts[None, :, :] - xy[:, None, :]
            lon = rel[:, :, 0] * cos_h + rel[:, :, 1] * sin_h
            lat = -rel[:, :, 0] * sin_h + rel[:, :, 1] * cos_h
            covers = (np.abs(lon) <= 0.5 * length + 1e-6) & (
                np.abs(lat) <= 0.5 * width + 1e-6
            )
            return steps, covers

        steps_s, covers_s = cover_mask(int(subject), valid_s)
        steps_o, covers_o = cover_mask(int(opponent), valid_o)
        if not np.any(covers_s) or not np.any(covers_o):
            return (None, None)
        common = np.any(covers_s, axis=0) & np.any(covers_o, axis=0)
        if not np.any(common):
            return (None, None)
        best_gap = np.inf
        best_first: bool | None = None
        for j in np.flatnonzero(common):
            ts = steps_s[covers_s[:, j]]
            to = steps_o[covers_o[:, j]]
            if ts.size == 0 or to.size == 0:
                continue
            # Occupancy interval boundaries lie about half a step outside samples.
            s_enter = float(ts[0])
            s_exit = float(ts[-1])
            o_enter = float(to[0])
            o_exit = float(to[-1])
            if s_exit < o_enter - 1e-9:
                gap = max(0.0, (o_enter - s_exit - 1.0)) * cfg.dt
                first = False
            elif o_exit < s_enter - 1e-9:
                gap = max(0.0, (s_enter - o_exit - 1.0)) * cfg.dt
                first = True
            else:
                gap = 0.0
                first = o_enter < s_enter
            if gap < best_gap - 1e-12:
                best_gap = gap
                best_first = first
        if not np.isfinite(best_gap):
            return (None, None)
        return (float(best_gap), best_first)

    return _memo(ctx, key, compute)


def aborted_state(
    ctx: Any,
    subject: int,
    subject_pass: PassageInterval | None,
    subject_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> tuple[bool, int | None]:
    interp = ctx.interp
    valid = np.flatnonzero(np.asarray(interp.valid[subject], dtype=bool))
    if valid.size == 0:
        return (False, None)
    speed = _fitted_speed_series(ctx, subject)
    last = int(valid[-1])
    end_speed = float(speed[last]) if np.isfinite(speed[last]) else None
    enter = subject_pass.actual_enter if subject_pass is not None else None
    exit_ = subject_pass.actual_exit if subject_pass is not None else None
    if enter is not None:
        if exit_ is not None:
            return (False, None)
        # Being slow at the end of observation is unresolved, not an abort;
        # only a visible reversal along the route counts as giving up.
        if subject_route is not None:
            pts = np.asarray(interp.xy[subject, valid], dtype=np.float64)
            if np.isfinite(pts).all() and pts.shape[0] >= 2:
                s, _d = geometry.polyline_arclengths(subject_route, pts)
                idx = int(np.argmax(s))
                if float(s[idx] - s[-1]) >= cfg.abort_reversal_m:
                    return (True, int(valid[idx]))
        return (False, None)
    if subject_route is not None and end_speed is not None and (end_speed < cfg.slow_speed_mps):
        pts = np.asarray(interp.xy[subject, valid], dtype=np.float64)
        if np.isfinite(pts).all() and pts.shape[0] >= 2:
            s, _d = geometry.polyline_arclengths(subject_route, pts)
            idx = int(np.argmax(s))
            if (
                idx > 0
                and float(s[idx] - s[idx - 1]) >= cfg.abort_reversal_m
                and float(s[idx] - s[-1]) >= cfg.abort_reversal_m
            ):
                return (True, int(valid[idx]))
    return (False, None)
