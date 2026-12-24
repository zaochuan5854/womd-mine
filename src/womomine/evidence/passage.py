"""Conflict region passage timing: when each body enters/exits, order and PET."""

from __future__ import annotations

import weakref
from typing import Any, Literal

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from womomine import geometry, kinematics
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
        return route_points(route)
    except (TypeError, ValueError):
        return None


def overlap_area(box: Polygon, region: Polygon, cfg: EvidenceConfig) -> float:
    if box.is_empty or not box.intersects(region):
        return 0.0
    return float(box.intersection(region).area)


class _WeakOwnerCache:
    """Per-scene cache maps that disappear when the owning object does.

    Keys include ``id(owner)`` only while the entry holds a weak reference to
    the owner and checks identity; a recycled address can never hit a stale
    entry, and scene data is not kept alive after its interpolation is dropped.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._owners: dict[int, tuple[weakref.ReferenceType[Any], dict[Any, Any]]] = {}

    def for_owner(self, owner: Any) -> dict[Any, Any]:
        key = id(owner)
        entry = self._owners.get(key)
        if entry is not None and entry[0]() is owner:
            return entry[1]
        data: dict[Any, Any] = {}

        def _cleanup(ref: weakref.ReferenceType[Any], cache_key: int = key) -> None:
            current = self._owners.get(cache_key)
            if current is not None and current[0] is ref:
                self._owners.pop(cache_key, None)

        try:
            ref = weakref.ref(owner, _cleanup)
        except TypeError:  # pragma: no cover - defensive
            return data
        if len(self._owners) >= 64:
            self._owners.clear()
        self._owners[key] = (ref, data)
        return data


_AGENT_POSE_CACHE = _WeakOwnerCache(1024)
_GEOMETRY_CACHE = _WeakOwnerCache(4096)
_PASSAGE_CACHE = _WeakOwnerCache(8192)


def _region_key(region: Polygon) -> bytes:
    return bytes(region.wkb)


def _route_key(route_pts: np.ndarray | None) -> tuple[object, ...] | None:
    if route_pts is None:
        return None
    arr = np.asarray(route_pts, dtype=np.float64)
    return (arr.shape, arr.tobytes())


def _agent_poses(
    interp: kinematics.InterpolationResult, agent: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache = _AGENT_POSE_CACHE.for_owner(interp)
    hit = cache.get(int(agent))
    if hit is not None:
        return hit
    valid = np.asarray(interp.valid[agent], dtype=bool)
    valid_steps = np.flatnonzero(valid)
    if valid_steps.size == 0:
        result = (
            np.zeros(0, dtype=np.int64),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    else:
        xy = np.asarray(interp.xy[agent, valid_steps], dtype=np.float64)
        heading = np.asarray(interp.heading[agent, valid_steps], dtype=np.float64)
        finite = np.isfinite(xy).all(axis=1) & np.isfinite(heading)
        steps = valid_steps[finite].astype(np.int64)
        result = (steps, xy[finite], heading[finite])
    if len(cache) >= 1024:
        cache.clear()
    cache[int(agent)] = result
    return result


def _agent_geometry_shapely(
    interp: kinematics.InterpolationResult,
    agent: int,
    region: Polygon,
    length: float,
    width: float,
    cfg: EvidenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    inside = np.zeros(N_STEPS, dtype=bool)
    dist = np.full(N_STEPS, np.inf, dtype=np.float64)
    steps, xy, heading = _agent_poses(interp, agent)
    if steps.size == 0:
        return inside, dist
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
    return inside, dist


def agent_geometry(
    interp: kinematics.InterpolationResult,
    agents: Any,
    agent: int,
    region: Polygon,
    cfg: EvidenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    cache = _GEOMETRY_CACHE.for_owner(interp)
    key = (int(agent), _region_key(region), float(cfg.area_eps_m2))
    hit = cache.get(key)
    if hit is not None:
        return (hit[0].copy(), hit[1].copy())
    inside = np.zeros(N_STEPS, dtype=bool)
    dist = np.full(N_STEPS, np.inf, dtype=np.float64)
    length, width = agent_size(agents, agent)
    steps, xy, heading = _agent_poses(interp, agent)
    rings = geometry.prepare_polygon(region)
    if steps.size:
        if rings is None:
            inside, dist = _agent_geometry_shapely(interp, agent, region, length, width, cfg)
        else:
            areas, dists = geometry.polygon_boxes_geometry(
                rings, xy, heading, 0.5 * length, 0.5 * width
            )
            hit_mask = areas > cfg.area_eps_m2
            inside[steps[hit_mask]] = True
            dist[steps] = dists
    if len(cache) >= 4096:
        cache.clear()
    cache[key] = (inside.copy(), dist.copy())
    return (inside, dist)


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
) -> float:
    rings = geometry.prepare_polygon(region)
    lo, hi = (0.0, 1.0)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        pose = _pose_at(interp, agent, t_out, t_in, mid)
        hit = False
        if pose is not None:
            if rings is not None:
                area, _d = geometry.polygon_box_geometry(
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


def _travel_time(distance: float, speed: float, cfg: EvidenceConfig) -> float:
    d = max(0.0, float(distance))
    if d <= 1e-09:
        return 0.0
    v = max(0.0, float(speed)) if np.isfinite(speed) else 0.0
    cap = max(cfg.default_speed_limit_mps, v)
    if v >= cfg.free_flow_moving_speed_mps:
        return d / v
    a = max(cfg.free_flow_accel_mps2, 1e-06)
    d_cap = (cap * cap - v * v) / (2.0 * a)
    if d <= d_cap:
        return (-v + float(np.sqrt(max(0.0, v * v + 2.0 * a * d)))) / a
    return (cap - v) / a + (d - d_cap) / cap


def _route_boxes_overlap(
    route_pts: np.ndarray,
    s0: float,
    s1: float,
    region: Polygon,
    length: float,
    width: float,
    cfg: EvidenceConfig,
) -> list[tuple[float, bool]]:
    total = geometry.polyline_length(route_pts)
    lo = max(0.0, min(s0, s1))
    hi = min(total, max(s0, s1))
    if hi - lo <= 1e-09:
        return []
    n = max(2, int(np.ceil((hi - lo) / cfg.route_sample_m)) + 1)
    ss = np.linspace(lo, hi, n)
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
    # A box cannot touch a region when its centre is farther than the body's
    # corner radius from the region's bounding box. This only skips samples
    # that are guaranteed not to hit; the returned sample list is unchanged.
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
        areas, _d = geometry.polygon_boxes_geometry(
            rings, p[idx], headings[idx], 0.5 * length, 0.5 * width
        )
        hits[idx] = areas > cfg.area_eps_m2
    return [(float(ss[k]), bool(hits[k])) for k in range(n) if valid_dir[k]]


def _infer_route_passage(
    interp: kinematics.InterpolationResult,
    agents: Any,
    agent: int,
    route_pts: np.ndarray,
    region: Polygon,
    cfg: EvidenceConfig,
) -> PassageInterval | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    last = int(valid[-1])
    pos = np.asarray(interp.xy[agent, last], dtype=np.float64)
    vel = np.asarray(interp.vel[agent, last], dtype=np.float64)
    speed = float(np.linalg.norm(vel)) if np.isfinite(vel).all() else 0.0
    s0, dist0 = geometry.polyline_project(route_pts, pos)
    if float(dist0) > 3.0:
        return None
    length, width = agent_size(agents, agent)
    samples = _route_boxes_overlap(
        route_pts, s0, geometry.polyline_length(route_pts), region, length, width, cfg
    )
    hits = [s for s, hit in samples if hit]
    if not hits:
        return None
    enter_s, exit_s = (min(hits), max(hits))
    t_enter = float(last) + _travel_time(enter_s - s0, speed, cfg) / cfg.dt
    t_exit = float(last) + _travel_time(exit_s - s0, speed, cfg) / cfg.dt
    return PassageInterval(
        start=max(float(last), t_enter),
        end=max(t_enter, t_exit),
        start_basis="inferred",
        end_basis="inferred",
        actual=False,
    )


def _infer_route_exit(
    interp: kinematics.InterpolationResult,
    agents: Any,
    agent: int,
    last_inside: int,
    route_pts: np.ndarray,
    region: Polygon,
    cfg: EvidenceConfig,
) -> float | None:
    pos = np.asarray(interp.xy[agent, last_inside], dtype=np.float64)
    if not np.isfinite(pos).all():
        return None
    vel = np.asarray(interp.vel[agent, last_inside], dtype=np.float64)
    speed = float(np.linalg.norm(vel)) if np.isfinite(vel).all() else 0.0
    s0, dist0 = geometry.polyline_project(route_pts, pos)
    if float(dist0) > 3.0:
        return None
    length, width = agent_size(agents, agent)
    samples = _route_boxes_overlap(
        route_pts, s0, geometry.polyline_length(route_pts), region, length, width, cfg
    )
    hit_max = max((s for s, hit in samples if hit), default=None)
    if hit_max is None:
        return None
    after = [s for s, hit in samples if not hit and s > hit_max]
    if not after:
        return None
    exit_s = min(after)
    return float(last_inside) + _travel_time(exit_s - s0, speed, cfg) / cfg.dt


def passage_interval(
    interp: kinematics.InterpolationResult,
    agents: Any,
    agent: int,
    region: Polygon,
    inside: np.ndarray,
    route_pts: np.ndarray | None,
    cfg: EvidenceConfig,
) -> PassageInterval | None:
    inside_arr = np.asarray(inside, dtype=bool)
    cache = _PASSAGE_CACHE.for_owner(interp)
    key = (
        int(agent),
        _region_key(region),
        _route_key(route_pts),
        inside_arr.shape,
        inside_arr.tobytes(),
        cfg,
    )
    hit = cache.get(key)
    if hit is not None:
        return hit
    valid = np.asarray(interp.valid[agent], dtype=bool)
    runs = true_runs(inside_arr & valid)
    length, width = agent_size(agents, agent)
    if runs:
        a, b = runs[0]
        before = np.flatnonzero(valid[:a])
        if a == 0 or before.size == 0:
            start = float(a)
        else:
            p = int(before[-1])
            frac = _boundary_fraction(
                interp, agent, p, a, region, length, width, cfg, entering=True
            )
            start = p + frac * (a - p)
        after = np.flatnonzero(valid[b + 1 :])
        end: float | None = None
        end_basis: Literal["observed", "inferred"] | None = None
        if after.size:
            n = b + 1 + int(after[0])
            frac = _boundary_fraction(
                interp, agent, n, b, region, length, width, cfg, entering=False
            )
            end = b + frac * (n - b)
            end_basis = "observed"
        elif route_pts is not None:
            inf_end = _infer_route_exit(interp, agents, agent, b, route_pts, region, cfg)
            if inf_end is not None and inf_end >= start:
                end = max(start, inf_end)
                end_basis = "inferred"
        result = PassageInterval(start, end, "observed", end_basis, actual=True)
    elif route_pts is not None:
        result = _infer_route_passage(interp, agents, agent, route_pts, region, cfg)
    else:
        result = None
    if len(cache) >= 8192:
        cache.clear()
    cache[key] = result
    return result


def condition_mask(
    interp: kinematics.InterpolationResult,
    agent: int,
    inside: np.ndarray,
    dist: np.ndarray,
    passage: PassageInterval | None,
    region: Polygon,
    cfg: EvidenceConfig,
    *,
    is_subject: bool,
) -> np.ndarray:
    valid = np.asarray(interp.valid[agent], dtype=bool)
    cond = np.zeros(N_STEPS, dtype=bool)
    max_eta = cfg.subject_eta_s if is_subject else cfg.opponent_eta_s
    centroid = region.centroid
    cx, cy = (float(centroid.x), float(centroid.y))
    end = passage.end if passage is not None else None
    start_obs = passage.start if passage is not None and passage.start_basis == "observed" else None
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return cond
    t = idx.astype(np.float64)
    inside_idx = np.asarray(inside, dtype=bool)[idx]
    dist_idx = np.asarray(dist, dtype=np.float64)[idx]
    not_after_end = np.ones(idx.size, dtype=bool)
    if end is not None:
        not_after_end = t <= float(end) + 1e-09
    result = inside_idx.copy()
    near = dist_idx <= cfg.subject_near_m + 1e-09 if is_subject else np.zeros(idx.size, dtype=bool)
    result |= not_after_end & near
    xy = np.asarray(interp.xy[agent, idx], dtype=np.float64)
    vel = np.asarray(interp.vel[agent, idx], dtype=np.float64)
    finite = np.isfinite(xy).all(axis=1) & np.isfinite(vel).all(axis=1)
    speed = np.linalg.norm(vel, axis=1)
    toward = (cx - xy[:, 0]) * vel[:, 0] + (cy - xy[:, 1]) * vel[:, 1] > 0.0
    eta = (
        finite
        & (speed > cfg.eta_min_speed_mps)
        & toward
        & np.isfinite(dist_idx)
        & (dist_idx / np.where(speed > 0.0, speed, 1.0) <= max_eta + 1e-09)
    )
    result |= not_after_end & eta
    if start_obs is not None:
        start_cond = (
            not_after_end & (start_obs >= t - 1e-09) & ((start_obs - t) * cfg.dt <= max_eta + 1e-09)
        )
        result |= start_cond
    cond[idx] = result
    return cond


def paths_overlap(
    agents: Any,
    subject: int,
    opponent: int,
    subject_route: np.ndarray | None,
    opponent_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> bool | None:
    if subject_route is None or opponent_route is None:
        return None
    _, ws = agent_size(agents, subject)
    _, wo = agent_size(agents, opponent)
    a_pts = np.asarray(subject_route, dtype=np.float64).reshape(-1, 2)
    b_pts = np.asarray(opponent_route, dtype=np.float64).reshape(-1, 2)
    # Bounding-box reject first: buffered strips cannot overlap when their
    # half-width-expanded bounding boxes are disjoint.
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
    a = LineString(a_pts).buffer(0.5 * ws, cap_style="flat")
    b = LineString(b_pts).buffer(0.5 * wo, cap_style="flat")
    if not a.intersects(b):
        return False
    return float(a.intersection(b).area) > cfg.path_overlap_min_area_m2


def urgency_from_passage(
    interp: kinematics.InterpolationResult,
    agent: int,
    passage: PassageInterval | None,
    region: Polygon,
    cfg: EvidenceConfig,
) -> np.ndarray:
    out = np.full(N_STEPS, np.inf, dtype=np.float64)
    if passage is not None and passage.start is not None:
        t = np.arange(N_STEPS, dtype=np.float64)
        before = t < passage.start - 1e-09
        out[before] = passage.start - t[before]
        if passage.end is None:
            out[~before] = 0.0
        else:
            during = (~before) & (t <= passage.end + 1e-09)
            out[during] = 0.0
        return out
    centroid = region.centroid
    cx, cy = (float(centroid.x), float(centroid.y))
    valid = np.asarray(interp.valid[agent], dtype=bool)
    xy = np.asarray(interp.xy[agent], dtype=np.float64)
    vel = np.asarray(interp.vel[agent], dtype=np.float64)
    finite = valid & np.isfinite(xy).all(axis=1) & np.isfinite(vel).all(axis=1)
    speed = np.linalg.norm(vel, axis=1)
    toward = (cx - xy[:, 0]) * vel[:, 0] + (cy - xy[:, 1]) * vel[:, 1] > 0.0
    ok = finite & (speed > cfg.eta_min_speed_mps) & toward
    if np.any(ok):
        idx = np.flatnonzero(ok)
        rings = geometry.prepare_polygon(region)
        if rings is not None:
            d = geometry.points_polygon_distances(rings, xy[idx])
        else:
            d = np.asarray(shapely.distance(shapely.points(xy[idx]), region), dtype=np.float64)
        out[idx] = d / speed[idx] / cfg.dt
    return out


def order_and_pet(
    subj: PassageInterval | None, opp: PassageInterval | None, dt: float
) -> tuple[bool | None, float | None]:
    s_enter = subj.actual_enter if subj is not None else None
    s_exit = subj.actual_exit if subj is not None else None
    o_enter = opp.actual_enter if opp is not None else None
    o_exit = opp.actual_exit if opp is not None else None
    if o_enter is None:
        return (False if s_enter is not None else None, None)
    if s_enter is None:
        return (True if o_exit is not None else None, None)
    if o_exit is not None and o_exit <= s_enter + 1e-09:
        return (True, max(0.0, (s_enter - o_exit) * dt))
    if s_exit is not None and s_exit <= o_enter + 1e-09:
        return (False, max(0.0, (o_enter - s_exit) * dt))
    if o_enter < s_enter - 1e-09:
        first = "opponent"
    elif s_enter < o_enter - 1e-09:
        first = "subject"
    elif s_exit is not None and o_exit is not None and (o_exit < s_exit):
        first = "opponent"
    else:
        first = "subject"
    if first == "opponent":
        pet = max(0.0, (s_enter - o_exit) * dt) if o_exit is not None else None
        return (True, pet)
    pet = max(0.0, (o_enter - s_exit) * dt) if s_exit is not None else None
    return (False, pet)


def aborted_state(
    interp: kinematics.InterpolationResult,
    subject: int,
    subject_pass: PassageInterval | None,
    subject_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> tuple[bool, int | None]:
    valid = np.flatnonzero(np.asarray(interp.valid[subject], dtype=bool))
    if valid.size == 0:
        return (False, None)
    speed = kinematics.speed(interp.vel[subject], interp.valid[subject])
    last = int(valid[-1])
    end_speed = float(speed[last]) if np.isfinite(speed[last]) else None
    enter = subject_pass.actual_enter if subject_pass is not None else None
    exit_ = subject_pass.actual_exit if subject_pass is not None else None
    if enter is not None:
        if exit_ is not None:
            return (False, None)
        if end_speed is not None and end_speed < cfg.slow_speed_mps:
            inside_steps = valid[
                (valid >= enter - 1e-09)
                & np.isfinite(speed[valid])
                & (speed[valid] < cfg.slow_speed_mps)
            ]
            step = int(inside_steps[0]) if inside_steps.size else int(round(enter))
            return (True, step)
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
