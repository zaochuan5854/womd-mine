"""Conflict region passage timing: when each body enters/exits, order and PET."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from womomine import kinematics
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


def agent_geometry(
    interp: kinematics.InterpolationResult,
    agents: Any,
    agent: int,
    region: Polygon,
    cfg: EvidenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    inside = np.zeros(N_STEPS, dtype=bool)
    dist = np.full(N_STEPS, np.inf, dtype=np.float64)
    length, width = agent_size(agents, agent)
    valid = np.asarray(interp.valid[agent], dtype=bool)
    for t in np.flatnonzero(valid).tolist():
        h = float(interp.heading[agent, t])
        xy = np.asarray(interp.xy[agent, t], dtype=np.float64)
        if not (np.isfinite(xy).all() and np.isfinite(h)):
            continue
        box = box_polygon(xy, h, length, width)
        if not box.intersects(region):
            dist[t] = float(box.distance(region))
            continue
        area = overlap_area(box, region, cfg)
        if area > cfg.area_eps_m2:
            inside[t] = True
            dist[t] = 0.0
        else:
            dist[t] = float(box.distance(region))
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
    lo, hi = (0.0, 1.0)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        pose = _pose_at(interp, agent, t_out, t_in, mid)
        hit = False
        if pose is not None:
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
    interp: kinematics.InterpolationResult,
    agent: int,
    step: int,
    line: LineString,
    s0: float,
    s1: float,
    region: Polygon,
    length: float,
    width: float,
    cfg: EvidenceConfig,
) -> list[tuple[float, bool]]:
    total = float(line.length)
    lo = max(0.0, min(s0, s1))
    hi = min(total, max(s0, s1))
    if hi - lo <= 1e-09:
        return []
    n = max(2, int(np.ceil((hi - lo) / cfg.route_sample_m)) + 1)
    out: list[tuple[float, bool]] = []
    for s in np.linspace(lo, hi, n):
        p = line.interpolate(float(s))
        p2 = line.interpolate(min(total, float(s) + 0.15))
        p1 = line.interpolate(max(0.0, float(s) - 0.15))
        d = np.array([p2.x - p1.x, p2.y - p1.y], dtype=np.float64)
        if np.linalg.norm(d) <= 1e-09:
            continue
        h = float(np.arctan2(d[1], d[0]))
        hit = (
            overlap_area(box_polygon(np.array([p.x, p.y]), h, length, width), region, cfg)
            > cfg.area_eps_m2
        )
        out.append((float(s), hit))
    return out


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
    line = LineString(route_pts)
    s0 = float(line.project(Point(float(pos[0]), float(pos[1]))))
    if float(Point(float(pos[0]), float(pos[1])).distance(line)) > 3.0:
        return None
    length, width = agent_size(agents, agent)
    samples = _route_boxes_overlap(
        interp, agent, last, line, s0, float(line.length), region, length, width, cfg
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
    line = LineString(route_pts)
    s0 = float(line.project(Point(float(pos[0]), float(pos[1]))))
    if float(Point(float(pos[0]), float(pos[1])).distance(line)) > 3.0:
        return None
    length, width = agent_size(agents, agent)
    samples = _route_boxes_overlap(
        interp, agent, last_inside, line, s0, float(line.length), region, length, width, cfg
    )
    [s for s, hit in samples if not hit and s > s0]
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
    valid = np.asarray(interp.valid[agent], dtype=bool)
    runs = true_runs(inside & valid)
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
        return PassageInterval(start, end, "observed", end_basis, actual=True)
    if route_pts is not None:
        return _infer_route_passage(interp, agents, agent, route_pts, region, cfg)
    return None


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
    for t in np.flatnonzero(valid).tolist():
        if inside[t]:
            cond[t] = True
            continue
        if end is not None and t > end + 1e-09:
            continue
        if is_subject and dist[t] <= cfg.subject_near_m + 1e-09:
            cond[t] = True
            continue
        xy = np.asarray(interp.xy[agent, t], dtype=np.float64)
        vel = np.asarray(interp.vel[agent, t], dtype=np.float64)
        if not (np.isfinite(xy).all() and np.isfinite(vel).all()):
            continue
        speed = float(np.linalg.norm(vel))
        toward = (cx - xy[0]) * vel[0] + (cy - xy[1]) * vel[1] > 0.0
        if (
            speed > cfg.eta_min_speed_mps
            and toward
            and np.isfinite(dist[t])
            and float(dist[t]) / speed <= max_eta + 1e-09
        ):
            cond[t] = True
            continue
        if (
            start_obs is not None
            and start_obs >= t - 1e-09
            and (start_obs - t) * cfg.dt <= max_eta + 1e-09
        ):
            cond[t] = True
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
    a = LineString(subject_route).buffer(0.5 * ws, cap_style="flat")
    b = LineString(opponent_route).buffer(0.5 * wo, cap_style="flat")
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
    centroid = region.centroid
    cx, cy = (float(centroid.x), float(centroid.y))
    for t in range(N_STEPS):
        if passage is not None and passage.start is not None:
            if t < passage.start - 1e-09:
                out[t] = passage.start - t
            elif passage.end is None or t <= passage.end + 1e-09:
                out[t] = 0.0
            continue
        if not interp.valid[agent, t]:
            continue
        xy = np.asarray(interp.xy[agent, t], dtype=np.float64)
        vel = np.asarray(interp.vel[agent, t], dtype=np.float64)
        if not (np.isfinite(xy).all() and np.isfinite(vel).all()):
            continue
        speed = float(np.linalg.norm(vel))
        if speed <= cfg.eta_min_speed_mps:
            continue
        if (cx - xy[0]) * vel[0] + (cy - xy[1]) * vel[1] <= 0.0:
            continue
        d = float(region.distance(Point(float(xy[0]), float(xy[1]))))
        out[t] = d / speed / cfg.dt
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
            line = LineString(subject_route)
            pts = np.asarray(interp.xy[subject, valid], dtype=np.float64)
            if np.isfinite(pts).all() and pts.shape[0] >= 2:
                s = np.array([line.project(Point(float(p[0]), float(p[1]))) for p in pts])
                idx = np.argmax(s)
                if float(s[idx] - s[-1]) >= cfg.abort_reversal_m:
                    return (True, int(valid[idx]))
        return (False, None)
    if subject_route is not None and end_speed is not None and (end_speed < cfg.slow_speed_mps):
        line = LineString(subject_route)
        pts = np.asarray(interp.xy[subject, valid], dtype=np.float64)
        if np.isfinite(pts).all() and pts.shape[0] >= 2:
            s = np.array([line.project(Point(float(p[0]), float(p[1]))) for p in pts])
            idx = int(np.argmax(s))
            if (
                idx > 0
                and float(s[idx] - s[idx - 1]) >= cfg.abort_reversal_m
                and float(s[idx] - s[-1]) >= cfg.abort_reversal_m
            ):
                return (True, int(valid[idx]))
    return (False, None)
