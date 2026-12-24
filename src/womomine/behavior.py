"""Driving-behaviour evidence for conflict events.

Intervals are returned in step indices (10 Hz, 0..90), matching ``Conflict``
enter/exit fields.  Each interval is a tuple ``(start_step, end_step, extreme)``
with inclusive bounds:

- ``slow_intervals``: speed below 2 m/s for at least 1 s; ``extreme`` is the
  minimum speed in m/s.
- ``decel_intervals``: longitudinal acceleration at or below -1.5 m/s^2 (the
  0.5 s centered window of :mod:`womomine.kinematics`); ``extreme`` is the
  minimum (most negative) acceleration in m/s^2.

``free_flow_arrival`` returns an arrival time as an absolute step index (not
seconds), so it can be compared directly with conflict passage steps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from womomine import kinematics
from womomine.types import Agents, AgentType, Scenario


@dataclass(frozen=True)
class BehaviorConfig:
    """Thresholds and their units (initial values, to be tuned)."""

    dt: float = kinematics.DT
    max_gap_s: float = 0.5
    # Slow / stopped (spec 3.1).
    slow_speed_mps: float = 2.0
    slow_min_duration_s: float = 1.0
    # Braking (spec 3.3).
    decel_threshold_mps2: float = 1.5
    decel_window_s: float = 0.5
    decel_min_duration_s: float = 0.0
    # Free-flow virtual trajectory (spec 3.5).
    free_flow_accel_mps2: float = 1.5
    free_flow_moving_speed_mps: float = 2.0
    default_speed_limit_mps: float = 13.4  # 30 mph when the map has no limit
    lateral_accel_limit_mps2: float = 2.5
    free_flow_baseline_lookback_s: float = 3.0
    free_flow_baseline_speed_tol_mps: float = 0.1
    # Yield evidence window / comparison.
    yield_virtual_overlap_s: float = 3.0
    yield_lookback_s: float = 1.0
    # Leader explanation.
    moving_speed_mps: float = 0.3
    leader_same_direction_rad: float = np.pi / 6.0
    leader_lateral_m: float = 2.0
    leader_max_gap_m: float = 20.0
    leader_max_headway_s: float = 3.0
    leader_min_match_fraction: float = 0.5
    leader_interval_margin_steps: float = 10.0  # 1 s before/after interval
    leader_vehicle_types: tuple[int, ...] = (int(AgentType.VEHICLE),)
    # Route-following fallback for turning leaders (same curved lane / arc).
    leader_turn_lateral_m: float = 2.5
    leader_turn_max_angle_rad: float = np.pi / 3.0
    leader_turn_min_ahead_m: float = 0.5


CONFIG = BehaviorConfig()

_INTERP_ACCEL_CACHE: dict[tuple[int, float, float], tuple[object, np.ndarray]] = {}


def _accel_for_interp(
    interp: kinematics.InterpolationResult, window_s: float, dt: float
) -> np.ndarray:
    key = (id(interp), float(window_s), float(dt))
    hit = _INTERP_ACCEL_CACHE.get(key)
    if hit is not None and hit[0] is interp:
        return hit[1]
    arr = np.asarray(
        kinematics.longitudinal_acceleration(interp, window_s=window_s, dt=dt),
        dtype=np.float64,
    )
    if len(_INTERP_ACCEL_CACHE) >= 32:
        _INTERP_ACCEL_CACHE.clear()
    _INTERP_ACCEL_CACHE[key] = (interp, arr)
    return arr


def _interpolation(
    source: Scenario | Agents | kinematics.InterpolationResult, config: BehaviorConfig
):
    if isinstance(source, kinematics.InterpolationResult):
        return source
    if isinstance(source, Scenario):
        return kinematics.interpolate(source, max_gap_s=config.max_gap_s)
    if isinstance(source, Agents):
        return kinematics.interpolate_agents(source, max_gap_s=config.max_gap_s)
    raise TypeError(f"unsupported source for behaviour analysis: {type(source)!r}")


def _agent_speed(interp: kinematics.InterpolationResult, agent: int) -> np.ndarray:
    return np.asarray(kinematics.speed(interp.vel[agent], interp.valid[agent]), dtype=np.float64)


def slow_intervals(
    scenario: Scenario | Agents | kinematics.InterpolationResult,
    agent: int,
    config: BehaviorConfig = CONFIG,
) -> list[tuple[int, int, float]]:
    """Return intervals where speed < 2 m/s for at least 1 s."""
    interp = _interpolation(scenario, config)
    speed = _agent_speed(interp, agent)
    mask = np.isfinite(speed) & (speed < config.slow_speed_mps)
    return _runs_to_intervals(
        mask,
        speed,
        min_duration_steps=config.slow_min_duration_s / config.dt,
        extreme=np.min,
        inclusive_span=True,
    )


def decel_intervals(
    scenario: Scenario | Agents | kinematics.InterpolationResult,
    agent: int,
    config: BehaviorConfig = CONFIG,
) -> list[tuple[int, int, float]]:
    """Return intervals where longitudinal deceleration >= 1.5 m/s^2."""
    if isinstance(scenario, kinematics.InterpolationResult):
        interp = scenario
    else:
        interp = _interpolation(scenario, config)
    accel = _accel_for_interp(interp, config.decel_window_s, config.dt)
    if accel.ndim == 2:
        acc_agent = np.asarray(accel[agent], dtype=np.float64)
    else:  # pragma: no cover - defensive for a single-agent array
        acc_agent = np.asarray(accel, dtype=np.float64)
    mask = np.isfinite(acc_agent) & (acc_agent <= -config.decel_threshold_mps2)
    return _runs_to_intervals(
        mask,
        acc_agent,
        min_duration_steps=config.decel_min_duration_s / config.dt,
        extreme=np.min,
        inclusive_span=False,
    )


def _runs_to_intervals(
    mask: np.ndarray,
    values: np.ndarray,
    *,
    min_duration_steps: float,
    extreme: Any,
    inclusive_span: bool,
) -> list[tuple[int, int, float]]:
    n = int(mask.size)
    out: list[tuple[int, int, float]] = []
    start: int | None = None
    for i in range(n + 1):
        active = i < n and bool(mask[i])
        if active and start is None:
            start = i
        elif not active and start is not None:
            end = i - 1
            span = float(end - start) if inclusive_span else float(i - start)
            if span >= min_duration_steps - 1e-9:
                vals = values[start : end + 1]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    out.append((int(start), int(end), float(extreme(vals))))
            start = None
    return out


# ---------------------------------------------------------------------------
# Free-flow virtual trajectory


def _extract_path_points(path: Any) -> np.ndarray | None:
    if path is None:
        return None
    pts = getattr(path, "points", path)
    try:
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
        return None
    if arr.shape[0] > 1:
        keep = np.ones(arr.shape[0], dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(arr, axis=0), axis=1) > 1e-9
        arr = arr[keep]
    return arr if arr.shape[0] >= 1 else None


def _curvature_speed_cap(points: np.ndarray, config: BehaviorConfig) -> float:
    """Lateral-acceleration speed cap sqrt(a_lat / kappa); inf if straight."""
    if points.shape[0] < 3:
        return float("inf")
    max_kappa = 0.0
    for i in range(1, points.shape[0] - 1):
        a = points[i] - points[i - 1]
        b = points[i + 1] - points[i]
        la = float(np.linalg.norm(a))
        lb = float(np.linalg.norm(b))
        if la <= 1e-9 or lb <= 1e-9:
            continue
        cross = float(a[0] * b[1] - a[1] * b[0])
        dot = float(a[0] * b[0] + a[1] * b[1])
        angle = abs(float(np.arctan2(cross, dot)))
        if angle < 1e-4:
            continue
        ds = 0.5 * (la + lb)
        max_kappa = max(max_kappa, angle / ds)
    if max_kappa <= 1e-9:
        return float("inf")
    return float(np.sqrt(config.lateral_accel_limit_mps2 / max_kappa))


def _nearest_valid_at_or_before(
    interp: kinematics.InterpolationResult, agent: int, t: float
) -> int | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    cand = valid[valid <= t + 1e-9]
    if cand.size:
        return int(cand[-1])
    return int(valid[0])


def _observed_distance(
    interp: kinematics.InterpolationResult,
    agent: int,
    t_from: float,
    t_to: float,
) -> float:
    if t_to <= t_from:
        return 0.0
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size < 2:
        return 0.0
    pts = np.asarray(interp.xy[agent, valid], dtype=np.float64)
    mask = (valid >= t_from - 1e-9) & (valid <= t_to + 1e-9)
    # Include the nearest sample just outside each end when available.
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return 0.0
    lo = max(0, int(idx[0]) - 1)
    hi = min(valid.size - 1, int(idx[-1]) + 1)
    sub = pts[lo : hi + 1]
    if sub.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(sub, axis=0), axis=1)))


def _baseline_step(
    interp: kinematics.InterpolationResult,
    agent: int,
    t_start_step: float,
    config: BehaviorConfig,
) -> tuple[int, float]:
    """Choose the free-flow baseline and its speed.

    Using the speed after braking has started underestimates what the vehicle
    would have done had it not yielded.  If ``t_start`` lies in a slow/braked
    episode (slow interval or deceleration chain, including a long wait after
    stopping), the baseline is moved to just before that episode began and the
    highest pre-braking speed in a short lookback is used.
    """
    interp_agent = interp
    valid = np.flatnonzero(np.asarray(interp_agent.valid[agent], dtype=bool))
    if valid.size == 0:
        return 0, 0.0
    speed = _agent_speed(interp_agent, agent)
    slow = slow_intervals(interp_agent, agent, config)
    decel = decel_intervals(interp_agent, agent, config)
    episodes: list[tuple[float, float]] = []
    raw = [(float(s), float(e)) for s, e, _ in slow] + [(float(s), float(e)) for s, e, _ in decel]
    for s, e in sorted(raw):
        if episodes and s <= episodes[-1][1] + 3.0 + 1e-9:
            episodes[-1] = (episodes[-1][0], max(episodes[-1][1], e))
        else:
            episodes.append((s, e))
    containing = [ep for ep in episodes if ep[0] - 1e-9 <= t_start_step <= ep[1] + 1e-9]
    if not containing:
        step = _nearest_valid_at_or_before(interp_agent, agent, t_start_step)
        assert step is not None
        sp = float(speed[step]) if np.isfinite(speed[step]) else 0.0
        return step, sp
    ep_start = min(ep[0] for ep in containing)
    lookback_steps = config.free_flow_baseline_lookback_s / config.dt
    lo = max(int(valid[0]), int(np.floor(ep_start - lookback_steps)))
    hi = min(int(valid[-1]), int(np.floor(t_start_step + 1e-9)))
    window_steps = valid[(valid >= lo) & (valid <= hi)]
    if window_steps.size == 0:
        step = _nearest_valid_at_or_before(interp_agent, agent, ep_start)
        assert step is not None
        sp = float(speed[step]) if np.isfinite(speed[step]) else 0.0
        return step, sp
    vals = speed[window_steps]
    finite = np.isfinite(vals)
    if not np.any(finite):
        step = _nearest_valid_at_or_before(interp_agent, agent, ep_start)
        assert step is not None
        return step, float(speed[step])
    max_speed = float(np.max(vals[finite]))
    near_max = window_steps[finite & (vals >= max_speed - config.free_flow_baseline_speed_tol_mps)]
    # Latest sample still at the pre-brake speed, i.e. just before braking.
    step = int(near_max[-1]) if near_max.size else int(window_steps[finite][-1])
    return step, max_speed


def free_flow_arrival(
    scenario: Scenario,
    agent: int,
    t_start: float,
    path: Any,
    distance: float,
    speed_limit: float | None,
    config: BehaviorConfig = CONFIG,
) -> float | None:
    """Arrival at a target ``distance`` along ``path`` under free flow.

    Parameters
    ----------
    t_start:
        Conflict start step (step index).
    path:
        Forward path (``CandidatePath`` or ``(P, 2)`` points).
    distance:
        Distance in metres from the agent's position at ``t_start`` to the
        target along ``path``.
    speed_limit:
        Lane speed limit in m/s, or ``None`` for the 13.4 m/s default.  On a
        curved path the cap is additionally limited by
        ``sqrt(2.5 / kappa)`` using the maximum curvature of ``path``.

    Returns the absolute arrival step index, or ``None`` if the vehicle cannot
    move (stopped with a non-positive effective cap).  The baseline time is
    moved before braking if the vehicle has already started its slow/brake
    episode at ``t_start``; the distance travelled up to ``t_start`` is added
    back so the reference position stays at the pre-braking location.
    """
    interp = kinematics.interpolate(scenario, max_gap_s=config.max_gap_s)
    baseline_step, v_ref = _baseline_step(interp, agent, float(t_start), config)
    if v_ref <= 1e-9:
        # No useful motion at baseline; still allow a stopped vehicle to use
        # the stop-start logic below.
        v_ref = 0.0
    if t_start > baseline_step:
        distance = float(distance) + _observed_distance(
            interp, agent, float(baseline_step), float(t_start)
        )
    else:
        distance = float(distance)
    if distance <= 0:
        return float(baseline_step)
    pts = _extract_path_points(path)
    cap = (
        float(speed_limit)
        if speed_limit is not None and speed_limit > 0
        else config.default_speed_limit_mps
    )
    if pts is not None and pts.shape[0] >= 3:
        cap = min(cap, _curvature_speed_cap(pts, config))
    else:
        cap = min(cap, float("inf"))
    if cap <= 1e-9:
        return None
    if v_ref >= config.free_flow_moving_speed_mps:
        travel_s = distance / v_ref
        return float(baseline_step + travel_s / config.dt)
    # Stopped/slow: constant acceleration up to the cap.
    a = config.free_flow_accel_mps2
    v_cap = max(cap, v_ref)
    d_to_cap = (v_cap * v_cap - v_ref * v_ref) / (2.0 * a)
    if distance <= d_to_cap + 1e-12:
        disc = v_ref * v_ref + 2.0 * a * distance
        travel_s = (-v_ref + float(np.sqrt(max(disc, 0.0)))) / a
    else:
        t_acc = (v_cap - v_ref) / a
        travel_s = t_acc + (distance - d_to_cap) / v_cap
    return float(baseline_step + travel_s / config.dt)


# ---------------------------------------------------------------------------
# Yield evidence


def _region_polygon(region: np.ndarray) -> Polygon:
    poly = Polygon(np.asarray(region, dtype=np.float64).reshape(-1, 2))
    if not poly.is_valid:
        poly = poly.buffer(0)
    if not isinstance(poly, Polygon) or poly.is_empty:
        fixed = poly.buffer(0)
        parts = [p for p in getattr(fixed, "geoms", []) if isinstance(p, Polygon)]
        poly = max(parts, key=lambda p: p.area) if parts else Polygon()
    return poly


def _conflict_start_step(
    scenario: Scenario,
    conflict: Any,
    config: BehaviorConfig,
) -> float:
    from womomine import conflict as conflict_mod

    interp = kinematics.interpolate(scenario, max_gap_s=config.max_gap_s)
    poly = _region_polygon(conflict.region)
    ccfg = conflict_mod.ConflictConfig()
    mask = conflict_mod._both_condition_mask(
        interp,
        conflict.subject,
        conflict.opponent,
        poly,
        conflict.subject_enter,
        conflict.subject_exit,
        conflict.opponent_enter,
        conflict.opponent_exit,
        ccfg,
    )
    need = int(np.ceil(ccfg.min_condition_duration_s / ccfg.dt - 1e-9))
    run_start: int | None = None
    run = 0
    for t, val in enumerate(mask.tolist()):
        if val:
            if run == 0:
                run_start = t
            run += 1
            if run >= need and run_start is not None:
                return float(run_start)
        else:
            run = 0
            run_start = None
    return 0.0


def _position_at_step(
    interp: kinematics.InterpolationResult, agent: int, step: float
) -> np.ndarray | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    lo = valid[valid <= step + 1e-9]
    if lo.size == 0:
        return np.asarray(interp.xy[agent, int(valid[0])], dtype=np.float64)
    k = int(lo[-1])
    if abs(step - k) <= 1e-9:
        return np.asarray(interp.xy[agent, k], dtype=np.float64)
    # Interpolate to the next valid sample if adjacent.
    nxt = valid[valid > k]
    if nxt.size and int(nxt[0]) == k + 1:
        tau = min(1.0, max(0.0, step - k))
        p0 = np.asarray(interp.xy[agent, k], dtype=np.float64)
        p1 = np.asarray(interp.xy[agent, int(nxt[0])], dtype=np.float64)
        return p0 * (1.0 - tau) + p1 * tau
    return np.asarray(interp.xy[agent, k], dtype=np.float64)


def _virtual_path_and_distance(
    scenario: Scenario,
    interp: kinematics.InterpolationResult,
    agent: int,
    t_start_step: float,
    region_poly: Polygon,
    paths: Any | None,
    config: BehaviorConfig,
) -> tuple[np.ndarray, float, float | None]:
    """Build a path from observation (+ optional CandidatePath) and distance."""
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return np.zeros((1, 2)), 0.0, None
    # Observed polyline (contiguous valid samples only).
    obs_pts = np.asarray(interp.xy[agent, valid], dtype=np.float64)
    # Keep the first contiguous segment ending at the last valid sample.
    obs_last_step = int(valid[-1])
    pts_list = [obs_pts]
    speed_limit: float | None = None
    if paths is not None:
        try:
            supplied = paths(agent, obs_last_step)
        except (KeyError, IndexError):
            supplied = []
        best_pts: np.ndarray | None = None
        best_dist = np.inf
        last_xy = obs_pts[-1]
        for cand in supplied or []:
            cpts = _extract_path_points(cand)
            if cpts is None or cpts.shape[0] < 2:
                continue
            d = float(LineString(cpts).distance(region_poly))
            if d < best_dist:
                best_dist = d
                best_pts = cpts
                lane_ids = list(getattr(cand, "lane_ids", []) or [])
                limit = None
                for lid in lane_ids:
                    lane = scenario.map.lanes.get(int(lid))
                    if (
                        lane is not None
                        and lane.speed_limit_mps is not None
                        and (limit is None or lane.speed_limit_mps < limit)
                    ):
                        limit = lane.speed_limit_mps
                if limit is not None:
                    speed_limit = float(limit)
        if best_pts is not None:
            # Avoid duplicating the shared start point.
            if np.allclose(best_pts[0], last_xy, atol=1e-6):
                pts_list.append(best_pts[1:])
            else:
                pts_list.append(best_pts)
            del last_xy
    pts = np.vstack(pts_list) if len(pts_list) > 1 else obs_pts
    # Remove duplicates.
    keep = np.ones(pts.shape[0], dtype=bool)
    if pts.shape[0] > 1:
        keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9
    pts = pts[keep]
    if pts.shape[0] == 1:
        line = LineString([pts[0], pts[0] + np.array([1e-6, 0.0])])
    else:
        line = LineString(pts)
    start_pos = _position_at_step(interp, agent, t_start_step)
    if start_pos is None:
        start_pos = pts[0]
    s_start = float(line.project(Point(start_pos)))
    inter = line.intersection(region_poly)
    s_target: float | None = None
    if not inter.is_empty:
        coords: list[tuple[float, float]] = []
        for geom in getattr(inter, "geoms", [inter]):
            if hasattr(geom, "exterior"):
                coords.extend(list(geom.exterior.coords))
            elif hasattr(geom, "coords"):
                coords.extend(list(geom.coords))
        s_candidates = []
        for c in coords:
            s = float(line.project(Point(c)))
            if s >= s_start - 1e-6:
                s_candidates.append(s)
        if s_candidates:
            s_target = min(s_candidates)
    if s_target is None:
        # Append the closest region boundary point to the end of the path.
        from shapely.ops import nearest_points

        end_pt = Point(pts[-1])
        _, p_region = nearest_points(end_pt, region_poly)
        target = np.array([p_region.x, p_region.y], dtype=np.float64)
        if np.linalg.norm(target - pts[-1]) > 1e-9:
            pts = np.vstack([pts, target[None, :]])
            line = LineString(pts)
            s_target = float(line.length)
        else:
            s_target = float(line.length)
    distance = max(0.0, float(s_target - s_start))
    return pts, distance, speed_limit


def yield_evidence(
    scenario: Scenario,
    conflict: Any,
    paths: Any | None = None,
    config: BehaviorConfig = CONFIG,
    *,
    speed_limit: float | None = None,
) -> Literal["strong", "weak", "none"]:
    """Strength of evidence that the subject yielded (spec 3.5)."""
    if getattr(conflict, "first", None) != "opponent":
        return "none"
    interp = kinematics.interpolate(scenario, max_gap_s=config.max_gap_s)
    subject = int(conflict.subject)
    t_start = _conflict_start_step(scenario, conflict, config)
    t_limit = (
        conflict.opponent_exit
        if conflict.opponent_exit is not None
        else (conflict.opponent_enter if conflict.opponent_enter is not None else 90.0)
    )
    slow = slow_intervals(interp, subject, config)
    decel = decel_intervals(interp, subject, config)
    lo_window = max(0.0, t_start - config.yield_lookback_s / config.dt)
    has_slow = any(s <= t_limit + 1e-6 and e >= lo_window - 1e-6 for s, e, _ in slow) or any(
        s <= t_limit + 1e-6 and e >= lo_window - 1e-6 for s, e, _ in decel
    )
    if not has_slow:
        return "none"
    region_poly = _region_polygon(conflict.region)
    pts, distance, path_limit = _virtual_path_and_distance(
        scenario, interp, subject, t_start, region_poly, paths, config
    )
    limit = speed_limit if speed_limit is not None else path_limit
    virtual_arrival = free_flow_arrival(scenario, subject, t_start, pts, distance, limit, config)
    opp_time = (
        conflict.opponent_enter if conflict.opponent_enter is not None else conflict.opponent_exit
    )
    if virtual_arrival is None or opp_time is None:
        return "weak"
    # Virtual arrival first, or within 3 s of the opponent's arrival -> strong.
    if virtual_arrival <= float(opp_time) + config.yield_virtual_overlap_s / config.dt + 1e-6:
        return "strong"
    return "weak"


# ---------------------------------------------------------------------------
# Required deceleration


def required_decel(speed: float, distance: float, arrival_time: float) -> float:
    """Minimum constant deceleration (m/s^2, magnitude) to stay outside region.

    The vehicle starts at ``speed`` (m/s) and must not travel more than
    ``distance`` (m) during ``arrival_time`` (s), the time until the opponent
    clears the region.  It may stop earlier; the two cases are handled
    separately:

    - ``distance >= speed * arrival_time / 2``: the vehicle is still moving
      (or stops exactly at the horizon) and
      ``a = 2 * (speed * arrival_time - distance) / arrival_time^2``.
    - ``distance < speed * arrival_time / 2``: it must stop before the horizon,
      ``a = speed^2 / (2 * distance)``.

    Returns 0 when no deceleration is needed or the vehicle is already stopped,
    and ``inf`` if it is already inside the region while still moving.
    """
    v = float(speed)
    d = float(distance)
    t = float(arrival_time)
    if v <= 0.0:
        return 0.0
    if t <= 0.0:
        return 0.0
    if d <= 0.0:
        return float("inf")
    if v * t <= d + 1e-12:
        return 0.0
    if d >= 0.5 * v * t - 1e-12:
        return float(2.0 * (v * t - d) / (t * t))
    return float(v * v / (2.0 * d))


# ---------------------------------------------------------------------------
# Leader explanation


def _interval_bounds(interval: Any) -> tuple[float, float]:
    if hasattr(interval, "start") and hasattr(interval, "end"):
        return float(interval.start), float(interval.end)
    seq = list(interval)
    if len(seq) < 2:
        raise ValueError("interval must contain at least (start, end)")
    return float(seq[0]), float(seq[1])


def _unit(vec: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(vec))
    if not np.isfinite(n) or n <= 1e-9:
        return None
    return vec / n


def _motion_direction(
    interp: kinematics.InterpolationResult, agent: int, t: int, config: BehaviorConfig
) -> np.ndarray | None:
    vel = np.asarray(interp.vel[agent, t], dtype=np.float64)
    sp = float(np.linalg.norm(vel))
    if sp >= config.moving_speed_mps:
        d = _unit(vel)
        if d is not None:
            return d
    h = float(interp.heading[agent, t])
    if np.isfinite(h):
        return np.array([np.cos(h), np.sin(h)], dtype=np.float64)
    return None


def _project_polyline(
    points: np.ndarray, query: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project points onto a polyline; return (s, distance, segment index)."""
    if points.shape[0] < 2:
        return (
            np.zeros(query.shape[0], dtype=np.float64),
            np.linalg.norm(query - points[0], axis=1),
            np.zeros(query.shape[0], dtype=np.int64),
        )
    a = points[:-1]
    seg = points[1:] - a
    l2 = np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-12)
    seg_len = np.sqrt(l2)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    qx = query[:, 0, None]
    qy = query[:, 1, None]
    ax = a[None, :, 0]
    ay = a[None, :, 1]
    sx = seg[None, :, 0]
    sy = seg[None, :, 1]
    dx = qx - ax
    dy = qy - ay
    dot = dx * sx + dy * sy
    t = np.clip(dot / l2[None, :], 0.0, 1.0)
    gx = ax + t * sx
    gy = ay + t * sy
    ex = qx - gx
    ey = qy - gy
    dist2 = ex * ex + ey * ey
    idx = np.argmin(dist2, axis=1)
    rows = np.arange(query.shape[0])
    dist = np.sqrt(dist2[rows, idx])
    s = cum[idx] + t[rows, idx] * seg_len[idx]
    return s, dist, idx


_LANE_GRAPH_CACHE: dict[int, tuple[Any, Any]] = {}
_LANE_PATH_CACHE: dict[tuple[int, int, int], tuple[object, object, int, np.ndarray | None]] = {}


def _lane_path_extension(
    scenario: Scenario, interp: kinematics.InterpolationResult, agent: int
) -> np.ndarray | None:
    from womomine import lanes

    path_key = (id(interp), id(scenario.map), int(agent))
    path_hit = _LANE_PATH_CACHE.get(path_key)
    if (
        path_hit is not None
        and path_hit[0] is interp
        and path_hit[1] is scenario.map
        and path_hit[2] == int(agent)
    ):
        return path_hit[3]
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        _LANE_PATH_CACHE[path_key] = (interp, scenario.map, int(agent), None)
        return None
    key = id(scenario.map)
    cached = _LANE_GRAPH_CACHE.get(key)
    if cached is not None and cached[0] is scenario.map:
        graph = cached[1]
    else:
        graph = lanes.LaneGraph(scenario.map)
        if len(_LANE_GRAPH_CACHE) >= 8:
            _LANE_GRAPH_CACHE.clear()
        _LANE_GRAPH_CACHE[key] = (scenario.map, graph)
    track = lanes.match_lanes(scenario, agent, graph=graph)
    paths = lanes.future_paths(scenario, graph, track, agent, int(valid[-1]))
    result: np.ndarray | None = None
    for cand in paths or []:
        pts = _extract_path_points(cand)
        if pts is not None and pts.shape[0] >= 2:
            result = pts
            break
    if len(_LANE_PATH_CACHE) >= 512:
        _LANE_PATH_CACHE.clear()
    _LANE_PATH_CACHE[path_key] = (interp, scenario.map, int(agent), result)
    return result


def _leader_reference(
    scenario: Scenario,
    interp: kinematics.InterpolationResult,
    agent: int,
    route: Any,
    config: BehaviorConfig,
) -> np.ndarray | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    parts: list[np.ndarray] = []
    if valid.size:
        pts = np.asarray(interp.xy[agent, valid], dtype=np.float64)
        keep = np.ones(pts.shape[0], dtype=bool)
        if pts.shape[0] > 1:
            keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6
        parts.append(pts[keep])
    ext = _extract_path_points(route)
    if ext is None:
        ext = _lane_path_extension(scenario, interp, agent)
    if ext is not None:
        if parts and np.linalg.norm(ext[0] - parts[-1][-1]) <= 1e-3:
            ext = ext[1:]
        if ext.shape[0]:
            parts.append(ext)
    if not parts:
        return None
    pts = np.vstack(parts)
    return pts if pts.shape[0] >= 2 else None


def _leader_matches(
    scenario: Scenario,
    interp: kinematics.InterpolationResult,
    agent: int,
    steps: Sequence[int],
    config: BehaviorConfig,
    route: Any = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Per-other (matched, considered) boolean arrays over ``steps``."""
    agents = scenario.agents
    n = int(len(agents.ids))
    step_arr = np.asarray([int(t) for t in steps], dtype=np.int64)
    size = int(step_arr.size)
    if size == 0:
        return {}, {}
    valid = np.asarray(interp.valid, dtype=bool)
    xy = np.asarray(interp.xy, dtype=np.float64)
    vel_s = np.asarray(interp.vel, dtype=np.float64)[:, step_arr, :]
    speed_s = np.linalg.norm(vel_s, axis=2)
    directions = np.zeros((n, size, 2), dtype=np.float64)
    direction_ok = np.zeros((n, size), dtype=bool)
    moving = np.isfinite(speed_s) & (speed_s >= config.moving_speed_mps)
    if np.any(moving):
        directions[moving] = vel_s[moving] / speed_s[moving, None]
        direction_ok[moving] = True
    heading_s = np.asarray(interp.heading, dtype=np.float64)[:, step_arr]
    fallback = ~direction_ok & np.isfinite(heading_s)
    if np.any(fallback):
        h = heading_s[fallback]
        directions[fallback, 0] = np.cos(h)
        directions[fallback, 1] = np.sin(h)
        direction_ok[fallback] = True

    considered_base = valid[agent, step_arr] & direction_ok[agent]
    if not np.any(considered_base):
        return {}, {}
    ref = _leader_reference(scenario, interp, agent, route, config)
    ref_s_full = np.full(size, np.nan, dtype=np.float64)
    if ref is not None:
        idx = np.flatnonzero(considered_base)
        s_ref, _, _ = _project_polyline(ref, np.asarray(xy[agent, step_arr[idx]], dtype=np.float64))
        ref_s_full[idx] = s_ref

    types = agents.types
    candidates = [
        other
        for other in range(n)
        if other != agent
        and int(types[other]) in config.leader_vehicle_types
        and bool(np.any(valid[other]))
    ]
    if not candidates:
        return {}, {}
    considered_all = considered_base[None, :] & valid[candidates][:, step_arr]
    keep_rows = np.flatnonzero(np.any(considered_all, axis=1))
    if keep_rows.size == 0:
        return {}, {}
    candidates_arr = np.asarray(candidates, dtype=np.int64)[keep_rows]
    considered = considered_all[keep_rows]
    dirs_o = directions[candidates_arr]
    dir_ok_o = direction_ok[candidates_arr]
    matched = np.zeros(considered.shape, dtype=bool)

    if ref is not None:
        rows, cols = np.nonzero(considered)
        if rows.size:
            # A point outside the reference's box widened by the lateral
            # tolerance cannot project within that tolerance; skip it before
            # the more expensive projection.
            q_xy = xy[candidates_arr[rows], step_arr[cols]]
            margin = config.leader_turn_lateral_m + 1e-09
            in_box = (
                (q_xy[:, 0] >= float(ref[:, 0].min()) - margin)
                & (q_xy[:, 0] <= float(ref[:, 0].max()) + margin)
                & (q_xy[:, 1] >= float(ref[:, 1].min()) - margin)
                & (q_xy[:, 1] <= float(ref[:, 1].max()) + margin)
            )
            rows = rows[in_box]
            cols = cols[in_box]
            o_xy = q_xy[in_box]
        if rows.size:
            o_s, o_d, o_seg = _project_polyline(ref, o_xy)
            gap = o_s - ref_s_full[cols]
            sp_agent = speed_s[agent, cols]
            seg = ref[o_seg + 1] - ref[o_seg]
            seg_norm = np.linalg.norm(seg, axis=1)
            tangent_ok = np.isfinite(seg_norm) & (seg_norm > 1e-9)
            tangent = np.zeros_like(seg)
            tangent[tangent_ok] = seg[tangent_ok] / seg_norm[tangent_ok, None]
            keep = gap > config.leader_turn_min_ahead_m
            keep &= o_d <= config.leader_turn_lateral_m
            safe_sp = np.where(sp_agent > 0.5, sp_agent, 1.0)
            far = gap > config.leader_max_gap_m
            headway_bad = (sp_agent <= 0.5) | (
                (sp_agent > 0.5) & (gap / safe_sp > config.leader_max_headway_s)
            )
            keep &= ~(far & headway_bad)
            keep &= tangent_ok & dir_ok_o[rows, cols]
            dir_o = dirs_o[rows, cols]
            cross = tangent[:, 0] * dir_o[:, 1] - tangent[:, 1] * dir_o[:, 0]
            dot = tangent[:, 0] * dir_o[:, 0] + tangent[:, 1] * dir_o[:, 1]
            angle = np.abs(np.arctan2(cross, dot))
            keep &= angle <= config.leader_turn_max_angle_rad
            if np.any(keep):
                matched[rows[keep], cols[keep]] = True

    rows, cols = np.nonzero(considered & ~matched)
    if rows.size:
        base_ok = direction_ok[agent, cols] & dir_ok_o[rows, cols]
        rows = rows[base_ok]
        cols = cols[base_ok]
        if rows.size:
            dir_s = directions[agent, cols]
            dir_o = dirs_o[rows, cols]
            cross = dir_s[:, 0] * dir_o[:, 1] - dir_s[:, 1] * dir_o[:, 0]
            dot = dir_s[:, 0] * dir_o[:, 0] + dir_s[:, 1] * dir_o[:, 1]
            angle = np.abs(np.arctan2(cross, dot))
            same = angle < config.leader_same_direction_rad
            p_s = xy[agent, step_arr[cols]]
            p_o = xy[candidates_arr[rows], step_arr[cols]]
            rel = p_o - p_s
            lon = rel[:, 0] * dir_s[:, 0] + rel[:, 1] * dir_s[:, 1]
            lat = np.abs(dir_s[:, 0] * rel[:, 1] - dir_s[:, 1] * rel[:, 0])
            keep = same & ~((lon <= 0.0) | (lat > config.leader_lateral_m))
            sp_agent = speed_s[agent, cols]
            headway = np.where(
                sp_agent > 0.5,
                lon / np.where(sp_agent > 0.5, sp_agent, 1.0),
                np.inf,
            )
            keep &= ~((lon > config.leader_max_gap_m) & (headway > config.leader_max_headway_s))
            if np.any(keep):
                matched[rows[keep], cols[keep]] = True

    matched_map: dict[int, np.ndarray] = {}
    considered_map: dict[int, np.ndarray] = {}
    for row, other in enumerate(candidates_arr.tolist()):
        if np.any(matched[row]):
            matched_map[int(other)] = matched[row]
            considered_map[int(other)] = considered[row]
    return matched_map, considered_map


def _leader_slow_mask(
    interp: kinematics.InterpolationResult,
    other: int,
    steps: Sequence[int],
    config: BehaviorConfig,
) -> np.ndarray:
    slow = slow_intervals(interp, other, config)
    decel = decel_intervals(interp, other, config)
    margin = config.leader_interval_margin_steps
    out = np.zeros(len(steps), dtype=bool)
    for k, t in enumerate(steps):
        tt = float(t)
        if any(s <= tt + margin + 1e-9 and e >= tt - margin - 1e-9 for s, e, _ in slow) or any(
            s <= tt + margin + 1e-9 and e >= tt - margin - 1e-9 for s, e, _ in decel
        ):
            out[k] = True
    return out


def leader_explained_mask(
    scenario: Scenario,
    agent: int,
    steps: Sequence[int] | None = None,
    config: BehaviorConfig = CONFIG,
    *,
    route: Any = None,
    interpolated: kinematics.InterpolationResult | None = None,
) -> np.ndarray:
    """Steps (0..90) explained by a vehicle immediately ahead.

    Turning leaders can have heading differences above the straight threshold
    and lateral offsets beyond 2 m from the tangent; both vehicles are
    projected onto the subject's observed path (plus optional ``route``
    extension) and compared by distance along that path.
    """
    interp = interpolated if interpolated is not None else _interpolation(scenario, config)
    step_list = [int(t) for t in (range(kinematics.N_STEPS) if steps is None else steps)]
    out = np.zeros(kinematics.N_STEPS, dtype=bool)
    if not step_list or agent < 0 or agent >= int(len(scenario.agents.ids)):
        return out
    matched_map, _ = _leader_matches(scenario, interp, agent, step_list, config, route)
    for other, matched in matched_map.items():
        hits = matched & _leader_slow_mask(interp, other, step_list, config)
        if np.any(hits):
            for k in np.flatnonzero(hits).tolist():
                out[step_list[k]] = True
    return out


def explained_by_leader(
    scenario: Scenario,
    agent: int,
    interval: Sequence[float] | Any,
    config: BehaviorConfig = CONFIG,
    *,
    route: Any = None,
) -> bool:
    """Whether a slowdown/stop is explained by a vehicle immediately ahead.

    A leader must be ahead in the same direction (straight criterion: lateral
    <= 2 m, heading difference < 30 deg; or route-following criterion for
    turning arcs) and itself be slow or decelerating around the interval.
    The leader candidate set includes **all vehicle tracks, including the
    conflict opponent itself** when it is the vehicle ahead.
    """
    start, end = _interval_bounds(interval)
    interp = _interpolation(scenario, config)
    agents = scenario.agents
    n = int(len(agents.ids))
    if agent < 0 or agent >= n:
        return False
    valid = np.asarray(interp.valid[agent], dtype=bool)
    steps = [t for t in np.flatnonzero(valid).tolist() if start - 1e-9 <= t <= end + 1e-9]
    if not steps:
        nearest = int(np.clip(round(0.5 * (start + end)), 0, kinematics.N_STEPS - 1))
        if not valid[nearest]:
            cand = np.flatnonzero(valid)
            if cand.size == 0:
                return False
            nearest = int(cand[np.argmin(np.abs(cand - nearest))])
        steps = [nearest]
    matched_map, considered_map = _leader_matches(scenario, interp, agent, steps, config, route)
    margin = config.leader_interval_margin_steps
    lo = start - margin
    hi = end + margin
    for other, matched in matched_map.items():
        total = int(np.count_nonzero(considered_map.get(other, matched)))
        if total == 0:
            continue
        if int(np.count_nonzero(matched)) < max(
            1, int(np.ceil(config.leader_min_match_fraction * total))
        ):
            continue
        leader_slow = slow_intervals(interp, other, config)
        leader_decel = decel_intervals(interp, other, config)
        if any(s <= hi + 1e-9 and e >= lo - 1e-9 for s, e, _ in leader_slow):
            return True
        if any(s <= hi + 1e-9 and e >= lo - 1e-9 for s, e, _ in leader_decel):
            return True
    return False
