"""How a vehicle would have moved from some moment on if nobody were in its way.

This is the yardstick for "it slowed for somebody": a vehicle that slows no
more than the bend ahead requires has not reacted, and two road users who would
have come close without the change are the ones who had something to settle.
Signals, stop signs and other road users are left out on purpose; ``evidence``
adds them.

The speed limit along a route is ``sqrt(a_lat / curvature)``.  Curvature is
measured over a fixed 12 m window of the route: route points are first thinned
to one point per metre of travel, so stopped-vehicle jitter collapses to one
point instead of becoming artificial turns, and the 12 m window damps small
lane-seam kinks and irregular point spacing.  A backward pass applies the
usual braking limit to that cap and a forward pass applies the usual
acceleration limit.  A moving vehicle keeps its
speed at ``t0`` unless a bend requires slowing; a stopped or creeping vehicle
accelerates to the usual speed.  After a bend it accelerates back to that same target
speed.  Beyond the end of ``route`` the direction is unknown, so the same
speed profile continues straight.

The numerical values below were measured on development training shards
0, 20, 40, 100, 120 and 140 (cyclists also 160..455) on right/left turns and
curves with no other road user within 8 m, no moving road user within 15 m, no
leader within 30 m, no stop sign within 8 m and no red signal on the lanes the
vehicle occupies.  The medians and quartiles are reported in the task report;
cyclists are kept separate because their values differ substantially.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext
from womomine.types import AgentType


@dataclass(frozen=True)
class FreeMotionConfig:
    """Motion parameters with units.

    Vehicle values come from 53 right/left turns and 102 curves; cyclist
    values from 47 curves.  Lateral acceleration is the median of each
    vehicle's median ``v**2 * curvature`` through the bend.  Braking and
    acceleration are the medians of per-vehicle linear speed slopes while
    slowing/speeding up.  The usual speed is the median speed reached after a
    turn (8.86 m/s) or on a curve (9.05 m/s).
    """

    dt: float = 0.1
    # Below this speed (the specification's "low speed or stopped") a vehicle is
    # waiting or creeping, not cruising: left alone it sets off to usual_speed.
    moving_speed_mps: float = 2.0
    # Mean over the first 3 s of 1,064 starts from standstill on shards 24, 47
    # and 95: median 1.57, quartiles 1.26 and 1.93 m/s^2. Higher than the
    # acceleration after a bend.
    launch_accel_mps2: float = 1.6
    lateral_accel_mps2: float = 1.8
    cyclist_lateral_accel_mps2: float = 0.6
    decel_mps2: float = 1.0
    cyclist_decel_mps2: float = 0.6
    accel_mps2: float = 1.0
    cyclist_accel_mps2: float = 0.65
    usual_speed_mps: float = 8.9
    cyclist_usual_speed_mps: float = 5.4
    # Fixed-length curvature window and its uniform resampling step.
    curvature_window_m: float = 12.0
    curvature_step_m: float = 2.0
    # Drop points until at least this far from the last kept point (jitter).
    route_decimate_m: float = 1.0
    curve_min_length_m: float = 2.0
    # Spatial step of the two-pass speed profile.
    profile_step_m: float = 2.0
    # Ignore speed differences below this in ``curve_limited``.
    curve_tolerance_mps: float = 0.01


CONFIG = FreeMotionConfig()


@dataclass(frozen=True)
class FreeMotion:
    """Motion along ``route`` from step ``t0``, sampled every 0.1 s."""

    t0: int
    s: np.ndarray  # (N,) m along the route, s[0] at the vehicle centre at t0
    v: np.ndarray  # (N,) m/s
    curve_limited: np.ndarray  # (N,) bool: slower than at t0 because of a bend ahead


# ---------------------------------------------------------------------------
# Route curvature


def _prepare_route(route: np.ndarray, radius: float) -> np.ndarray:
    """Drop non-finite points and jitter, keeping one point per ``radius`` m."""
    arr = np.asarray(route, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    arr = arr.reshape(-1, 2)
    if not np.isfinite(arr).all():
        arr = arr[np.isfinite(arr).all(axis=1)]
    if radius <= 0.0 or arr.shape[0] <= 2:
        return arr
    r2 = radius * radius
    coords = arr.tolist()
    keep = [0]
    ax, ay = coords[0]
    last = len(coords) - 1
    for i in range(1, len(coords)):
        px, py = coords[i]
        dx = px - ax
        dy = py - ay
        if dx * dx + dy * dy >= r2:
            keep.append(i)
            ax, ay = px, py
    if keep[-1] != last:
        keep.append(last)
    return arr[keep]


def _prefix(values: np.ndarray) -> np.ndarray:
    out = np.empty(values.size + 1, dtype=np.float64)
    out[0] = 0.0
    np.cumsum(values, out=out[1:])
    return out


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def curvature_profile(
    route: np.ndarray, config: FreeMotionConfig = CONFIG
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (s_grid, curvature, processed_points, cumulative_length).

    Curvature at a point is the heading change between line fits to the first
    and second halves of the fixed-length window centred there, divided by the
    half-window arc length.  Near either end the window shifts inward to keep
    its full length.  A straight route gives zero curvature; routes shorter
    than ``curve_min_length_m`` have no reliable bend direction and also give
    zero.
    """
    pts = _prepare_route(route, config.route_decimate_m)
    if pts.shape[0] < 2:
        return np.zeros(1), np.zeros(1), pts, np.zeros(pts.shape[0])
    delta = np.diff(pts, axis=0)
    seg = np.hypot(delta[:, 0], delta[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    length = float(cum[-1])
    if length <= 1e-9:
        return np.array([0.0]), np.array([0.0]), pts, cum
    ds = config.curvature_step_m
    m = max(2, int(math.ceil(length / ds)) + 1)
    s_grid = np.arange(m, dtype=np.float64) * (length / (m - 1))
    x = np.interp(s_grid, cum, pts[:, 0])
    y = np.interp(s_grid, cum, pts[:, 1])
    x = x - x[0]
    y = y - y[0]
    win_n = int(round(config.curvature_window_m / ds)) + 1
    win_n = min(max(win_n, 4), m)
    if length < config.curve_min_length_m or win_n < 4:
        return s_grid, np.zeros(m), pts, cum
    lo = np.arange(m) - win_n // 2
    lo = np.minimum(np.maximum(lo, 0), m - win_n)
    hi = lo + win_n
    half = (win_n + 1) // 2
    # Start/end indices of the two half-length line fits, shape (2, m).
    starts = np.stack((lo, hi - half))
    ends = np.stack((lo + half, hi))
    px = _prefix(x)
    py = _prefix(y)
    px2 = _prefix(x * x)
    py2 = _prefix(y * y)
    pxy = _prefix(x * y)
    n = ends - starts
    sx = px[ends] - px[starts]
    sy = py[ends] - py[starts]
    sx2 = px2[ends] - px2[starts]
    sy2 = py2[ends] - py2[starts]
    sxy = pxy[ends] - pxy[starts]
    mxx = sx2 - sx * sx / n
    myy = sy2 - sy * sy / n
    mxy = sxy - sx * sy / n
    axis = 0.5 * np.arctan2(2.0 * mxy, mxx - myy)
    chord = np.arctan2(y[ends - 1] - y[starts], x[ends - 1] - x[starts])
    delta = (axis - chord + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    headings = chord + delta
    turn = _wrap_angle(headings[1] - headings[0])
    kappa = np.abs(turn) / max(0.5 * (win_n - 1) * ds, 1e-9)
    kappa[kappa < 1e-4] = 0.0
    return s_grid, kappa, pts, cum


def _speed_cap(
    s_grid: np.ndarray,
    kappa: np.ndarray,
    query_s: np.ndarray,
    a_lat: float,
) -> np.ndarray:
    out = np.full(query_s.shape, np.inf, dtype=np.float64)
    if s_grid.size < 2:
        return out
    q = np.minimum(np.maximum(query_s, s_grid[0]), s_grid[-1])
    k = np.interp(q, s_grid, kappa, left=0.0, right=0.0)
    bend = k > 0.0
    out[bend] = np.sqrt(a_lat / k[bend])
    return out


def curve_speed(route: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Speed (m/s) at which vehicles usually take the bend at each ``s``; inf if straight."""
    s_arr = np.asarray(s, dtype=np.float64)
    s_grid, kappa, _pts, _cum = curvature_profile(route, CONFIG)
    return _speed_cap(s_grid, kappa, s_arr, CONFIG.lateral_accel_mps2)


def _curvature_cached(
    ctx: ScenarioContext, route: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    memo = getattr(ctx, "memo", None)
    if callable(memo):
        key = ("free_motion.curvature_profile", route)
        return memo(key, lambda: curvature_profile(route, CONFIG))
    return curvature_profile(route, CONFIG)


def _project_arclength(pts: np.ndarray, cum: np.ndarray, xy: np.ndarray) -> float:
    if pts.shape[0] < 2 or not np.isfinite(xy).all():
        return 0.0
    seg = pts[1:] - pts[:-1]
    l2 = np.sum(seg * seg, axis=1)
    rel = xy[None, :] - pts[:-1]
    t = np.clip(np.sum(rel * seg, axis=1) / np.maximum(l2, 1e-18), 0.0, 1.0)
    closest = pts[:-1] + t[:, None] * seg
    dist2 = np.sum((xy[None, :] - closest) ** 2, axis=1)
    j = int(np.argmin(dist2))
    return float(cum[j] + t[j] * math.sqrt(float(l2[j])))


# ---------------------------------------------------------------------------
# Motion


def _speed_at_or_before(
    ctx: ScenarioContext, agent: int, t0: int
) -> tuple[float, np.ndarray | None]:
    """Speed and position at ``t0`` using no observation after ``t0``."""
    interp = ctx.interp
    # Use only observed samples at or before t0: an interpolated value at t0
    # could have been filled from an observation after t0.
    valid = interp.observed[agent]
    vel = interp.vel[agent]
    xy = interp.xy[agent]
    speed = 0.0
    v_now = vel[t0]
    if bool(valid[t0]) and bool(np.isfinite(v_now).all()):
        speed = float(math.hypot(float(v_now[0]), float(v_now[1])))
    else:
        finite_v = valid & np.isfinite(vel).all(axis=1)
        upto = np.flatnonzero(finite_v[: t0 + 1])
        if upto.size:
            k = int(upto[-1])
            speed = float(math.hypot(float(vel[k, 0]), float(vel[k, 1])))
    pos = None
    p_now = xy[t0]
    if bool(valid[t0]) and bool(np.isfinite(p_now).all()):
        pos = np.asarray(p_now, dtype=np.float64)
    else:
        finite_xy = valid & np.isfinite(xy).all(axis=1)
        upto_xy = np.flatnonzero(finite_xy[: t0 + 1])
        if upto_xy.size:
            pos = np.asarray(xy[int(upto_xy[-1])], dtype=np.float64)
    return speed, pos


def free_motion(
    ctx: ScenarioContext, agent: int, route: np.ndarray, t0: int, horizon_s: float = 8.0
) -> FreeMotion:
    """Motion of a vehicle or cyclist along ``route`` (P, 2) from its state at ``t0``.

    Keeps the speed it had at ``t0``, or sets off to a usual speed when it was
    standing, and slows in time for bends with a usual deceleration.  After a
    bend it speeds up again at the usual acceleration towards that target
    speed: the speed at ``t0`` if it was moving, otherwise the usual speed.
    Nothing observed after ``t0`` is used as a speed.
    """
    cfg = CONFIG
    scenario = ctx.scenario
    agents = scenario.agents
    idx = int(agent)
    if idx < 0 or idx >= len(agents.ids):
        raise IndexError(f"agent index {idx} out of range")
    n_steps = ctx.interp.valid.shape[1]
    t0 = max(0, min(int(t0), n_steps - 1))
    v0, pos = _speed_at_or_before(ctx, idx, t0)
    moving = v0 >= cfg.moving_speed_mps
    is_cyclist = int(agents.types[idx]) == int(AgentType.CYCLIST)
    if is_cyclist:
        a_lat = cfg.cyclist_lateral_accel_mps2
        a_dec = cfg.cyclist_decel_mps2
        a_acc = cfg.cyclist_accel_mps2
        usual = cfg.cyclist_usual_speed_mps
    else:
        a_lat = cfg.lateral_accel_mps2
        a_dec = cfg.decel_mps2
        a_acc = cfg.accel_mps2 if moving else cfg.launch_accel_mps2
        usual = cfg.usual_speed_mps

    target = v0 if moving else usual
    n_out = max(1, int(math.floor(float(horizon_s) / cfg.dt + 1e-9)) + 1)
    if n_out == 1:
        return FreeMotion(
            t0=t0,
            s=np.zeros(1, dtype=np.float64),
            v=np.array([v0], dtype=np.float64),
            curve_limited=np.zeros(1, dtype=bool),
        )

    # Curvature of the bend ahead, queried from the vehicle's start on the route.
    s_grid, kappa, pts, cum = _curvature_cached(ctx, route)
    total_route = float(cum[-1]) if cum.size else 0.0
    s_start = 0.0
    if pos is not None and pts.shape[0] >= 2:
        dx0 = float(pts[0, 0]) - float(pos[0])
        dy0 = float(pts[0, 1]) - float(pos[1])
        if dx0 * dx0 + dy0 * dy0 > 1e-12:
            s_start = _project_arclength(pts, cum, pos)
    remaining = max(0.0, total_route - s_start)

    dx = cfg.profile_step_m
    max_dist = max(v0, target) * float(horizon_s) + 2.0
    lookahead = target * target / (2.0 * a_dec) + 2.0 if a_dec > 0 else 0.0
    grid_end = max(max_dist, min(remaining, max_dist + lookahead))
    n_grid = max(3, int(math.ceil(grid_end / dx)) + 1)
    x = np.arange(n_grid, dtype=np.float64) * dx
    grid_end = float(x[-1])

    # Curve cap along the grid; beyond the end of the route no bend is known.
    cap_world = _speed_cap(s_grid, kappa, s_start + x, a_lat)
    if remaining < grid_end:
        cap_world[s_start + x > total_route] = np.inf
    cap = np.minimum(cap_world, target)

    # Backward pass: largest speed from which every future cap can still be
    # met with the usual braking deceleration.
    weighted = cap * cap + 2.0 * a_dec * x
    suffix_min = np.minimum.accumulate(weighted[::-1])[::-1]
    v_ceiling = np.sqrt(np.maximum(suffix_min - 2.0 * a_dec * x, 0.0))

    # Forward pass: start from the observed speed, accelerate at most by a_acc,
    # and never decelerate faster than a_dec when the ceiling is already lower.
    v_profile = np.empty(n_grid, dtype=np.float64)
    prev = v0
    v_profile[0] = prev
    ceil_list = v_ceiling.tolist()
    for i in range(1, n_grid):
        ceiling = ceil_list[i]
        if prev > ceiling:
            sq = prev * prev - 2.0 * a_dec * dx
            decel_speed = math.sqrt(sq) if sq > 0.0 else 0.0
            prev = decel_speed if decel_speed > ceiling else ceiling
        else:
            sq = prev * prev + 2.0 * a_acc * dx
            accel_speed = math.sqrt(sq)
            prev = accel_speed if accel_speed < ceiling else ceiling
        v_profile[i] = prev

    # Each grid interval has a constant acceleration (linear speed in time),
    # so motion between nodes is integrated exactly.  Sampling in time then
    # stays accurate even at the very start of a stopped vehicle's launch.
    speeds = v_profile[:-1] + v_profile[1:]
    dt_seg = np.divide(
        2.0 * dx,
        speeds,
        out=np.full(speeds.shape, 1e12, dtype=np.float64),
        where=speeds > 1e-12,
    )
    t_nodes = np.empty(n_grid, dtype=np.float64)
    t_nodes[0] = 0.0
    np.cumsum(dt_seg, out=t_nodes[1:])
    times = np.arange(n_out, dtype=np.float64) * cfg.dt
    seg = np.searchsorted(t_nodes, times, side="right") - 1
    seg = np.clip(seg, 0, n_grid - 2)
    local_t = times - t_nodes[seg]
    v_lo = v_profile[seg]
    v_hi = v_profile[seg + 1]
    accel_seg = (v_hi * v_hi - v_lo * v_lo) / (2.0 * dx)
    s_out = x[seg] + v_lo * local_t + 0.5 * accel_seg * local_t * local_t
    v_out = v_lo + accel_seg * local_t

    # Without bends, on the same grid, so that both profiles are rounded alike.
    straight_sq = np.minimum(target * target, v0 * v0 + 2.0 * a_acc * x)
    v_free = np.sqrt(np.interp(s_out, x, straight_sq))
    curve_limited = v_out < v_free - cfg.curve_tolerance_mps
    return FreeMotion(t0=t0, s=s_out, v=v_out, curve_limited=curve_limited)
