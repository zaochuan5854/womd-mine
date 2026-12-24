"""How a vehicle's heading swung away from a lane path and back.

A lane change is an S-shaped movement: relative to the road the heading leaves
parallel, points towards the new lane, and becomes parallel again. A turn only
decays towards parallel once the vehicle is in its new road. This module
describes the swings; whether one is a lane change is for
``maneuvers.lane_changes`` to decide.

Headings are compared with the path direction at the vehicle's position, so a
curved road gives no swing. The opposite error exists too: a lane that bends
away under a vehicle going straight gives a swing relative to that lane only.
``own_turn_rad`` tells the two apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext
from womomine.geometry import wrap_angle
from womomine.lane_paths import LanePath


@dataclass(frozen=True)
class HeadingSwingConfig:
    """Thresholds for describing relative-heading swings (radians, metres, seconds)."""

    dt: float = 0.1
    # On dev shard 0 lane-keeping, median noise fell 0.0077 -> 0.0070 rad from
    # no smoothing to 0.3 s; 0.5 s gave only 0.0068, so 0.3 s keeps timing.
    smoothing_s: float = 0.3  # centred moving average over the relative angle
    # Reference lane changes on dev shard 0 had peak speed >= 1.84 m/s (1st
    # percentile); below 1.5 m/s heading mostly reflects pose noise.
    min_speed_mps: float = 1.5  # below this the heading says little about motion
    max_lateral_m: float = 8.0  # still "alongside" the path within this offset
    # About 1.7x the median lane-keeping relative-angle noise (0.007 rad).
    min_swing_rad: float = 0.012  # smaller rises/falls are heading noise, not a turn
    parallel_rad: float = 0.015  # angle at which the swing counts as parallel again
    zero_cross_tol_rad: float = 1e-6


DEFAULT_CONFIG = HeadingSwingConfig()


@dataclass(frozen=True)
class HeadingSwing:
    """One swing to one side. Steps are 0..90; angles are radians.

    ``start_rad``, ``peak_rad`` and ``end_rad`` are the size of the angle on
    that side (non-negative). ``side`` says which way the vehicle points.
    """

    side: str  # "left" or "right": where the vehicle points relative to the path
    t_start: int  # the angle starts to grow, from parallel or from a remaining angle
    t_peak: int
    t_end: int  # parallel again, or the last step before the angle grows again
    start_rad: float  # angle still left at t_start; near 0 when it began parallel
    peak_rad: float
    end_rad: float
    own_turn_rad: float  # change of the vehicle's own heading from t_start to t_peak,
    # positive towards ``side``; near 0 when the road bends and the vehicle does not
    grew: bool  # False: the angle was only ever decaying, as when leaving a turn
    start_observed: bool  # False: already under way at the first observed step
    end_observed: bool  # False: observation ended before it was parallel again


def _path_headings(path: LanePath, s_values: np.ndarray) -> np.ndarray:
    """Tangent heading of ``path`` at each finite arclength in ``s_values``."""
    pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    out = np.full(len(s_values), np.nan, dtype=np.float64)
    if pts.shape[0] < 2:
        return out
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    good = seg_len > 1e-9
    if not np.any(good):
        return out
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = float(cum[-1])
    if not np.isfinite(total) or total <= 1e-9:
        return out
    finite = np.isfinite(s_values)
    if not np.any(finite):
        return out
    clipped = np.clip(s_values[finite], 0.0, total)
    seg_ids = np.searchsorted(cum, clipped, side="right") - 1
    seg_ids = np.clip(seg_ids, 0, len(seg) - 1)
    # Step forward to the nearest non-degenerate segment.
    good_ids = np.flatnonzero(good)
    next_good = np.empty(len(seg), dtype=np.int64)
    last_good = int(good_ids[-1])
    for i in range(len(seg) - 1, -1, -1):
        if good[i]:
            last_good = i
        next_good[i] = last_good
    chosen = next_good[seg_ids]
    tangents = seg[chosen] / seg_len[chosen, None]
    out[finite] = np.arctan2(tangents[:, 1], tangents[:, 0])
    return out


def _smooth_runs(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average within each contiguous finite run."""
    out = np.array(values, dtype=np.float64, copy=True)
    if window <= 1:
        return out
    finite = np.isfinite(out)
    n = len(out)
    half = window // 2
    i = 0
    while i < n:
        if not finite[i]:
            i += 1
            continue
        j = i
        while j < n and finite[j]:
            j += 1
        seg = np.unwrap(out[i:j])
        m = j - i
        if m >= 2:
            csum = np.concatenate(([0.0], np.cumsum(seg)))
            pos = np.arange(m)
            lo = np.maximum(0, pos - half)
            hi = np.minimum(m, pos + half + 1)
            out[i:j] = (csum[hi] - csum[lo]) / (hi - lo)
        else:
            out[i:j] = seg
        i = j
    return out


def _heading_and_speed(
    ctx: ScenarioContext, agent: int, config: HeadingSwingConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    interp = ctx.interp
    idx = int(agent)
    valid = np.asarray(interp.valid[idx], dtype=bool)
    xy = np.asarray(interp.xy[idx], dtype=np.float64)
    heading = np.asarray(interp.heading[idx], dtype=np.float64)
    vel = np.asarray(interp.vel[idx], dtype=np.float64)
    speed = np.linalg.norm(vel, axis=-1)
    finite = valid & np.isfinite(xy).all(axis=-1) & np.isfinite(heading) & np.isfinite(speed)
    finite &= speed >= config.min_speed_mps
    return xy, heading, finite


def _relative_angle(
    ctx: ScenarioContext, agent: int, path: LanePath, config: HeadingSwingConfig
) -> np.ndarray:
    xy, heading, finite = _heading_and_speed(ctx, agent, config)
    n = len(heading)
    out = np.full(n, np.nan, dtype=np.float64)
    idx = np.flatnonzero(finite)
    if idx.size == 0 or path.lane_ids is None or len(path.points) < 2:
        return out
    s_vals, d_vals = path.locate(xy[idx])
    keep = (
        np.isfinite(s_vals)
        & np.isfinite(d_vals)
        & (np.abs(d_vals) <= config.max_lateral_m + 1e-9)
    )
    if not np.any(keep):
        return out
    rows = idx[keep]
    path_h = _path_headings(path, s_vals[keep])
    ok = np.isfinite(path_h)
    rows = rows[ok]
    out[rows] = np.asarray(wrap_angle(heading[rows] - path_h[ok]), dtype=np.float64)
    # Smooth the angle relative to the path, so a curve shared by both cancels.
    window = max(1, int(round(config.smoothing_s / config.dt)))
    if window % 2 == 0:
        window += 1
    smoothed = _smooth_runs(out, window)
    # Keep invalid samples NaN even where convolution would not touch them.
    smoothed[~np.isfinite(out)] = np.nan
    return np.asarray(wrap_angle(smoothed), dtype=np.float64)


def relative_heading(
    ctx: ScenarioContext,
    agent: int,
    path: LanePath,
    config: HeadingSwingConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """(91,) smoothed heading minus path direction, positive to the left.

    NaN where the agent is not observed or not alongside the path, and where it
    is too slow for its heading to say where it is going.
    """
    return _relative_angle(ctx, agent, path, config)


def _own_heading_turn(
    ctx: ScenarioContext,
    agent: int,
    t0: int,
    t1: int,
    side_sign: float,
    config: HeadingSwingConfig,
) -> float:
    if t1 <= t0:
        return 0.0
    interp = ctx.interp
    idx = int(agent)
    valid = np.asarray(interp.valid[idx], dtype=bool)
    heading = np.asarray(interp.heading[idx], dtype=np.float64)
    lo = max(0, int(t0))
    hi = min(len(heading) - 1, int(t1))
    sel = valid[lo : hi + 1] & np.isfinite(heading[lo : hi + 1])
    if not np.any(sel):
        return 0.0
    h = heading[lo : hi + 1][sel]
    if len(h) == 1:
        return 0.0
    unwrapped = np.unwrap(h)
    delta = float(unwrapped[-1] - unwrapped[0])
    return float(side_sign * delta)


def _extrema(times: list[int], values: list[float], tol: float) -> list[tuple[int, float, str]]:
    """Alternating turning points (min/max) with amplitude at least ``tol``.

    The first and last point of the run can be turning points.  A monotonic run
    yields no turning point when its total change is below ``tol``.
    """
    n = len(values)
    if n < 2:
        return []
    lo_i = hi_i = 0
    lo_v = hi_v = float(values[0])
    i = 1
    direction = 0
    ext: list[tuple[int, float, str]] = []
    cur_i = 0
    cur_v = float(values[0])
    while i < n:
        v = float(values[i])
        if v <= lo_v:
            lo_v = v
            lo_i = i
        if v >= hi_v:
            hi_v = v
            hi_i = i
        if hi_v - lo_v >= tol:
            if hi_i > lo_i:
                direction = 1
                ext.append((int(times[lo_i]), lo_v, "min"))
                cur_i, cur_v = hi_i, hi_v
            else:
                direction = -1
                ext.append((int(times[hi_i]), hi_v, "max"))
                cur_i, cur_v = lo_i, lo_v
            break
        i += 1
    if direction == 0:
        return []
    for j in range(i + 1, n):
        v = float(values[j])
        if direction == 1:
            if v >= cur_v:
                cur_v = v
                cur_i = j
            elif cur_v - v >= tol:
                ext.append((int(times[cur_i]), cur_v, "max"))
                direction = -1
                cur_i, cur_v = j, v
        else:
            if v <= cur_v:
                cur_v = v
                cur_i = j
            elif v - cur_v >= tol:
                ext.append((int(times[cur_i]), cur_v, "min"))
                direction = 1
                cur_i, cur_v = j, v
    last_t, last_v, last_kind = ext[-1]
    if direction == 1 and last_kind == "min":
        if cur_v - last_v >= tol or (cur_i != ext[-1][0] and cur_v > last_v):
            ext.append((int(times[cur_i]), cur_v, "max"))
    elif direction == -1 and last_kind == "max" and (
        last_v - cur_v >= tol or (cur_i != ext[-1][0] and cur_v < last_v)
    ):
        ext.append((int(times[cur_i]), cur_v, "min"))
    return ext


def _zero_crossing(
    times: list[int], values: list[float], i: int, j: int, positive_after: bool
) -> tuple[int, float]:
    """First sample between indices i and j where the sign becomes the target."""
    if positive_after:
        for k in range(i, j + 1):
            if values[k] > 0.0:
                if k == i:
                    return times[k], NEG_ZERO
                return times[k], 0.0
        return times[j], 0.0
    for k in range(i, j + 1):
        if values[k] < 0.0:
            return times[k], 0.0
    return times[j], 0.0


NEG_ZERO = 0.0


def heading_swings(
    ctx: ScenarioContext,
    agent: int,
    path: LanePath,
    config: HeadingSwingConfig = DEFAULT_CONFIG,
) -> tuple[HeadingSwing, ...]:
    """All swings against ``path`` in time order, small ones included.

    Consecutive swings to the same side are separate when the angle clearly
    dipped in between, as in two lane changes in a row.
    """
    angle = _relative_angle(ctx, agent, path, config)
    n = len(angle)
    if n < 2:
        return ()
    interp = ctx.interp
    idx = int(agent)
    observed = np.asarray(interp.valid[idx], dtype=bool) & np.isfinite(
        np.asarray(interp.xy[idx], dtype=np.float64)
    ).all(axis=-1)
    obs_steps = np.flatnonzero(observed)
    first_obs = int(obs_steps[0]) if obs_steps.size else 0
    tol = float(config.min_swing_rad)
    swings: list[HeadingSwing] = []
    i = 0
    while i < n:
        if not np.isfinite(angle[i]):
            i += 1
            continue
        j = i
        while j < n and np.isfinite(angle[j]):
            j += 1
        run_times = list(range(i, j))
        run_vals = [float(v) for v in angle[i:j]]
        ext = _extrema(run_times, run_vals, tol)
        run_first = run_times[0]
        run_last = run_times[-1]
        pos_by_t = {t: k for k, t in enumerate(run_times)}
        for idx_e, (t_peak, v_peak, kind) in enumerate(ext):
            if kind == "max":
                if v_peak <= 0.0:
                    continue
                side = "left"
                side_sign = 1.0
                peak_rad = abs(v_peak)
                prev = ext[idx_e - 1] if idx_e > 0 else None
                nxt = ext[idx_e + 1] if idx_e + 1 < len(ext) else None
            else:
                if v_peak >= 0.0:
                    continue
                side = "right"
                side_sign = -1.0
                peak_rad = abs(v_peak)
                prev = ext[idx_e - 1] if idx_e > 0 else None
                nxt = ext[idx_e + 1] if idx_e + 1 < len(ext) else None
            p_idx = pos_by_t[t_peak]
            if abs(peak_rad) < tol - 1e-12:
                continue
            # --- start ---------------------------------------------------
            if prev is None:
                t_start = t_peak
                start_rad = peak_rad
                grew = False
            else:
                t_prev, v_prev, _ = prev
                prev_idx = pos_by_t[t_prev]
                same_side_prev = (side_sign * v_prev) >= 0.0
                if same_side_prev:
                    t_start = t_prev
                    start_rad = abs(v_prev)
                    grew = p_idx > prev_idx and peak_rad > start_rad + 1e-9
                else:
                    # Started after crossing zero from the other side.
                    t_start, start_rad = _zero_crossing(
                        run_times, run_vals, prev_idx, p_idx, positive_after=(side == "left")
                    )
                    grew = p_idx > prev_idx and peak_rad > start_rad + 1e-9
            # --- end -----------------------------------------------------
            if nxt is None:
                suffix = [side_sign * v for v in run_vals[p_idx:]]
                min_val = min(suffix) if suffix else 0.0
                if min_val <= config.parallel_rad + 1e-9:
                    t_end = t_peak
                    for k in range(p_idx, len(run_vals)):
                        if side_sign * run_vals[k] <= config.parallel_rad + 1e-9:
                            t_end = run_times[k]
                            break
                    v_end = run_vals[pos_by_t[t_end]]
                    end_rad = 0.0 if side_sign * v_end < 0.0 else abs(v_end)
                    end_observed = True
                else:
                    t_end = run_last
                    v_end = run_vals[pos_by_t[t_end]]
                    end_rad = 0.0 if side_sign * v_end < 0.0 else abs(v_end)
                    end_observed = end_rad <= config.parallel_rad + 1e-9
            else:
                t_next, v_next, _ = nxt
                next_idx = pos_by_t[t_next]
                same_side_next = (side_sign * v_next) >= 0.0
                if same_side_next:
                    end_rad = abs(v_next)
                    if end_rad <= config.parallel_rad + 1e-9:
                        t_end = t_next
                        for k in range(p_idx, next_idx + 1):
                            if side_sign * run_vals[k] <= config.parallel_rad + 1e-9:
                                t_end = run_times[k]
                                break
                        v_end = run_vals[pos_by_t[t_end]]
                        end_rad = 0.0 if side_sign * v_end < 0.0 else abs(v_end)
                    else:
                        t_end = t_next
                    end_observed = not (
                        t_next == run_last and end_rad > config.parallel_rad + 1e-9
                    )
                else:
                    t_end, end_rad = _zero_crossing(
                        run_times, run_vals, p_idx, next_idx, positive_after=(side == "right")
                    )
                    end_observed = True
            start_observed = not (t_start == run_first and start_rad > config.parallel_rad + 1e-9)
            if not grew:
                # A decaying swing whose elevated angle was already there at
                # the first observed step started before observation.
                first_proj = side_sign * run_vals[0]
                if first_proj > config.parallel_rad + 1e-9:
                    start_observed = False
            if t_start < first_obs:
                start_observed = False
            own_turn = _own_heading_turn(ctx, agent, t_start, t_peak, side_sign, config)
            swings.append(
                HeadingSwing(
                    side=side,
                    t_start=int(t_start),
                    t_peak=int(t_peak),
                    t_end=int(t_end),
                    start_rad=float(start_rad),
                    peak_rad=float(peak_rad),
                    end_rad=float(end_rad),
                    own_turn_rad=float(own_turn),
                    grew=bool(grew),
                    start_observed=bool(start_observed),
                    end_observed=bool(end_observed),
                )
            )
        i = j
    swings.sort(key=lambda s: (s.t_start, s.t_peak, s.t_end))
    return tuple(swings)


__all__ = [
    "DEFAULT_CONFIG",
    "HeadingSwing",
    "HeadingSwingConfig",
    "heading_swings",
    "relative_heading",
]
