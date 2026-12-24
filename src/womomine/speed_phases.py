"""When a road user slowed, waited and set off, as a few straight speed segments.

Single acceleration samples in WOMD are too noisy to say that somebody braked,
and the recorded velocity is noisier than the positions, so speed is taken from
the positions. A tracking jump is not a change of speed.
The speed curve of the whole track is therefore described by a small number of
straight segments, and a change of speed is read from the segments. Why the
speed changed is for ``evidence`` to decide.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from womomine import kinematics
from womomine.context import ScenarioContext
from womomine.types import AgentType


class PhaseKind(StrEnum):
    STOPPED = "stopped"
    STEADY = "steady"
    SLOWING = "slowing"
    SPEEDING_UP = "speeding_up"


@dataclass(frozen=True)
class SpeedPhase:
    """One segment. Steps are 0..90, both ends included; speeds in m/s."""

    kind: PhaseKind
    t_start: int  # for SLOWING this is the onset: when the reaction became visible
    t_end: int
    v_start: float  # of the fitted segment, not of a single sample
    v_end: float
    accel: float  # m/s^2, slope of the segment
    rms_error: float  # m/s, how far the samples lie from the segment
    ignored_samples: int  # tracking jumps inside the segment, left out of the fit
    start_observed: bool  # False: the phase was under way when first observed
    end_observed: bool  # False: observation ended during the phase


@dataclass(frozen=True)
class SpeedPhaseConfig:
    """Noise scale per road-user type and the thresholds derived from it.

    All speed noise values are in m/s and were measured on the first 30
    allowed training shards (sorted ids 00000, 00002, 00004, ..., 00057,
    excluding 00500/00600/00700/00744/00767/00792/00800). For every moving
    track (max speed >= 1 m/s, at least 15 observed steps) we took the robust
    second-difference noise estimate
    ``median(|v[t+1] - 2 v[t] + v[t-1]|) / (sqrt(6) * 0.6745)`` and used the
    median over tracks. Third differences gave the same values to 0.01 m/s.
    Result: vehicle 0.19 (259,886 tracks), pedestrian 0.12 (59,389),
    cyclist 0.36 (5,444).

    ``stop_floor_mps`` comes from the same tracks while stopped (speed
    below 0.25 m/s for at least 0.5 s): observed speed is not zero but a
    jitter with mean 0.10-0.14 m/s and standard deviation about 0.06 m/s.
    The floor is roughly ``mean + 2.5 * sd`` (vehicle 0.25, pedestrian
    0.29, cyclist 0.30), so a horizontal segment below it is fitted as a
    true stop at speed 0.

    The per-segment penalty is ``segment_penalty_factor * sigma^2`` in
    (m/s)^2, i.e. the scale of the measurement noise, so one noisy sample
    never buys a new segment. For a track of ~91 steps, BIC for one more
    linear segment (a new slope and a new knot, 2 parameters) is
    ``2 * ln(91) * sigma^2 = 9.0 * sigma^2``; the factor is rounded to 10 to
    cover searching the discrete knot positions. ``steady_z`` is the same
    noise scale expressed as a z-score on the speed change across a segment.
    It is 4 rather than 3 because the breakpoint is chosen to maximise the
    contrast: a 1-step knot shift can tilt a long neighbouring steady piece
    enough to look like a 3-sigma slowing. ``merge_z`` joins adjacent
    same-direction segments whose slope difference is within 3 standard
    errors; two genuinely different decels (say -2 and -4 m/s^2) stay apart.
    """

    dt: float = kinematics.DT
    noise_vehicle_mps: float = 0.19
    noise_pedestrian_mps: float = 0.12
    noise_cyclist_mps: float = 0.36
    noise_other_mps: float = 0.19  # fallback: vehicle-like noise
    stop_floor_vehicle_mps: float = 0.25
    stop_floor_pedestrian_mps: float = 0.29
    stop_floor_cyclist_mps: float = 0.30
    stop_floor_other_mps: float = 0.25
    segment_penalty_factor: float = 10.0
    steady_z: float = 4.0
    merge_z: float = 3.0


CONFIG = SpeedPhaseConfig()


def _noise_and_stop_floor(agent_type: int, config: SpeedPhaseConfig) -> tuple[float, float]:
    if agent_type == int(AgentType.PEDESTRIAN):
        return config.noise_pedestrian_mps, config.stop_floor_pedestrian_mps
    if agent_type == int(AgentType.CYCLIST):
        return config.noise_cyclist_mps, config.stop_floor_cyclist_mps
    if agent_type == int(AgentType.VEHICLE):
        return config.noise_vehicle_mps, config.stop_floor_vehicle_mps
    return config.noise_other_mps, config.stop_floor_other_mps


_TRI_INDEX_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _tri_indices(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hit = _TRI_INDEX_CACHE.get(m)
    if hit is None:
        ii, jj = np.triu_indices(m, 1)
        hit = (ii, jj, (jj - ii + 1).astype(np.float64))
        _TRI_INDEX_CACHE[m] = hit
    return hit


def _prefixes(y: np.ndarray) -> tuple[np.ndarray, ...]:
    m = int(y.size)
    k = np.arange(m, dtype=np.float64)
    zero = np.zeros(1)
    return (
        np.concatenate((zero, np.cumsum(y))),
        np.concatenate((zero, np.cumsum(y * y))),
        np.concatenate((zero, np.cumsum(k))),
        np.concatenate((zero, np.cumsum(k * k))),
        np.concatenate((zero, np.cumsum(k * y))),
    )


def _segment_cost_matrix(
    y: np.ndarray, penalty: float, pref: tuple[np.ndarray, ...]
) -> np.ndarray:
    """SSE + penalty for every inclusive segment [i..j] with i < j."""
    m = int(y.size)
    pref_y, pref_yy, pref_k, pref_kk, pref_ky = pref
    ii, jj, n = _tri_indices(m)
    sy = pref_y[jj + 1] - pref_y[ii]
    syy = pref_yy[jj + 1] - pref_yy[ii]
    sk = pref_k[jj + 1] - pref_k[ii]
    sky = pref_ky[jj + 1] - pref_ky[ii]
    skk = pref_kk[jj + 1] - pref_kk[ii]
    centered_y = syy - sy * sy / n
    cov = sky - sk * sy / n
    var = skk - sk * sk / n
    sse = centered_y - cov * cov / var
    costs = np.full((m, m), np.inf)
    costs[ii, jj] = np.maximum(sse, 0.0) + penalty
    return costs


def _dp_endpoints(
    y: np.ndarray, penalty: float, pref: tuple[np.ndarray, ...] | None = None
) -> list[int]:
    """Breakpoints of the penalised continuous piecewise-linear fit.

    Returns indices b0=0 < b1 < ... < bK=m-1. Adjacent segments share their
    boundary sample, so the fitted polyline is continuous.
    """
    m = int(y.size)
    if m <= 1:
        return [0] if m == 1 else []
    if pref is None:
        pref = _prefixes(y)
    costs = _segment_cost_matrix(y, penalty, pref)
    best = np.full(m, np.inf)
    back = np.zeros(m, dtype=np.int64)
    best[1] = costs[0, 1]
    for j in range(2, m):
        cand = costs[1:j, j] + best[1:j]
        arg = int(cand.argmin())
        split_cost = float(cand[arg])
        base_cost = float(costs[0, j])
        if base_cost <= split_cost:
            best[j] = base_cost
        else:
            best[j] = split_cost
            back[j] = arg + 1
    endpoints = [m - 1]
    cur = m - 1
    while back[cur] > 0:
        cur = int(back[cur])
        endpoints.append(cur)
    endpoints.append(0)
    endpoints.reverse()
    return endpoints


def _line_stats(
    i: int, j: int, pref: tuple[np.ndarray, ...]
) -> tuple[float, float, float]:
    """OLS line over inclusive [i..j]; returns (value_at_i, value_at_j, sse)."""
    pref_y, pref_yy, pref_k, pref_kk, pref_ky = pref
    n = float(j - i + 1)
    sy = float(pref_y[j + 1] - pref_y[i])
    syy = float(pref_yy[j + 1] - pref_yy[i])
    sk = float(pref_k[j + 1] - pref_k[i])
    sky = float(pref_ky[j + 1] - pref_ky[i])
    skk = float(pref_kk[j + 1] - pref_kk[i])
    if j <= i:
        return sy, sy, 0.0
    cov = sky - sk * sy / n
    var = skk - sk * sk / n
    slope = cov / var if var > 0 else 0.0
    intercept = (sy - slope * sk) / n
    v_i = intercept + slope * i
    v_j = intercept + slope * j
    sse = syy - sy * sy / n - cov * slope
    return v_i, v_j, max(sse, 0.0)


def _merge_adjacent_stops(segments: list[list[object]]) -> list[list[object]]:
    merged: list[list[object]] = []
    for seg in segments:
        if seg[2] and merged and merged[-1][2]:
            merged[-1][1] = seg[1]
        else:
            merged.append([seg[0], seg[1], seg[2]])
    return merged


def _se_accel(n_samples: int, sigma: float, dt: float) -> float:
    """Standard error of the slope (m/s^2) of a line over ``n_samples``."""
    n = float(n_samples)
    denom = dt * np.sqrt(n * (n * n - 1.0)) if n > 1.0 else 0.0
    return float(np.sqrt(12.0) * sigma / denom) if denom > 0.0 else float("inf")


def _merge_similar_segments(
    y: np.ndarray,
    segments: list[list[object]],
    sigma: float,
    dt: float,
    steady_z: float,
    merge_z: float,
    pref: tuple[np.ndarray, ...],
) -> list[list[object]]:
    """Merge adjacent moving segments whose slopes cannot be told apart."""
    changed = True
    while changed and len(segments) > 1:
        changed = False
        out: list[list[object]] = [segments[0][:]]
        for seg in segments[1:]:
            prev = out[-1]
            if (not prev[2]) and (not seg[2]):
                a0, b0 = int(prev[0]), int(prev[1])
                a1, b1 = int(seg[0]), int(seg[1])
                v0a, v0b, _ = _line_stats(a0, b0, pref)
                v1a, v1b, _ = _line_stats(a1, b1, pref)
                n0 = b0 - a0 + 1
                n1 = b1 - a1 + 1
                acc0 = (v0b - v0a) / ((b0 - a0) * dt) if b0 > a0 else 0.0
                acc1 = (v1b - v1a) / ((b1 - a1) * dt) if b1 > a1 else 0.0
                se0 = sigma * np.sqrt(12.0 * (n0 - 1) / (n0 * (n0 + 1)))
                se1 = sigma * np.sqrt(12.0 * (n1 - 1) / (n1 * (n1 + 1)))
                z0 = abs(v0b - v0a) / se0 if se0 > 0 else 0.0
                z1 = abs(v1b - v1a) / se1 if se1 > 0 else 0.0
                steady0 = z0 < steady_z
                steady1 = z1 < steady_z
                same = False
                if steady0 and steady1:
                    same = True
                elif (not steady0) and (not steady1) and (acc0 * acc1 > 0.0):
                    diff_se = np.hypot(_se_accel(n0, sigma, dt), _se_accel(n1, sigma, dt))
                    if abs(acc0 - acc1) <= merge_z * diff_se:
                        same = True
                if same:
                    prev[1] = b1
                    changed = True
                    continue
            out.append(seg[:])
        segments = out
    return segments


def _prepare_segments(
    y: np.ndarray, endpoints: list[int], stop_floor: float, pref: tuple[np.ndarray, ...]
) -> list[list[object]]:
    segments: list[list[object]] = []
    for a, b in zip(endpoints[:-1], endpoints[1:], strict=False):
        v_a, v_b, _ = _line_stats(int(a), int(b), pref)
        is_stop = max(abs(v_a), abs(v_b)) <= stop_floor
        segments.append([int(a), int(b), is_stop])
    segments = _merge_adjacent_stops(segments)
    # A moving segment between two stops has both end knots fixed at zero.
    # If it is a low creep it is part of the stop; if it rises above the floor
    # it must be an acceleration and a deceleration, split at the peak.
    changed = True
    while changed:
        changed = False
        out: list[list[object]] = []
        for r, seg in enumerate(segments):
            a, b, is_stop = int(seg[0]), int(seg[1]), bool(seg[2])
            left_stop = r > 0 and bool(segments[r - 1][2])
            right_stop = r + 1 < len(segments) and bool(segments[r + 1][2])
            if not is_stop and left_stop and right_stop:
                if b - a < 2 or float(np.max(y[a : b + 1])) <= stop_floor:
                    seg = [a, b, True]
                    changed = True
                else:
                    peak = a + 1 + int(np.argmax(y[a + 1 : b]))
                    out.append([a, peak, False])
                    out.append([peak, b, False])
                    changed = True
                    continue
            out.append(seg)
        segments = _merge_adjacent_stops(out)
    return segments


def _continuous_fit(y: np.ndarray, segments: list[list[object]]) -> np.ndarray:
    """Least-squares knot speeds for a continuous spline; stops fixed at 0."""
    n_seg = len(segments)
    n_knots = n_seg + 1
    knots = [int(segments[0][0])] + [int(seg[1]) for seg in segments]
    fixed = [False] * n_knots
    for r, seg in enumerate(segments):
        if bool(seg[2]):
            fixed[r] = True
            fixed[r + 1] = True
    free_map = [-1] * n_knots
    n_free = 0
    for q in range(n_knots):
        if not fixed[q]:
            free_map[q] = n_free
            n_free += 1
    z = np.zeros(n_knots, dtype=np.float64)
    if n_free == 0:
        return z
    diag = [0.0] * n_free
    off = [0.0] * max(n_free - 1, 0)
    rhs = [0.0] * n_free
    y_list = y.tolist() if isinstance(y, np.ndarray) else list(y)
    seg_bounds = [(int(seg[0]), int(seg[1]), bool(seg[2])) for seg in segments]
    seg_idx = 0
    for t, yt in enumerate(y_list):
        while seg_idx + 1 < n_seg and t > seg_bounds[seg_idx][1]:
            seg_idx += 1
        a, b, is_stop = seg_bounds[seg_idx]
        if t == knots[seg_idx]:
            fi = free_map[seg_idx]
            if fi >= 0:
                diag[fi] += 1.0
                rhs[fi] += yt
            continue
        if t == knots[seg_idx + 1]:
            fi = free_map[seg_idx + 1]
            if fi >= 0:
                diag[fi] += 1.0
                rhs[fi] += yt
            continue
        if is_stop:
            continue
        frac = (t - a) / float(b - a)
        w0 = 1.0 - frac
        w1 = frac
        f0 = free_map[seg_idx]
        f1 = free_map[seg_idx + 1]
        if f0 >= 0:
            diag[f0] += w0 * w0
            rhs[f0] += w0 * yt
        if f1 >= 0:
            diag[f1] += w1 * w1
            rhs[f1] += w1 * yt
        if f0 >= 0 and f1 >= 0:
            lo = f0 if f0 < f1 else f1
            off[lo] += w0 * w1
    # Solve tridiagonal system (Thomas algorithm).
    n = n_free
    b_diag = diag[:]
    d = rhs[:]
    for i in range(1, n):
        denom = b_diag[i - 1]
        w = off[i - 1] / denom if denom != 0.0 else 0.0
        b_diag[i] -= w * off[i - 1]
        d[i] -= w * d[i - 1]
    sol = [0.0] * n
    if b_diag[n - 1] != 0.0:
        sol[n - 1] = d[n - 1] / b_diag[n - 1]
    for i in range(n - 2, -1, -1):
        sol[i] = (d[i] - off[i] * sol[i + 1]) / b_diag[i] if b_diag[i] != 0.0 else 0.0
    for q in range(n_knots):
        fq = free_map[q]
        if fq >= 0:
            z[q] = sol[fq]
    return z


def _segment_sse(
    a: int, b: int, v_a: float, v_b: float, pref: tuple[np.ndarray, ...]
) -> float:
    pref_y, pref_yy, _, _, pref_ky = pref
    n = b - a + 1
    d = float(b - a)
    if d <= 0.0:
        sy = float(pref_y[b + 1] - pref_y[a])
        return 0.0 if sy == 0.0 else (sy * sy)
    slope = (v_b - v_a) / d
    sy = float(pref_y[b + 1] - pref_y[a])
    syy = float(pref_yy[b + 1] - pref_yy[a])
    # local x = t - a ranges 0..d
    sky = float(pref_ky[b + 1] - pref_ky[a])
    sxy_local = sky - a * sy
    sx = d * (d + 1.0) * 0.5
    sxx = d * (d + 1.0) * (2.0 * d + 1.0) / 6.0
    sse = (
        syy
        - 2.0 * v_a * sy
        - 2.0 * slope * sxy_local
        + v_a * v_a * n
        + 2.0 * v_a * slope * sx
        + slope * slope * sxx
    )
    return max(sse, 0.0)


def _run_phases(
    y: np.ndarray,
    step_offset: int,
    sigma: float,
    stop_floor: float,
    penalty: float,
    steady_z: float,
    dt: float,
    merge_z: float = 3.0,
) -> list[SpeedPhase]:
    m = int(y.size)
    if m == 0:
        return []
    if m == 1:
        v = float(y[0])
        is_stop = v <= stop_floor
        kind = PhaseKind.STOPPED if is_stop else PhaseKind.STEADY
        val = 0.0 if is_stop else v
        return [
            SpeedPhase(
                kind=kind,
                t_start=step_offset,
                t_end=step_offset,
                v_start=val,
                v_end=val,
                accel=0.0,
                rms_error=abs(v - val),
                start_observed=False,
                end_observed=False,
            )
        ]
    pref = _prefixes(y)
    endpoints = _dp_endpoints(y, penalty, pref)
    segments = _prepare_segments(y, endpoints, stop_floor, pref)
    segments = _merge_similar_segments(
        y, segments, sigma, dt, steady_z, merge_z, pref
    )
    # Merging can make a moving piece sit between two stops; settle that again.
    segments = _prepare_segments(
        y, [int(segments[0][0])] + [int(seg[1]) for seg in segments], stop_floor, pref
    )
    segments = _merge_similar_segments(
        y, segments, sigma, dt, steady_z, merge_z, pref
    )
    if len(segments) == 1:
        a, b, is_stop = int(segments[0][0]), int(segments[0][1]), bool(segments[0][2])
        if is_stop:
            sse = float(pref[1][b + 1] - pref[1][a])
            return [
                SpeedPhase(
                    kind=PhaseKind.STOPPED,
                    t_start=step_offset + a,
                    t_end=step_offset + b,
                    v_start=0.0,
                    v_end=0.0,
                    accel=0.0,
                    rms_error=float(np.sqrt(sse / (b - a + 1))),
                    start_observed=False,
                    end_observed=False,
                )
            ]
        v_a, v_b, sse = _line_stats(a, b, pref)
        duration_steps = b - a
        accel = (v_b - v_a) / (duration_steps * dt) if duration_steps > 0 else 0.0
        n = duration_steps + 1
        se_change = sigma * np.sqrt(12.0 * (n - 1) / (n * (n + 1)))
        z_change = abs(v_b - v_a) / se_change if se_change > 0 else 0.0
        if z_change < steady_z:
            kind = PhaseKind.STEADY
        elif accel < 0.0:
            kind = PhaseKind.SLOWING
        else:
            kind = PhaseKind.SPEEDING_UP
        return [
            SpeedPhase(
                kind=kind,
                t_start=step_offset + a,
                t_end=step_offset + b,
                v_start=float(v_a),
                v_end=float(v_b),
                accel=float(accel),
                rms_error=float(np.sqrt(sse / (b - a + 1))),
                start_observed=False,
                end_observed=False,
            )
        ]
    z = _continuous_fit(y, segments)
    phases: list[SpeedPhase] = []
    n_seg = len(segments)
    for r, seg in enumerate(segments):
        a, b, is_stop = int(seg[0]), int(seg[1]), bool(seg[2])
        v_a = float(z[r])
        v_b = float(z[r + 1])
        duration_steps = b - a
        accel = (v_b - v_a) / (duration_steps * dt) if duration_steps > 0 else 0.0
        if is_stop:
            kind = PhaseKind.STOPPED
            v_a = 0.0
            v_b = 0.0
            accel = 0.0
            sse = float(pref[1][b + 1] - pref[1][a])
        else:
            # z-score of the speed change over this segment, using the
            # noise scale of the road-user type and the segment length.
            n = duration_steps + 1
            se_change = sigma * np.sqrt(12.0 * (n - 1) / (n * (n + 1)))
            z_change = abs(v_b - v_a) / se_change if se_change > 0 else 0.0
            if z_change < steady_z:
                kind = PhaseKind.STEADY
            elif accel < 0.0:
                kind = PhaseKind.SLOWING
            else:
                kind = PhaseKind.SPEEDING_UP
            sse = _segment_sse(a, b, v_a, v_b, pref)
        rms = float(np.sqrt(sse / (b - a + 1)))
        phases.append(
            SpeedPhase(
                kind=kind,
                t_start=step_offset + a,
                t_end=step_offset + b,
                v_start=v_a,
                v_end=v_b,
                accel=float(accel),
                rms_error=rms,
                start_observed=(r != 0),
                end_observed=(r != n_seg - 1),
            )
        )
    return phases


def speed_phases(
    ctx: ScenarioContext,
    agent: int,
    config: SpeedPhaseConfig = CONFIG,
) -> tuple[SpeedPhase, ...]:
    """The phases of ``agent`` in time order; gaps in observation split them.

    Works for vehicles, cyclists and pedestrians. Nothing is dropped because it
    is small: whether a drop in speed is large enough to matter depends on the
    question and is decided above.
    """
    idx = int(agent)
    interp = ctx.interp
    speed = kinematics.speed(interp.vel[idx], interp.valid[idx]).astype(np.float64)
    valid = np.isfinite(speed)
    if not np.any(valid):
        return ()
    agent_type = int(ctx.scenario.agents.types[idx])
    sigma, stop_floor = _noise_and_stop_floor(agent_type, config)
    penalty = config.segment_penalty_factor * sigma * sigma
    phases: list[SpeedPhase] = []
    n = speed.size
    t = 0
    while t < n:
        if not valid[t]:
            t += 1
            continue
        start = t
        while t < n and valid[t]:
            t += 1
        run = speed[start:t]
        phases.extend(
            _run_phases(
                run,
                start,
                sigma,
                stop_floor,
                penalty,
                config.steady_z,
                config.dt,
                config.merge_z,
            )
        )
    return tuple(phases)
