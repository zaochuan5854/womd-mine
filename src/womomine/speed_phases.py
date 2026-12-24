"""When a road user slowed, waited and set off, as a few straight speed segments.

Single acceleration samples in WOMD are too noisy to say that somebody braked,
and the recorded velocity is noisier than the positions, so speed is taken from
the positions (:func:`womomine.kinematics.along_track_speed`). Tracking jumps
are left out of the fit instead of becoming a change of speed. The speed curve
of the whole track is described by a small number of straight segments, and a
change of speed is read from the segments. Why the speed changed is for
``evidence`` to decide.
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
    rms_error: float  # m/s, how far the fitted (non-jump) samples lie from it
    ignored_samples: int  # tracking jumps inside the segment, left out of the fit
    start_observed: bool  # False: the phase was under way when first observed
    end_observed: bool  # False: observation ended during the phase


@dataclass(frozen=True)
class SpeedPhaseConfig:
    """Thresholds derived from positions and measured on development shards.

    Speed input
    -----------
    ``kinematics.along_track_speed`` projects the 1-step central displacement
    on the +-5-step (1 s) chord direction; a chord shorter than 0.15 m is
    treated as at rest. Speed noise is measured per track as the robust
    second-difference scale
    ``median(|y[t+1] - 2 y[t] + y[t-1]|) / (sqrt(5) * 0.6745)``. For the
    central difference of independent position noise the second difference
    has five times the variance of one speed sample, hence sqrt(5).

    Measurement noise bounds
    ------------------------
    On development shards 00100/00110/00120 the per-track noise percentiles
    (all tracks 10% / 97%) were: vehicle 0.01/0.35, pedestrian 0.00/0.23,
    cyclist 0.06/0.40 m/s. Because many very smooth tracks give exactly
    zero, the lower bounds use the 10th percentile of non-zero estimates
    (vehicle 0.033, pedestrian 0.034, cyclist 0.076) rounded up to
    0.03/0.03/0.07 m/s, still above the 1 cm position quantisation floor
    (about 0.02 m/s). Upper bounds are the 97% points rounded up:
    vehicle 0.36, pedestrian 0.23, cyclist 0.40 m/s.

    Stop floor
    ----------
    On the same shards, speed from positions while the recorded speed was
    below 0.2 m/s had 95th percentile 0 and 99th percentile about 0.18-0.19
    m/s (vehicle/pedestrian; too few cyclist stops, same order). A segment
    whose fitted endpoints are at most 0.18/0.19/0.20 m/s is therefore fitted
    as a horizontal stop at 0.

    Correlation, standard error and penalty
    ---------------------------------------
    Adjacent speed samples share positions, so their noise is correlated
    (the central difference has variance sigma^2 and covariance -0.5 sigma^2
    at lag 2, plus one-sided ends). The standard error of a segment's speed
    change is computed from the exact finite-difference covariance matrix
    ``D D^T`` for each segment length instead of ``sigma / sqrt(n)``; for a
    9 s segment this standard error is about 0.6 times the white-noise one,
    while for 0.6 s it is about 2 times larger. The segment penalty is
    calibrated under the same correlated noise (see
    ``segment_penalty_factor``): for ~91 samples BIC for one extra segment
    is ``2 ln(91) = 9.0`` noise units; the correlated residual energy is
    1.0-1.4 times the white value for the segment lengths used here, so the
    factor is 12 rather than 9.

    Tracking jumps and acceleration limits
    -------------------------------------
    A sample is left out of the fit when its local curvature
    ``|y[t] - (y[t-1]+y[t+1])/2|`` exceeds
    ``max(outlier_sigma * sigma, outlier_accel_frac * max_accel * dt)``, or
    its 1-step change exceeds 1.5 times the physical acceleration limit.
    Ignored samples pay a constant cost (truncated quadratic loss) inside the
    dynamic program, and segments whose slope exceeds the type's acceleration
    limit are not allowed. ``max_accel`` is 10 m/s^2 for vehicles (allows the
    8 m/s^2 emergency braking of the specification with margin; 99.9% of
    0.5 s slopes on development data were within 11 m/s^2 including noise),
    5 m/s^2 for pedestrians and 6 m/s^2 for cyclists (development 99.9%
    0.5 s slopes were 4-7 m/s^2 including jumps, and normal hard braking is
    below these). The outlier cutoff is 5 sigma or 0.75 of the acceleration
    limit times dt, whichever is larger; a 8 m/s^2 brake onset gives a local
    curvature of only 0.4 m/s, below the 0.75 m/s vehicle cutoff.

    Classification and continuous consistency
    ----------------------------------------
    ``steady_z`` is a 4.5-sigma speed change using the correlation-corrected
    standard error; the 4.5 rather than 4 threshold absorbs the selection
    bias of choosing the breakpoint. ``merge_z`` joins adjacent same-direction
    segments whose slope difference is within 3 combined standard errors.
    After the DP and continuous fit, ``refine_boundaries`` locally moves or
    removes breakpoints under the final continuous-spline loss (weights and
    outliers included), so the chosen breakpoints minimise the same objective
    as the reported fit rather than the independent-line DP surrogate.
    """

    dt: float = kinematics.DT
    noise_lower_vehicle_mps: float = 0.03
    noise_lower_pedestrian_mps: float = 0.03
    noise_lower_cyclist_mps: float = 0.07
    noise_lower_other_mps: float = 0.03
    noise_upper_vehicle_mps: float = 0.36
    noise_upper_pedestrian_mps: float = 0.23
    noise_upper_cyclist_mps: float = 0.40
    noise_upper_other_mps: float = 0.36
    stop_floor_vehicle_mps: float = 0.18
    stop_floor_pedestrian_mps: float = 0.19
    stop_floor_cyclist_mps: float = 0.20
    stop_floor_other_mps: float = 0.18
    max_accel_vehicle_mps2: float = 10.0
    max_accel_pedestrian_mps2: float = 5.0
    max_accel_cyclist_mps2: float = 6.0
    max_accel_other_mps2: float = 10.0
    segment_penalty_factor: float = 12.0
    steady_z: float = 4.5
    merge_z: float = 3.0
    outlier_sigma: float = 5.0
    outlier_accel_frac: float = 0.75
    min_chord_m: float = 0.15
    refine_boundaries: bool = True


CONFIG = SpeedPhaseConfig()


@dataclass(frozen=True)
class _TypeParams:
    noise_lower: float
    noise_upper: float
    stop_floor: float
    max_accel: float


def _type_params(agent_type: int, config: SpeedPhaseConfig) -> _TypeParams:
    if agent_type == int(AgentType.PEDESTRIAN):
        return _TypeParams(
            config.noise_lower_pedestrian_mps,
            config.noise_upper_pedestrian_mps,
            config.stop_floor_pedestrian_mps,
            config.max_accel_pedestrian_mps2,
        )
    if agent_type == int(AgentType.CYCLIST):
        return _TypeParams(
            config.noise_lower_cyclist_mps,
            config.noise_upper_cyclist_mps,
            config.stop_floor_cyclist_mps,
            config.max_accel_cyclist_mps2,
        )
    if agent_type == int(AgentType.VEHICLE):
        return _TypeParams(
            config.noise_lower_vehicle_mps,
            config.noise_upper_vehicle_mps,
            config.stop_floor_vehicle_mps,
            config.max_accel_vehicle_mps2,
        )
    return _TypeParams(
        config.noise_lower_other_mps,
        config.noise_upper_other_mps,
        config.stop_floor_other_mps,
        config.max_accel_other_mps2,
    )


_TRI_INDEX_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_DV_SE_CACHE: dict[tuple[int, float], float] = {}


def _tri_indices(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hit = _TRI_INDEX_CACHE.get(m)
    if hit is None:
        ii, jj = np.triu_indices(m, 1)
        hit = (ii, jj, (jj - ii + 1).astype(np.float64))
        _TRI_INDEX_CACHE[m] = hit
    return hit


def _dv_se_factor(n: int, dt: float = kinematics.DT) -> float:
    """F such that se(speed change over n samples) = sigma * sqrt(F).

    Exact finite-sample variance of the OLS endpoint difference for speed
    built from 1-step central differences (1-sided at the ends).
    """
    key = (n, round(float(dt), 6))
    hit = _DV_SE_CACHE.get(key)
    if hit is not None:
        return hit
    if n <= 1:
        return 0.0
    if n == 2:
        # Both samples come from the same single displacement; a slope is
        # not observable. Use a deliberately large standard error.
        return 4.0
    t = np.arange(n, dtype=np.float64)
    w = t - float(np.mean(t))
    sxx = float(np.sum(w * w))
    coeff = np.zeros(n, dtype=np.float64)
    for k in range(n):
        a = max(0, k - 1)
        b = min(n - 1, k + 1)
        span = (b - a) * dt
        coeff[b] += w[k] / span
        coeff[a] -= w[k] / span
    # Position noise variance is 1; interior speed variance is 1/(2 dt^2).
    f = ((n - 1.0) / sxx) ** 2 * (2.0 * dt * dt) * float(np.dot(coeff, coeff))
    _DV_SE_CACHE[key] = f
    return f


def _prefixes(
    y: np.ndarray, weights: np.ndarray, ignored: np.ndarray | None = None
) -> tuple[np.ndarray, ...]:
    m = int(y.size)
    k = np.arange(m, dtype=np.float64)
    w = weights.astype(np.float64)
    zero = np.zeros(1)
    wy = w * y
    ign = (1.0 - w) if ignored is None else ignored.astype(np.float64)
    return (
        np.concatenate((zero, np.cumsum(w))),
        np.concatenate((zero, np.cumsum(wy))),
        np.concatenate((zero, np.cumsum(w * y * y))),
        np.concatenate((zero, np.cumsum(w * k))),
        np.concatenate((zero, np.cumsum(w * k * k))),
        np.concatenate((zero, np.cumsum(w * k * y))),
        np.concatenate((zero, np.cumsum(ign))),
    )


def _segment_cost_matrix(
    m: int,
    pref: tuple[np.ndarray, ...],
    penalty: float,
    outlier_cost: float,
    max_slope: float,
    dt: float,
) -> np.ndarray:
    """Penalised robust segment cost for every inclusive [i..j], i < j.

    Active samples contribute squared error; ignored samples (tracking jumps)
    contribute the constant ``outlier_cost``. Segments whose slope exceeds
    ``max_slope`` per step (physical acceleration limit) are forbidden.
    """
    p_w, p_wy, p_wyy, p_wk, p_wkk, p_wky, p_ign = pref
    ii, jj, _ = _tri_indices(m)
    sw = p_w[jj + 1] - p_w[ii]
    swy = p_wy[jj + 1] - p_wy[ii]
    swyy = p_wyy[jj + 1] - p_wyy[ii]
    swk = p_wk[jj + 1] - p_wk[ii]
    swkk = p_wkk[jj + 1] - p_wkk[ii]
    swky = p_wky[jj + 1] - p_wky[ii]
    sign = p_ign[jj + 1] - p_ign[ii]
    safe_w = np.where(sw > 0.0, sw, 1.0)
    centered_y = swyy - swy * swy / safe_w
    cov = swky - swk * swy / safe_w
    var = swkk - swk * swk / safe_w
    has_slope = (sw >= 2.0) & (var > 0.0)
    safe_var = np.where(has_slope, var, 1.0)
    slope = np.where(has_slope, cov / safe_var, 0.0)  # per step
    sse = np.where(sw >= 2.0, centered_y - cov * slope, 0.0)
    bad_slope = has_slope & (np.abs(slope) > max_slope + 1e-9)
    costs = np.full((m, m), np.inf)
    vals = np.maximum(sse, 0.0) + outlier_cost * sign + penalty
    vals = np.where(bad_slope, np.inf, vals)
    costs[ii, jj] = vals
    return costs


def _dp_endpoints(
    m: int,
    _y: np.ndarray,
    penalty: float,
    pref: tuple[np.ndarray, ...],
    outlier_cost: float,
    max_slope: float,
    dt: float,
) -> list[int]:
    """Breakpoints b0=0 < b1 < ... < bK=m-1 of the penalised fit."""
    if m <= 1:
        return [0] if m == 1 else []
    costs = _segment_cost_matrix(m, pref, penalty, outlier_cost, max_slope, dt)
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
    if not np.isfinite(best[m - 1]):
        return [0, m - 1]
    endpoints = [m - 1]
    cur = m - 1
    while back[cur] > 0:
        cur = int(back[cur])
        endpoints.append(cur)
    endpoints.append(0)
    endpoints.reverse()
    return endpoints


def _wline_stats(
    i: int, j: int, pref: tuple[np.ndarray, ...]
) -> tuple[float, float, float, float]:
    """Weighted OLS over active samples in inclusive [i..j].

    Returns (value_at_i, value_at_j, sse, active_count).
    """
    p_w, p_wy, p_wyy, p_wk, p_wkk, p_wky, _ = pref
    n = float(p_w[j + 1] - p_w[i])
    if n <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    sy = float(p_wy[j + 1] - p_wy[i])
    syy = float(p_wyy[j + 1] - p_wyy[i])
    if j <= i or n < 2.0:
        v = sy / n
        return v, v, 0.0, n
    sk = float(p_wk[j + 1] - p_wk[i])
    sky = float(p_wky[j + 1] - p_wky[i])
    skk = float(p_wkk[j + 1] - p_wkk[i])
    cov = sky - sk * sy / n
    var = skk - sk * sk / n
    slope = cov / var if var > 0.0 else 0.0
    intercept = (sy - slope * sk) / n
    v_i = intercept + slope * i
    v_j = intercept + slope * j
    sse = syy - sy * sy / n - cov * slope
    return v_i, v_j, max(sse, 0.0), n


def _wsegment_sse(
    a: int, b: int, v_a: float, v_b: float, pref: tuple[np.ndarray, ...]
) -> float:
    """SSE of active samples [a..b] against line from v_a at a to v_b at b."""
    p_w, p_wy, p_wyy, p_wk, p_wkk, p_wky, _ = pref
    n = float(p_w[b + 1] - p_w[a])
    if n <= 0.0:
        return 0.0
    sy = float(p_wy[b + 1] - p_wy[a])
    syy = float(p_wyy[b + 1] - p_wyy[a])
    d = float(b - a)
    if d <= 0.0:
        return max(syy - sy * sy / n, 0.0)
    slope = (v_b - v_a) / d
    sk = float(p_wk[b + 1] - p_wk[a])
    skk = float(p_wkk[b + 1] - p_wkk[a])
    sky = float(p_wky[b + 1] - p_wky[a])
    sxy = sky - a * sy
    sx = sk - a * n
    sxx = skk - 2.0 * a * sk + a * a * n
    sse = (
        syy
        - 2.0 * v_a * sy
        - 2.0 * slope * sxy
        + v_a * v_a * n
        + 2.0 * v_a * slope * sx
        + slope * slope * sxx
    )
    return max(sse, 0.0)


def _merge_adjacent_stops(segments: list[list[object]]) -> list[list[object]]:
    merged: list[list[object]] = []
    for seg in segments:
        if seg[2] and merged and merged[-1][2]:
            merged[-1][1] = seg[1]
        else:
            merged.append([seg[0], seg[1], seg[2]])
    return merged


def _se_accel(n_span: int, n_active: float, sigma: float, dt: float) -> float:
    """Standard error of segment acceleration under correlated speed noise."""
    if n_span <= 2 or n_active <= 1.0:
        return float("inf")
    f = _dv_se_factor(n_span, dt)
    scale = np.sqrt(n_span / max(n_active, 1.0))
    return float(sigma * np.sqrt(f) * scale / ((n_span - 1) * dt))


def _merge_similar_segments(
    segments: list[list[object]],
    pref: tuple[np.ndarray, ...],
    sigma: float,
    dt: float,
    steady_z: float,
    merge_z: float,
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
                v0a, v0b, _, na0 = _wline_stats(a0, b0, pref)
                v1a, v1b, _, na1 = _wline_stats(a1, b1, pref)
                n0 = b0 - a0 + 1
                n1 = b1 - a1 + 1
                acc0 = (v0b - v0a) / ((b0 - a0) * dt) if b0 > a0 else 0.0
                acc1 = (v1b - v1a) / ((b1 - a1) * dt) if b1 > a1 else 0.0
                se0 = _se_accel(n0, na0, sigma, dt) * (n0 - 1) * dt if n0 > 1 else float("inf")
                se1 = _se_accel(n1, na1, sigma, dt) * (n1 - 1) * dt if n1 > 1 else float("inf")
                z0 = abs(v0b - v0a) / se0 if np.isfinite(se0) and se0 > 0 else 0.0
                z1 = abs(v1b - v1a) / se1 if np.isfinite(se1) and se1 > 0 else 0.0
                steady0 = z0 < steady_z
                steady1 = z1 < steady_z
                same = False
                if steady0 and steady1:
                    same = True
                elif (not steady0) and (not steady1) and (acc0 * acc1 > 0.0):
                    diff_se = np.hypot(
                        _se_accel(n0, na0, sigma, dt),
                        _se_accel(n1, na1, sigma, dt),
                    )
                    if np.isfinite(diff_se) and abs(acc0 - acc1) <= merge_z * diff_se:
                        same = True
                if same:
                    prev[1] = b1
                    changed = True
                    continue
            out.append(seg[:])
        segments = out
    return segments


def _prepare_segments(
    y: np.ndarray,
    active_mask: np.ndarray,
    endpoints: list[int],
    stop_floor: float,
    pref: tuple[np.ndarray, ...],
) -> list[list[object]]:
    segments: list[list[object]] = []
    for a, b in zip(endpoints[:-1], endpoints[1:], strict=False):
        v_a, v_b, _, _ = _wline_stats(int(a), int(b), pref)
        is_stop = max(abs(v_a), abs(v_b)) <= stop_floor
        segments.append([int(a), int(b), is_stop])
    segments = _merge_adjacent_stops(segments)
    # A moving segment between two stops has both end knots fixed at zero.
    changed = True
    while changed:
        changed = False
        out: list[list[object]] = []
        for r, seg in enumerate(segments):
            a, b, is_stop = int(seg[0]), int(seg[1]), bool(seg[2])
            left_stop = r > 0 and bool(segments[r - 1][2])
            right_stop = r + 1 < len(segments) and bool(segments[r + 1][2])
            if not is_stop and left_stop and right_stop:
                active = active_mask[a : b + 1]
                max_v = float(np.max(y[a : b + 1][active])) if np.any(active) else 0.0
                if b - a < 2 or max_v <= stop_floor:
                    seg = [a, b, True]
                    changed = True
                else:
                    yy = np.where(active, y[a : b + 1], -np.inf)
                    peak = a + 1 + int(np.argmax(yy[1:-1])) if b - a >= 2 else a
                    out.append([a, peak, False])
                    out.append([peak, b, False])
                    changed = True
                    continue
            out.append(seg)
        segments = _merge_adjacent_stops(out)
    return segments


def _solve_continuous_spline(
    y: np.ndarray,
    segments: list[list[object]],
    active_mask: np.ndarray,
    pref: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    """Fast continuous-spline LS solve from active-sample prefix sums.

    Returns knot values (zero at stops) and the active-sample SSE.
    """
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
    syy_total = float(pref[2][y.size])
    if n_free == 0:
        return z, syy_total
    diag = [0.0] * n_free
    off = [0.0] * max(n_free - 1, 0)
    rhs = [0.0] * n_free

    def _range_sum(pref_arr: np.ndarray, lo: int, hi: int) -> float:
        # sum over indices lo..hi inclusive
        if hi < lo:
            return 0.0
        return float(pref_arr[hi + 1] - pref_arr[lo])

    p_w, p_wy, p_wyy, p_wk, p_wkk, p_wky, _ = pref
    for r, seg in enumerate(segments):
        a, b, is_stop = int(seg[0]), int(seg[1]), bool(seg[2])
        if is_stop or b <= a:
            continue
        f0 = free_map[r]
        f1 = free_map[r + 1]
        if f0 < 0 and f1 < 0:
            continue
        if b - a >= 2:
            lo = a + 1
            hi = b - 1
            n = _range_sum(p_w, lo, hi)
            if n > 0.0:
                s1 = _range_sum(p_wk, lo, hi)
                s2 = _range_sum(p_wkk, lo, hi)
                sy = _range_sum(p_wy, lo, hi)
                sty = _range_sum(p_wky, lo, hi)
                d = float(b - a)
                inv = 1.0 / d
                inv2 = inv * inv
                c00 = (b * b * n - 2.0 * b * s1 + s2) * inv2
                c11 = (s2 - 2.0 * a * s1 + a * a * n) * inv2
                c01 = ((a + b) * s1 - s2 - a * b * n) * inv2
                r0 = (b * sy - sty) * inv
                r1 = (sty - a * sy) * inv
                if f0 >= 0:
                    diag[f0] += c00
                    rhs[f0] += r0
                if f1 >= 0:
                    diag[f1] += c11
                    rhs[f1] += r1
                if f0 >= 0 and f1 >= 0:
                    lo_f = f0 if f0 < f1 else f1
                    off[lo_f] += c01
    for q in range(n_knots):
        k = knots[q]
        fq = free_map[q]
        if fq >= 0 and bool(active_mask[k]):
            diag[fq] += 1.0
            rhs[fq] += float(y[k])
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
    dot = 0.0
    for q in range(n_knots):
        fq = free_map[q]
        if fq >= 0:
            val = sol[fq]
            z[q] = val
            dot += val * rhs[fq]
    sse = max(syy_total - dot, 0.0)
    return z, sse


def _continuous_fit(
    y: np.ndarray,
    segments: list[list[object]],
    active_mask: np.ndarray,
    pref: tuple[np.ndarray, ...] | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Weighted least-squares knot speeds for a continuous spline.

    Non-ignored samples enter the fit; stops are fixed at speed 0. Returns
    (knot speeds, predicted values at every sample).
    """
    if pref is None:
        pref = _prefixes(y, active_mask.astype(np.float64))
    z, _ = _solve_continuous_spline(y, segments, active_mask, pref)
    pred = np.zeros(y.size, dtype=np.float64)
    seg_idx = 0
    for t in range(int(y.size)):
        while seg_idx + 1 < len(segments) and t > int(segments[seg_idx][1]):
            seg_idx += 1
        a, b = int(segments[seg_idx][0]), int(segments[seg_idx][1])
        if b <= a:
            pred[t] = z[seg_idx]
        else:
            frac = (t - a) / float(b - a)
            pred[t] = z[seg_idx] * (1.0 - frac) + z[seg_idx + 1] * frac
    return z, pred.tolist()


def _initial_ignored(
    y: np.ndarray,
    sigma: float,
    max_accel: float,
    config: SpeedPhaseConfig,
    reliable: np.ndarray | None = None,
) -> np.ndarray:
    m = int(y.size)
    ignored = np.zeros(m, dtype=bool)
    if m >= 3:
        local = y[1:-1] - 0.5 * (y[:-2] + y[2:])
        cutoff = max(
            config.outlier_sigma * sigma,
            config.outlier_accel_frac * max_accel * config.dt,
        )
        ignored[1:-1] = np.abs(local) > cutoff
    if m >= 2:
        diff = np.abs(np.diff(y))
        bad = diff > 1.5 * max_accel * config.dt
        ignored[:-1] |= bad
        ignored[1:] |= bad
    if reliable is not None:
        ignored &= reliable
    return ignored


def _fit_run(
    y: np.ndarray,
    ignored: np.ndarray,
    reliable: np.ndarray,
    sigma: float,
    stop_floor: float,
    penalty: float,
    max_accel: float,
    outlier_cost: float,
    steady_z: float,
    merge_z: float,
    dt: float,
    refine: bool = False,
    outlier_sigma: float = 5.0,
    outlier_accel_frac: float = 0.75,
) -> tuple[list[list[object]], np.ndarray, np.ndarray]:
    m = int(y.size)
    max_slope = max_accel * dt
    current_ignored = ignored.copy()
    segments: list[list[object]] = []
    z = np.zeros(1)
    pred = np.zeros(m)
    for _ in range(4):
        active_mask = reliable & (~current_ignored)
        weights = active_mask.astype(np.float64)
        pref = _prefixes(y, weights, current_ignored)
        endpoints = _dp_endpoints(
            m, y, penalty, pref, outlier_cost, max_slope, dt
        )
        segments = _prepare_segments(
            y, active_mask, endpoints, stop_floor, pref
        )
        segments = _merge_similar_segments(
            segments, pref, sigma, dt, steady_z, merge_z
        )
        segments = _prepare_segments(
            y,
            active_mask,
            [int(segments[0][0])] + [int(seg[1]) for seg in segments],
            stop_floor,
            pref,
        )
        segments = _merge_similar_segments(
            segments, pref, sigma, dt, steady_z, merge_z
        )
        if refine and len(segments) > 1:
            segments = _refine_segments(
                y,
                segments,
                active_mask,
                pref,
                penalty,
                outlier_cost,
                max_accel,
                dt,
                int(np.sum(current_ignored)),
            )
        z, pred = _continuous_fit(y, segments, active_mask, pref)
        cutoff = max(
            sigma * outlier_sigma,
            outlier_accel_frac * max_accel * dt,
        )
        residual = np.abs(y - pred)
        new_bad = active_mask & (residual > cutoff)
        if not np.any(new_bad):
            break
        bad_idx = np.flatnonzero(new_bad)
        runs = np.split(bad_idx, np.where(np.diff(bad_idx) > 1)[0] + 1)
        changed = False
        for run in runs:
            if len(run) <= 4:
                current_ignored[run] = True
                changed = True
        if not changed:
            break
    return segments, z, current_ignored


def _fit_objective(
    y: np.ndarray,
    segments: list[list[object]],
    active_mask: np.ndarray,
    pref: tuple[np.ndarray, ...],
    penalty: float,
    outlier_cost: float,
    max_accel: float,
    dt: float,
    ignored_count: int = 0,
) -> float:
    """Continuous-spline objective used to compare boundary placements."""
    z, sse = _solve_continuous_spline(y, segments, active_mask, pref)
    violation = 0.0
    for r, seg in enumerate(segments):
        a, b, is_stop = int(seg[0]), int(seg[1]), bool(seg[2])
        if not is_stop and b > a:
            accel = (float(z[r + 1]) - float(z[r])) / ((b - a) * dt)
            excess = abs(accel) - max_accel
            if excess > 0.0:
                violation += excess * excess
    return (
        sse
        + outlier_cost * int(ignored_count)
        + penalty * len(segments)
        + 1.0e4 * violation
    )


def _refine_segments(
    y: np.ndarray,
    segments: list[list[object]],
    active_mask: np.ndarray,
    pref: tuple[np.ndarray, ...],
    penalty: float,
    outlier_cost: float,
    max_accel: float,
    dt: float,
    ignored_count: int = 0,
    max_sweeps: int = 2,
) -> list[list[object]]:
    """Local search over breakpoints under the final continuous-spline loss."""
    current = [[int(s[0]), int(s[1]), bool(s[2])] for s in segments]
    best_obj = _fit_objective(
        y, current, active_mask, pref, penalty, outlier_cost, max_accel, dt, ignored_count
    )
    for _ in range(max_sweeps):
        improved = False
        for r in range(len(current) - 1):
            left = current[r]
            right = current[r + 1]
            if bool(left[2]) or bool(right[2]):
                continue
            old_b = int(left[1])
            for new_b in (old_b - 1, old_b + 1):
                if new_b <= int(left[0]) or new_b >= int(right[1]):
                    continue
                cand = [seg[:] for seg in current]
                cand[r][1] = new_b
                cand[r + 1][0] = new_b
                obj = _fit_objective(
                    y, cand, active_mask, pref, penalty, outlier_cost, max_accel, dt, ignored_count
                )
                if obj + 1e-9 < best_obj:
                    best_obj = obj
                    current = cand
                    improved = True
        r = 0
        while r < len(current) - 1:
            if bool(current[r][2]) != bool(current[r + 1][2]):
                r += 1
                continue
            cand = [seg[:] for seg in current]
            merged = [int(current[r][0]), int(current[r + 1][1]), bool(current[r][2])]
            cand[r : r + 2] = [merged]
            obj = _fit_objective(
                y, cand, active_mask, pref, penalty, outlier_cost, max_accel, dt, ignored_count
            )
            if obj + 1e-9 < best_obj:
                best_obj = obj
                current = cand
                improved = True
            else:
                r += 1
        if not improved:
            break
    return current


def _track_noise(
    runs: list[np.ndarray], params: _TypeParams
) -> float:
    estimates: list[float] = []
    for y in runs:
        if y.size >= 5:
            d2 = y[2:] - 2.0 * y[1:-1] + y[:-2]
            estimates.append(
                float(np.median(np.abs(d2)) / (np.sqrt(5.0) * 0.67448975))
            )
    if not estimates:
        return params.noise_lower
    value = float(np.median(estimates))
    return float(np.clip(value, params.noise_lower, params.noise_upper))


def _ignored_counts(
    ignored: np.ndarray, segments: list[list[object]]
) -> list[int]:
    counts = [0] * len(segments)
    idx = np.flatnonzero(ignored)
    for t in idx:
        for r, seg in enumerate(segments):
            if int(seg[0]) <= t <= int(seg[1]):
                counts[r] += 1
                break
    return counts


def _run_phases(
    y: np.ndarray,
    reliable: np.ndarray,
    step_offset: int,
    sigma: float,
    params: _TypeParams,
    penalty: float,
    steady_z: float,
    dt: float,
    merge_z: float,
    outlier_cost: float,
    config: SpeedPhaseConfig | None = None,
) -> list[SpeedPhase]:
    m = int(y.size)
    if m == 0:
        return []
    if m == 1:
        v = float(y[0])
        is_stop = v <= params.stop_floor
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
                ignored_samples=0,
                start_observed=False,
                end_observed=False,
            )
        ]
    if config is None:
        config = CONFIG
    ignored = _initial_ignored(y, sigma, params.max_accel, config, reliable)
    segments, z, ignored = _fit_run(
        y,
        ignored,
        reliable,
        sigma,
        params.stop_floor,
        penalty,
        params.max_accel,
        outlier_cost,
        steady_z,
        merge_z,
        dt,
        refine=config.refine_boundaries,
        outlier_sigma=config.outlier_sigma,
        outlier_accel_frac=config.outlier_accel_frac,
    )
    active_mask = reliable & (~ignored)
    weights = active_mask.astype(np.float64)
    pref = _prefixes(y, weights, ignored)
    counts = _ignored_counts(ignored, segments)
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
            sse = float(pref[2][b + 1] - pref[2][a])
        else:
            n_span = duration_steps + 1
            n_active = float(pref[0][b + 1] - pref[0][a])
            se_change = (
                sigma
                * np.sqrt(_dv_se_factor(n_span, dt))
                * np.sqrt(n_span / max(n_active, 1.0))
            )
            z_change = abs(v_b - v_a) / se_change if se_change > 0 else 0.0
            if z_change < steady_z:
                kind = PhaseKind.STEADY
            elif accel < 0.0:
                kind = PhaseKind.SLOWING
            else:
                kind = PhaseKind.SPEEDING_UP
            sse = _wsegment_sse(a, b, v_a, v_b, pref)
        n_active = float(pref[0][b + 1] - pref[0][a])
        rms = float(np.sqrt(sse / n_active)) if n_active > 0 else 0.0
        phases.append(
            SpeedPhase(
                kind=kind,
                t_start=step_offset + a,
                t_end=step_offset + b,
                v_start=v_a,
                v_end=v_b,
                accel=float(accel),
                rms_error=rms,
                ignored_samples=int(counts[r]),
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
    xy = interp.xy[idx]
    valid = interp.valid[idx] & np.all(np.isfinite(xy), axis=1)
    if not np.any(valid):
        return ()
    speed = kinematics.along_track_speed(
        xy, valid, dt=config.dt, min_chord_m=config.min_chord_m
    ).astype(np.float64)
    speed = np.where(valid, speed, np.nan)
    interpolated = np.asarray(interp.interpolated[idx], dtype=bool)
    unreliable = interpolated.copy()
    if unreliable.size >= 2:
        unreliable[1:] |= interpolated[:-1]
        unreliable[:-1] |= interpolated[1:]
    reliable = valid & (~unreliable)
    agent_type = int(ctx.scenario.agents.types[idx])
    params = _type_params(agent_type, config)
    # Split at observation gaps.
    runs_idx: list[tuple[int, int]] = []
    t = 0
    n = int(speed.size)
    while t < n:
        if not valid[t]:
            t += 1
            continue
        start = t
        while t < n and valid[t]:
            t += 1
        runs_idx.append((start, t))
    sigma = _track_noise(
        [speed[a:b][reliable[a:b]] for a, b in runs_idx if np.any(reliable[a:b])],
        params,
    )
    penalty = config.segment_penalty_factor * sigma * sigma
    outlier_cost = max(
        config.outlier_sigma * sigma,
        config.outlier_accel_frac * params.max_accel * config.dt,
    ) ** 2
    phases: list[SpeedPhase] = []
    for a, b in runs_idx:
        phases.extend(
            _run_phases(
                speed[a:b],
                reliable[a:b],
                a,
                sigma,
                params,
                penalty,
                config.steady_z,
                config.dt,
                config.merge_z,
                outlier_cost,
                config,
            )
        )
    return tuple(phases)
