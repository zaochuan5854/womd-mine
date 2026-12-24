"""Trajectory interpolation, speed, longitudinal acceleration, oriented boxes.

Conventions (docs/architecture.md): 10 Hz steps (dt = 0.1 s), right-handed
coordinates with heading in radians counter-clockwise from +X (forward direction
(cos h, sin h); left direction (-sin h, cos h)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from womomine import kernels
from womomine.types import Agents, Scenario

DT = 0.1
N_STEPS = 91
MAX_GAP_SECONDS = 0.5


@dataclass
class InterpolationResult:
    """Result of :func:`interpolate`.

    ``valid`` is True for observed or successfully interpolated samples,
    ``observed`` for original valid samples, and ``interpolated`` only for
    samples filled by interpolation. Missing entries remain NaN.
    """

    valid: np.ndarray  # (N,91) bool (observed | interpolated)
    observed: np.ndarray  # (N,91) bool (original valid mask)
    interpolated: np.ndarray  # (N,91) bool
    xy: np.ndarray  # (N,91,2) float32, NaN where invalid
    heading: np.ndarray  # (N,91) float32, NaN where invalid
    vel: np.ndarray  # (N,91,2) float32, NaN where invalid


def _as_agents(scenario_or_agents: Scenario | Agents) -> Agents:
    if isinstance(scenario_or_agents, Scenario):
        return scenario_or_agents.agents
    if isinstance(scenario_or_agents, Agents):
        return scenario_or_agents
    if hasattr(scenario_or_agents, "agents"):
        return scenario_or_agents.agents
    return scenario_or_agents  # type: ignore[return-value]


def interpolate_agents(
    agents: Agents,
    max_gap_s: float = MAX_GAP_SECONDS,
    dt: float = DT,
) -> InterpolationResult:
    """Linearly interpolate short internal gaps (no extrapolation at the ends).

    A run of consecutive missing steps is filled only when the number of missing
    steps is ``<= round(max_gap_s / dt)`` (default 5 missing steps = 0.5 s).
    Gaps before the first valid observation or after the last are never filled.
    Heading is interpolated as an angle along the shortest arc; xy and velocity
    are interpolated linearly.
    """
    observed = np.asarray(agents.valid, dtype=bool)
    n, t_len = observed.shape
    xy = np.asarray(agents.xy, dtype=np.float32).copy()
    heading = np.asarray(agents.heading, dtype=np.float32).copy()
    vel = np.asarray(agents.vel, dtype=np.float32).copy()
    valid = observed.copy()
    interpolated_mask = np.zeros_like(observed)
    # Invalid entries always become NaN in the output arrays.
    xy[~observed] = np.nan
    heading[~observed] = np.nan
    vel[~observed] = np.nan

    max_gap_steps = int(np.floor(max_gap_s / dt + 1e-9))
    if max_gap_steps < 1:
        return InterpolationResult(
            valid=valid,
            observed=observed.copy(),
            interpolated=interpolated_mask,
            xy=xy,
            heading=heading,
            vel=vel,
        )

    xy = np.ascontiguousarray(xy, dtype=np.float32)
    heading = np.ascontiguousarray(heading, dtype=np.float32)
    vel = np.ascontiguousarray(vel, dtype=np.float32)
    valid = np.ascontiguousarray(valid, dtype=np.bool_)
    interpolated_mask = np.ascontiguousarray(interpolated_mask, dtype=np.bool_)
    kernels.interpolate_gaps(
        np.ascontiguousarray(observed, dtype=np.bool_),
        xy,
        heading,
        vel,
        valid,
        interpolated_mask,
        max_gap_steps,
    )

    return InterpolationResult(
        valid=valid,
        observed=observed.copy(),
        interpolated=interpolated_mask,
        xy=xy,
        heading=heading,
        vel=vel,
    )


def interpolate(
    scenario_or_agents: Scenario | Agents,
    max_gap_s: float = MAX_GAP_SECONDS,
    dt: float = DT,
) -> InterpolationResult:
    """Interpolate short gaps in ``scenario.agents`` or an ``Agents`` object."""
    return interpolate_agents(_as_agents(scenario_or_agents), max_gap_s=max_gap_s, dt=dt)


def _extract_vel_valid(
    obj: Any, valid: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    if hasattr(obj, "vel"):
        vel = np.asarray(obj.vel, dtype=np.float32)
        if valid is None and hasattr(obj, "valid"):
            valid = np.asarray(obj.valid, dtype=bool)
        return vel, valid
    return np.asarray(obj, dtype=np.float32), valid


def speed(vel: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Speed magnitude ``|vel|`` in m/s, NaN where invalid.

    ``vel`` has shape (...,2). If ``valid`` is omitted, non-finite velocity
    components are treated as invalid.
    """
    arr = np.asarray(vel, dtype=np.float32)
    sp = np.linalg.norm(arr, axis=-1).astype(np.float32)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        return np.where(v, sp, np.float32(np.nan)).astype(np.float32)
    finite = np.all(np.isfinite(arr), axis=-1)
    return np.where(finite, sp, np.float32(np.nan)).astype(np.float32)


def along_track_speed(
    xy: np.ndarray,
    valid: np.ndarray | None = None,
    dt: float = DT,
    chord_half_steps: int = 5,
    min_chord_m: float = 0.15,
) -> np.ndarray:
    """Speed along the direction of travel from positions, in m/s.

    For each observed sample the displacement over the neighbouring steps
    (central difference, one-sided at the ends, span at least one step) is
    projected on the local direction of travel, taken as the chord over
    ``+-chord_half_steps`` samples. When that chord is shorter than
    ``min_chord_m`` the direction is not defined and the speed is reported as
    zero, so position jitter at a stop does not become speed.

    Missing samples stay NaN. Short internal gaps are normally already filled
    by :func:`interpolate`; this function works on one contiguous valid run.
    ``xy`` has shape ``(...,T,2)``; returns float32 with shape ``(...,T)``.
    """
    arr = np.asarray(xy, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != 2:
        raise ValueError(f"xy must have shape (...,T,2), got {arr.shape}")
    lead = arr.shape[:-2]
    t_len = arr.shape[-2]
    flat = arr.reshape((-1, t_len, 2))
    if valid is None:
        mask = np.all(np.isfinite(flat), axis=-1)
    else:
        v = np.asarray(valid, dtype=bool)
        mask = v.reshape((-1, t_len)) & np.all(np.isfinite(flat), axis=-1)
    out = np.full((flat.shape[0], t_len), np.nan, dtype=np.float32)
    h = max(1, int(chord_half_steps))
    for row in range(flat.shape[0]):
        x = flat[row]
        ok = mask[row]
        t = 0
        while t < t_len:
            if not ok[t]:
                t += 1
                continue
            start = t
            while t < t_len and ok[t]:
                t += 1
            n = t - start
            run = x[start:t]
            if n == 1:
                out[row, start] = 0.0
                continue
            idx = np.arange(n, dtype=np.float64)
            a = np.maximum(0.0, idx - 1.0).astype(np.int64)
            b = np.minimum(float(n - 1), idx + 1.0).astype(np.int64)
            span = (b - a) * float(dt)
            disp = run[b] - run[a]
            ca = np.maximum(0.0, idx - float(h)).astype(np.int64)
            cb = np.minimum(float(n - 1), idx + float(h)).astype(np.int64)
            chord = run[cb] - run[ca]
            length = np.linalg.norm(chord, axis=-1)
            good = length > float(min_chord_m)
            unit = np.zeros_like(chord)
            unit[good] = chord[good] / length[good, None]
            along = np.einsum("ij,ij->i", disp, unit) / np.where(span > 0, span, 1.0)
            v = np.where(good, np.maximum(0.0, along), 0.0)
            out[row, start:t] = v.astype(np.float32)
    return out.reshape(lead + (t_len,))


def longitudinal_acceleration(
    obj: Any,
    valid: np.ndarray | None = None,
    window_s: float = 0.5,
    dt: float = DT,
) -> np.ndarray:
    """Longitudinal (tangential) acceleration in m/s^2; braking is negative.

    Uses a centered difference of speed over ``window_s`` (default 0.5 s, no
    strong low-pass filter): ``a(t) = (s(t+W/2) - s(t-W/2)) / W``. Non-integer
    half-step positions are linearly interpolated between samples. Samples whose
    required window or input speed is missing are NaN (no edge extrapolation).

    ``obj`` may be a velocity array (...,91,2), an ``Agents`` object, or an
    ``InterpolationResult`` (whose interpolated trajectories/valid masks are
    used).
    """
    vel, vmask = _extract_vel_valid(obj, valid)
    if vel.ndim < 2 or vel.shape[-1] != 2:
        raise ValueError(f"velocity must have shape (...,T,2), got {vel.shape}")
    lead_shape = vel.shape[:-2]
    t_len = vel.shape[-2]
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    vel_flat = np.ascontiguousarray(vel.reshape((-1, t_len, 2)), dtype=np.float32)
    if vmask is None:
        mask_flat = np.ones((vel_flat.shape[0], t_len), dtype=np.bool_)
    else:
        mask_flat = np.ascontiguousarray(
            np.asarray(vmask, dtype=bool).reshape((-1, t_len)), dtype=np.bool_
        )
    n = vel_flat.shape[0]
    out = np.empty((n, t_len), dtype=np.float32)
    kernels.longitudinal_acceleration(vel_flat, mask_flat, out, float(window_s), float(dt))
    return out.reshape(lead_shape + (t_len,))


def oriented_box_vertices(
    xy: np.ndarray,
    heading: np.ndarray,
    length: np.ndarray | float,
    width: np.ndarray | float,
) -> np.ndarray:
    """Vertices of heading-oriented rectangles in counter-clockwise order.

    Body frame: forward = (cos h, sin h), left = (-sin h, cos h). Returns shape
    ``(..., 4, 2)`` with order front-left, rear-left, rear-right, front-right.
    Inputs broadcast against each other.
    """
    xy_arr = np.asarray(xy, dtype=np.float64)
    h_arr = np.asarray(heading, dtype=np.float64)
    l_arr = np.asarray(length, dtype=np.float64)
    w_arr = np.asarray(width, dtype=np.float64)
    if xy_arr.shape[-1] != 2:
        raise ValueError(f"xy must have shape (...,2), got {xy_arr.shape}")
    batch_shape = np.broadcast_shapes(xy_arr.shape[:-1], h_arr.shape, l_arr.shape, w_arr.shape)
    center = np.broadcast_to(xy_arr, batch_shape + (2,))
    h = np.broadcast_to(h_arr, batch_shape)
    half_l = np.broadcast_to(l_arr, batch_shape) * 0.5
    half_w = np.broadcast_to(w_arr, batch_shape) * 0.5
    fx = np.cos(h) * half_l
    fy = np.sin(h) * half_l
    lx = -np.sin(h) * half_w
    ly = np.cos(h) * half_w
    front_left = center + np.stack([fx + lx, fy + ly], axis=-1)
    rear_left = center + np.stack([-fx + lx, -fy + ly], axis=-1)
    rear_right = center + np.stack([-fx - lx, -fy - ly], axis=-1)
    front_right = center + np.stack([fx - lx, fy - ly], axis=-1)
    return np.stack([front_left, rear_left, rear_right, front_right], axis=-2)


def segment_dp_endpoints(costs: Any) -> list[int]:
    """Breakpoints chosen by the penalised segment dynamic program."""
    matrix = np.ascontiguousarray(np.asarray(costs, dtype=np.float64))
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("costs must be a square matrix")
    m = matrix.shape[0]
    if m == 0:
        return []
    if m == 1:
        return [0]
    out = np.empty(m, dtype=np.int64)
    count = int(kernels.dp_segment_endpoints(matrix, out))
    return [int(v) for v in out[:count]]


def continuous_spline_solve(
    y: Any,
    active_mask: Any,
    segments: Any,
    pref: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    """Solve the continuous-spline weights from segment lists and prefix sums."""
    seg_rows = list(segments)
    n_seg = len(seg_rows)
    seg_a = np.empty(n_seg, dtype=np.int64)
    seg_b = np.empty(n_seg, dtype=np.int64)
    seg_stop = np.empty(n_seg, dtype=np.bool_)
    for r, seg in enumerate(seg_rows):
        seg_a[r] = int(seg[0])
        seg_b[r] = int(seg[1])
        seg_stop[r] = bool(seg[2])
    z = np.zeros(n_seg + 1, dtype=np.float64)
    sse = kernels.continuous_spline_solve(
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(active_mask, dtype=np.bool_),
        seg_a,
        seg_b,
        seg_stop,
        pref[0],
        pref[1],
        pref[2],
        pref[3],
        pref[4],
        pref[5],
        z,
    )
    return z, float(sse)


def segment_cost_matrix(
    m: int,
    pref: tuple[np.ndarray, ...],
    penalty: float,
    outlier_cost: float,
    max_slope: float,
) -> np.ndarray:
    """Penalised robust segment cost matrix, filled by a compiled kernel."""
    p_w, p_wy, p_wyy, p_wk, p_wkk, p_wky, p_ign = pref
    costs = np.full((m, m), np.inf, dtype=np.float64)
    if m > 1:
        kernels.segment_cost_matrix_kernel(
            np.ascontiguousarray(p_w, dtype=np.float64),
            np.ascontiguousarray(p_wy, dtype=np.float64),
            np.ascontiguousarray(p_wyy, dtype=np.float64),
            np.ascontiguousarray(p_wk, dtype=np.float64),
            np.ascontiguousarray(p_wkk, dtype=np.float64),
            np.ascontiguousarray(p_wky, dtype=np.float64),
            np.ascontiguousarray(p_ign, dtype=np.float64),
            float(penalty),
            float(outlier_cost),
            float(max_slope),
            costs,
        )
    return costs


def continuous_spline_objective(
    y: Any,
    active_mask: Any,
    segments: Any,
    pref: tuple[np.ndarray, ...],
    penalty: float,
    outlier_cost: float,
    max_accel: float,
    dt: float,
    ignored_count: int = 0,
) -> float:
    """Continuous-spline objective used to compare boundary placements."""
    seg_rows = list(segments)
    n_seg = len(seg_rows)
    seg_a = np.empty(n_seg, dtype=np.int64)
    seg_b = np.empty(n_seg, dtype=np.int64)
    seg_stop = np.empty(n_seg, dtype=np.bool_)
    for r, seg in enumerate(seg_rows):
        seg_a[r] = int(seg[0])
        seg_b[r] = int(seg[1])
        seg_stop[r] = bool(seg[2])
    return float(
        kernels.continuous_spline_objective_kernel(
            np.ascontiguousarray(y, dtype=np.float64),
            np.ascontiguousarray(active_mask, dtype=np.bool_),
            seg_a,
            seg_b,
            seg_stop,
            np.ascontiguousarray(pref[0], dtype=np.float64),
            np.ascontiguousarray(pref[1], dtype=np.float64),
            np.ascontiguousarray(pref[2], dtype=np.float64),
            np.ascontiguousarray(pref[3], dtype=np.float64),
            np.ascontiguousarray(pref[4], dtype=np.float64),
            np.ascontiguousarray(pref[5], dtype=np.float64),
            float(penalty),
            float(outlier_cost),
            float(max_accel),
            float(dt),
            int(ignored_count),
        )
    )


def continuous_spline_fit(
    y: Any,
    active_mask: Any,
    segments: Any,
    pref: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the continuous spline and predict every sample."""
    seg_rows = list(segments)
    n_seg = len(seg_rows)
    seg_a = np.empty(n_seg, dtype=np.int64)
    seg_b = np.empty(n_seg, dtype=np.int64)
    seg_stop = np.empty(n_seg, dtype=np.bool_)
    for r, seg in enumerate(seg_rows):
        seg_a[r] = int(seg[0])
        seg_b[r] = int(seg[1])
        seg_stop[r] = bool(seg[2])
    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    active_arr = np.ascontiguousarray(active_mask, dtype=np.bool_)
    z = np.zeros(n_seg + 1, dtype=np.float64)
    pred = np.zeros(y_arr.shape[0], dtype=np.float64)
    kernels.continuous_spline_fit_kernel(
        y_arr,
        active_arr,
        seg_a,
        seg_b,
        seg_stop,
        np.ascontiguousarray(pref[0], dtype=np.float64),
        np.ascontiguousarray(pref[1], dtype=np.float64),
        np.ascontiguousarray(pref[2], dtype=np.float64),
        np.ascontiguousarray(pref[3], dtype=np.float64),
        np.ascontiguousarray(pref[4], dtype=np.float64),
        np.ascontiguousarray(pref[5], dtype=np.float64),
        z,
        pred,
    )
    return z, pred
