"""Trajectory interpolation, speed, longitudinal acceleration, oriented boxes.

Conventions (docs/architecture.md): 10 Hz steps (dt = 0.1 s), right-handed
coordinates with heading in radians counter-clockwise from +X (forward direction
(cos h, sin h); left direction (-sin h, cos h)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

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

    two_pi = 2.0 * np.pi
    for i in range(n):
        obs_idx = np.flatnonzero(observed[i])
        if obs_idx.size < 2:
            continue
        for lo, hi in zip(obs_idx[:-1], obs_idx[1:], strict=False):
            gap_len = int(hi - lo - 1)
            if gap_len <= 0 or gap_len > max_gap_steps:
                continue
            fill = np.arange(lo + 1, hi)
            frac = (fill - lo) / float(hi - lo)
            # xy and velocity: linear interpolation.
            xy[i, fill] = (
                xy[i, lo][None, :] * (1.0 - frac[:, None]) + xy[i, hi][None, :] * frac[:, None]
            )
            vel[i, fill] = (
                vel[i, lo][None, :] * (1.0 - frac[:, None]) + vel[i, hi][None, :] * frac[:, None]
            )
            # Heading: shortest angular difference.
            h0 = float(heading[i, lo])
            h1 = float(heading[i, hi])
            delta = ((h1 - h0 + np.pi) % two_pi) - np.pi
            heading[i, fill] = (h0 + frac * delta).astype(np.float32)
            valid[i, fill] = True
            interpolated_mask[i, fill] = True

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


def _extract_vel_valid(obj: Any, valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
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
    vel_flat = vel.reshape((-1, t_len, 2))
    mask_flat = None if vmask is None else np.asarray(vmask, dtype=bool).reshape((-1, t_len))
    sp = speed(vel_flat, mask_flat)
    n = sp.shape[0]
    out = np.full((n, t_len), np.nan, dtype=np.float32)
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    half_steps = 0.5 * window_s / dt

    def _sample_at(pos: float) -> np.ndarray | None:
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        if lo < 0 or hi >= t_len:
            return None
        if lo == hi:
            return sp[:, lo]
        w = pos - lo
        return sp[:, lo] * (1.0 - w) + sp[:, hi] * w

    for t in range(t_len):
        before = _sample_at(t - half_steps)
        after = _sample_at(t + half_steps)
        if before is None or after is None:
            continue
        # NaNs propagate naturally for invalid speeds.
        out[:, t] = ((after - before) / float(window_s)).astype(np.float32)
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
