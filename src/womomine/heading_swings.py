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

from womomine import geometry
from womomine.context import ScenarioContext
from womomine.lane_paths import LanePath, _path_key_parts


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


def _heading_and_speed(
    ctx: ScenarioContext, agent: int, config: HeadingSwingConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def compute() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    return ctx.memo(("heading_swings.heading_and_speed", int(agent), config), compute)


def _observed_info(ctx: ScenarioContext, agent: int) -> tuple[np.ndarray, int]:
    def compute() -> tuple[np.ndarray, int]:
        interp = ctx.interp
        idx = int(agent)
        observed = np.asarray(interp.valid[idx], dtype=bool) & np.isfinite(
            np.asarray(interp.xy[idx], dtype=np.float64)
        ).all(axis=-1)
        obs_steps = np.flatnonzero(observed)
        first_obs = int(obs_steps[0]) if obs_steps.size else 0
        return observed, first_obs

    return ctx.memo(("heading_swings.observed", int(agent)), compute)


def _turn_data(ctx: ScenarioContext, agent: int) -> tuple[np.ndarray, np.ndarray]:
    def compute() -> tuple[np.ndarray, np.ndarray]:
        interp = ctx.interp
        idx = int(agent)
        valid = np.asarray(interp.valid[idx], dtype=bool)
        heading = np.asarray(interp.heading[idx], dtype=np.float64)
        return valid, heading

    return ctx.memo(("heading_swings.turn_data", int(agent)), compute)


def _relative_angle(
    ctx: ScenarioContext, agent: int, path: LanePath, config: HeadingSwingConfig
) -> np.ndarray:
    xy, heading, finite = _heading_and_speed(ctx, agent, config)
    window = max(1, int(round(config.smoothing_s / config.dt)))
    if window % 2 == 0:
        window += 1
    return geometry.prepared_relative_heading(
        path._prepared(),
        xy,
        heading,
        finite,
        config.max_lateral_m,
        window,
    )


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
    if t1 <= t0:
        return 0.0
    valid, heading = _turn_data(ctx, agent)
    return geometry.heading_turn_delta(
        valid, heading, int(t0), int(t1), float(side_sign), len(heading)
    )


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
    key = (
        "heading_swings.heading_swings",
        int(agent),
        path.lane_ids,
        path.lane_start_s,
        _path_key_parts(path),
        config,
    )
    return ctx.memo(key, lambda: _heading_swings_impl(ctx, agent, path, config))


def _heading_swings_impl(
    ctx: ScenarioContext,
    agent: int,
    path: LanePath,
    config: HeadingSwingConfig,
) -> tuple[HeadingSwing, ...]:
    angle = _relative_angle(ctx, agent, path, config)
    n = len(angle)
    if n < 2:
        return ()
    _observed, first_obs = _observed_info(ctx, agent)
    raw = geometry.extract_heading_swings(
        angle,
        float(config.min_swing_rad),
        float(config.parallel_rad),
        int(first_obs),
    )
    swings: list[HeadingSwing] = []
    for (
        side_code,
        t_start,
        t_peak,
        t_end,
        start_rad,
        peak_rad,
        end_rad,
        grew,
        start_observed,
        end_observed,
    ) in raw:
        side = "left" if side_code == 1 else "right"
        own_turn = _own_heading_turn(
            ctx, agent, t_start, t_peak, float(side_code), config
        )
        swings.append(
            HeadingSwing(
                side=side,
                t_start=t_start,
                t_peak=t_peak,
                t_end=t_end,
                start_rad=start_rad,
                peak_rad=peak_rad,
                end_rad=end_rad,
                own_turn_rad=own_turn,
                grew=grew,
                start_observed=start_observed,
                end_observed=end_observed,
            )
        )
    swings.sort(key=lambda s: (s.t_start, s.t_peak, s.t_end))
    return tuple(swings)


__all__ = [
    "DEFAULT_CONFIG",
    "HeadingSwing",
    "HeadingSwingConfig",
    "heading_swings",
    "relative_heading",
]
