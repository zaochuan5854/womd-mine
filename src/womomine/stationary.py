"""Which vehicles stayed stopped, and which stopped vehicles are in a queue.

Two questions used by B4 and C1:

* Did a vehicle stay stopped over a time range?  Tracking jitter can make a
  stopped vehicle appear to move for a step or two, so the test is based on a
  robust position spread and median drift rather than on instantaneous speed.
  Only vehicles (``AgentType.VEHICLE``) are answered, and a vehicle that is
  not observed over enough of the range is not called stationary.
* Is a stopped or slow vehicle a car in a traffic queue (signal/stop-sign
  queue, or following another slow car in the same lane strip)?  The design
  (algorithm_design 11.8) defines a queued vehicle as one within 1.5 m of the
  centre of its travel lane that either has a slow vehicle (<= 2 m/s) directly
  ahead in the same lane strip within 16 m or has a stop line within 40 m
  ahead.  It does not remove every stopped vehicle near a stop line: a car
  parked on the shoulder can be within 40 m of a stop line and still not be in
  the lane band.

This module answers only those two facts.  Whether a queued car is an
obstacle for B4, or a road wall for C1, is decided by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine import geometry
from womomine.context import ScenarioContext
from womomine.lane_paths import (
    LanePath,
    _path_key_parts,
    lane_path,
    nearest_lane_geometry,
    nearest_lane_geometry_many,
    nearest_lane_match,
)
from womomine.types import AgentType

N_STEPS = 91


@dataclass(frozen=True)
class StationaryConfig:
    """Thresholds for "stayed stopped" (metres and fractions).

    ``min_observed_fraction=0.5`` requires at least half of the time range to
    be observed, so a vehicle seen only briefly is not assumed stopped.
    ``max_jitter_radius_m=1.5`` and ``jitter_quantile=0.9`` allow a few
    tracking jumps: 90% of observed positions must stay within 1.5 m of the
    median position.  ``max_median_drift_m=1.0`` compares the median positions
    in the first and last quarters of the valid observations, which rejects a
    slow creep (0.2 m/s over 9 s moves 1.8 m) while tolerating jitter.
    """

    min_observed_fraction: float = 0.5
    jitter_quantile: float = 0.9
    max_jitter_radius_m: float = 1.5
    max_median_drift_m: float = 1.0


DEFAULT_CONFIG = StationaryConfig()


@dataclass(frozen=True)
class QueueConfig:
    """Thresholds for calling a slow vehicle a member of a traffic queue.

    All distances are metres, speeds metres per second, angles radians unless
    the field name says otherwise.

    * ``lane_lateral_m=1.5`` (design 11.8): the vehicle is in the travel lane,
      not on the shoulder.  Lane half-width is 1.75 m; 1.5 m keeps the lane
      band clear of shoulder parking (typically 2.5-3.2 m from the centre).
    * ``ahead_speed_mps=2.0``: the spec's low-speed/stopped threshold (3.1).
    * ``ahead_distance_m=16.0`` (design 11.8): the next queued car ahead is
      within 16 m in the same lane strip.
    * ``stop_line_distance_m=40.0`` (design 11.8): a stop line ahead within
      40 m marks the stopped vehicle as queueing even when the car immediately
      ahead is not visible.
    * ``stop_line_lateral_m=5.0``: tolerance when projecting a stop-line point
      onto the path; stop-line points sit on the lane centre and map noise is
      small compared with a lane width.
    """

    lane_lateral_m: float = 1.5
    ahead_speed_mps: float = 2.0
    ahead_distance_m: float = 16.0
    stop_line_distance_m: float = 40.0
    stop_line_lateral_m: float = 5.0
    stop_line_behind_tolerance_m: float = 1.0


DEFAULT_QUEUE_CONFIG = QueueConfig()


def _stationary_mask_arrays(
    xy: np.ndarray,
    valid: np.ndarray,
    types: np.ndarray,
    start: int,
    end: int,
    config: StationaryConfig,
) -> np.ndarray:
    n = xy.shape[0]
    out = np.zeros(n, dtype=bool)
    if end < start or n == 0:
        return out
    steps = slice(start, end + 1, None)
    xys = np.asarray(xy[:, steps, :], dtype=np.float64)
    keep = np.asarray(valid[:, steps], dtype=bool) & np.isfinite(xys).all(axis=-1)
    n_steps = end - start + 1
    count = np.count_nonzero(keep, axis=1)
    enough = (
        (types == int(AgentType.VEHICLE))
        & (count >= 2)
        & (count >= config.min_observed_fraction * n_steps - 1e-9)
    )
    if not np.any(enough):
        return out
    rows = np.flatnonzero(enough)
    pts = xys[rows]
    keep_r = keep[rows]
    cnt = count[rows].astype(np.float64)
    x_sum = np.sum(np.where(keep_r, pts[:, :, 0], 0.0), axis=1)
    y_sum = np.sum(np.where(keep_r, pts[:, :, 1], 0.0), axis=1)
    cx = x_sum / np.maximum(cnt, 1.0)
    cy = y_sum / np.maximum(cnt, 1.0)
    dx = pts[:, :, 0] - cx[:, None]
    dy = pts[:, :, 1] - cy[:, None]
    dist = np.sqrt(dx * dx + dy * dy)
    within = keep_r & (dist <= config.max_jitter_radius_m + 1e-9)
    frac_inside = np.count_nonzero(within, axis=1) / np.maximum(cnt, 1.0)
    q = max(1, n_steps // 4)
    first_keep = keep_r[:, :q]
    last_keep = keep_r[:, -q:]
    first_cnt = np.count_nonzero(first_keep, axis=1).astype(np.float64)
    last_cnt = np.count_nonzero(last_keep, axis=1).astype(np.float64)
    first_x = np.sum(np.where(first_keep, pts[:, :q, 0], 0.0), axis=1) / np.maximum(first_cnt, 1.0)
    first_y = np.sum(np.where(first_keep, pts[:, :q, 1], 0.0), axis=1) / np.maximum(first_cnt, 1.0)
    last_x = np.sum(np.where(last_keep, pts[:, -q:, 0], 0.0), axis=1) / np.maximum(last_cnt, 1.0)
    last_y = np.sum(np.where(last_keep, pts[:, -q:, 1], 0.0), axis=1) / np.maximum(last_cnt, 1.0)
    drift = np.sqrt((last_x - first_x) ** 2 + (last_y - first_y) ** 2)
    ok = (
        (frac_inside >= config.jitter_quantile - 1e-9)
        & (first_cnt > 0)
        & (last_cnt > 0)
        & (drift <= config.max_median_drift_m + 1e-9)
    )
    out[rows[ok]] = True
    return out


def stationary_mask(
    ctx: ScenarioContext,
    start: int = 0,
    end: int = N_STEPS - 1,
    config: StationaryConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Boolean mask (one entry per agent) of vehicles stationary over the range."""
    start_i = max(0, int(start))
    end_i = min(N_STEPS - 1, int(end))

    def compute() -> np.ndarray:
        agents = ctx.scenario.agents
        n = len(agents.ids)
        out = np.zeros(n, dtype=bool)
        if end_i < start_i:
            return out
        interp = ctx.interp
        xy = np.asarray(interp.xy, dtype=np.float64)
        valid = np.asarray(interp.valid, dtype=bool)
        types = np.asarray(agents.types, dtype=np.int64)
        return _stationary_mask_arrays(
            xy, valid, types, start_i, end_i, config
        )

    return ctx.memo(
        ("stationary.mask", start_i, end_i, config),
        compute,
    )


def stationary_agents(
    ctx: ScenarioContext,
    start: int = 0,
    end: int = N_STEPS - 1,
    config: StationaryConfig = DEFAULT_CONFIG,
) -> list[int]:
    """Agent indices of vehicles stationary over the range."""
    mask = stationary_mask(ctx, start, end, config)
    return [int(i) for i in np.flatnonzero(mask).tolist()]


def is_stationary(
    ctx: ScenarioContext,
    agent: int,
    start: int = 0,
    end: int = N_STEPS - 1,
    config: StationaryConfig = DEFAULT_CONFIG,
) -> bool:
    mask = stationary_mask(ctx, start, end, config)
    idx = int(agent)
    return 0 <= idx < mask.shape[0] and bool(mask[idx])


def stop_line_positions(
    ctx: ScenarioContext,
    path: LanePath,
    config: QueueConfig = DEFAULT_QUEUE_CONFIG,
) -> tuple[float, ...]:
    """Arclengths on ``path`` of stop lines for the lanes the path uses."""
    path_lanes = {int(v) for v in path.lane_ids}
    if not path_lanes:
        return ()
    pts = np.asarray(path.points, dtype=np.float64)
    if pts.shape[0] < 2 or not np.isfinite(pts).all():
        return ()

    key = (
        "stationary.stop_lines",
        _path_key_parts(path),
        float(config.stop_line_lateral_m),
    )

    def compute() -> tuple[float, ...]:
        scenario = ctx.scenario
        positions: list[float] = []

        def add_point(raw: np.ndarray) -> None:
            p = np.asarray(raw, dtype=np.float64).reshape(2)
            if not np.isfinite(p).all():
                return
            s_val, dist = geometry.polyline_project(pts, p)
            if not (np.isfinite(s_val) and np.isfinite(dist)):
                return
            if float(dist) > float(config.stop_line_lateral_m):
                return
            positions.append(float(s_val))

        for sign in scenario.map.stop_signs:
            add_point(sign.position)
        signals = scenario.signals
        for j in range(len(np.asarray(signals.lane_ids).reshape(-1))):
            pt = np.asarray(signals.stop_point[j], dtype=np.float64)
            add_point(pt)
        positions.sort()
        return tuple(positions)

    return ctx.memo(key, compute)


def path_sample_xy(path: LanePath, s: float) -> tuple[float, float]:
    return geometry.prepared_sample_position_xy(path._prepared(), float(s))


def _queue_fast(
    ctx: ScenarioContext,
    agent: int,
    facts,
    motion,
    config: QueueConfig,
) -> bool:
    """Queue check without building a LanePath (used for C1 boundaries).

    Uses the nearest lane's local tangent at the vehicle; this keeps the
    stationary-boundary queue test cheap per scene while applying the same
    distance/speed thresholds as the path-based check used by B4.
    """
    traj = facts.trajectory(int(agent))
    if traj.shape[0] == 0:
        return False
    point = np.median(traj, axis=0)
    heading = float(facts.heading[int(agent)])
    lane_id, dist, tx, ty = nearest_lane_geometry(
        ctx,
        point,
        heading if np.isfinite(heading) else None,
    )
    if lane_id < 0 or dist > float(config.lane_lateral_m) + 1e-9:
        return False
    if not (np.isfinite(tx) and np.isfinite(ty)):
        return False
    point = np.asarray(point, dtype=np.float64)
    scenario = ctx.scenario
    for sign in scenario.map.stop_signs:
        p = np.asarray(sign.position, dtype=np.float64).reshape(2)
        delta = p - point
        gap = float(delta[0] * tx + delta[1] * ty)
        lateral = abs(float(delta[0] * ty - delta[1] * tx))
        if (
            -float(config.stop_line_behind_tolerance_m) - 1e-9
            <= gap
            <= float(config.stop_line_distance_m) + 1e-9
            and lateral <= float(config.stop_line_lateral_m) + 1e-9
        ):
            return True
    signals = scenario.signals
    for j in range(len(np.asarray(signals.lane_ids).reshape(-1))):
        p = np.asarray(signals.stop_point[j], dtype=np.float64).reshape(2)
        if not np.isfinite(p).all():
            continue
        delta = p - point
        gap = float(delta[0] * tx + delta[1] * ty)
        lateral = abs(float(delta[0] * ty - delta[1] * tx))
        if (
            -float(config.stop_line_behind_tolerance_m) - 1e-9
            <= gap
            <= float(config.stop_line_distance_m) + 1e-9
            and lateral <= float(config.stop_line_lateral_m) + 1e-9
        ):
            return True
    n = len(scenario.agents.ids)
    types = np.asarray(scenario.agents.types, dtype=np.int64)
    pad = float(config.ahead_distance_m) + 8.0
    idx_arr = np.arange(n)
    nearby_ok = (
        (types == int(AgentType.VEHICLE))
        & (idx_arr != int(agent))
        & np.isfinite(facts.minx)
        & (facts.maxx >= point[0] - pad)
        & (facts.minx <= point[0] + pad)
        & (facts.maxy >= point[1] - pad)
        & (facts.miny <= point[1] + pad)
    )
    others = np.flatnonzero(nearby_ok)
    if others.size == 0:
        return False
    point_parts: list[np.ndarray] = []
    for other in others.tolist():
        steps = np.flatnonzero(facts.valid_xy[other])
        if steps.size == 0:
            continue
        sp = motion.speed[other, steps]
        slow = np.isfinite(sp) & (
            sp <= float(config.ahead_speed_mps) + 1e-9
        )
        if not bool(np.any(slow)):
            continue
        point_parts.append(
            np.asarray(facts.xy[other, steps[slow]], dtype=np.float64)
        )
    if not point_parts:
        return False
    pts = np.concatenate(point_parts, axis=0)
    delta = pts - point[None, :]
    ahead = delta[:, 0] * tx + delta[:, 1] * ty
    lateral = np.abs(delta[:, 0] * ty - delta[:, 1] * tx)
    return bool(
        np.any(
            (ahead > 1e-6)
            & (ahead <= float(config.ahead_distance_m) + 1e-9)
            & (lateral <= float(config.lane_lateral_m) + 1e-9)
        )
    )


def _own_path(
    ctx: ScenarioContext,
    agent: int,
    facts,
    max_lateral_m: float | None = None,
) -> tuple[LanePath | None, int]:
    """Travel-lane path through the agent's nearest lane, plus a reference step."""
    valid = facts.valid_xy[int(agent)]
    rows = np.flatnonzero(valid)
    if rows.size == 0:
        return None, -1
    ref_step = int(rows[rows.size // 2])
    traj = facts.trajectory(int(agent))
    if traj.shape[0] == 0:
        return None, -1
    point = np.median(traj, axis=0)
    heading = float(facts.heading[int(agent)])
    lane_id, distance = nearest_lane_match(
        ctx,
        point,
        heading if np.isfinite(heading) else None,
    )
    if lane_id < 0:
        return None, -1
    if max_lateral_m is not None and distance > float(max_lateral_m) + 1e-9:
        return None, -1
    follow = traj if traj.shape[0] >= 2 else None
    path = lane_path(
        ctx,
        lane_id,
        follow=follow,
        back_m=20.0,
        ahead_m=100.0,
    )
    if not path.lane_ids or path.points.shape[0] < 2:
        return None, -1
    return path, ref_step


def _locate_at_step(
    path: LanePath,
    agent: int,
    facts,
    step: int | None,
) -> tuple[float, float]:
    if step is not None:
        t = int(step)
        if 0 <= t < facts.xy.shape[1] and bool(facts.valid_xy[int(agent), t]):
            xy = facts.xy[int(agent), t]
            s_vals, d_vals = path.locate(np.asarray([xy], dtype=np.float64))
            return float(s_vals[0]), float(d_vals[0])
    traj = facts.trajectory(int(agent))
    if traj.shape[0] == 0:
        return float("nan"), float("nan")
    med = np.median(traj, axis=0)
    s_vals, d_vals = path.locate(np.asarray([med], dtype=np.float64))
    return float(s_vals[0]), float(d_vals[0])


def queued_stationary_mask(
    ctx: ScenarioContext,
    start: int = 0,
    end: int = N_STEPS - 1,
    stationary_config: StationaryConfig = DEFAULT_CONFIG,
    config: QueueConfig = DEFAULT_QUEUE_CONFIG,
    agents: tuple[int, ...] | list[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Queue answer for every stationary vehicle, computed in one batch.

    C1 asks this for all parked/stopped boundary vehicles of a scene; batching
    the lane lookup avoids rebuilding a lane path per vehicle.  The rules are
    the same as :func:`is_in_queue` (local lane tangent approximation).
    """

    def compute() -> np.ndarray:
        mask = stationary_mask(ctx, start, end, stationary_config)
        n = mask.shape[0]
        out = np.zeros(n, dtype=bool)
        rows = np.flatnonzero(mask)
        if rows.size == 0:
            return out
        # Import lazily to avoid a module cycle at import time.
        from womomine import agent_facts

        facts = agent_facts.agent_facts(ctx)
        motion = agent_facts.motion_facts(ctx)
        if agents is not None:
            wanted = np.asarray(sorted({int(v) for v in agents}), dtype=np.int64)
            wanted = wanted[(wanted >= 0) & (wanted < n)]
            rows = rows[np.isin(rows, wanted)]
            if rows.size == 0:
                return out
        points = np.zeros((rows.size, 2), dtype=np.float64)
        headings = np.full(rows.size, np.nan, dtype=np.float64)
        valid_row = np.zeros(rows.size, dtype=bool)
        for i, agent in enumerate(rows.tolist()):
            traj = facts.trajectory(int(agent))
            if traj.shape[0] == 0:
                continue
            points[i] = np.median(traj, axis=0)
            headings[i] = float(facts.heading[int(agent)])
            valid_row[i] = True
        lid_arr, dist_arr, tx_arr, ty_arr = nearest_lane_geometry_many(
            ctx, points, headings
        )
        in_lane = (
            valid_row
            & (lid_arr >= 0)
            & (dist_arr <= float(config.lane_lateral_m) + 1e-9)
        )
        if not bool(np.any(in_lane)):
            return out
        scenario = ctx.scenario
        types = np.asarray(scenario.agents.types, dtype=np.int64)
        # All slow observed vehicle points in the scene, with their owners.
        is_vehicle = types == int(AgentType.VEHICLE)
        speed = motion.speed
        slow_mask = (
            is_vehicle[:, None]
            & facts.valid_xy
            & np.isfinite(speed)
            & (speed <= float(config.ahead_speed_mps) + 1e-9)
        )
        slow_owner = np.nonzero(slow_mask)[0]
        slow_pts = (
            np.asarray(facts.xy[slow_mask], dtype=np.float64)
            if slow_owner.size
            else np.zeros((0, 2), dtype=np.float64)
        )
        # Stop lines with their lane restrictions.
        stop_lines: list[tuple[float, float, np.ndarray | None]] = []
        for sign in scenario.map.stop_signs:
            p = np.asarray(sign.position, dtype=np.float64).reshape(2)
            if not np.isfinite(p).all():
                continue
            lanes = {int(v) for v in sign.lane_ids}
            stop_lines.append(
                (float(p[0]), float(p[1]), np.asarray(sorted(lanes), dtype=np.int64) if lanes else None)
            )
        signals = scenario.signals
        for j, raw_lane in enumerate(np.asarray(signals.lane_ids).reshape(-1).tolist()):
            p = np.asarray(signals.stop_point[j], dtype=np.float64).reshape(2)
            if not np.isfinite(p).all():
                continue
            stop_lines.append(
                (float(p[0]), float(p[1]), np.asarray([int(raw_lane)], dtype=np.int64))
            )
        stop_arr = (
            np.asarray([[a, b] for a, b, _l in stop_lines], dtype=np.float64)
            if stop_lines
            else np.zeros((0, 2), dtype=np.float64)
        )
        ahead_limit = float(config.ahead_distance_m)
        lateral_limit = float(config.lane_lateral_m)
        behind_tol = float(config.stop_line_behind_tolerance_m)
        stop_limit = float(config.stop_line_distance_m)
        stop_lateral = float(config.stop_line_lateral_m)
        if slow_pts.shape[0]:
            slow_x = slow_pts[:, 0]
            slow_y = slow_pts[:, 1]
        for i, agent in enumerate(rows.tolist()):
            if not bool(in_lane[i]):
                continue
            px, py = float(points[i, 0]), float(points[i, 1])
            tx, ty = float(tx_arr[i]), float(ty_arr[i])
            queued = False
            if stop_lines and stop_arr.shape[0]:
                dx = stop_arr[:, 0] - px
                dy = stop_arr[:, 1] - py
                gap = dx * tx + dy * ty
                lateral = np.abs(dx * ty - dy * tx)
                ok = (
                    (gap >= -behind_tol - 1e-9)
                    & (gap <= stop_limit + 1e-9)
                    & (lateral <= stop_lateral + 1e-9)
                )
                if bool(np.any(ok)):
                    queued = True
            if not queued and slow_pts.shape[0]:
                box = (
                    (np.abs(slow_x - px) <= ahead_limit + 5.0)
                    & (np.abs(slow_y - py) <= ahead_limit + 5.0)
                    & (slow_owner != int(agent))
                )
                if bool(np.any(box)):
                    dx = slow_x[box] - px
                    dy = slow_y[box] - py
                    ahead = dx * tx + dy * ty
                    lateral = np.abs(dx * ty - dy * tx)
                    queued = bool(
                        np.any(
                            (ahead > 1e-6)
                            & (ahead <= ahead_limit + 1e-9)
                            & (lateral <= lateral_limit + 1e-9)
                        )
                    )
            if queued:
                out[int(agent)] = True
        return out

    agent_key = (
        None
        if agents is None
        else tuple(sorted({int(v) for v in agents}))
    )
    return ctx.memo(
        (
            "stationary.queue_mask",
            int(start),
            int(end),
            stationary_config,
            config,
            agent_key,
        ),
        compute,
    )


def is_in_queue(
    ctx: ScenarioContext,
    agent: int,
    *,
    step: int | None = None,
    path: LanePath | None = None,
    s: float | None = None,
    d: float | None = None,
    config: QueueConfig = DEFAULT_QUEUE_CONFIG,
) -> bool:
    """Whether a vehicle is in a traffic queue at ``step`` (or statically).

    ``path`` and ``(s, d)`` may be supplied by a caller that already located
    the vehicle on the subject's lane path (B4 does this).  Otherwise the
    vehicle's own matched lane path is used.  With ``step=None`` the ahead-car
    condition is checked over the observed steps (used for stationary parked /
    queued boundaries in C1); with an explicit ``step`` only that time is used
    (used by B4 at ``t_pass`` for a slow moving vehicle).
    """
    idx = int(agent)
    n = len(ctx.scenario.agents.ids)
    if not (0 <= idx < n):
        return False
    if int(ctx.scenario.agents.types[idx]) != int(AgentType.VEHICLE):
        return False

    from womomine import agent_facts

    def compute() -> bool:
        facts = agent_facts.agent_facts(ctx)
        motion = agent_facts.motion_facts(ctx)
        if path is None:
            return _queue_fast(ctx, idx, facts, motion, config)
        ref_path = path
        ref_step: int | None = (
            None if step is None else max(0, min(N_STEPS - 1, int(step)))
        )
        s0 = None if s is None else float(s)
        d0 = None if d is None else float(d)
        if ref_path is None:
            ref_path, own_step = _own_path(
                ctx, idx, facts, max_lateral_m=float(config.lane_lateral_m)
            )
            if ref_path is None:
                return False
            if ref_step is None:
                ref_step = own_step if own_step >= 0 else None
        if ref_path.points.shape[0] < 2:
            return False
        if s0 is None or d0 is None or not (np.isfinite(s0) and np.isfinite(d0)):
            s0, d0 = _locate_at_step(ref_path, idx, facts, ref_step)
        if not (np.isfinite(s0) and np.isfinite(d0)):
            return False
        if abs(float(d0)) > float(config.lane_lateral_m) + 1e-9:
            return False

        for line_s in stop_line_positions(ctx, ref_path, config):
            gap = float(line_s) - float(s0)
            if (
                -float(config.stop_line_behind_tolerance_m) - 1e-9
                <= gap
                <= float(config.stop_line_distance_m) + 1e-9
            ):
                return True

        types = np.asarray(ctx.scenario.agents.types, dtype=np.int64)
        xy = facts.xy
        valid_xy = facts.valid_xy
        speed = motion.speed
        is_vehicle = types == int(AgentType.VEHICLE)
        is_vehicle[idx] = False
        pad = float(config.ahead_distance_m) + 8.0
        if ref_step is not None:
            cand_pt = xy[idx, ref_step]
            if not bool(np.isfinite(cand_pt).all()):
                cand_pt = np.asarray(
                    path_sample_xy(ref_path, float(s0)), dtype=np.float64
                )
            mask = (
                is_vehicle
                & valid_xy[:, ref_step]
                & np.isfinite(xy[:, ref_step]).all(axis=1)
                & (np.abs(xy[:, ref_step, 0] - float(cand_pt[0])) <= pad)
                & (np.abs(xy[:, ref_step, 1] - float(cand_pt[1])) <= pad)
            )
            sp = speed[:, ref_step]
            mask &= np.isfinite(sp) & (
                sp <= float(config.ahead_speed_mps) + 1e-9
            )
            others = np.flatnonzero(mask)
            if others.size == 0:
                return False
            s_vals, d_vals = ref_path.locate(
                np.asarray(xy[others, ref_step], dtype=np.float64)
            )
            finite = np.isfinite(s_vals) & np.isfinite(d_vals)
            if not bool(np.any(finite)):
                return False
            s_rel = s_vals[finite] - float(s0)
            same_band = (
                np.abs(d_vals[finite]) <= float(config.lane_lateral_m) + 1e-9
            )
            ahead = (
                (s_rel > 1e-6)
                & (s_rel <= float(config.ahead_distance_m) + 1e-9)
                & same_band
            )
            return bool(np.any(ahead))

        traj = facts.trajectory(idx)
        if traj.shape[0] == 0:
            return False
        med = np.median(traj, axis=0)
        slow_any = (
            is_vehicle
            & np.isfinite(motion.min_speed)
            & (motion.min_speed <= float(config.ahead_speed_mps) + 1e-9)
            & np.isfinite(facts.minx)
        )
        slow_any &= (
            (facts.maxx >= float(med[0]) - pad)
            & (facts.minx <= float(med[0]) + pad)
            & (facts.maxy >= float(med[1]) - pad)
            & (facts.miny <= float(med[1]) + pad)
        )
        others = np.flatnonzero(slow_any)
        if others.size == 0:
            return False
        pts_list: list[np.ndarray] = []
        for other in others.tolist():
            steps = np.flatnonzero(valid_xy[other])
            if steps.size == 0:
                continue
            sp = speed[other, steps]
            slow = np.isfinite(sp) & (
                sp <= float(config.ahead_speed_mps) + 1e-9
            )
            if not bool(np.any(slow)):
                continue
            chosen = steps[slow]
            pts_list.append(np.asarray(xy[other, chosen], dtype=np.float64))
        if not pts_list:
            return False
        pts = np.concatenate(pts_list, axis=0)
        s_vals, d_vals = ref_path.locate(pts)
        finite = np.isfinite(s_vals) & np.isfinite(d_vals)
        if not bool(np.any(finite)):
            return False
        s_rel = s_vals[finite] - float(s0)
        same_band = np.abs(d_vals[finite]) <= float(config.lane_lateral_m) + 1e-9
        ahead = (
            (s_rel > 1e-6)
            & (s_rel <= float(config.ahead_distance_m) + 1e-9)
            & same_band
        )
        return bool(np.any(ahead))

    if path is None:
        key = (
            "stationary.in_queue.own",
            idx,
            None if step is None else int(step),
            config,
        )
        return bool(ctx.memo(key, compute))
    key = (
        "stationary.in_queue.path",
        idx,
        None if step is None else int(step),
        _path_key_parts(path),
        None if s is None else round(float(s), 3),
        None if d is None else round(float(d), 3),
        config,
    )
    return bool(ctx.memo(key, compute))


__all__ = [
    "DEFAULT_CONFIG",
    "DEFAULT_QUEUE_CONFIG",
    "QueueConfig",
    "StationaryConfig",
    "is_in_queue",
    "is_stationary",
    "queued_stationary_mask",
    "stationary_agents",
    "stationary_mask",
    "stop_line_positions",
]
