"""Obstacle avoidances of one vehicle (used by B4).

The module answers only facts about the subject: which obstacle was ahead in
its lane, on which side and when it moved out, how far it left the lane centre,
when it returned (if it did), or that it is still waiting behind a stationary
obstacle.  Who is met beyond the lane boundary is not answered here.

An obstacle is a stationary vehicle blocking the subject's lane, or a slower
vehicle, cyclist or pedestrian in that lane.  Vehicles queued before a signal
or stop-sign stop line are not obstacles: their queue is ordinary traffic.

The post-avoidance route used by B4 is built from the lane path: it shifts to
the avoidance side alongside the obstacle and returns to the original lane.
A vehicle that completed a move into the adjacent lane is still returned, with
the doubt ``moved_to_adjacent_lane``; B1 may also report the same movement.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from womomine import agent_facts, geometry, narrow_sections
from womomine.context import ScenarioContext
from womomine.events import IntentSource
from womomine.heading_swings import heading_swings
from womomine.lane_paths import LanePath, lane_path, path_beside
from womomine.stationary import stationary_mask
from womomine.types import AgentType

N_STEPS = 91
DT = 0.1


class AvoidanceStage(StrEnum):
    AVOIDED = "avoided"
    WAITING = "waiting"


@dataclass(frozen=True)
class AvoidanceConfig:
    """Thresholds with units and rationale.

    ``min_offset_m=1.0`` is spec 4 B4's lateral deviation from the lane centre.
    ``obstacle_lateral_m=2.0`` keeps obstacles in the subject's lane: half a
    3.5 m lane is 1.75 m, and 2.0 m still excludes the adjacent lane centre
    (3.5 m away).  ``obstacle_lookahead_m=40.0`` covers several seconds of
    approach at urban speeds.  ``slower_margin_mps=0.3`` accepts a road user
    clearly slower than the subject.  ``wait_speed_mps=2.0`` and
    ``wait_min_s=1.0`` use the spec's low-speed/stopped state.
    ``stop_line_search_m=60.0`` is the longest queue before a stop line that
    is treated as signal/stop-sign queuing rather than an obstacle.

    The detour route uses a smooth lateral shift of
    ``detour_ramp_in_m=8.0`` / ``detour_ramp_out_m=10.0`` with
    ``detour_plateau_margin_m=1.5`` beside the obstacle and
    ``detour_clearance_m=0.5`` between bodies; these are geometry margins for
    the constructed path, not event conditions.  ``max_detour_m=8.0`` caps it.
    """

    min_offset_m: float = 1.0
    obstacle_lateral_m: float = 2.0
    obstacle_lookahead_m: float = 40.0
    slower_margin_mps: float = 0.3
    screen_lateral_m: float = 2.5
    wait_speed_mps: float = 2.0
    wait_min_s: float = 1.0
    stop_line_search_m: float = 60.0
    stop_line_lateral_m: float = 5.0
    detour_ramp_in_m: float = 8.0
    detour_ramp_out_m: float = 10.0
    detour_plateau_margin_m: float = 1.5
    detour_clearance_m: float = 0.5
    max_detour_m: float = 8.0
    route_tail_m: float = 15.0
    return_gap_s: float = 0.5
    max_own_turn_deg: float = 45.0


DEFAULT_CONFIG = AvoidanceConfig()
OBSTACLE_TYPES = frozenset(
    {int(AgentType.VEHICLE), int(AgentType.CYCLIST), int(AgentType.PEDESTRIAN)}
)


@dataclass(frozen=True)
class Avoidance:
    """One obstacle avoidance or waiting state of one vehicle.

    ``side`` is the side of the lane path the vehicle moved to (or would move
    to when waiting).  ``t_return`` is when it was back near the original lane
    centre; ``None`` when it stayed in another lane or observation ended.
    ``route`` goes alongside the obstacle on ``side`` and returns to the
    original lane; ``bump_s_from`` / ``bump_s_to`` delimit that lateral
    excursion on ``base_path``.  ``steps`` are the observed steps spent out of
    the lane (or waiting behind the obstacle).
    """

    agent: int
    obstacle: int
    stage: AvoidanceStage
    side: str
    t_start: int
    t_peak: int | None
    t_end: int
    t_return: int | None
    max_offset_m: float
    lane_id: int
    base_path: LanePath
    route: np.ndarray
    bump_s_from: float
    bump_s_to: float
    peak_s: float
    steps: tuple[int, ...]
    intent_source: IntentSource
    doubts: tuple[str, ...]


def _scene_obstacles(
    ctx: ScenarioContext,
) -> tuple[
    agent_facts.AgentFacts,
    np.ndarray,
    np.ndarray,
    agent_facts.MotionFacts,
    np.ndarray,
    np.ndarray,
]:
    def build() -> tuple[
        agent_facts.AgentFacts,
        np.ndarray,
        np.ndarray,
        agent_facts.MotionFacts,
        np.ndarray,
        np.ndarray,
    ]:
        facts = agent_facts.agent_facts(ctx)
        motion = agent_facts.motion_facts(ctx)
        types = np.asarray(ctx.scenario.agents.types, dtype=np.int64)
        eligible = np.isin(types, list(OBSTACLE_TYPES)) & np.isfinite(facts.minx)
        centers = np.column_stack(
            [
                0.5 * (facts.minx + facts.maxx),
                0.5 * (facts.miny + facts.maxy),
            ]
        )
        stop_pts: list[np.ndarray] = []
        for sign in ctx.scenario.map.stop_signs:
            pt = np.asarray(sign.position, dtype=np.float64).reshape(2)
            if np.isfinite(pt).all():
                stop_pts.append(pt)
        signals = ctx.scenario.signals
        for pt_raw in np.asarray(signals.stop_point, dtype=np.float64).reshape(-1, 2):
            if np.isfinite(pt_raw).all():
                stop_pts.append(pt_raw)
        stop_array = (
            np.asarray(stop_pts, dtype=np.float64)
            if stop_pts
            else np.zeros((0, 2), dtype=np.float64)
        )
        return (
            facts,
            eligible,
            stationary_mask(ctx),
            motion,
            centers,
            stop_array,
        )

    return ctx.memo(("maneuvers.avoidances.scene.v2",), build)


def _plausible_obstacles(
    ctx: ScenarioContext,
    subject: int,
    config: AvoidanceConfig,
    facts: agent_facts.AgentFacts,
    eligible_mask: np.ndarray,
    stationary: np.ndarray,
    motion: agent_facts.MotionFacts,
    centers: np.ndarray,
    stop_array: np.ndarray,
) -> list[int]:
    """Cheap spatial/speed screen before building a lane path for a subject."""
    s_idx = int(subject)
    if not bool(facts.valid_xy[s_idx].any()):
        return []
    margin = float(config.obstacle_lookahead_m + 5.0)
    minx = float(facts.minx[s_idx]) - margin
    maxx = float(facts.maxx[s_idx]) + margin
    miny = float(facts.miny[s_idx]) - margin
    maxy = float(facts.maxy[s_idx]) + margin
    box_ok = (
        eligible_mask
        & (facts.maxx >= minx)
        & (facts.minx <= maxx)
        & (facts.maxy >= miny)
        & (facts.miny <= maxy)
    )
    box_ok[s_idx] = False
    subj_max = motion.max_speed[s_idx]
    if not np.isfinite(subj_max):
        return []
    base = np.flatnonzero(box_ok)
    if base.size == 0:
        return []
    subj_xy = facts.xy[s_idx]
    subj_valid = facts.valid_xy[s_idx]
    subj_speed = motion.speed[s_idx]
    vel_s = np.asarray(ctx.interp.vel[s_idx], dtype=np.float64)
    v_ok = np.isfinite(vel_s).all(axis=-1) & np.isfinite(subj_speed) & (subj_speed > 0.1)
    subj_dir = np.zeros((N_STEPS, 2), dtype=np.float64)
    subj_dir[v_ok, 0] = vel_s[v_ok, 0] / subj_speed[v_ok]
    subj_dir[v_ok, 1] = vel_s[v_ok, 1] / subj_speed[v_ok]
    dir_ok = v_ok
    both = (
        facts.valid_xy[base]
        & subj_valid[None, :]
        & dir_ok[None, :]
    )
    delta = facts.xy[base] - subj_xy[None, :, :]
    dirs = np.broadcast_to(subj_dir[None, :, :], delta.shape)
    lon = delta[:, :, 0] * dirs[:, :, 0] + delta[:, :, 1] * dirs[:, :, 1]
    lat = np.abs(
        delta[:, :, 0] * dirs[:, :, 1] - delta[:, :, 1] * dirs[:, :, 0]
    )
    near = (
        both
        & (lon >= -2.0)
        & (lon <= config.obstacle_lookahead_m + 5.0)
        & (lat <= config.screen_lateral_m)
    )
    near_any = np.any(near, axis=1)
    if not np.any(near_any):
        return []
    stat_here = np.asarray(stationary[base], dtype=bool)
    keep = near_any & stat_here
    slower = (
        both
        & near
        & np.isfinite(motion.speed[base])
        & np.isfinite(subj_speed[None, :])
        & (
            subj_speed[None, :]
            > motion.speed[base] + config.slower_margin_mps + 1e-9
        )
    )
    keep |= near_any & (~stat_here) & np.any(slower, axis=1)
    if stop_array.shape[0] and np.any(keep & stat_here):
        stat_rows = base[keep & stat_here]
        centers_s = centers[stat_rows]
        dx = centers_s[:, 0:1] - stop_array[None, :, 0]
        dy = centers_s[:, 1:2] - stop_array[None, :, 1]
        near_stop = np.any(dx * dx + dy * dy <= 40.0 * 40.0, axis=1)
        # Remove queued stationary vehicles near a stop line from the screen.
        if np.any(near_stop):
            remove = set(int(v) for v in stat_rows[near_stop].tolist())
            keep[keep & stat_here] = False
            if remove:
                kept: list[int] = []
                for v in base[keep].tolist():
                    if int(v) not in remove:
                        kept.append(int(v))
                return kept
    return [int(v) for v in base[keep].tolist()]


def _source_lane(ctx: ScenarioContext, subject: int) -> int:
    facts = agent_facts.agent_facts(ctx)
    motion = agent_facts.motion_facts(ctx)
    valid = facts.valid_xy[int(subject)]
    steps = np.flatnonzero(valid)
    if steps.size == 0:
        return -1
    step = int(steps[0])
    moving = steps[
        np.isfinite(motion.speed[int(subject), steps])
        & (motion.speed[int(subject), steps] > 1.0)
    ]
    if moving.size:
        step = int(moving[0])
    heading_val = float(ctx.interp.heading[int(subject), step])
    heading = heading_val if np.isfinite(heading_val) else None
    return agent_facts.nearest_lane_id(
        ctx, facts.xy[int(subject), step], heading
    )


def _stop_line_positions(
    ctx: ScenarioContext, path: LanePath, config: AvoidanceConfig
) -> tuple[float, ...]:
    """Arclengths on ``path`` of stop lines for its lanes."""
    scenario = ctx.scenario
    path_lanes = {int(v) for v in path.lane_ids}
    if not path_lanes:
        return ()
    pts = np.asarray(path.points, dtype=np.float64)
    if pts.shape[0] < 2:
        return ()
    positions: list[float] = []
    lateral_limit = float(config.stop_line_lateral_m)

    def add_point(raw: np.ndarray, lane_ids: set[int] | None = None) -> None:
        p = np.asarray(raw, dtype=np.float64).reshape(2)
        if not np.isfinite(p).all():
            return
        s_val, dist = geometry.polyline_project(pts, p)
        if not np.isfinite(s_val) or not np.isfinite(dist):
            return
        if float(dist) > lateral_limit:
            return
        if lane_ids is not None:
            lane_here = int(path.lane_at(float(s_val)))
            if lane_here not in lane_ids and lane_here not in path_lanes:
                return
        positions.append(float(s_val))

    for sign in scenario.map.stop_signs:
        sign_lanes = {int(v) for v in sign.lane_ids}
        if not (sign_lanes & path_lanes):
            continue
        add_point(sign.position)
    signals = scenario.signals
    for j, raw_lane in enumerate(np.asarray(signals.lane_ids).reshape(-1).tolist()):
        lid = int(raw_lane)
        if lid not in path_lanes:
            continue
        pt = np.asarray(signals.stop_point[j], dtype=np.float64)
        add_point(pt)
    positions.sort()
    return tuple(positions)


def _before_stop_line(
    ctx: ScenarioContext,
    path: LanePath,
    s_obstacle: float,
    stop_lines: tuple[float, ...],
    config: AvoidanceConfig,
) -> bool:
    if not np.isfinite(s_obstacle) or not stop_lines:
        return False
    for s_stop in stop_lines:
        gap = float(s_stop) - float(s_obstacle)
        if -0.5 <= gap <= config.stop_line_search_m:
            return True
    return False


def _smoothstep(u: float) -> float:
    x = min(1.0, max(0.0, float(u)))
    return x * x * (3.0 - 2.0 * x)


def _build_route(
    ctx: ScenarioContext,
    subject: int,
    obstacle: int,
    path: LanePath,
    subject_traj: np.ndarray,
    s_first: float,
    s_last: float,
    s_obstacle: float,
    d_obstacle: float,
    side_sign: float,
    observed_offset_m: float,
    config: AvoidanceConfig,
    observed_d_last: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Lane-following route that goes around the obstacle and returns."""
    agents = ctx.scenario.agents
    _ls, w_s = geometry.agent_size(agents, int(subject))
    length_o, w_o = geometry.agent_size(agents, int(obstacle))
    required = 0.5 * (float(w_s) + float(w_o)) + float(config.detour_clearance_m)
    detour = required + side_sign * float(d_obstacle)
    beside = None
    try:
        beside = path_beside(
            ctx,
            path,
            float(s_obstacle),
            "left" if side_sign > 0 else "right",
            follow=subject_traj if len(subject_traj) >= 2 else None,
        )
    except (ValueError, KeyError):
        beside = None
    if observed_offset_m > 0.0:
        detour = max(detour, float(observed_offset_m))
    elif beside is not None:
        detour = max(detour, float(beside.separation_m))
    detour = min(float(config.max_detour_m), max(0.5, float(detour)))

    half_len = 0.5 * float(length_o)
    full_start = float(s_obstacle) - half_len - float(config.detour_plateau_margin_m)
    full_end = float(s_obstacle) + half_len + float(config.detour_plateau_margin_m)
    ramp_start = full_start - float(config.detour_ramp_in_m)
    bump_end = full_end + float(config.detour_ramp_out_m)
    prep = path._prepared()
    total = float(prep.total)
    if not np.isfinite(total) or total <= 1e-6:
        pts = np.asarray(path.points, dtype=np.float64)
        return pts, float(s_obstacle), float(s_obstacle)
    s0 = max(0.0, min(float(s_first), ramp_start))
    if s0 >= full_start - 0.5:
        ramp_start = max(0.0, full_start - 2.0)
        s0 = min(float(s_first), ramp_start)
    s1 = min(
        total,
        max(
            float(s_last) + float(config.route_tail_m),
            bump_end + float(config.route_tail_m),
        ),
    )
    if s1 <= s0 + 1.0:
        s1 = min(total, s0 + max(2.0, float(length_o) + 5.0))
    if s1 <= s0:
        pts = np.asarray(path.points, dtype=np.float64)
        return pts, float(s_obstacle), float(s_obstacle)
    step = 1.0
    n = max(3, int(np.ceil((s1 - s0) / step)) + 1)
    ss = np.linspace(s0, s1, n)
    xy = geometry.prepared_sample_positions(prep, ss)
    tx, ty, ok = geometry.prepared_tangents(prep, ss)
    if not np.all(ok):
        for i in np.flatnonzero(~ok).tolist():
            j0 = max(0, i - 1)
            j1 = min(n - 1, i + 1)
            delta = xy[j1] - xy[j0]
            norm = float(np.hypot(delta[0], delta[1]))
            if norm > 1e-12:
                tx[i], ty[i] = delta[0] / norm, delta[1] / norm
    offsets = np.zeros(n, dtype=np.float64)
    for i, s_val in enumerate(ss.tolist()):
        if s_val <= ramp_start:
            f = 0.0
        elif s_val < full_start:
            f = _smoothstep((s_val - ramp_start) / max(1e-9, full_start - ramp_start))
        elif s_val <= full_end:
            f = 1.0
        elif s_val < bump_end:
            f = 1.0 - _smoothstep((s_val - full_end) / max(1e-9, bump_end - full_end))
        else:
            f = 0.0
        offsets[i] = side_sign * detour * f

    def offset_points(
        s_a: float, s_b: float, offset_fn
    ) -> np.ndarray:
        if s_b <= s_a + 1e-6:
            return np.zeros((0, 2), dtype=np.float64)
        nn = max(2, int(np.ceil((s_b - s_a) / 1.0)) + 1)
        s_vals = np.linspace(s_a, s_b, nn)
        p = geometry.prepared_sample_positions(prep, s_vals)
        t_x, t_y, good = geometry.prepared_tangents(prep, s_vals)
        if not np.all(good):
            for k in np.flatnonzero(~good).tolist():
                j0 = max(0, k - 1)
                j1 = min(nn - 1, k + 1)
                dv = p[j1] - p[j0]
                norm = float(np.hypot(dv[0], dv[1]))
                if norm > 1e-12:
                    t_x[k], t_y[k] = dv[0] / norm, dv[1] / norm
        out = p.copy()
        for k, s_val in enumerate(s_vals.tolist()):
            lat = float(offset_fn(s_val))
            out[k, 0] += -t_y[k] * lat
            out[k, 1] += t_x[k] * lat
        return out

    if observed_offset_m > 0.0 and subject_traj.shape[0] >= 2:
        # The observed part keeps the real trajectory, so the region with
        # another road user matches where the vehicle actually went.  Only the
        # unobserved continuation (or the return from an adjacent lane) is
        # constructed along the lane path.
        observed_pts = geometry.route_points(subject_traj)
        if observed_pts is None or observed_pts.shape[0] < 2:
            observed_pts = np.asarray(path.points, dtype=np.float64)
        last_side = (
            side_sign * float(observed_d_last)
            if observed_d_last is not None and np.isfinite(observed_d_last)
            else detour
        )
        if last_side < 0.2:
            last_side = 0.0
        if s_last >= full_end and abs(last_side) <= 0.5:
            # Already back in the lane: follow the lane for the rest of the
            # route horizon.
            tail = offset_points(
                float(s_last),
                min(total, float(s_last) + float(config.route_tail_m) + 5.0),
                lambda _s: 0.0,
            )
            combined = observed_pts
            if tail.shape[0]:
                combined = np.vstack([combined, tail[1:]])
            route_pts = geometry.route_points(combined)
        elif s_last >= full_end and abs(last_side) > 0.5:
            # Still in the adjacent lane after the obstacle: return to the
            # original lane over the ramp distance.
            ret_start = float(s_last)
            ret_end = min(total, ret_start + float(config.detour_ramp_out_m))
            side_start = side_sign * last_side
            start_lat = side_start
            ret = offset_points(
                ret_start,
                ret_end,
                lambda s_val: start_lat
                * (1.0 - _smoothstep((s_val - ret_start) / max(1e-9, ret_end - ret_start))),
            )
            tail = offset_points(
                ret_end,
                min(total, ret_end + float(config.route_tail_m) + 5.0),
                lambda _s: 0.0,
            )
            combined = observed_pts
            if ret.shape[0]:
                combined = np.vstack([combined, ret[1:]])
            if tail.shape[0]:
                combined = np.vstack([combined, tail[1:]])
            route_pts = geometry.route_points(combined)
        else:
            cont_start = max(float(s_last), float(s0))
            if cont_start < full_start:
                f0 = min(
                    1.0,
                    max(
                        0.0,
                        last_side / max(detour, 1e-9),
                    ),
                )

                def cont_offset(s_val: float) -> float:
                    if s_val < full_start:
                        u = (s_val - cont_start) / max(1e-9, full_start - cont_start)
                        f = f0 + (1.0 - f0) * _smoothstep(u)
                    elif s_val <= full_end:
                        f = 1.0
                    elif s_val < bump_end:
                        f = 1.0 - _smoothstep(
                            (s_val - full_end) / max(1e-9, bump_end - full_end)
                        )
                    else:
                        f = 0.0
                    return side_sign * detour * f
            else:
                def cont_offset(s_val: float) -> float:
                    if s_val <= full_end:
                        f = max(last_side / max(detour, 1e-9), 0.0)
                    elif s_val < bump_end:
                        f = max(last_side / max(detour, 1e-9), 0.0) * (
                            1.0
                            - _smoothstep(
                                (s_val - full_end)
                                / max(1e-9, bump_end - full_end)
                            )
                        )
                    else:
                        f = 0.0
                    return side_sign * detour * f

            cont = offset_points(cont_start, s1, cont_offset)
            combined = observed_pts
            if cont.shape[0]:
                combined = np.vstack([combined, cont[1:]])
            route_pts = geometry.route_points(combined)
        if route_pts is None or route_pts.shape[0] < 2:
            route_pts = observed_pts
        bump_from = max(float(ramp_start), float(s0))
        bump_to = min(float(bump_end), float(s1))
        if s_last >= full_end and abs(last_side) > 0.5:
            bump_to = min(total, float(s_last) + float(config.detour_ramp_out_m))
        return route_pts, bump_from, bump_to

    # Waiting behind the obstacle: construct the full detour and return.
    route_pts = xy.copy()
    route_pts[:, 0] += -ty * offsets
    route_pts[:, 1] += tx * offsets
    route_pts = geometry.route_points(route_pts)
    if route_pts is None or route_pts.shape[0] < 2:
        route_pts = np.asarray(path.points, dtype=np.float64)
    bump_from = max(float(ramp_start), float(s0))
    bump_to = min(float(bump_end), float(s1))
    return route_pts, bump_from, bump_to


def _path_locations(
    path: LanePath, agent: int, facts: agent_facts.AgentFacts
) -> tuple[np.ndarray, np.ndarray]:
    valid = facts.valid_xy[int(agent)]
    xy = facts.xy[int(agent)]
    s_o = np.full(N_STEPS, np.nan, dtype=np.float64)
    d_o = np.full(N_STEPS, np.nan, dtype=np.float64)
    if np.any(valid):
        s_vals, d_vals = path.locate(xy[valid])
        idx = np.flatnonzero(valid)
        s_o[idx] = s_vals
        d_o[idx] = d_vals
    return s_o, d_o


def _locate_steps(
    path: LanePath,
    agent: int,
    facts: agent_facts.AgentFacts,
    steps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Locate one agent on the path only at ``steps`` (used per swing)."""
    s_o = np.full(N_STEPS, np.nan, dtype=np.float64)
    d_o = np.full(N_STEPS, np.nan, dtype=np.float64)
    valid = facts.valid_xy[int(agent), steps]
    if np.any(valid):
        chosen = steps[valid]
        s_vals, d_vals = path.locate(facts.xy[int(agent), chosen])
        s_o[chosen] = s_vals
        d_o[chosen] = d_vals
    finite = np.isfinite(s_o) & np.isfinite(d_o)
    return s_o, d_o, finite


def _obstacle_geometry(
    ctx: ScenarioContext,
    obstacle: int,
    path: LanePath,
    stationary: bool,
    steps: np.ndarray,
    facts: agent_facts.AgentFacts | None = None,
    cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    if facts is None:
        facts = agent_facts.agent_facts(ctx)
    if cache is not None and int(obstacle) in cache:
        s_o, d_o = cache[int(obstacle)]
    elif cache is not None:
        s_o, d_o = _path_locations(path, int(obstacle), facts)
        cache[int(obstacle)] = (s_o, d_o)
    else:
        s_o, d_o = _path_locations(path, int(obstacle), facts)
    finite = np.isfinite(s_o) & np.isfinite(d_o)
    if stationary:
        chosen = finite & np.isin(np.arange(N_STEPS), steps)
        if not np.any(chosen):
            chosen = finite
        s_ref = float(np.median(s_o[chosen])) if np.any(chosen) else float("nan")
        d_ref = float(np.median(d_o[chosen])) if np.any(chosen) else float("nan")
    else:
        step = int(steps[len(steps) // 2]) if len(steps) else 0
        if finite[step]:
            s_ref = float(s_o[step])
            d_ref = float(d_o[step])
        else:
            candidates = np.flatnonzero(finite & np.isin(np.arange(N_STEPS), steps))
            if candidates.size:
                s_ref = float(np.median(s_o[candidates]))
                d_ref = float(np.median(d_o[candidates]))
            else:
                s_ref = float("nan")
                d_ref = float("nan")
    return s_o, d_o, s_ref, d_ref


def _d_at(d_arr: np.ndarray, t: int, lo: int) -> float | None:
    hi = min(N_STEPS - 1, max(int(t), int(lo)))
    if 0 <= hi < N_STEPS and np.isfinite(d_arr[hi]):
        return float(d_arr[hi])
    start = min(max(0, int(lo)), N_STEPS - 1)
    for k in range(hi, start - 1, -1):
        if np.isfinite(d_arr[k]):
            return float(d_arr[k])
    for k in range(start, hi + 1):
        if np.isfinite(d_arr[k]):
            return float(d_arr[k])
    return None


def _find_lateral_avoidances(
    ctx: ScenarioContext,
    subject: int,
    path: LanePath,
    xy: np.ndarray,
    s_arr: np.ndarray,
    d_arr: np.ndarray,
    valid_steps: np.ndarray,
    candidates: list[int],
    stationary: np.ndarray,
    speeds: np.ndarray,
    config: AvoidanceConfig,
) -> list[Avoidance]:
    swings = heading_swings(ctx, subject, path)
    if not swings:
        return []
    facts = agent_facts.agent_facts(ctx)
    gap_steps = max(1, int(round(config.return_gap_s / DT)))
    consumed: set[int] = set()
    out: list[Avoidance] = []
    stop_lines: tuple[float, ...] | None = None
    traj_valid = np.isfinite(xy).all(axis=-1)
    traj = xy[traj_valid]
    if traj.shape[0] < 2:
        return []
    for i, swing in enumerate(swings):
        if i in consumed:
            continue
        side = swing.side
        side_sign = 1.0 if side == "left" else -1.0
        t_start = int(swing.t_start)
        if not (0 <= t_start < N_STEPS):
            continue
        if not np.isfinite(d_arr[t_start]):
            near = np.flatnonzero(
                np.isfinite(d_arr)
                & (np.arange(N_STEPS) >= t_start)
                & np.isin(np.arange(N_STEPS), valid_steps)
            )
            if near.size == 0:
                continue
            t_start = int(near[0])
        return_index: int | None = None
        if i + 1 < len(swings) and (i + 1) not in consumed:
            nxt = swings[i + 1]
            if (
                nxt.side != side
                and nxt.t_start >= swing.t_start
                and nxt.t_start <= swing.t_end + gap_steps
            ):
                d0 = _d_at(d_arr, t_start, t_start)
                d1 = _d_at(d_arr, int(swing.t_end), t_start)
                d2 = _d_at(d_arr, int(nxt.t_end), int(nxt.t_start))
                if d0 is not None and d1 is not None and d2 is not None:
                    outward_shift = side_sign * (d1 - d0)
                    return_shift = side_sign * (d1 - d2)
                    if (
                        outward_shift > 0.4
                        and return_shift > 0.4 * outward_shift
                        and abs(d2 - d0) < 0.65 * abs(d1 - d0)
                    ):
                        return_index = i + 1
        if return_index is not None:
            episode_end = int(swings[return_index].t_end)
            t_return = episode_end
        else:
            if bool(swing.end_observed):
                episode_end = int(swing.t_end)
            else:
                episode_end = int(valid_steps[-1])
                if episode_end < int(swing.t_start):
                    episode_end = int(valid_steps[-1])
            t_return = None
        episode_end = min(N_STEPS - 1, max(t_start, episode_end))
        steps = valid_steps[
            (valid_steps >= t_start) & (valid_steps <= episode_end)
        ]
        if steps.size < 2:
            continue
        steps = steps[np.isfinite(d_arr[steps]) & np.isfinite(s_arr[steps])]
        if steps.size < 2:
            continue
        d_vals = d_arr[steps]
        q_vals = side_sign * d_vals
        d_origin = float(d_arr[t_start]) if np.isfinite(d_arr[t_start]) else float(d_vals[0])
        baseline = side_sign * d_origin
        peak_pos = int(np.argmax(q_vals))
        peak_step = int(steps[peak_pos])
        peak_q = float(q_vals[peak_pos])
        shift = peak_q - baseline
        max_abs = float(np.max(np.abs(d_vals)))
        if shift < config.min_offset_m - 1e-9 or max_abs < config.min_offset_m - 1e-9:
            continue
        s_peak = float(s_arr[peak_step])
        # Cutting the inside of a corner changes the vehicle's own heading far
        # more than a lane-changing swerve does; such movements are not
        # obstacle avoidances.
        headings = np.asarray(ctx.interp.heading[subject], dtype=np.float64)
        h_ep = headings[steps]
        h_ep = h_ep[np.isfinite(h_ep)]
        if h_ep.size >= 2:
            unwrapped = np.unwrap(h_ep)
            turn = float(np.max(np.abs(unwrapped - unwrapped[0])))
            if turn > np.deg2rad(config.max_own_turn_deg) + 1e-9:
                continue

        lookback = int(round(0.5 / DT))
        probe = valid_steps[
            (valid_steps >= max(0, t_start - lookback))
            & (valid_steps <= episode_end)
        ]
        if probe.size == 0:
            continue
        subject_speed = speeds[subject]
        window_speed = probe[
            np.isfinite(subject_speed[probe])
        ]
        if window_speed.size == 0:
            continue
        best_obstacle: int | None = None
        best_data: tuple[int, np.ndarray, np.ndarray, float, float] | None = None
        probe_xy_s = xy[probe]
        motion_vel = np.asarray(ctx.interp.vel[subject], dtype=np.float64)
        ordered: list[tuple[float, int]] = []
        for other in candidates:
            both_mask = facts.valid_xy[other, probe]
            if not bool(np.any(both_mask)):
                continue
            raw_delta = facts.xy[other, probe][both_mask] - probe_xy_s[both_mask]
            raw_dist = np.hypot(raw_delta[:, 0], raw_delta[:, 1])
            min_raw = float(np.min(raw_dist))
            if min_raw > float(config.obstacle_lookahead_m + 20.0):
                continue
            is_stat = bool(stationary[other])
            if not is_stat:
                obs_speed = speeds[other]
                both = probe[
                    np.isfinite(obs_speed[probe]) & np.isfinite(subject_speed[probe])
                ]
                if both.size == 0 or not bool(
                    np.any(
                        subject_speed[both]
                        > obs_speed[both] + config.slower_margin_mps + 1e-9
                    )
                ):
                    continue
            svel = motion_vel[probe][both_mask]
            ssp = speeds[subject, probe][both_mask]
            moving_ok = np.isfinite(ssp) & (ssp > 0.1) & np.isfinite(svel).all(axis=1)
            if bool(np.any(moving_ok)):
                rd = raw_delta[moving_ok]
                sv = svel[moving_ok] / ssp[moving_ok, None]
                lon_raw = rd[:, 0] * sv[:, 0] + rd[:, 1] * sv[:, 1]
                lat_raw = np.abs(rd[:, 0] * sv[:, 1] - rd[:, 1] * sv[:, 0])
                raw_ok = (
                    (lon_raw >= -2.0)
                    & (lon_raw <= config.obstacle_lookahead_m + 5.0)
                    & (lat_raw <= config.obstacle_lateral_m + 1.0)
                )
                if not bool(np.any(raw_ok)):
                    continue
            ordered.append((min_raw, int(other)))
        ordered.sort(key=lambda item: (item[0], item[1]))
        for _raw_dist, other in ordered:
            is_stat = bool(stationary[other])
            s_o, d_o, finite = _locate_steps(path, other, facts, probe)
            probe_finite = np.isfinite(s_arr[probe]) & finite[probe]
            if not bool(np.any(probe_finite)):
                continue
            probe_steps_finite = probe[probe_finite]
            if is_stat:
                s_ref = float(np.median(s_o[probe[finite[probe]]]))
                d_ref = float(np.median(d_o[probe[finite[probe]]]))
            else:
                mid_step = int(probe[len(probe) // 2])
                if finite[mid_step]:
                    s_ref = float(s_o[mid_step])
                    d_ref = float(d_o[mid_step])
                else:
                    s_ref = float(np.median(s_o[probe_steps_finite]))
                    d_ref = float(np.median(d_o[probe_steps_finite]))
            if not np.isfinite(s_ref) or not np.isfinite(d_ref):
                continue
            if abs(float(d_ref)) > config.obstacle_lateral_m + 1e-9:
                continue
            ahead_vals = s_o[probe_steps_finite] - s_arr[probe_steps_finite]
            lateral_vals = np.abs(d_o[probe_steps_finite])
            good_ahead = ahead_vals[
                (ahead_vals >= 0.0)
                & (ahead_vals <= config.obstacle_lookahead_m + 1e-9)
                & (lateral_vals <= config.obstacle_lateral_m + 1e-9)
            ]
            if good_ahead.size == 0:
                continue
            if is_stat:
                if stop_lines is None:
                    stop_lines = _stop_line_positions(ctx, path, config)
                if _before_stop_line(ctx, path, s_ref, stop_lines, config):
                    continue
            best_obstacle = int(other)
            best_data = (int(other), s_o, d_o, s_ref, d_ref)
            break
        if best_obstacle is None or best_data is None:
            continue
        _obstacle, _s_o, _d_o, s_ref, d_ref = best_data
        s_first = float(s_arr[valid_steps[0]])
        s_last = float(s_arr[valid_steps[-1]])
        if not (np.isfinite(s_first) and np.isfinite(s_last)):
            finite_s = s_arr[valid_steps][np.isfinite(s_arr[valid_steps])]
            if finite_s.size == 0:
                continue
            s_first = float(np.min(finite_s))
            s_last = float(np.max(finite_s))
        if return_index is not None:
            consumed.add(return_index)
        observed_offset = float(max(0.0, peak_q - 0.0))
        route, bump_from, bump_to = _build_route(
            ctx,
            subject,
            best_obstacle,
            path,
            traj,
            s_first,
            s_last,
            s_ref,
            d_ref,
            side_sign,
            observed_offset,
            config,
            observed_d_last=_d_at(d_arr, int(steps[-1]), int(steps[0])),
        )
        doubts: list[str] = []
        if return_index is None:
            d_end = float(d_arr[int(steps[-1])])
            if abs(d_end - d_origin) > 0.5 * config.min_offset_m and abs(d_end) >= 0.5 * config.min_offset_m:
                doubts.append("moved_to_adjacent_lane")
            if not bool(swing.end_observed):
                doubts.append("end_not_observed")
        else:
            if not bool(swing.end_observed):
                doubts.append("end_not_observed")
        if not bool(swing.start_observed):
            doubts.append("start_not_observed")
        excursion_steps = tuple(
            int(t)
            for t in steps.tolist()
            if side_sign * float(d_arr[int(t)]) >= config.min_offset_m - 1e-9
        )
        if not excursion_steps:
            excursion_steps = tuple(int(t) for t in steps.tolist())
        out.append(
            Avoidance(
                agent=int(subject),
                obstacle=int(best_obstacle),
                stage=AvoidanceStage.AVOIDED,
                side=side,
                t_start=int(t_start),
                t_peak=int(peak_step),
                t_end=int(steps[-1]),
                t_return=None if t_return is None else int(t_return),
                max_offset_m=float(max_abs),
                lane_id=int(path.lane_at(s_peak)),
                base_path=path,
                route=route,
                bump_s_from=float(bump_from),
                bump_s_to=float(bump_to),
                peak_s=float(s_peak),
                steps=excursion_steps,
                intent_source=IntentSource.OBSERVED,
                doubts=tuple(dict.fromkeys(doubts)),
            )
        )
    return out


def _waiting_avoidances(
    ctx: ScenarioContext,
    subject: int,
    path: LanePath,
    xy: np.ndarray,
    s_arr: np.ndarray,
    d_arr: np.ndarray,
    valid_steps: np.ndarray,
    candidates: list[int],
    stationary: np.ndarray,
    speeds: np.ndarray,
    already: list[Avoidance],
    config: AvoidanceConfig,
) -> list[Avoidance]:
    used = {a.obstacle for a in already}
    stat_candidates = [o for o in candidates if bool(stationary[o]) and o not in used]
    if not stat_candidates:
        return []
    subject_speed = speeds[subject]
    low_mask = (
        np.isfinite(subject_speed)
        & (subject_speed <= config.wait_speed_mps + 1e-9)
    )
    wait_min_steps = max(1, int(round(config.wait_min_s / DT)))
    if not any(
        b - a + 1 >= wait_min_steps
        for a, b in geometry.true_runs(low_mask)
    ):
        return []
    stop_lines = _stop_line_positions(ctx, path, config)
    facts = agent_facts.agent_facts(ctx)
    geo_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    finite_steps = valid_steps[np.isfinite(xy[valid_steps]).all(axis=-1)]
    traj = xy[finite_steps]
    if traj.shape[0] < 2:
        return []
    best: tuple[float, int, tuple[int, int], float, float] | None = None
    low_steps = valid_steps[low_mask[valid_steps]]
    for other in stat_candidates:
        if low_steps.size:
            obs_pts = facts.xy[other, low_steps]
            obs_ok = facts.valid_xy[other, low_steps]
            if bool(np.any(obs_ok)):
                delta = obs_pts[obs_ok] - xy[low_steps[obs_ok]]
                if float(np.min(np.hypot(delta[:, 0], delta[:, 1]))) > (
                    config.obstacle_lookahead_m + 20.0
                ):
                    continue
        s_o, d_o, s_ref, d_ref = _obstacle_geometry(
            ctx, other, path, True, valid_steps, facts, geo_cache
        )
        if not np.isfinite(s_ref) or not np.isfinite(d_ref):
            continue
        if abs(float(d_ref)) > config.obstacle_lateral_m + 1e-9:
            continue
        if _before_stop_line(ctx, path, s_ref, stop_lines, config):
            continue
        behind = (
            np.isfinite(s_o) & np.isfinite(d_o) & np.isfinite(s_arr)
            & (np.abs(d_o) <= config.obstacle_lateral_m + 1e-9)
            & ((s_o - s_arr) >= 0.0)
            & ((s_o - s_arr) <= config.obstacle_lookahead_m + 1e-9)
        )
        # The subject must never have got past this obstacle.
        passed = np.isfinite(s_o) & np.isfinite(s_arr) & (s_arr > s_o + 1.0)
        if bool(np.any(passed & valid_steps_mask(valid_steps))):
            continue
        low = (
            np.isfinite(subject_speed)
            & (subject_speed <= config.wait_speed_mps + 1e-9)
        )
        wait_mask = behind & low
        runs = geometry.true_runs(wait_mask)
        for a, b in runs:
            if b - a + 1 < wait_min_steps:
                continue
            gap_vals = (s_o - s_arr)[a : b + 1]
            gap_vals = gap_vals[np.isfinite(gap_vals)]
            if gap_vals.size == 0:
                continue
            gap = float(np.min(gap_vals))
            key = (-(b - a + 1), gap, other)
            if best is None or key < (
                -(best[2][1] - best[2][0] + 1),
                best[3],
                best[1],
            ):
                best = (key[0], other, (int(a), int(b)), gap, float(d_ref))
    if best is None:
        return []
    _dur, other, (a, b), _gap, d_ref = best
    s_o, _d_o, s_ref, d_ref = _obstacle_geometry(
        ctx, other, path, True, valid_steps, facts, geo_cache
    )
    s_first = float(s_arr[valid_steps[0]])
    s_last = float(s_arr[valid_steps[-1]])
    finite_s = s_arr[valid_steps][np.isfinite(s_arr[valid_steps])]
    if not np.isfinite(s_first) and finite_s.size:
        s_first = float(np.min(finite_s))
    if not np.isfinite(s_last) and finite_s.size:
        s_last = float(np.max(finite_s))
    if not np.isfinite(s_first) or not np.isfinite(s_last) or not np.isfinite(s_ref):
        return []
    agents = ctx.scenario.agents
    _ls, w_s = geometry.agent_size(agents, int(subject))
    _lo, w_o = geometry.agent_size(agents, int(other))
    required = 0.5 * (float(w_s) + float(w_o)) + float(config.detour_clearance_m)
    prep = path._prepared()
    tx, ty, ok_t = geometry.prepared_tangents(prep, np.asarray([s_ref]))
    if ok_t[0]:
        p_at = geometry.prepared_sample_positions(prep, np.asarray([s_ref]))[0]
        left_clear, right_clear = narrow_sections.road_edge_distances(
            ctx, p_at, np.array([tx[0], ty[0]], dtype=np.float64)
        )
    else:
        left_clear = right_clear = float("inf")
    left_score = left_clear - (required + float(d_ref))
    right_score = right_clear - (required - float(d_ref))
    left_score = left_score if np.isfinite(left_score) else -1e9
    right_score = right_score if np.isfinite(right_score) else -1e9
    side_sign = 1.0 if left_score >= right_score else -1.0
    side = "left" if side_sign > 0 else "right"
    route, bump_from, bump_to = _build_route(
        ctx,
        subject,
        other,
        path,
        traj,
        s_first,
        s_last,
        s_ref,
        d_ref,
        side_sign,
        0.0,
        config,
    )
    wait_steps = tuple(range(int(a), int(b) + 1))
    d_vals = d_arr[np.asarray(wait_steps, dtype=np.int64)]
    d_vals = d_vals[np.isfinite(d_vals)]
    max_offset = float(np.max(np.abs(d_vals))) if d_vals.size else 0.0
    lane_ref = int(path.lane_at(float(s_last)))
    return [
        Avoidance(
            agent=int(subject),
            obstacle=int(other),
            stage=AvoidanceStage.WAITING,
            side=side,
            t_start=int(a),
            t_peak=None,
            t_end=int(b),
            t_return=None,
            max_offset_m=max_offset,
            lane_id=lane_ref,
            base_path=path,
            route=route,
            bump_s_from=float(bump_from),
            bump_s_to=float(bump_to),
            peak_s=float(s_ref),
            steps=wait_steps,
            intent_source=IntentSource.INFERRED,
            doubts=("waiting_behind_obstacle",),
        )
    ]


def valid_steps_mask(valid_steps: np.ndarray) -> np.ndarray:
    mask = np.zeros(N_STEPS, dtype=bool)
    mask[np.asarray(valid_steps, dtype=np.int64)] = True
    return mask


def find_avoidances(
    ctx: ScenarioContext,
    agent: int,
    config: AvoidanceConfig = DEFAULT_CONFIG,
) -> list[Avoidance]:
    """All obstacle avoidances and waiting states of ``agent``."""
    idx = int(agent)
    n = len(ctx.scenario.agents.ids)
    if not (0 <= idx < n):
        return []

    def compute() -> list[Avoidance]:
        if int(ctx.scenario.agents.types[idx]) != int(AgentType.VEHICLE):
            return []
        (
            facts,
            eligible_mask,
            stationary,
            motion,
            centers,
            stop_array,
        ) = _scene_obstacles(ctx)
        candidates = _plausible_obstacles(
            ctx,
            idx,
            config,
            facts,
            eligible_mask,
            stationary,
            motion,
            centers,
            stop_array,
        )
        if not candidates:
            return []
        interp = ctx.interp
        valid = np.asarray(interp.valid[idx], dtype=bool)
        xy = np.asarray(interp.xy[idx], dtype=np.float64)
        valid_steps = np.flatnonzero(valid & np.isfinite(xy).all(axis=-1))
        if valid_steps.size < 2:
            return []
        lane_id = _source_lane(ctx, idx)
        if lane_id < 0:
            return []
        path = lane_path(ctx, int(lane_id), follow=None, back_m=0.0, ahead_m=100.0)
        lanes_map = ctx.scenario.map.lanes
        branches = path.lane_ids and any(
            len(lanes_map[int(lid)].exit_lanes) > 1
            or len(lanes_map[int(lid)].entry_lanes) > 1
            for lid in path.lane_ids
            if int(lid) in lanes_map
        )
        if branches:
            headings_obs = np.asarray(
                ctx.interp.heading[int(idx)], dtype=np.float64
            )[valid_steps]
            headings_obs = headings_obs[np.isfinite(headings_obs)]
            heading_span = (
                float(
                    np.max(
                        np.abs(
                            np.unwrap(headings_obs) - np.unwrap(headings_obs)[0]
                        )
                    )
                )
                if headings_obs.size >= 2
                else 0.0
            )
            if heading_span > np.deg2rad(25.0):
                traj = np.ascontiguousarray(xy[valid_steps], dtype=np.float64)
                path = lane_path(
                    ctx,
                    int(lane_id),
                    follow=traj,
                    back_m=0.0,
                    ahead_m=100.0,
                )
        if not path.lane_ids or len(path.points) < 2:
            return []
        s_vals = np.full(N_STEPS, np.nan, dtype=np.float64)
        d_vals = np.full(N_STEPS, np.nan, dtype=np.float64)
        s_sub, d_sub = path.locate(xy[valid_steps])
        s_vals[valid_steps] = s_sub
        d_vals[valid_steps] = d_sub
        finite = np.isfinite(s_vals) & np.isfinite(d_vals)
        if int(np.count_nonzero(finite & valid)) < 2:
            return []
        speeds = motion.speed
        finite_d = d_vals[valid_steps]
        finite_d = finite_d[np.isfinite(finite_d)]
        lateral_range = (
            float(np.max(finite_d) - np.min(finite_d))
            if finite_d.size >= 2
            else 0.0
        )
        if lateral_range >= config.min_offset_m - 1e-9:
            out = _find_lateral_avoidances(
                ctx,
                idx,
                path,
                xy,
                s_vals,
                d_vals,
                valid_steps,
                candidates,
                stationary,
                speeds,
                config,
            )
        else:
            out = []
        stat_left = [
            o
            for o in candidates
            if bool(stationary[o]) and o not in {a.obstacle for a in out}
        ]
        subject_speed_arr = speeds[idx]
        low_steps = (
            np.isfinite(subject_speed_arr)
            & (subject_speed_arr <= config.wait_speed_mps + 1e-9)
            & valid
        )
        min_wait = max(1, int(round(config.wait_min_s / DT)))
        has_wait = any(
            b - a + 1 >= min_wait for a, b in geometry.true_runs(low_steps)
        )
        if stat_left and has_wait:
            out.extend(
                _waiting_avoidances(
                    ctx,
                    idx,
                    path,
                    xy,
                    s_vals,
                    d_vals,
                    valid_steps,
                    candidates,
                    stationary,
                    speeds,
                    out,
                    config,
                )
            )
        return out

    return ctx.memo(
        ("maneuvers.avoidances", idx, config),
        compute,
    )


__all__ = [
    "Avoidance",
    "AvoidanceConfig",
    "AvoidanceStage",
    "DEFAULT_CONFIG",
    "find_avoidances",
]
