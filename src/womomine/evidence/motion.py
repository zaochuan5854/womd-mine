"""How one agent moved (speed_phases) and what explains it without an opponent.

Everything here depends on a single agent (and its route), so it is cached in
``ctx.memo`` and reused for every opponent the agent is paired with.  Speeds,
decelerations and waiting come from :mod:`womomine.speed_phases`; the
opponent-free reference motion comes from :mod:`womomine.free_motion`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from womomine import free_motion, geometry, speed_phases
from womomine.context import ScenarioContext
from womomine.geometry import true_runs
from womomine.signals import SignalSource
from womomine.speed_phases import PhaseKind, SpeedPhase
from womomine.types import AgentType, SignalState

from .passage import _memo, agent_route, route_projection
from .types import N_STEPS, EvidenceConfig, RejectionReason


@dataclass(frozen=True)
class PhaseProfile:
    """Fitted speed and acceleration at each step, built from speed_phases."""

    agent: int
    phases: tuple[SpeedPhase, ...]
    speed: np.ndarray  # (91,) m/s from the fitted phases; NaN where unobserved
    accel: np.ndarray  # (91,) m/s^2 of the phase covering the step
    valid: np.ndarray  # (91,) bool
    low: np.ndarray  # below the agent type's wait/slow threshold
    stopped: np.ndarray  # below stop threshold
    slowing: np.ndarray  # inside a SLOWING phase


@dataclass(frozen=True)
class FreeProfile:
    """Free motion sampled every step from ``t0`` (times are t0 + index)."""

    t0: int
    s: np.ndarray  # m travelled from t0
    v: np.ndarray  # m/s
    curve_limited: np.ndarray  # bool
    fallback_speed_mps: float | None = None


@dataclass(frozen=True)
class AgentMotion:
    """Per-step facts of one agent; all arrays have shape (91,)."""

    agent: int
    valid: np.ndarray
    speed: np.ndarray  # fitted speed from speed_phases, not raw velocity
    accel: np.ndarray  # fitted phase acceleration, negative while braking
    phases: tuple[SpeedPhase, ...]
    low: np.ndarray
    braking: np.ndarray  # inside a SLOWING phase
    causes: dict[RejectionReason, np.ndarray]
    # Per other vehicle explaining steps as a followed leader, and which of
    # those steps are same-lane following (not merge/crossing adjustment).
    leader_masks: dict[int, np.ndarray]
    leader_same_lane: dict[int, np.ndarray]
    raw_red: np.ndarray


def _wait_speed_threshold(agent_type: int, cfg: EvidenceConfig) -> float:
    # The spec's low-speed state is < 2 m/s for every road-user type; pedestrian
    # waiting is decided by the free-walk comparison, not by this threshold.
    return cfg.slow_speed_mps


def phase_profile(ctx: Any, agent: int) -> PhaseProfile:
    """Fitted speed-phase profile of ``agent``, cached per scene."""
    key = ("evidence.phase_profile", int(agent))

    def compute() -> PhaseProfile:
        agent_i = int(agent)
        phases = tuple(speed_phases.speed_phases(ctx, agent_i))
        interp = ctx.interp
        valid = np.asarray(interp.valid[agent_i], dtype=bool)
        speed = np.full(N_STEPS, np.nan, dtype=np.float64)
        accel = np.full(N_STEPS, np.nan, dtype=np.float64)
        slowing = np.zeros(N_STEPS, dtype=bool)
        for phase in phases:
            a = max(0, int(phase.t_start))
            b = min(N_STEPS - 1, int(phase.t_end))
            if b < a:
                continue
            if phase.kind == PhaseKind.STOPPED:
                vals = np.zeros(b - a + 1, dtype=np.float64)
            elif b == a:
                vals = np.array([phase.v_start], dtype=np.float64)
            else:
                vals = np.linspace(float(phase.v_start), float(phase.v_end), b - a + 1)
            speed[a : b + 1] = vals
            accel[a : b + 1] = float(phase.accel)
            if phase.kind == PhaseKind.SLOWING:
                slowing[a : b + 1] = True
        agent_type = int(ctx.scenario.agents.types[agent_i])
        cfg = EvidenceConfig()
        valid_speed = valid & np.isfinite(speed)
        # Use the configured thresholds later through masks built in agent_motion;
        # this default profile is cached independent of a caller's config.
        low_thr = _wait_speed_threshold(agent_type, cfg)
        return PhaseProfile(
            agent=agent_i,
            phases=phases,
            speed=speed,
            accel=accel,
            valid=valid_speed,
            low=valid_speed & (speed < low_thr),
            stopped=valid_speed & (speed < cfg.stop_speed_mps),
            slowing=slowing,
        )

    return _memo(ctx, key, compute)


def _pedestrian_free_walk_speed(ctx: Any, agent: int, cfg: EvidenceConfig) -> float:
    profile = phase_profile(ctx, agent)
    speeds: list[float] = []
    for phase in profile.phases:
        if phase.kind in (PhaseKind.STEADY, PhaseKind.SPEEDING_UP, PhaseKind.SLOWING):
            for value in (phase.v_start, phase.v_end):
                if np.isfinite(value) and value > 0.1:
                    speeds.append(float(value))
    if speeds:
        value = float(np.percentile(speeds, 75))
        return float(np.clip(value, cfg.walk_stopped_mps + 0.3, 2.5))
    return float(cfg.pedestrian_default_speed_mps)


def free_profile(
    ctx: Any,
    agent: int,
    route_pts: np.ndarray | None,
    t0: int,
    horizon_s: float = 10.0,
    cfg: EvidenceConfig = None,
) -> FreeProfile | None:
    """Opponent-free motion from ``t0`` along the agent route, cached per scene."""
    if cfg is None:
        cfg = EvidenceConfig()
    route = route_pts
    if route is None:
        route = agent_route(ctx, agent)
    if route is None or route.shape[0] < 2:
        return None
    t0 = int(max(0, min(N_STEPS - 1, int(t0))))
    horizon_s = max(0.1, float(horizon_s))
    key = (
        "evidence.free_profile",
        int(agent),
        route,
        t0,
        round(horizon_s, 3),
        int(ctx.scenario.agents.types[agent]),
        cfg,
    )

    def compute() -> FreeProfile | None:
        prof = phase_profile(ctx, int(agent))
        finite_steps = np.flatnonzero(prof.valid)
        if finite_steps.size:
            sel = finite_steps[finite_steps <= t0]
            t_state = int(sel[-1]) if sel.size else int(finite_steps[0])
            v0 = float(prof.speed[t_state])
            if not np.isfinite(v0):
                v0 = 0.0
        else:
            v0 = 0.0
        n = max(1, int(np.floor(horizon_s / cfg.dt + 1e-9)) + 1)
        agent_type = int(ctx.scenario.agents.types[int(agent)])
        if agent_type == int(AgentType.PEDESTRIAN):
            walk = _pedestrian_free_walk_speed(ctx, int(agent), cfg)
            target = walk if v0 < walk else v0
            target = max(target, cfg.walk_stopped_mps + 0.1)
            times = np.arange(n, dtype=np.float64) * cfg.dt
            accel = cfg.pedestrian_free_accel_mps2 if v0 < target else 0.0
            if accel > 0.0:
                t_to_target = (target - v0) / accel
                v = np.where(times <= t_to_target, v0 + accel * times, target)
                s = np.where(
                    times <= t_to_target,
                    v0 * times + 0.5 * accel * times * times,
                    (v0 * t_to_target + 0.5 * accel * t_to_target * t_to_target)
                    + target * (times - t_to_target),
                )
            else:
                v = np.full(n, target, dtype=np.float64)
                s = target * times
            return FreeProfile(
                t0=t0,
                s=np.maximum(s, 0.0),
                v=np.maximum(v, 0.0),
                curve_limited=np.zeros(n, dtype=bool),
                fallback_speed_mps=target,
            )
        motion = free_motion.free_motion(ctx, int(agent), route, t0, horizon_s=horizon_s)
        return FreeProfile(
            t0=t0,
            s=np.asarray(motion.s, dtype=np.float64),
            v=np.asarray(motion.v, dtype=np.float64),
            curve_limited=np.asarray(motion.curve_limited, dtype=bool),
        )

    return _memo(ctx, key, compute)


def _agent_lanes(ctx: Any, agent: int) -> list[int]:
    lanes: list[int] = []
    track_fn = getattr(ctx, "lane_track", None)
    track = None
    if callable(track_fn):
        try:
            track = track_fn(int(agent))
        except Exception:
            track = None
    if track is not None:
        for lid, _a, _b in getattr(track, "sequence", []) or []:
            lid = int(lid)
            if lid >= 0 and lid not in lanes:
                lanes.append(lid)
        arr = getattr(track, "lane_id", None)
        if arr is not None:
            for lid in np.asarray(arr).reshape(-1).tolist():
                lid = int(lid)
                if lid >= 0 and lid not in lanes:
                    lanes.append(lid)
    future = getattr(ctx, "future_paths", None)
    if callable(future):
        interp = ctx.interp
        finite = np.asarray(interp.valid[int(agent)], dtype=bool) & np.isfinite(
            interp.xy[int(agent)]
        ).all(axis=-1)
        steps = np.flatnonzero(finite)
        if steps.size:
            try:
                cands = future(int(agent), int(steps[-1])) or []
            except Exception:
                cands = []
            for cand in cands:
                for lid in getattr(cand, "lane_ids", []) or []:
                    lid = int(lid)
                    if lid >= 0 and lid not in lanes and lid in ctx.scenario.map.lanes:
                        lanes.append(lid)
    return lanes


def _recorded_signal_series(ctx: Any, lane_id: int) -> np.ndarray:
    """(91,) bool: recorded red/yellow on this lane (imputed states ignored)."""
    key = ("evidence.recorded_signal", int(lane_id))

    def compute() -> np.ndarray:
        out = np.zeros(N_STEPS, dtype=bool)
        view = getattr(ctx, "signal_view", None)
        if view is None:
            return out
        bad = {
            int(SignalState.STOP),
            int(SignalState.ARROW_STOP),
            int(SignalState.CAUTION),
            int(SignalState.ARROW_CAUTION),
            int(SignalState.FLASHING_STOP),
            int(SignalState.FLASHING_CAUTION),
        }
        for t in range(N_STEPS):
            try:
                state, source = view.get(int(lane_id), t)
            except Exception:
                continue
            if source == SignalSource.RECORDED and int(state) in bad:
                out[t] = True
        return out

    return _memo(ctx, key, compute)


def _signal_lane_stop_point(ctx: Any, lane_id: int) -> np.ndarray | None:
    scenario = ctx.scenario
    signals = getattr(scenario, "signals", None)
    if signals is not None and len(getattr(signals, "lane_ids", [])):
        for idx, lid in enumerate(np.asarray(signals.lane_ids).reshape(-1).tolist()):
            if int(lid) != int(lane_id):
                continue
            pt = np.asarray(signals.stop_point[idx], dtype=np.float64).reshape(2)
            if np.isfinite(pt).all():
                return pt
            break
    lane = scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return None
    pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0 or not np.isfinite(pts).all():
        return None
    is_intersection = False
    graph = getattr(ctx, "lane_graph", None)
    if graph is not None:
        try:
            is_intersection = bool(graph.is_intersection_lane(int(lane_id)))
        except Exception:
            is_intersection = False
    return pts[0].copy() if is_intersection else pts[-1].copy()


def _braking_start(profile: PhaseProfile, stop: int) -> int:
    """First step of the uninterrupted slowing that ends in the stop at ``stop``."""
    first = int(stop)
    while first > 0 and (profile.slowing[first - 1] or profile.stopped[first - 1]):
        first -= 1
    return first


def _left_on_red(
    series: np.ndarray, before: np.ndarray, profile: PhaseProfile, cfg: EvidenceConfig
) -> np.ndarray:
    """Steps of a stop at red that the light does not explain.

    A vehicle that sets off and crosses the line while the light is still red
    was free to go after a normal stop.
    """
    out = np.zeros(N_STEPS, dtype=bool)
    past = np.flatnonzero(profile.valid & ~before)
    past = past[past > np.flatnonzero(before)[0]]
    if past.size == 0 or not series[past[0]]:
        return out
    stops = [r for r in true_runs(profile.stopped & before) if r[1] < past[0]]
    if not stops:
        return out
    first, _last = stops[-1]
    normal = int(round(cfg.stop_sign_normal_wait_s / cfg.dt))
    # A stop under way at the first step has already lasted for some time.
    begin = first if first == np.flatnonzero(before)[0] else first + normal
    out[begin : past[0]] = True
    return out


def _stop_line_masks(
    ctx: Any,
    agent: int,
    route_pts: np.ndarray | None,
    profile: PhaseProfile,
    cfg: EvidenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Recorded red/yellow explanation, only while before the corresponding stop line."""
    signal_mask = np.zeros(N_STEPS, dtype=bool)
    raw = np.zeros(N_STEPS, dtype=bool)
    if route_pts is None or route_pts.shape[0] < 2:
        return (signal_mask, raw)
    interp = ctx.interp
    valid = np.asarray(interp.valid[int(agent)], dtype=bool) & np.isfinite(
        interp.xy[int(agent)]
    ).all(axis=-1)
    if not np.any(valid):
        return (signal_mask, raw)
    s_arr, _dist = route_projection(ctx, int(agent), route_pts)
    grace = max(0, int(round(cfg.signal_release_grace_s / cfg.dt)))
    for lid in _agent_lanes(ctx, int(agent)):
        series = _recorded_signal_series(ctx, lid)
        if not np.any(series):
            continue
        stop_pt = _signal_lane_stop_point(ctx, lid)
        if stop_pt is None:
            continue
        s_stop, dist_stop = geometry.polyline_project(route_pts, stop_pt)
        if not np.isfinite(dist_stop) or float(dist_stop) > 4.0:
            continue
        before = valid & np.isfinite(s_arr) & (s_arr <= float(s_stop) + cfg.stop_line_tolerance_m)
        if not np.any(before):
            continue
        effective = series.copy()
        last_bad = -(10**6)
        for t in range(N_STEPS):
            if series[t]:
                last_bad = t
            elif t - last_bad <= grace:
                effective[t] = True
        signal_mask |= before & effective & ~_left_on_red(series, before, profile, cfg)
        raw |= before & series
    return (signal_mask, raw)


def _stop_sign_mask(
    ctx: Any, agent: int, profile: PhaseProfile, cfg: EvidenceConfig
) -> np.ndarray:
    mask = np.zeros(N_STEPS, dtype=bool)
    scenario = ctx.scenario
    signs = getattr(scenario.map, "stop_signs", None) or []
    if not signs:
        return mask
    track_fn = getattr(ctx, "lane_track", None)
    if not callable(track_fn):
        return mask
    try:
        track = track_fn(int(agent))
    except Exception:
        return mask
    lane_arr = np.asarray(getattr(track, "lane_id", np.full(N_STEPS, -1)), dtype=np.int64)
    interp = ctx.interp
    xy = np.asarray(interp.xy[int(agent)], dtype=np.float64)
    valid = np.asarray(interp.valid[int(agent)], dtype=bool) & np.isfinite(xy).all(axis=-1)
    # Many vehicles only slow to a walking pace at a sign.
    stop_mask = profile.valid & (profile.speed < cfg.slow_speed_mps)
    stop_mask &= valid
    normal_wait = int(round(cfg.stop_sign_normal_wait_s / cfg.dt))
    for a, _b in true_runs(stop_mask):
        lane_here = int(lane_arr[a]) if 0 <= a < lane_arr.size else -1
        if lane_here < 0:
            continue
        p = xy[a]
        if not np.isfinite(p).all():
            continue
        for sign in signs:
            sign_lanes = {int(v) for v in sign.lane_ids}
            if lane_here not in sign_lanes:
                continue
            pos = np.asarray(sign.position, dtype=np.float64).reshape(2)
            if not np.isfinite(pos).all():
                continue
            if float(np.linalg.norm(p - pos)) > cfg.stop_sign_near_m:
                continue
            lo = _braking_start(profile, int(a))
            hi = min(N_STEPS - 1, int(a) + normal_wait)
            mask[lo : hi + 1] = True
    return mask


def _leader_masks(
    ctx: Any,
    agent: int,
    route_pts: np.ndarray | None,
    profile: PhaseProfile,
    cfg: EvidenceConfig,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Steps where each other vehicle is a same-lane leader being followed.

    A leader must be a vehicle ahead on the same lane (or, only where lane
    assignment is missing, ahead in the same direction within the lateral
    tolerance).  A merge or crossing vehicle that briefly shares a heading is
    not a leader of this kind.
    """
    scenario = ctx.scenario
    agents = scenario.agents
    interp = ctx.interp
    n_agents = len(agents.ids)
    agent_i = int(agent)
    lead_masks: dict[int, np.ndarray] = {}
    same_lane_masks: dict[int, np.ndarray] = {}
    valid = (
        np.asarray(interp.valid[agent_i], dtype=bool)
        & np.isfinite(interp.xy[agent_i]).all(axis=-1)
    )
    steps = np.flatnonzero(valid)
    if steps.size == 0:
        return (lead_masks, same_lane_masks)
    # Directions for all agents at these steps, vectorised once.
    xy_all = np.asarray(interp.xy[:, steps, :], dtype=np.float64)
    vel_all = np.asarray(interp.vel[:, steps, :], dtype=np.float64)
    heading_all = np.asarray(interp.heading[:, steps], dtype=np.float64)
    valid_all = np.asarray(interp.valid[:, steps], dtype=bool) & np.isfinite(xy_all).all(axis=2)
    vel_finite = np.isfinite(vel_all).all(axis=2)
    vel_norm = np.linalg.norm(np.where(vel_finite[..., None], vel_all, 0.0), axis=2)
    use_vel = vel_finite & (vel_norm >= 0.3)
    heading_finite = np.isfinite(heading_all)
    dirs_all = np.zeros((n_agents, steps.size, 2), dtype=np.float64)
    safe_norm = np.where(use_vel, vel_norm, 1.0)
    vel_dir = vel_all / safe_norm[..., None]
    cos_h = np.cos(heading_all)
    sin_h = np.sin(heading_all)
    head_dir = np.stack([cos_h, sin_h], axis=-1)
    dirs_all = np.where(use_vel[..., None], vel_dir, head_dir)
    dir_ok_all = use_vel | heading_finite
    dirs_all = np.where(dir_ok_all[..., None], dirs_all, 0.0)
    xy_a = xy_all[agent_i]
    dirs_a = dirs_all[agent_i]
    dir_ok_a = dir_ok_all[agent_i]
    speed_a = np.asarray(profile.speed[steps], dtype=np.float64)
    speed_a = np.where(np.isfinite(speed_a), np.maximum(speed_a, 0.0), 0.0)
    route_s_a = None
    route_bbox = None
    if route_pts is not None and route_pts.shape[0] >= 2:
        s_arr, _ = route_projection(ctx, agent_i, route_pts)
        route_s_a = s_arr[steps]
        margin = cfg.leader_max_gap_m + cfg.leader_route_lateral_m + 5.0
        route_bbox = (
            float(np.min(route_pts[:, 0])) - margin,
            float(np.max(route_pts[:, 0])) + margin,
            float(np.min(route_pts[:, 1])) - margin,
            float(np.max(route_pts[:, 1])) + margin,
        )
    lane_a = None
    track_fn = getattr(ctx, "lane_track", None)
    if callable(track_fn):
        try:
            track_a = track_fn(agent_i)
            lane_a = np.asarray(getattr(track_a, "lane_id", np.full(N_STEPS, -1)), dtype=np.int64)
        except Exception:
            lane_a = None
    # Skip agents that never come near the agent's path/position box.
    if route_bbox is not None:
        xmin, xmax, ymin, ymax = route_bbox
    else:
        margin = cfg.leader_max_gap_m + cfg.leader_lateral_m + 5.0
        xmin = float(np.min(xy_a[:, 0])) - margin
        xmax = float(np.max(xy_a[:, 0])) + margin
        ymin = float(np.min(xy_a[:, 1])) - margin
        ymax = float(np.max(xy_a[:, 1])) + margin
    in_box = (
        valid_all
        & (xy_all[:, :, 0] >= xmin)
        & (xy_all[:, :, 0] <= xmax)
        & (xy_all[:, :, 1] >= ymin)
        & (xy_all[:, :, 1] <= ymax)
    )
    candidates = np.flatnonzero(np.any(in_box, axis=1)).tolist()
    for other in candidates:
        if other == agent_i:
            continue
        if int(agents.types[other]) != int(AgentType.VEHICLE):
            continue
        ok = valid_all[other]
        if not np.any(ok):
            continue
        xy_o = xy_all[other]
        dirs_o = dirs_all[other]
        dir_ok_o = dir_ok_all[other]
        lane_o = None
        if lane_a is not None and callable(track_fn):
            try:
                lane_o = np.asarray(
                    getattr(track_fn(other), "lane_id", np.full(N_STEPS, -1)),
                    dtype=np.int64,
                )
            except Exception:
                lane_o = None
        has_lane = np.zeros(steps.size, dtype=bool)
        same_lane = np.zeros(steps.size, dtype=bool)
        if lane_a is not None and lane_o is not None:
            has_lane = ok & (lane_a[steps] >= 0) & (lane_o[steps] >= 0)
            same_lane = has_lane & (lane_a[steps] == lane_o[steps])
        matched = np.zeros(steps.size, dtype=bool)
        route_same_lane = np.zeros(steps.size, dtype=bool)
        if route_pts is not None and route_s_a is not None:
            s_o, d_o, _seg = geometry.project_polyline_many(route_pts, xy_o)
            gap = s_o - route_s_a
            safe_sp = np.where(speed_a > 0.5, speed_a, 1.0)
            ahead = (
                ok
                & dir_ok_o
                & np.isfinite(gap)
                & (gap > cfg.leader_min_ahead_m)
                & (d_o <= cfg.leader_route_lateral_m)
                & ((gap <= cfg.leader_max_gap_m) | (gap / safe_sp <= cfg.leader_max_headway_s))
            )
            if np.any(ahead):
                for k in np.flatnonzero(ahead).tolist():
                    tangent = geometry.polyline_tangent(route_pts, float(s_o[k]))
                    if tangent is None:
                        continue
                    dot = float(np.clip(np.dot(tangent, dirs_o[k]), -1.0, 1.0))
                    if float(np.arccos(dot)) <= cfg.leader_route_max_angle_rad:
                        matched[k] = True
                        if d_o[k] <= cfg.leader_same_lane_tight_m:
                            route_same_lane[k] = True
        rel = xy_o - xy_a
        lon = rel[:, 0] * dirs_a[:, 0] + rel[:, 1] * dirs_a[:, 1]
        lat = np.abs(dirs_a[:, 0] * rel[:, 1] - dirs_a[:, 1] * rel[:, 0])
        dot = np.sum(dirs_a * dirs_o, axis=1)
        angle = np.arccos(np.clip(dot, -1.0, 1.0))
        same_dir = ok & dir_ok_a & dir_ok_o & (angle < cfg.leader_same_direction_rad)
        safe_sp = np.where(speed_a > 0.5, speed_a, 1.0)
        headway = np.where(lon > 0.0, lon / safe_sp, np.inf)
        straight_ok = (
            same_dir
            & (lon > 0.0)
            & (lat <= cfg.leader_lateral_m)
            & ((lon <= cfg.leader_max_gap_m) | (headway <= cfg.leader_max_headway_s))
        )
        tight = lat <= cfg.leader_same_lane_tight_m
        allowed = same_lane | (~has_lane) | tight
        straight = straight_ok & allowed
        matched |= straight
        same_lane_mask = matched & (
            same_lane | route_same_lane | (~has_lane & straight) | (tight & straight)
        )
        if not np.any(matched):
            continue
        other_profile = phase_profile(ctx, other)
        other_speed = other_profile.speed[steps]
        other_low = other_profile.low[steps]
        other_slowing = other_profile.slowing[steps]
        finite_other = np.isfinite(other_speed)
        closing = finite_other & (other_speed < speed_a - cfg.leader_speed_margin_mps)
        slow_or_slowing = other_low | (
            other_slowing & finite_other & (other_speed <= speed_a + cfg.leader_speed_margin_mps)
        )
        explain_steps = matched & (closing | slow_or_slowing)
        if not np.any(explain_steps):
            continue
        out = np.zeros(N_STEPS, dtype=bool)
        out_same = np.zeros(N_STEPS, dtype=bool)
        out[steps[explain_steps]] = True
        out_same[steps[explain_steps & same_lane_mask]] = True
        lead_masks[int(other)] = out
        same_lane_masks[int(other)] = out_same
    return (lead_masks, same_lane_masks)


def agent_motion(
    ctx: ScenarioContext, agent: int, route: np.ndarray | None, config: EvidenceConfig
) -> AgentMotion:
    """Motion and opponent-independent causes, cached per scenario, agent and route."""
    route_pts = agent_route(ctx, int(agent), route) if route is not None else None
    key = (
        "evidence.agent_motion",
        int(agent),
        None if route_pts is None else route_pts,
        config,
    )

    def compute() -> AgentMotion:
        aidx = int(agent)
        scenario = ctx.scenario
        agents = scenario.agents
        interp = ctx.interp
        base = phase_profile(ctx, aidx)
        valid = np.asarray(interp.valid[aidx], dtype=bool)
        speed = np.where(base.valid, base.speed, np.nan)
        accel = np.where(base.valid, base.accel, np.nan)
        low_thr = _wait_speed_threshold(int(agents.types[aidx]), config)
        low = valid & np.isfinite(speed) & (speed < low_thr)
        braking = valid & base.slowing
        route_for_agent = agent_route(ctx, aidx) if route_pts is None else route_pts
        agent_type = int(agents.types[aidx])
        if agent_type in (int(AgentType.VEHICLE), int(AgentType.CYCLIST)):
            signal_mask, raw_red = _stop_line_masks(
                ctx, aidx, route_for_agent, base, config
            )
            stop_mask = _stop_sign_mask(ctx, aidx, base, config)
        else:
            signal_mask = np.zeros(N_STEPS, dtype=bool)
            raw_red = np.zeros(N_STEPS, dtype=bool)
            stop_mask = np.zeros(N_STEPS, dtype=bool)
        leader_masks, same_lane = _leader_masks(
            ctx, aidx, route_for_agent, base, config
        )
        causes = {
            RejectionReason.SIGNAL: signal_mask & valid,
            RejectionReason.STOP_SIGN: stop_mask & valid,
        }
        return AgentMotion(
            agent=aidx,
            valid=valid,
            speed=speed,
            accel=accel,
            phases=base.phases,
            low=low,
            braking=braking,
            causes=causes,
            leader_masks=leader_masks,
            leader_same_lane=same_lane,
            raw_red=raw_red,
        )

    return _memo(ctx, key, compute)


def pair_leader_mask(
    motion: AgentMotion,
    opponent: int,
    *,
    opponent_is_same_lane_leader: bool | None = None,
) -> np.ndarray:
    """Leader explanation for this pair: other leaders always, the opponent
    itself only when it is a same-lane follower relation (not merge/crossing)."""
    out = np.zeros(N_STEPS, dtype=bool)
    for other, mask in motion.leader_masks.items():
        if int(other) == int(opponent):
            if opponent_is_same_lane_leader is None or opponent_is_same_lane_leader:
                out |= motion.leader_same_lane.get(other, mask)
        else:
            out |= mask
    return out
