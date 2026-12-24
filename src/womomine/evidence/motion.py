"""How one agent moved, and what explains it without any opponent.

Everything here depends on a single agent (and its route), so it is computed
once per agent and reused for every opponent it is paired with.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from womomine import behavior, kinematics
from womomine.context import ScenarioContext
from womomine.geometry import true_runs
from womomine.types import AgentType, SignalState

from .types import N_STEPS, EvidenceConfig, RejectionReason, _bcfg


def effective_signal_series(states: np.ndarray) -> np.ndarray:
    raw = np.asarray(states, dtype=np.int16)
    yellow = (int(SignalState.CAUTION), int(SignalState.ARROW_CAUTION))
    known = (raw > 0) & ~np.isin(raw, yellow)
    out = raw.copy()
    out[raw <= 0] = 0
    for i in np.flatnonzero(np.isin(raw, yellow)).tolist():
        prev = np.flatnonzero(known[:i])
        if prev.size:
            out[i] = raw[int(prev[-1])]
            continue
        nxt = np.flatnonzero(known[i + 1 :])
        out[i] = raw[int(i + 1 + nxt[0])] if nxt.size else 0
    return out


def _agent_lanes(ctx: ScenarioContext, agent: int) -> list[int]:
    track = ctx.lane_track(agent)
    lanes: list[int] = []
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
    return lanes


def signal_masks(ctx: ScenarioContext, agent: int) -> tuple[np.ndarray, np.ndarray]:
    red = np.zeros(N_STEPS, dtype=bool)
    green = np.zeros(N_STEPS, dtype=bool)
    if int(ctx.scenario.agents.types[agent]) not in (
        int(AgentType.VEHICLE),
        int(AgentType.CYCLIST),
    ):
        return (red, green)
    view = ctx.signal_view
    lanes = _agent_lanes(ctx, agent)
    if not any(view.has_lane(lid) for lid in lanes):
        valid = np.flatnonzero(np.asarray(ctx.interp.valid[agent], dtype=bool))
        if valid.size:
            for cand in ctx.future_paths(agent, int(valid[-1])) or []:
                for lid in getattr(cand, "lane_ids", []) or []:
                    lid = int(lid)
                    if lid >= 0 and lid not in lanes and view.has_lane(lid):
                        lanes.append(lid)
    for lid in lanes:
        if not view.has_lane(lid):
            continue
        states, _src = view.series(lid, 0, N_STEPS - 1)
        eff = effective_signal_series(states)
        red |= np.isin(eff, [int(SignalState.STOP), int(SignalState.ARROW_STOP)])
        green |= np.isin(eff, [int(SignalState.GO), int(SignalState.ARROW_GO)])
    return (red, green)


def signal_explained_mask(red: np.ndarray, cfg: EvidenceConfig) -> np.ndarray:
    out = red.copy()
    grace = int(round(cfg.signal_release_grace_s / cfg.dt))
    last_red = -(10**6)
    for t in range(N_STEPS):
        if red[t]:
            last_red = t
            out[t] = True
        elif t - last_red <= grace:
            out[t] = True
    return out


def stop_sign_mask(
    ctx: ScenarioContext, agent: int, interp: kinematics.InterpolationResult, cfg: EvidenceConfig
) -> np.ndarray:
    mask = np.zeros(N_STEPS, dtype=bool)
    signs = getattr(ctx.scenario.map, "stop_signs", None) or []
    if not signs:
        return mask
    lanes = set(_agent_lanes(ctx, agent))
    if not lanes:
        return mask
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return mask
    xy_arr = np.asarray(interp.xy[agent, valid], dtype=np.float64)
    controlled = []
    for sign in signs:
        if not set(int(v) for v in sign.lane_ids) & lanes:
            continue
        pos = np.asarray(sign.position, dtype=np.float64).reshape(2)
        if (
            np.isfinite(pos).all()
            and float(np.min(np.linalg.norm(xy_arr - pos[None, :], axis=1))) > cfg.stop_sign_near_m
        ):
            continue
        controlled.append(pos)
    if not controlled:
        return mask
    speed = kinematics.speed(interp.vel[agent], interp.valid[agent])
    stop_mask = np.asarray(interp.valid[agent], bool) & (speed < cfg.stop_speed_mps)
    for a, _b in true_runs(stop_mask):
        p = np.asarray(interp.xy[agent, a], dtype=np.float64)
        if not any(float(np.linalg.norm(p - pos)) <= cfg.stop_sign_near_m for pos in controlled):
            continue
        lo = max(0, a - int(round(cfg.stop_sign_decel_lookback_s / cfg.dt)))
        hi = min(N_STEPS - 1, a + int(round(cfg.stop_sign_normal_wait_s / cfg.dt)))
        mask[lo : hi + 1] = True
    return mask


def launch_mask(speed: np.ndarray, valid: np.ndarray, cfg: EvidenceConfig) -> np.ndarray:
    out = np.zeros(N_STEPS, dtype=bool)
    sp = np.asarray(speed, dtype=np.float64)
    sm = np.full(N_STEPS, np.nan, dtype=np.float64)
    for t in range(N_STEPS):
        lo, hi = (max(0, t - 2), min(N_STEPS, t + 3))
        vals = sp[lo:hi]
        finite = vals[np.isfinite(vals)]
        if finite.size:
            sm[t] = float(finite.mean())
    slow_mask = np.asarray(valid, bool) & np.isfinite(sp) & (sp < cfg.slow_speed_mps)
    look = max(1, int(round(cfg.launch_lookahead_s / cfg.dt)))
    for a, b in true_runs(slow_mask):
        for t in range(a, b + 1):
            if not np.isfinite(sp[t]) or sp[t] <= cfg.stop_speed_mps or (not np.isfinite(sm[t])):
                continue
            left = max(a, t - look)
            right = min(b, t + look)
            vals = sm[left : right + 1]
            vals = vals[np.isfinite(vals)]
            if vals.size < 2:
                continue
            if float(np.max(vals) - np.min(vals)) < cfg.launch_min_rise_mps:
                continue
            pre = sm[max(a, t - look) : t]
            post = sm[t + 1 : min(b, t + look) + 1]
            pre = pre[np.isfinite(pre)]
            post = post[np.isfinite(post)]
            if pre.size == 0 or post.size == 0:
                if post.size and float(np.mean(post) - sm[t]) >= cfg.launch_min_rise_mps * 0.5:
                    out[t] = True
                continue
            if float(np.mean(post) - np.mean(pre)) >= cfg.launch_min_rise_mps:
                out[t] = True
    return out


@dataclass(frozen=True)
class AgentMotion:
    """Per-step facts of one agent; all arrays have shape (91,)."""

    agent: int
    valid: np.ndarray
    speed: np.ndarray
    accel: np.ndarray  # longitudinal, negative while braking
    slow: np.ndarray  # below the slow (vehicles) or stop (others) threshold
    braking: np.ndarray  # at least the evidence deceleration
    # Steps whose slowness or braking has a cause other than an opponent:
    # red signal, stop sign, launching, leader. Kept apart so that a rejection
    # can name its reason.
    causes: dict[RejectionReason, np.ndarray]
    # Raw red state (without the release grace), needed by the short-PET rule.
    raw_red: np.ndarray = field(default_factory=lambda: np.zeros(N_STEPS, dtype=bool))


def _all_acceleration(ctx: ScenarioContext, cfg: EvidenceConfig) -> np.ndarray:
    interp = ctx.interp
    key = (id(interp), float(cfg.decel_window_s), float(cfg.dt))
    cache = getattr(ctx, "_evidence_accel_cache", None)
    if cache is None:
        cache = {}
        ctx._evidence_accel_cache = cache
    hit = cache.get(key)
    if hit is not None and hit[0] is interp:
        return hit[1]
    arr = np.asarray(
        kinematics.longitudinal_acceleration(interp, window_s=cfg.decel_window_s, dt=cfg.dt),
        dtype=np.float64,
    )
    cache[key] = (interp, arr)
    return arr


def _ctx_lane_path(ctx: ScenarioContext, agent: int) -> np.ndarray | None:
    if getattr(ctx, "_lane_graph_factory", None) is not None:
        return None
    if getattr(ctx, "_match_lanes_fn", None) is not None:
        return None
    valid = np.flatnonzero(np.asarray(ctx.interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    for cand in ctx.future_paths(agent, int(valid[-1])) or []:
        pts = getattr(cand, "points", None)
        if pts is None:
            continue
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if arr.shape[0] < 2 or not np.isfinite(arr).all():
            continue
        keep = np.ones(arr.shape[0], dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(arr, axis=0), axis=1) > 1e-6
        arr = arr[keep]
        if arr.shape[0] >= 2:
            return arr
    return None


def agent_motion(
    ctx: ScenarioContext, agent: int, route: np.ndarray | None, config: EvidenceConfig
) -> AgentMotion:
    """Motion and opponent-independent causes, cached per scenario, agent and route."""
    route_arr = None if route is None else np.asarray(route, dtype=np.float64).reshape(-1, 2)
    route_key = None if route_arr is None else (route_arr.shape, route_arr.tobytes())
    cache = getattr(ctx, "_evidence_motion_cache", None)
    if cache is None:
        cache = {}
        ctx._evidence_motion_cache = cache
    key = (int(agent), route_key, config)
    hit = cache.get(key)
    if hit is not None:
        return hit

    scenario = ctx.scenario
    interp = ctx.interp
    agents = scenario.agents
    valid = np.asarray(interp.valid[agent], dtype=bool)
    speed = np.asarray(kinematics.speed(interp.vel[agent], interp.valid[agent]), dtype=np.float64)
    accel_all = _all_acceleration(ctx, config)
    accel = np.asarray(accel_all[agent] if accel_all.ndim == 2 else accel_all, dtype=np.float64)
    is_vehicle = int(agents.types[agent]) == int(AgentType.VEHICLE)
    slow_thr = config.slow_speed_mps if is_vehicle else config.stop_speed_mps
    slow = valid & np.isfinite(speed) & (speed < slow_thr)
    braking = valid & np.isfinite(accel) & (accel <= -config.decel_mps2)
    leader_route = route_arr
    if leader_route is None:
        leader_route = _ctx_lane_path(ctx, int(agent))
    red_raw, _green = signal_masks(ctx, agent)
    causes = {
        RejectionReason.RED_SIGNAL: signal_explained_mask(red_raw, config),
        RejectionReason.STOP_SIGN: stop_sign_mask(ctx, agent, interp, config),
        RejectionReason.LAUNCHING: launch_mask(speed, valid, config),
        RejectionReason.LEADER: np.asarray(
            behavior.leader_explained_mask(
                scenario,
                agent,
                config=_bcfg(config),
                route=leader_route,
                interpolated=interp,
            ),
            dtype=bool,
        ),
    }
    motion = AgentMotion(
        agent=int(agent),
        valid=valid,
        speed=speed,
        accel=accel,
        slow=slow,
        braking=braking,
        causes=causes,
        raw_red=red_raw,
    )
    cache[key] = motion
    return motion
