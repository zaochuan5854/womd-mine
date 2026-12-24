"""Explanations for slow/stop behaviour: signals, stop signs, launching, leaders, others."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from womomine import kinematics
from womomine.geometry import true_runs
from womomine.types import AgentType, SignalState

from .passage import (
    PassageInterval,
    agent_geometry,
    extract_points,
    passage_interval,
    region_polygon,
    urgency_from_passage,
)
from .types import _REASON_PRIORITY, N_STEPS, EvidenceConfig, OpponentAssessment, RejectionReason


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


def _agent_lanes(ctx: Any, agent: int) -> list[int]:
    try:
        track = ctx.lane_track(agent)
    except Exception:
        return []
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


def signal_masks(ctx: Any, agent: int) -> tuple[np.ndarray, np.ndarray]:
    red = np.zeros(N_STEPS, dtype=bool)
    green = np.zeros(N_STEPS, dtype=bool)
    try:
        if int(ctx.scenario.agents.types[agent]) not in (
            int(AgentType.VEHICLE),
            int(AgentType.CYCLIST),
        ):
            return (red, green)
        view = ctx.signal_view
    except Exception:
        return (red, green)
    lanes = _agent_lanes(ctx, agent)
    if not any(view.has_lane(lid) for lid in lanes):
        try:
            valid = np.flatnonzero(np.asarray(ctx.interp.valid[agent], dtype=bool))
            if valid.size:
                for cand in ctx.future_paths(agent, int(valid[-1])) or []:
                    for lid in getattr(cand, "lane_ids", []) or []:
                        lid = int(lid)
                        if lid >= 0 and lid not in lanes and view.has_lane(lid):
                            lanes.append(lid)
        except Exception:
            pass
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
    ctx: Any, agent: int, interp: kinematics.InterpolationResult, cfg: EvidenceConfig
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


def other_opponent_mask(
    ctx: Any,
    subject: int,
    opponent: int,
    region: Polygon,
    opp_passage: PassageInterval | None,
    context_opponents: Sequence[Any],
    cfg: EvidenceConfig,
) -> np.ndarray:
    mask = np.zeros(N_STEPS, dtype=bool)
    if not context_opponents:
        return mask
    interp = ctx.interp
    current = urgency_from_passage(interp, opponent, opp_passage, region, cfg)
    best_other = np.full(N_STEPS, np.inf, dtype=np.float64)
    seen: set[int] = set()
    for item in context_opponents:
        other: int | None = None
        passage: PassageInterval | None = None
        reg = region
        if isinstance(item, OpponentAssessment):
            other = int(item.opponent)
            passage = item.opponent_interval
            if getattr(item, "region", None) is not None:
                reg = region_polygon(item.region)
        elif hasattr(item, "opponent"):
            other = int(item.opponent)
            if getattr(item, "region", None) is not None:
                reg = region_polygon(item.region)
            enter = getattr(item, "opponent_enter", None)
            exit_ = getattr(item, "opponent_exit", None)
            passage = PassageInterval(
                None if enter is None else float(enter),
                None if exit_ is None else float(exit_),
                "observed" if enter is not None else None,
                "observed" if exit_ is not None else None,
                enter is not None,
            )
        elif hasattr(item, "agent"):
            other = int(item.agent)
            if getattr(item, "region", None) is not None:
                reg = region_polygon(item.region)
            if other not in (subject, opponent):
                try:
                    route_pts = extract_points(getattr(item, "route", None))
                    inside, dist = agent_geometry(interp, ctx.scenario.agents, other, reg, cfg)
                    passage = passage_interval(
                        interp, ctx.scenario.agents, other, reg, inside, route_pts, cfg
                    )
                except Exception:
                    passage = None
        elif isinstance(item, (int, np.integer)):
            other = int(item)
            if other not in (subject, opponent):
                try:
                    inside, dist = agent_geometry(interp, ctx.scenario.agents, other, reg, cfg)
                    passage = passage_interval(
                        interp, ctx.scenario.agents, other, reg, inside, None, cfg
                    )
                except Exception:
                    passage = None
        if other is None or other in (opponent, subject) or other in seen:
            continue
        seen.add(other)
        if not 0 <= other < len(ctx.scenario.agents.ids):
            continue
        u = urgency_from_passage(interp, other, passage, reg, cfg)
        best_other = np.minimum(best_other, u)
    horizon = cfg.opponent_eta_s / cfg.dt + 1e-09
    explained = (best_other < current - cfg.other_opponent_margin_steps) & (best_other <= horizon)
    return explained


def evaluate(
    raw_mask: np.ndarray,
    base_mask: np.ndarray,
    window_mask: np.ndarray,
    reason_masks: Sequence[tuple[RejectionReason, np.ndarray]],
    min_duration_s: float,
    cfg: EvidenceConfig,
    outside_reason: RejectionReason,
) -> tuple[bool, list[tuple[int, int]], RejectionReason | None] | None:
    raw = raw_mask & base_mask
    if not np.any(raw):
        return None
    cand = raw & window_mask
    if not np.any(cand):
        return (False, [], outside_reason)
    remaining = cand.copy()
    counts: dict[RejectionReason, int] = {}
    for reason, mask in reason_masks:
        hit = remaining & mask
        if np.any(hit):
            counts[reason] = counts.get(reason, 0) + int(np.count_nonzero(hit))
            remaining &= ~mask
    runs = [(a, b) for a, b in true_runs(remaining) if (b - a) * cfg.dt >= min_duration_s - 1e-09]
    if runs:
        return (True, runs, None)
    if counts:
        reason = max(counts.items(), key=lambda kv: (kv[1], -_REASON_PRIORITY.get(kv[0], 99)))[0]
        return (False, [], reason)
    return (False, [], outside_reason)
