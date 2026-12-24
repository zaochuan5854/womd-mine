"""One function per kind of evidence in spec 3.3.

Each rule answers one question from facts already computed by ``motion`` and
``timing``: waiting/launch delay, braking, short PET and abort.  Subject and
opponent call the same functions with their own side facts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon

from womomine import geometry
from womomine.crosswalk_signals import WalkState, walk_series
from womomine.geometry import true_runs
from womomine.speed_phases import PhaseKind
from womomine.types import AgentType

from .motion import AgentMotion, free_profile, phase_profile
from .passage import _memo
from .timing import PairTiming, Usage, intervals_near, passage_usage
from .types import (
    _REASON_PRIORITY,
    N_STEPS,
    EvidenceConfig,
    Finding,
    IntervalDetail,
    RejectionReason,
)


@dataclass(frozen=True)
class SideFacts:
    """Facts of the agent being assessed (subject or opponent)."""

    ctx: Any
    agent: int
    motion: AgentMotion
    timing: PairTiming
    model: Any  # ArrivalModel
    route_pts: np.ndarray | None
    other_usage: Usage
    leader_mask: np.ndarray
    is_opponent: bool
    config: EvidenceConfig


def side_facts(
    ctx: Any,
    agent: int,
    motion: AgentMotion,
    timing: PairTiming,
    *,
    is_opponent: bool,
    leader_mask: np.ndarray,
    config: EvidenceConfig,
) -> SideFacts:
    if is_opponent:
        model = timing.opponent_model
        other = passage_usage(timing, "subject")
    else:
        model = timing.subject_model
        other = passage_usage(timing, "opponent")
    route_pts = None if model is None else model.route_pts
    return SideFacts(
        ctx=ctx,
        agent=int(agent),
        motion=motion,
        timing=timing,
        model=model,
        route_pts=route_pts,
        other_usage=other,
        leader_mask=np.asarray(leader_mask, dtype=bool),
        is_opponent=is_opponent,
        config=config,
    )


def _last_window(timing: PairTiming) -> int:
    hits = np.flatnonzero(timing.window)
    return int(hits[-1]) if hits.size else -1


def _dominant_reason(counts: dict[RejectionReason, int]) -> RejectionReason | None:
    if not counts:
        return None
    return max(
        counts.items(),
        key=lambda kv: (kv[1], -_REASON_PRIORITY.get(kv[0], 99)),
    )[0]


def _phase_free_compare(
    side: SideFacts, phase: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (actual, free_speed, curve_limited) over phase steps."""
    a = max(0, int(phase.t_start))
    b = min(N_STEPS - 1, int(phase.t_end))
    if b < a:
        return None
    duration_s = max(0.1, (b - a + 2) * side.config.dt)
    free = free_profile(
        side.ctx,
        side.agent,
        side.route_pts,
        int(phase.t_start),
        horizon_s=duration_s,
        cfg=side.config,
    )
    if free is None:
        return None
    idx = np.arange(0, b - a + 1)
    if idx[-1] >= free.v.size:
        pad = int(idx[-1] - free.v.size + 1)
        fv = np.concatenate([free.v, np.full(pad, free.v[-1] if free.v.size else 0.0)])
        cv = np.concatenate(
            [free.curve_limited, np.zeros(pad, dtype=bool)]
        )
    else:
        fv = free.v[idx]
        cv = free.curve_limited[idx]
    actual = np.asarray(side.motion.speed[a : b + 1], dtype=np.float64)
    return actual, np.asarray(fv, dtype=np.float64), np.asarray(cv, dtype=bool)


def _drop_meets(
    effective_drop: float, v_start: float, v_end: float, agent_type: int, cfg: EvidenceConfig
) -> bool:
    drop = max(0.0, float(effective_drop))
    if agent_type == int(AgentType.PEDESTRIAN):
        if v_end <= cfg.walk_stopped_mps:
            return True
        return drop >= (1.0 - cfg.pedestrian_stop_ratio) * max(v_start, 0.0)
    if agent_type == int(AgentType.CYCLIST):
        return drop >= cfg.decel_drop_cyclist_mps and drop >= cfg.decel_drop_cyclist_ratio * v_start
    return drop >= cfg.decel_drop_vehicle_mps or (
        drop >= cfg.decel_drop_vehicle_ratio * v_start
        and drop >= cfg.decel_drop_vehicle_min_mps
    )


def _in_junction(ctx: Any, agent: int, step: int) -> bool:
    lane = int(np.asarray(ctx.lane_track(int(agent)).lane_id)[step])
    return lane >= 0 and bool(ctx.lane_graph.is_intersection_lane(lane))


def _too_far_for_crossing(side: SideFacts, end: int) -> bool:
    """A vehicle whose slowing or wait ended well before a pedestrian's path.

    Vehicles wait for each other at the stop line, so this only concerns
    pedestrians and cyclists as the other side.  Inside a junction a stop line,
    a signal or its queue no longer explains the wait, and turning drivers hold
    back there while the exit crosswalk is in use, so any distance counts.
    """
    types = side.ctx.scenario.agents.types
    other = side.timing.subject_agent if side.is_opponent else side.timing.opponent_agent
    if side.model is None or int(types[side.agent]) != int(AgentType.VEHICLE):
        return False
    if int(types[other]) == int(AgentType.VEHICLE):
        return False
    gap = side.model.gap_to_region(end)
    if gap is None:
        return False
    if gap <= side.config.vru_wait_max_gap_m or _in_junction(side.ctx, side.agent, end):
        return False
    speed = float(side.motion.speed[end])
    rolling = side.config.near_gap_s * speed if np.isfinite(speed) else 0.0
    return gap > side.config.vru_wait_max_gap_m + rolling


def braked(side: SideFacts) -> Finding:
    """Did a slowing phase make room for the other agent to leave first?"""
    cfg = side.config
    motion = side.motion
    timing = side.timing
    agent_type = int(side.ctx.scenario.agents.types[side.agent])
    details: list[IntervalDetail] = []
    reasons: dict[RejectionReason, int] = {}
    explanations_all: set[str] = set()
    cause_mask = (
        motion.causes[RejectionReason.SIGNAL]
        | motion.causes[RejectionReason.STOP_SIGN]
        | side.leader_mask
    )
    other = side.other_usage
    near_gap_steps = cfg.near_gap_s / cfg.dt
    accepted_runs: list[tuple[int, int]] = []
    candidate_values: list[float] = []

    for phase in motion.phases:
        if phase.kind != PhaseKind.SLOWING or not (phase.v_end < phase.v_start):
            continue
        a = max(0, int(phase.t_start))
        b = min(N_STEPS - 1, int(phase.t_end))
        if b < a:
            continue
        steps = np.arange(a, b + 1)
        in_window = bool(np.any(timing.window[steps]))
        causes_here: list[str] = []
        cause_counts: dict[RejectionReason, int] = {}
        for reason, mask in (
            (RejectionReason.SIGNAL, motion.causes[RejectionReason.SIGNAL]),
            (RejectionReason.STOP_SIGN, motion.causes[RejectionReason.STOP_SIGN]),
            (RejectionReason.LEADER, side.leader_mask),
        ):
            hit = int(np.count_nonzero(mask[steps]))
            if hit:
                causes_here.append(str(reason.value))
                cause_counts[reason] = cause_counts.get(reason, 0) + hit
        explanations_all.update(causes_here)

        compare = _phase_free_compare(side, phase)
        if compare is None:
            free_v = np.full(steps.size, np.inf)
            curve_limited = np.zeros(steps.size, dtype=bool)
            actual = np.asarray(motion.speed[steps], dtype=np.float64)
        else:
            actual, free_v, curve_limited = compare
        finite = np.isfinite(actual) & np.isfinite(free_v)
        if np.any(finite):
            only_curve = bool(np.any(curve_limited[finite]))
            extra = free_v[finite] - actual[finite]
            max_extra = float(np.max(extra)) if extra.size else 0.0
        else:
            only_curve = bool(np.any(curve_limited))
            max_extra = 0.0
        total_drop = max(0.0, float(phase.v_start - phase.v_end))
        curve_only = only_curve and max_extra <= cfg.wait_free_margin_mps
        if only_curve:
            explanations_all.add("curve")
        candidate_values.append(total_drop)

        reason: RejectionReason | None = None
        e_before_s: float | None = None
        e_after_s: float | None = None
        exit_basis = other.exit_basis

        if other.exit is not None and a > other.exit + 1e-9:
            reason = RejectionReason.OPPONENT_ALREADY_CLEARED
        elif not in_window:
            reason = RejectionReason.OUTSIDE_CONFLICT
        elif cause_counts and all(
            cause_mask[t] for t in range(a, b + 1)
        ):
            reason = _dominant_reason(cause_counts)
        elif curve_only:
            reason = RejectionReason.CURVE
        elif not _drop_meets(total_drop, float(phase.v_start), float(phase.v_end), agent_type, cfg):
            reason = RejectionReason.TOO_SMALL_DECEL

        if reason is None:
            if side.model is None or other.exit is None:
                reason = RejectionReason.NOT_NEAR
            else:
                arr_before = side.model.arrival_from(a)
                arr_after = side.model.arrival_from(b)
                if arr_before is None or arr_after is None:
                    reason = RejectionReason.NOT_NEAR
                else:
                    e_before_s = (arr_before - other.exit) * cfg.dt
                    e_after_s = (arr_after - other.exit) * cfg.dt
                    usage_before = side.model.usage_from(a)
                    near = False
                    if usage_before is not None:
                        near = intervals_near(
                            usage_before[0],
                            usage_before[1],
                            other.enter,
                            other.exit,
                            near_gap_steps,
                        )
                    if e_before_s > cfg.settled_gap_s:
                        reason = RejectionReason.ALREADY_AFTER
                    elif not near:
                        reason = RejectionReason.NOT_NEAR
                    elif e_after_s <= 1e-9 or e_after_s - e_before_s < cfg.min_gap_gain_s:
                        reason = RejectionReason.STILL_FIRST
                    elif _too_far_for_crossing(side, b):
                        reason = RejectionReason.TOO_FAR
        accepted = reason is None
        if accepted:
            accepted_runs.append((a, b))
        else:
            reasons[reason] = reasons.get(reason, 0) + 1
        details.append(
            IntervalDetail(
                start=a,
                end=b,
                kind="deceleration",
                accepted=accepted,
                reason=reason,
                e_before=e_before_s,
                e_after=e_after_s,
                exit_basis=exit_basis,
                explanations=tuple(dict.fromkeys(causes_here)),
                speed_drop_mps=float(total_drop),
                duration_s=(b - a + 1) * cfg.dt,
                actual_speed_mps=float(phase.v_end),
                accel_mps2=float(phase.accel),
            )
        )

    if accepted_runs:
        accepted_details = [d for d in details if d.accepted]
        best = max(accepted_details, key=lambda d: d.speed_drop_mps or 0.0)
        return Finding(
            True,
            kind="deceleration",
            runs=tuple(accepted_runs),
            rejection=None,
            value=max((d.speed_drop_mps or 0.0) for d in details) if details else None,
            e_before=best.e_before,
            e_after=best.e_after,
            exit_basis=best.exit_basis,
            explanations=tuple(sorted(explanations_all)),
            details=tuple(details),
        )
    rejection = _dominant_reason(reasons)
    value = max(candidate_values) if candidate_values else None
    return Finding(
        False,
        kind="deceleration",
        runs=(),
        rejection=rejection,
        value=value,
        exit_basis=other.exit_basis,
        explanations=tuple(sorted(explanations_all)),
        details=tuple(details),
    )


def _release_step_after(motion: AgentMotion, end: int, cfg: EvidenceConfig) -> int | None:
    end_speed = motion.speed[end] if 0 <= end < N_STEPS else np.nan
    threshold = max(cfg.stop_speed_mps + 0.1, (0.0 if not np.isfinite(end_speed) else end_speed) + 0.2)
    for t in range(int(end) + 1, N_STEPS):
        if not motion.valid[t]:
            continue
        v = motion.speed[t]
        if np.isfinite(v) and v > threshold:
            return int(t)
    return None


def _crosswalk_ids_and_polygons(
    side: SideFacts,
) -> list[tuple[int, Polygon, np.ndarray]]:
    """Crosswalks touching the conflict region or the pedestrian's path."""
    region = side.model.region if side.model is not None else None
    interp = side.ctx.interp
    valid = np.asarray(interp.valid[side.agent], dtype=bool)
    xy = np.asarray(interp.xy[side.agent], dtype=np.float64)
    finite = valid & np.isfinite(xy).all(axis=1)
    agent_pts = xy[finite]
    direction: np.ndarray | None = None
    if side.route_pts is not None and side.route_pts.shape[0] >= 2:
        delta = side.route_pts[-1] - side.route_pts[0]
        if float(np.linalg.norm(delta)) >= 0.5:
            direction = geometry.unit(delta)
    if direction is None and agent_pts.shape[0] >= 2:
        delta = agent_pts[-1] - agent_pts[0]
        if float(np.linalg.norm(delta)) >= 0.5:
            direction = geometry.unit(delta)
    cos_parallel = float(np.cos(np.deg2rad(30.0)))
    out: list[tuple[int, Polygon, np.ndarray]] = []
    for cid, coords_raw in (getattr(side.ctx.scenario.map, "crosswalks", {}) or {}).items():
        coords = np.asarray(coords_raw, dtype=np.float64).reshape(-1, 2)
        if coords.shape[0] < 3 or not np.isfinite(coords).all():
            continue
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
            if poly.geom_type != "Polygon":
                continue
        if poly.is_empty:
            continue
        near = False
        if region is not None and poly.distance(region) <= 2.0:
            near = True
        if not near and agent_pts.shape[0]:
            ext = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
            dist = np.linalg.norm(agent_pts[:, None, :] - ext[None, :, :], axis=2)
            if float(np.min(dist)) <= 3.0 or any(
                poly.distance(Point(float(p[0]), float(p[1]))) <= 2.0 for p in agent_pts[::10]
            ):
                near = True
        if not near:
            continue
        rect = poly.minimum_rotated_rectangle
        rpts = np.asarray(rect.exterior.coords, dtype=np.float64)[:-1]
        if rpts.shape[0] >= 3:
            edges = np.roll(rpts, -1, axis=0) - rpts
            lengths = np.linalg.norm(edges, axis=1)
            axis = geometry.unit(edges[int(np.argmax(lengths))])
        else:
            axis = None
        if axis is None:
            continue
        # The crosswalk long axis is the pedestrian crossing direction.
        if direction is not None and abs(float(np.dot(axis, direction))) < cos_parallel:
            continue
        out.append((int(cid), poly, axis))
    return out


def _walk_series_cached(side: SideFacts, crosswalk_id: int) -> np.ndarray:
    return _memo(
        side.ctx,
        ("evidence.walk_series", int(crosswalk_id)),
        lambda: walk_series(side.ctx, int(crosswalk_id)),
    )


def _movement_starts(ctx: Any, agent: int, cfg: EvidenceConfig) -> tuple[int, ...]:
    key = ("evidence.movement_starts", int(agent), float(cfg.walk_stopped_mps), cfg.dt)

    def compute() -> tuple[int, ...]:
        profile = phase_profile(ctx, int(agent))
        speed = profile.speed
        valid = profile.valid
        out: list[int] = []
        prev_moving = False
        for t in range(N_STEPS):
            if not valid[t] or not np.isfinite(speed[t]):
                continue
            moving = speed[t] > cfg.walk_stopped_mps + 0.1
            if moving and not prev_moving:
                out.append(t)
            prev_moving = moving
        return tuple(out)

    return _memo(ctx, key, compute)


def _pedestrian_group_sync(
    side: SideFacts,
    wait_start: int,
    wait_end: int,
    crosswalks: list[tuple[int, Polygon, np.ndarray]],
) -> bool:
    """Did other people on the crosswalk or along traffic start around the same time?"""
    if not crosswalks:
        return False
    cfg = side.config
    interp = side.ctx.interp
    agents = side.ctx.scenario.agents
    threshold = cfg.walk_stopped_mps
    move_start = None
    for t in range(int(wait_end) - 1, N_STEPS):
        if not side.motion.valid[t]:
            continue
        v = side.motion.speed[t]
        if np.isfinite(v) and v > threshold + 0.1:
            move_start = t
            break
    if move_start is None:
        return False
    sync_steps = max(1, int(round(cfg.pedestrian_sync_s / cfg.dt)))
    near_m = cfg.pedestrian_group_near_m
    polys = [item[1] for item in crosswalks]
    axes = [item[2] for item in crosswalks]

    def near_crosswalk(pos: np.ndarray) -> int:
        pt = Point(float(pos[0]), float(pos[1]))
        for k, poly in enumerate(polys):
            if poly.distance(pt) <= near_m:
                return k
        return -1

    for other in range(len(agents.ids)):
        if int(other) == int(side.agent):
            continue
        valid_o = np.asarray(interp.valid[other], dtype=bool)
        if not np.any(valid_o):
            continue
        steps_o = np.flatnonzero(valid_o)
        xy_o = np.asarray(interp.xy[other, steps_o], dtype=np.float64)
        finite = np.isfinite(xy_o).all(axis=1)
        steps_o = steps_o[finite]
        xy_o = xy_o[finite]
        if steps_o.size == 0:
            continue
        atype = int(agents.types[other])
        if atype == int(AgentType.PEDESTRIAN):
            # Must be on the same crosswalk around the wait/move.
            near_idx = -1
            for k in np.flatnonzero(
                (steps_o >= max(0, wait_start - sync_steps))
                & (steps_o <= min(N_STEPS - 1, move_start + sync_steps))
            ).tolist():
                near_idx = near_crosswalk(xy_o[k])
                if near_idx >= 0:
                    break
            if near_idx < 0:
                continue
            starts = _movement_starts(side.ctx, int(other), cfg)
            if any(abs(t - move_start) <= sync_steps for t in starts):
                return True
        elif atype in (int(AgentType.VEHICLE), int(AgentType.CYCLIST)):
            # A platoon running along the crosswalk starting together.
            near_idx = -1
            t_probe = int(move_start)
            for k in np.flatnonzero(
                (steps_o >= max(0, move_start - sync_steps))
                & (steps_o <= min(N_STEPS - 1, move_start + sync_steps))
            ).tolist():
                near_idx = near_crosswalk(xy_o[k])
                if near_idx >= 0:
                    t_probe = int(steps_o[k])
                    break
            if near_idx < 0:
                continue
            vel = np.asarray(interp.vel[other, t_probe], dtype=np.float64)
            heading = float(interp.heading[other, t_probe])
            if np.isfinite(vel).all() and float(np.linalg.norm(vel)) > 0.1:
                direction = geometry.unit(vel)
            elif np.isfinite(heading):
                direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
            else:
                direction = None
            if direction is None:
                continue
            if abs(float(np.dot(direction, axes[near_idx]))) < float(np.cos(np.deg2rad(30.0))):
                continue
            starts = _movement_starts(side.ctx, int(other), cfg)
            if any(abs(t - move_start) <= sync_steps for t in starts):
                return True
    return False


def _pedestrian_wait_explanations(
    side: SideFacts,
    candidate: np.ndarray,
) -> tuple[np.ndarray, dict[str, set[int]]]:
    """Signal-held mask and per-run group-start explanation for a pedestrian."""
    held_mask = np.zeros(N_STEPS, dtype=bool)
    free_mask = np.zeros(N_STEPS, dtype=bool)
    if int(side.ctx.scenario.agents.types[side.agent]) != int(AgentType.PEDESTRIAN):
        return (held_mask, {})
    crosswalks = _crosswalk_ids_and_polygons(side)
    if not crosswalks:
        return (held_mask, {})
    for cid, _poly, _axis in crosswalks:
        states = _walk_series_cached(side, cid)
        held_mask |= states == int(WalkState.HELD)
        free_mask |= states == int(WalkState.FREE)
    group_explained: dict[str, set[int]] = {}
    for a, b in true_runs(candidate):
        steps = np.arange(a, b + 1)
        if np.any(held_mask[steps]):
            continue
        if np.any(free_mask[steps]):
            continue
        if _pedestrian_group_sync(side, a, b, crosswalks):
            group_explained.setdefault(str(RejectionReason.PEDESTRIAN_SIGNAL.value), set()).update(
                steps.tolist()
            )
    return (held_mask, group_explained)


def waited(side: SideFacts) -> Finding:
    """Did low-speed waiting/launch delay happen because of this opponent?"""
    cfg = side.config
    motion = side.motion
    timing = side.timing
    agent_type = int(side.ctx.scenario.agents.types[side.agent])
    details: list[IntervalDetail] = []
    reasons: dict[RejectionReason, int] = {}
    explanations_all: set[str] = set()
    candidate = np.zeros(N_STEPS, dtype=bool)
    noncandidate_low = np.zeros(N_STEPS, dtype=bool)
    noncandidate_reason: dict[int, RejectionReason] = {}

    for phase in motion.phases:
        a = max(0, int(phase.t_start))
        b = min(N_STEPS - 1, int(phase.t_end))
        if b < a:
            continue
        steps = np.arange(a, b + 1)
        low_steps = steps[motion.low[steps]]
        compare = None
        if low_steps.size == 0:
            if phase.kind != PhaseKind.STEADY or not phase.v_end < cfg.creep_speed_mps:
                continue
            compare = _phase_free_compare(side, phase)
            if compare is None or not np.nanmean(compare[0]) <= cfg.creep_free_ratio * np.nanmean(
                compare[1]
            ):
                continue
            low_steps = steps[motion.valid[steps]]
        if compare is None:
            compare = _phase_free_compare(side, phase)
        if compare is None:
            # Without a route, treat true stops/steady creeping as waiting.
            if phase.kind in (PhaseKind.STOPPED, PhaseKind.STEADY):
                candidate[low_steps] = True
            else:
                noncandidate_low[low_steps] = True
                for t in low_steps.tolist():
                    noncandidate_reason[int(t)] = (
                        RejectionReason.CURVE
                        if phase.kind == PhaseKind.SLOWING
                        else RejectionReason.LAUNCHING
                    )
            continue
        actual, free_v, curve = compare
        idx = low_steps - a
        actual_low = actual[idx]
        free_low = free_v[idx]
        finite = np.isfinite(actual_low) & np.isfinite(free_low)
        if finite.size:
            diff = free_low[finite] - actual_low[finite]
            mean_diff = float(np.mean(diff))
            max_diff = float(np.max(diff))
        else:
            mean_diff = 0.0
            max_diff = 0.0
        clear_slower = (
            max_diff >= cfg.wait_free_margin_mps
            and mean_diff >= cfg.wait_free_margin_mps * cfg.wait_free_mean_ratio
        )
        if clear_slower:
            candidate[low_steps] = True
        else:
            noncandidate_low[low_steps] = True
            if bool(np.any(curve[idx])):
                why = RejectionReason.CURVE
            elif phase.kind == PhaseKind.SPEEDING_UP:
                why = RejectionReason.LAUNCHING
            else:
                why = RejectionReason.LAUNCHING
            for t in low_steps.tolist():
                noncandidate_reason[int(t)] = why

    signal_mask = motion.causes[RejectionReason.SIGNAL]
    stop_mask = motion.causes[RejectionReason.STOP_SIGN]
    leader_mask = side.leader_mask | signal_mask | stop_mask
    ped_held_mask = np.zeros(N_STEPS, dtype=bool)
    ped_group: dict[str, set[int]] = {}
    if agent_type == int(AgentType.PEDESTRIAN):
        ped_held_mask, ped_group = _pedestrian_wait_explanations(side, candidate)
    explained_mask = leader_mask | ped_held_mask
    group_steps: set[int] = set()
    for vals in ped_group.values():
        group_steps.update(vals)
    if group_steps:
        explained_mask = explained_mask | np.isin(np.arange(N_STEPS), list(group_steps))

    if int(np.count_nonzero(candidate)) == 0:
        for t in np.flatnonzero(noncandidate_low & timing.window).tolist():
            why = noncandidate_reason.get(int(t), RejectionReason.LAUNCHING)
            reasons[why] = reasons.get(why, 0) + np.count_nonzero(
                np.array([noncandidate_reason.get(int(tt), why) == why for tt in [t]])
            )
        # Count reasons cleanly from non-candidate low steps.
        reasons = {}
        for t in np.flatnonzero(noncandidate_low & timing.window).tolist():
            why = noncandidate_reason.get(int(t), RejectionReason.LAUNCHING)
            reasons[why] = reasons.get(why, 0) + 1
        explanations_all.update(
            {
                "curve"
                for t in np.flatnonzero(noncandidate_low & timing.window).tolist()
                if noncandidate_reason.get(int(t)) == RejectionReason.CURVE
            }
        )
        explanations_all.update(
            {
                "launching"
                for t in np.flatnonzero(noncandidate_low & timing.window).tolist()
                if noncandidate_reason.get(int(t)) == RejectionReason.LAUNCHING
            }
        )
        rejection = _dominant_reason(reasons)
        if rejection is None and np.any(motion.low):
            low_steps = np.flatnonzero(motion.low)
            other_usage_early = side.other_usage
            if (
                other_usage_early.exit_basis == "observed"
                and other_usage_early.exit is not None
                and int(low_steps.min()) > other_usage_early.exit + 1e-9
            ):
                rejection = RejectionReason.OPPONENT_ALREADY_CLEARED
            else:
                rejection = RejectionReason.OUTSIDE_CONFLICT
            explanations_all.add(str(rejection.value))
        low_any = motion.low & timing.window
        if not np.any(low_any):
            low_any = motion.low
        detail = None
        step_idx = np.flatnonzero(low_any)
        if step_idx.size:
            detail = IntervalDetail(
                start=int(step_idx[0]),
                end=int(step_idx[-1]),
                kind="no_wait",
                accepted=False,
                reason=rejection,
                explanations=tuple(sorted(explanations_all)),
                duration_s=float(step_idx.size * cfg.dt),
            )
        return Finding(
            False,
            kind="no_wait",
            runs=(),
            rejection=rejection,
            value=0.0 if detail is not None else None,
            explanations=tuple(sorted(explanations_all)),
            details=(detail,) if detail is not None else (),
        )

    # Explanation reasons present on candidate steps.
    for reason, mask in (
        (RejectionReason.SIGNAL, signal_mask),
        (RejectionReason.STOP_SIGN, stop_mask),
        (RejectionReason.LEADER, side.leader_mask),
    ):
        if np.any(candidate & mask):
            explanations_all.add(str(reason.value))
    if np.any(candidate & (ped_held_mask | np.isin(np.arange(N_STEPS), list(group_steps)))):
        explanations_all.add(str(RejectionReason.PEDESTRIAN_SIGNAL.value))

    raw_runs = true_runs(candidate)
    unexplained = candidate & (~explained_mask) & timing.window
    unexplained_runs = true_runs(unexplained)
    # Record candidate portions removed by causes for traceability.
    for a, b in raw_runs:
        steps = np.arange(a, b + 1)
        explained_steps = steps[explained_mask[steps]]
        if explained_steps.size == 0:
            continue
        counts = {
            RejectionReason.SIGNAL: int(np.count_nonzero(signal_mask[steps])),
            RejectionReason.STOP_SIGN: int(np.count_nonzero(stop_mask[steps])),
            RejectionReason.LEADER: int(np.count_nonzero(side.leader_mask[steps])),
            RejectionReason.PEDESTRIAN_SIGNAL: int(
                np.count_nonzero(ped_held_mask[steps])
                + sum(1 for t in steps.tolist() if t in group_steps)
            ),
        }
        why = _dominant_reason({k: v for k, v in counts.items() if v > 0})
        if why is not None:
            reasons[why] = reasons.get(why, 0) + int(explained_steps.size)
        details.append(
            IntervalDetail(
                start=int(explained_steps[0]),
                end=int(explained_steps[-1]),
                kind="explained_wait",
                accepted=False,
                reason=why,
                explanations=tuple(str(k.value) for k, v in counts.items() if v > 0),
                duration_s=float(explained_steps.size * cfg.dt),
            )
        )

    other = side.other_usage
    near_gap_steps = cfg.near_gap_s / cfg.dt
    usage_cache: dict[int, tuple[float, float] | None] = {}

    def usage_at(t: int) -> tuple[float, float] | None:
        if t not in usage_cache:
            usage_cache[t] = (
                None if side.model is None else side.model.usage_from(int(t))
            )
        return usage_cache[t]

    accepted_runs: list[tuple[int, int]] = []
    accepted_details: list[IntervalDetail] = []
    wait_values: list[float] = []
    for a, b in unexplained_runs:
        duration_s = (b - a + 1) * cfg.dt
        wait_steps = 0
        e_start_s: float | None = None
        e_end_s: float | None = None
        if side.model is not None and other.exit is not None:
            u_start = usage_at(a)
            u_end = usage_at(b)
            if u_start is not None:
                e_start_s = (u_start[0] - other.exit) * cfg.dt
            if u_end is not None:
                e_end_s = (u_end[0] - other.exit) * cfg.dt
            for t in range(a, b + 1):
                if not timing.window[t]:
                    continue
                u = usage_at(t)
                if u is None:
                    continue
                if intervals_near(
                    u[0], u[1], other.enter, other.exit, near_gap_steps
                ):
                    wait_steps += 1
        wait_for_opp_s = float(wait_steps * cfg.dt)
        wait_values.append(wait_for_opp_s)
        release = _release_step_after(motion, b, cfg)
        released_after = None
        if release is not None and other.exit is not None:
            released_after = bool(
                -1e-9 <= (release - other.exit) * cfg.dt <= 2.0 + 1e-9
            )
        kind = "stop_wait"
        low_speeds = motion.speed[a : b + 1]
        finite_low = low_speeds[np.isfinite(low_speeds)]
        if finite_low.size and float(np.max(finite_low)) > cfg.stop_speed_mps:
            kind = "creep_wait"
        elif release is not None and release - b <= 3:
            kind = "launch_delay"

        reason: RejectionReason | None = None
        if duration_s < cfg.slow_min_s - 1e-9:
            reason = (
                RejectionReason.OPPONENT_ALREADY_CLEARED
                if other.exit_basis == "observed"
                and other.exit is not None
                and a > other.exit + 1e-9
                else RejectionReason.WAIT_TOO_SHORT
            )
        elif (
            side.is_opponent
            and other.exit_basis == "observed"
            and other.exit is not None
            and (release is None or release > other.exit + 2.0 / cfg.dt + 1e-9)
        ):
            reason = RejectionReason.WAIT_AFTER_OTHER_CLEARED
        if reason is None:
            if wait_for_opp_s <= 1e-9:
                reason = (
                    RejectionReason.OPPONENT_ALREADY_CLEARED
                    if other.exit_basis == "observed"
                    and other.exit is not None
                    and a > other.exit + 1e-9
                    else RejectionReason.NOT_NEAR
                )
            elif wait_for_opp_s < cfg.slow_min_s - 1e-9:
                reason = RejectionReason.WAIT_TOO_SHORT
            elif _too_far_for_crossing(side, b):
                reason = RejectionReason.TOO_FAR

        accepted = reason is None
        if accepted:
            accepted_runs.append((a, b))
        else:
            reasons[reason] = reasons.get(reason, 0) + 1
        detail = IntervalDetail(
            start=int(a),
            end=int(b),
            kind=kind,
            accepted=accepted,
            reason=reason,
            e_before=e_start_s,
            e_after=e_end_s,
            exit_basis=other.exit_basis,
            explanations=tuple(sorted(explanations_all)) if accepted else (),
            duration_s=duration_s,
            wait_for_opponent_s=wait_for_opp_s,
            released_after_other=released_after,
            actual_speed_mps=float(np.median(finite_low)) if finite_low.size else None,
        )
        details.append(detail)
        if accepted:
            accepted_details.append(detail)

    if accepted_runs:
        best = max(
            accepted_details,
            key=lambda d: (d.wait_for_opponent_s or 0.0, d.duration_s or 0.0),
        )
        kinds = {d.kind for d in accepted_details}
        kind = "creep_wait" if "creep_wait" in kinds else (
            "launch_delay" if "launch_delay" in kinds else "stop_wait"
        )
        accepted_val = max((d.wait_for_opponent_s or 0.0) for d in accepted_details)
        return Finding(
            True,
            kind=kind,
            runs=tuple(accepted_runs),
            rejection=None,
            value=accepted_val,
            e_before=best.e_before,
            e_after=best.e_after,
            exit_basis=best.exit_basis,
            explanations=tuple(sorted(explanations_all)),
            details=tuple(details),
            wait_for_opponent_s=accepted_val,
            released_after_other=any(bool(d.released_after_other) for d in accepted_details),
        )
    rejection = _dominant_reason(reasons)
    if rejection is None:
        cand_steps = np.flatnonzero(candidate)
        if (
            other.exit_basis == "observed"
            and other.exit is not None
            and cand_steps.size
            and int(cand_steps[0]) > other.exit + 1e-9
        ):
            rejection = RejectionReason.OPPONENT_ALREADY_CLEARED
        else:
            rejection = RejectionReason.OUTSIDE_CONFLICT
        explanations_all.add(str(rejection.value))
    value = max(wait_values + [0.0]) if wait_values else 0.0
    return Finding(
        False,
        kind="wait",
        runs=(),
        rejection=rejection,
        value=value,
        exit_basis=other.exit_basis,
        explanations=tuple(sorted(explanations_all)),
        details=tuple(details),
        wait_for_opponent_s=value,
    )


def _short_pet_signal_explained(
    late_motion: AgentMotion,
    late_enter: float,
    first_exit: float | None,
    cfg: EvidenceConfig,
) -> bool:
    """Whether a short PET was caused by recorded red holding the later side.

    Only the side that entered the region later can make the gap signal-timed.
    Its red-caused stop/deceleration must still be present at or after the
    earlier side's actual exit minus ``short_pet_signal_margin_s``.  Stop signs
    and a red that ended earlier do not explain why the two passed so close
    together.
    """
    if first_exit is None:
        return False
    # Red after the later side already entered this region belongs to a later
    # crossing, not to waiting for this one.
    last_allowed = min(N_STEPS - 1, int(np.ceil(float(late_enter))))
    red_hold = late_motion.causes[RejectionReason.SIGNAL] & (
        late_motion.low | late_motion.braking
    )
    steps = np.flatnonzero(red_hold[: last_allowed + 1])
    if steps.size == 0:
        return False
    margin_steps = cfg.short_pet_signal_margin_s / cfg.dt
    return bool(float(steps[-1]) >= float(first_exit) - margin_steps - 1e-9)


def short_pet(side: SideFacts, other_motion: AgentMotion) -> Finding:
    """Short same-place PET, only when both were observed and not signal-timed."""
    cfg = side.config
    timing = side.timing
    pet = timing.pet
    if pet is None:
        reason = (
            RejectionReason.INFERRED_ONLY
            if timing.subject is not None and timing.opponent is not None
            else RejectionReason.NOT_NEAR
        )
        return Finding(False, kind="short_pet", rejection=reason)
    if pet >= cfg.short_pet_s - 1e-9:
        reason = (
            RejectionReason.PET_NOT_SHORT
            if np.any(timing.window)
            else RejectionReason.OUTSIDE_CONFLICT
        )
        run = timing.conflict_runs[0] if timing.conflict_runs else (0, 0)
        detail = IntervalDetail(
            start=int(run[0]),
            end=int(run[1]),
            kind="short_pet",
            accepted=False,
            reason=reason,
            exit_basis="observed",
            actual_speed_mps=float(pet),
        )
        return Finding(
            False,
            kind="short_pet",
            rejection=reason,
            value=float(pet),
            exit_basis="observed",
            details=(detail,),
        )
    subject_pass = timing.subject
    opponent_pass = timing.opponent
    s_enter = subject_pass.actual_enter if subject_pass is not None else None
    o_enter = opponent_pass.actual_enter if opponent_pass is not None else None
    # Only recorded red holding the side that entered later until the earlier
    # side had almost left the region can make the gap signal-timed.
    opp_motion = side.motion if side.is_opponent else other_motion
    subj_motion = other_motion if side.is_opponent else side.motion
    rejection: RejectionReason | None = None
    if s_enter is not None and o_enter is not None:
        if o_enter <= s_enter:
            late_motion, first_pass, late_enter = subj_motion, opponent_pass, s_enter
        else:
            late_motion, first_pass, late_enter = opp_motion, subject_pass, o_enter
        first_exit = first_pass.actual_exit if first_pass is not None else None
        if _short_pet_signal_explained(late_motion, late_enter, first_exit, cfg):
            rejection = RejectionReason.SIGNAL
    if rejection is None and (
        (subject_pass is not None and subject_pass.start_basis != "observed")
        or (opponent_pass is not None and opponent_pass.start_basis != "observed")
    ):
        rejection = RejectionReason.INFERRED_ONLY
    run = timing.conflict_runs[0] if timing.conflict_runs else (0, 0)
    if rejection is not None:
        detail = IntervalDetail(
            start=int(run[0]),
            end=int(run[1]),
            kind="short_pet",
            accepted=False,
            reason=rejection,
            exit_basis="observed",
            explanations=(str(rejection.value),),
            actual_speed_mps=float(pet),
        )
        return Finding(
            False,
            kind="short_pet",
            rejection=rejection,
            value=float(pet),
            exit_basis="observed",
            explanations=(str(rejection.value),),
            details=(detail,),
        )
    detail = IntervalDetail(
        start=int(run[0]),
        end=int(run[1]),
        kind="short_pet",
        accepted=True,
        exit_basis="observed",
        actual_speed_mps=float(pet),
    )
    return Finding(
        True,
        kind="short_pet",
        runs=timing.conflict_runs,
        value=float(pet),
        exit_basis="observed",
        details=(detail,),
    )


def aborted(side: SideFacts) -> Finding:
    """Did the subject give up a movement it had begun during the conflict?"""
    cfg = side.config
    timing = side.timing
    step = timing.gave_up_step
    if step is None:
        return Finding(False)
    grace_steps = int(round(cfg.reaction_grace_s / cfg.dt))
    in_window = int(step) <= _last_window(timing) and any(
        a <= int(step) <= b + grace_steps for a, b in timing.conflict_runs
    )
    if not in_window:
        detail = IntervalDetail(
            start=int(step),
            end=int(step),
            kind="aborted",
            accepted=False,
            reason=RejectionReason.OUTSIDE_CONFLICT,
            explanations=(str(RejectionReason.OUTSIDE_CONFLICT.value),),
        )
        return Finding(
            False,
            kind="aborted",
            rejection=RejectionReason.OUTSIDE_CONFLICT,
            value=float(step),
            explanations=(str(RejectionReason.OUTSIDE_CONFLICT.value),),
            details=(detail,),
        )
    detail = IntervalDetail(start=int(step), end=int(step), kind="aborted", accepted=True)
    return Finding(
        True,
        kind="aborted",
        runs=((int(step), int(step)),),
        value=float(step),
        details=(detail,),
    )
