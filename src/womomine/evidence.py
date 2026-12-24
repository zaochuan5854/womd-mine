"""Per-opponent decision evidence shared by detector types (spec 3.2-3.6).

Detector-independent: checks whether *this* opponent in *this* conflict region
changed the subject/opponent motion or produced a short PET while the 3.2
conflict condition held.  Bodies are measured as rectangles; route extensions
give inferred passages with an explicit observed/inferred basis.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from womomine import behavior, kinematics
from womomine.events import Evidence, Opponent, Outcome, YieldEvidence
from womomine.types import AgentType, Scenario, SignalState

N_STEPS = 91


class RejectionReason(StrEnum):
    """Fixed, aggregatable reasons for rejecting an evidence candidate."""

    RED_SIGNAL = "red_signal"
    STOP_SIGN = "stop_sign"
    LEADER = "leader"
    OTHER_OPPONENT = "other_opponent"
    LAUNCHING = "launching"
    OPPONENT_ALREADY_CLEARED = "opponent_already_cleared"
    OUTSIDE_CONFLICT = "outside_conflict"
    NO_PATH_OVERLAP = "no_path_overlap"
    OPPONENT_HELD_BY_SIGNAL = "opponent_held_by_signal"
    NO_CONFLICT = "no_conflict"
    INFERRED_ONLY = "inferred_only"


_REASON_PRIORITY = {
    RejectionReason.NO_PATH_OVERLAP: 0,
    RejectionReason.OPPONENT_HELD_BY_SIGNAL: 1,
    RejectionReason.RED_SIGNAL: 2,
    RejectionReason.STOP_SIGN: 3,
    RejectionReason.LAUNCHING: 4,
    RejectionReason.LEADER: 5,
    RejectionReason.OTHER_OPPONENT: 6,
    RejectionReason.OPPONENT_ALREADY_CLEARED: 7,
    RejectionReason.OUTSIDE_CONFLICT: 8,
    RejectionReason.INFERRED_ONLY: 9,
}


@dataclass(frozen=True)
class EvidenceConfig:
    """Thresholds with units (initial values, tuned on training only)."""

    dt: float = kinematics.DT
    max_gap_s: float = 0.5
    subject_near_m: float = 30.0
    subject_eta_s: float = 3.0
    opponent_eta_s: float = 6.0
    min_conflict_s: float = 0.5
    eta_min_speed_mps: float = 0.1
    slow_speed_mps: float = 2.0
    slow_min_s: float = 1.0
    stop_speed_mps: float = 0.5
    decel_mps2: float = 1.5
    decel_window_s: float = 0.5
    short_pet_s: float = 3.0
    reaction_grace_s: float = 1.0
    free_flow_accel_mps2: float = 1.5
    free_flow_moving_speed_mps: float = 2.0
    default_speed_limit_mps: float = 13.4
    launch_noise_mps: float = 0.15
    launch_lookahead_s: float = 1.0
    launch_min_rise_mps: float = 0.12
    signal_release_grace_s: float = 1.0
    stop_sign_normal_wait_s: float = 1.5
    stop_sign_decel_lookback_s: float = 1.5
    stop_sign_near_m: float = 12.0
    other_opponent_margin_steps: float = 1.0
    yield_overlap_s: float = 3.0
    abort_reversal_m: float = 1.0
    route_sample_m: float = 0.5
    area_eps_m2: float = 1e-4
    ttc_horizon_s: float = 10.0
    path_overlap_min_area_m2: float = 1e-3


DEFAULT_CONFIG = EvidenceConfig()


@dataclass
class PassageInterval:
    """Body occupancy of the region; basis is observed or route-inferred."""

    start: float | None = None
    end: float | None = None
    start_basis: Literal["observed", "inferred"] | None = None
    end_basis: Literal["observed", "inferred"] | None = None
    actual: bool = False

    @property
    def actual_enter(self) -> float | None:
        return self.start if self.start_basis == "observed" else None

    @property
    def actual_exit(self) -> float | None:
        return self.end if self.actual_enter is not None and self.end_basis == "observed" else None


@dataclass
class OpponentAssessment:
    """Per-opponent conflict, passage, evidence and difficulty values."""

    subject: int
    opponent: int
    opponent_id: int
    subject_id: int
    object_type: AgentType
    region: np.ndarray
    conflict_runs: list[tuple[int, int]] = field(default_factory=list)
    t_start: float | None = None
    subject_interval: PassageInterval | None = None
    opponent_interval: PassageInterval | None = None
    passed_before_subject: bool | None = None
    pet: float | None = None
    evidence: list[Evidence] = field(default_factory=list)
    rejected: dict[Evidence, RejectionReason] = field(default_factory=dict)
    subject_slow_intervals: list[tuple[int, int, float]] = field(default_factory=list)
    subject_decel_intervals: list[tuple[int, int, float]] = field(default_factory=list)
    subject_stop_intervals: list[tuple[int, int]] = field(default_factory=list)
    opponent_slow_intervals: list[tuple[int, int, float]] = field(default_factory=list)
    opponent_decel_intervals: list[tuple[int, int, float]] = field(default_factory=list)
    t_decision_candidates: list[int] = field(default_factory=list)
    wait_time: float | None = None
    yield_evidence: YieldEvidence = YieldEvidence.NONE
    required_decel: float | None = None
    min_ttc: float | None = None
    max_decel: float | None = None
    subject_max_decel: float | None = None
    aborted: bool = False
    eligibility_rejection: RejectionReason | None = None

    @property
    def has_evidence(self) -> bool:
        return bool(self.evidence)


@dataclass
class EventSummary:
    """Event-level values ready to pass to ``events.Event``."""

    t_start: int | None = None
    t_decision: int | None = None
    t_conflict: int | None = None
    t_end: int | None = None
    outcome: Outcome = Outcome.UNRESOLVED
    yield_evidence: YieldEvidence = YieldEvidence.NONE
    min_pet: float | None = None
    min_ttc: float | None = None
    subject_max_decel: float | None = None
    required_decel: float | None = None
    wait_time: float | None = None
    rejected_gaps: int | None = None
    accepted_gap: float | None = None
    num_opponents: int | None = None
    opponents: list[Opponent] = field(default_factory=list)
    assessments: list[OpponentAssessment] = field(default_factory=list)

    def to_event_kwargs(self) -> dict[str, Any]:
        return {
            k: getattr(self, k)
            for k in (
                "opponents",
                "t_start",
                "t_decision",
                "t_conflict",
                "t_end",
                "outcome",
                "yield_evidence",
                "min_pet",
                "min_ttc",
                "subject_max_decel",
                "required_decel",
                "wait_time",
                "rejected_gaps",
                "accepted_gap",
                "num_opponents",
            )
        }


def _region_polygon(region: Any) -> Polygon:
    if isinstance(region, Polygon):
        poly = region
    else:
        poly = Polygon(np.asarray(region, dtype=np.float64).reshape(-1, 2))
    if not poly.is_valid:
        poly = poly.buffer(0)
    if not isinstance(poly, Polygon) or poly.is_empty:
        parts = [g for g in getattr(poly, "geoms", []) if isinstance(g, Polygon)]
        poly = max(parts, key=lambda p: p.area) if parts else Polygon()
    return poly


def _extract_points(route: Any) -> np.ndarray | None:
    if route is None:
        return None
    pts = getattr(route, "points", route)
    try:
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
        return None
    keep = np.ones(arr.shape[0], dtype=bool)
    if arr.shape[0] > 1:
        keep[1:] = np.linalg.norm(np.diff(arr, axis=0), axis=1) > 1e-09
    arr = arr[keep]
    return arr if arr.shape[0] >= 2 else None


def _agent_size(agents: Any, agent: int) -> tuple[float, float]:
    fallback = {1: (4.5, 1.9), 2: (0.6, 0.6), 3: (1.8, 0.6), 4: (1.0, 1.0)}
    size = np.asarray(agents.size[agent], dtype=np.float64).reshape(2)
    fl, fw = fallback.get(int(agents.types[agent]), (4.5, 1.9))
    length = float(size[0]) if np.isfinite(size[0]) and size[0] > 0 else fl
    width = float(size[1]) if np.isfinite(size[1]) and size[1] > 0 else fw
    return (length, width)


def _box_poly(xy: np.ndarray, heading: float, length: float, width: float) -> Polygon:
    verts = kinematics.oriented_box_vertices(
        np.asarray(xy, dtype=np.float64), float(heading), length, width
    )
    return Polygon(verts)


def _overlap_area(box: Polygon, region: Polygon, cfg: EvidenceConfig) -> float:
    if box.is_empty or not box.intersects(region):
        return 0.0
    return float(box.intersection(region).area)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, val in enumerate(np.asarray(mask, dtype=bool).tolist()):
        if val and start is None:
            start = i
        elif not val and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _agent_geometry(
    interp: kinematics.InterpolationResult,
    agents: Any,
    agent: int,
    region: Polygon,
    cfg: EvidenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    inside = np.zeros(N_STEPS, dtype=bool)
    dist = np.full(N_STEPS, np.inf, dtype=np.float64)
    length, width = _agent_size(agents, agent)
    valid = np.asarray(interp.valid[agent], dtype=bool)
    for t in np.flatnonzero(valid).tolist():
        h = float(interp.heading[agent, t])
        xy = np.asarray(interp.xy[agent, t], dtype=np.float64)
        if not (np.isfinite(xy).all() and np.isfinite(h)):
            continue
        box = _box_poly(xy, h, length, width)
        if not box.intersects(region):
            dist[t] = float(box.distance(region))
            continue
        area = _overlap_area(box, region, cfg)
        if area > cfg.area_eps_m2:
            inside[t] = True
            dist[t] = 0.0
        else:
            dist[t] = float(box.distance(region))
    return (inside, dist)


def _pose_at(
    interp: kinematics.InterpolationResult, agent: int, t0: int, t1: int, frac: float
) -> tuple[np.ndarray, float] | None:
    xy0 = np.asarray(interp.xy[agent, t0], dtype=np.float64)
    xy1 = np.asarray(interp.xy[agent, t1], dtype=np.float64)
    h0 = float(interp.heading[agent, t0])
    h1 = float(interp.heading[agent, t1])
    if not (
        np.isfinite(xy0).all() and np.isfinite(xy1).all() and np.isfinite(h0) and np.isfinite(h1)
    ):
        return None
    delta = (h1 - h0 + np.pi) % (2.0 * np.pi) - np.pi
    return (xy0 * (1.0 - frac) + xy1 * frac, h0 + frac * delta)


def _boundary_fraction(
    interp: kinematics.InterpolationResult,
    agent: int,
    t_out: int,
    t_in: int,
    region: Polygon,
    length: float,
    width: float,
    cfg: EvidenceConfig,
    *,
    entering: bool,
) -> float:
    lo, hi = (0.0, 1.0)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        pose = _pose_at(interp, agent, t_out, t_in, mid)
        hit = False
        if pose is not None:
            hit = (
                _overlap_area(_box_poly(pose[0], pose[1], length, width), region, cfg)
                > cfg.area_eps_m2
            )
        if entering:
            if hit:
                hi = mid
            else:
                lo = mid
        elif hit:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) if entering else lo


def _travel_time(distance: float, speed: float, cfg: EvidenceConfig) -> float:
    d = max(0.0, float(distance))
    if d <= 1e-09:
        return 0.0
    v = max(0.0, float(speed)) if np.isfinite(speed) else 0.0
    cap = max(cfg.default_speed_limit_mps, v)
    if v >= cfg.free_flow_moving_speed_mps:
        return d / v
    a = max(cfg.free_flow_accel_mps2, 1e-06)
    d_cap = (cap * cap - v * v) / (2.0 * a)
    if d <= d_cap:
        return (-v + float(np.sqrt(max(0.0, v * v + 2.0 * a * d)))) / a
    return (cap - v) / a + (d - d_cap) / cap


def _route_boxes_overlap(
    interp: kinematics.InterpolationResult,
    agent: int,
    step: int,
    line: LineString,
    s0: float,
    s1: float,
    region: Polygon,
    length: float,
    width: float,
    cfg: EvidenceConfig,
) -> list[tuple[float, bool]]:
    total = float(line.length)
    lo = max(0.0, min(s0, s1))
    hi = min(total, max(s0, s1))
    if hi - lo <= 1e-09:
        return []
    n = max(2, int(np.ceil((hi - lo) / cfg.route_sample_m)) + 1)
    out: list[tuple[float, bool]] = []
    for s in np.linspace(lo, hi, n):
        p = line.interpolate(float(s))
        p2 = line.interpolate(min(total, float(s) + 0.15))
        p1 = line.interpolate(max(0.0, float(s) - 0.15))
        d = np.array([p2.x - p1.x, p2.y - p1.y], dtype=np.float64)
        if np.linalg.norm(d) <= 1e-09:
            continue
        h = float(np.arctan2(d[1], d[0]))
        hit = (
            _overlap_area(_box_poly(np.array([p.x, p.y]), h, length, width), region, cfg)
            > cfg.area_eps_m2
        )
        out.append((float(s), hit))
    return out


def _infer_route_passage(
    interp: kinematics.InterpolationResult,
    agents: Any,
    agent: int,
    route_pts: np.ndarray,
    region: Polygon,
    cfg: EvidenceConfig,
) -> PassageInterval | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    last = int(valid[-1])
    pos = np.asarray(interp.xy[agent, last], dtype=np.float64)
    vel = np.asarray(interp.vel[agent, last], dtype=np.float64)
    speed = float(np.linalg.norm(vel)) if np.isfinite(vel).all() else 0.0
    line = LineString(route_pts)
    s0 = float(line.project(Point(float(pos[0]), float(pos[1]))))
    if float(Point(float(pos[0]), float(pos[1])).distance(line)) > 3.0:
        return None
    length, width = _agent_size(agents, agent)
    samples = _route_boxes_overlap(
        interp, agent, last, line, s0, float(line.length), region, length, width, cfg
    )
    hits = [s for s, hit in samples if hit]
    if not hits:
        return None
    enter_s, exit_s = (min(hits), max(hits))
    t_enter = float(last) + _travel_time(enter_s - s0, speed, cfg) / cfg.dt
    t_exit = float(last) + _travel_time(exit_s - s0, speed, cfg) / cfg.dt
    return PassageInterval(
        start=max(float(last), t_enter),
        end=max(t_enter, t_exit),
        start_basis="inferred",
        end_basis="inferred",
        actual=False,
    )


def _infer_route_exit(
    interp: kinematics.InterpolationResult,
    agents: Any,
    agent: int,
    last_inside: int,
    route_pts: np.ndarray,
    region: Polygon,
    cfg: EvidenceConfig,
) -> float | None:
    pos = np.asarray(interp.xy[agent, last_inside], dtype=np.float64)
    if not np.isfinite(pos).all():
        return None
    vel = np.asarray(interp.vel[agent, last_inside], dtype=np.float64)
    speed = float(np.linalg.norm(vel)) if np.isfinite(vel).all() else 0.0
    line = LineString(route_pts)
    s0 = float(line.project(Point(float(pos[0]), float(pos[1]))))
    if float(Point(float(pos[0]), float(pos[1])).distance(line)) > 3.0:
        return None
    length, width = _agent_size(agents, agent)
    samples = _route_boxes_overlap(
        interp, agent, last_inside, line, s0, float(line.length), region, length, width, cfg
    )
    [s for s, hit in samples if not hit and s > s0]
    hit_max = max((s for s, hit in samples if hit), default=None)
    if hit_max is None:
        return None
    after = [s for s, hit in samples if not hit and s > hit_max]
    if not after:
        return None
    exit_s = min(after)
    return float(last_inside) + _travel_time(exit_s - s0, speed, cfg) / cfg.dt


def _passage_interval(
    interp: kinematics.InterpolationResult,
    agents: Any,
    agent: int,
    region: Polygon,
    inside: np.ndarray,
    route_pts: np.ndarray | None,
    cfg: EvidenceConfig,
) -> PassageInterval | None:
    valid = np.asarray(interp.valid[agent], dtype=bool)
    runs = _runs(inside & valid)
    length, width = _agent_size(agents, agent)
    if runs:
        a, b = runs[0]
        before = np.flatnonzero(valid[:a])
        if a == 0 or before.size == 0:
            start = float(a)
        else:
            p = int(before[-1])
            frac = _boundary_fraction(
                interp, agent, p, a, region, length, width, cfg, entering=True
            )
            start = p + frac * (a - p)
        after = np.flatnonzero(valid[b + 1 :])
        end: float | None = None
        end_basis: Literal["observed", "inferred"] | None = None
        if after.size:
            n = b + 1 + int(after[0])
            frac = _boundary_fraction(
                interp, agent, n, b, region, length, width, cfg, entering=False
            )
            end = b + frac * (n - b)
            end_basis = "observed"
        elif route_pts is not None:
            inf_end = _infer_route_exit(interp, agents, agent, b, route_pts, region, cfg)
            if inf_end is not None and inf_end >= start:
                end = max(start, inf_end)
                end_basis = "inferred"
        return PassageInterval(start, end, "observed", end_basis, actual=True)
    if route_pts is not None:
        return _infer_route_passage(interp, agents, agent, route_pts, region, cfg)
    return None


def _condition_mask(
    interp: kinematics.InterpolationResult,
    agent: int,
    inside: np.ndarray,
    dist: np.ndarray,
    passage: PassageInterval | None,
    region: Polygon,
    cfg: EvidenceConfig,
    *,
    is_subject: bool,
) -> np.ndarray:
    valid = np.asarray(interp.valid[agent], dtype=bool)
    cond = np.zeros(N_STEPS, dtype=bool)
    max_eta = cfg.subject_eta_s if is_subject else cfg.opponent_eta_s
    centroid = region.centroid
    cx, cy = (float(centroid.x), float(centroid.y))
    end = passage.end if passage is not None else None
    start_obs = passage.start if passage is not None and passage.start_basis == "observed" else None
    for t in np.flatnonzero(valid).tolist():
        if inside[t]:
            cond[t] = True
            continue
        if end is not None and t > end + 1e-09:
            continue
        if is_subject and dist[t] <= cfg.subject_near_m + 1e-09:
            cond[t] = True
            continue
        xy = np.asarray(interp.xy[agent, t], dtype=np.float64)
        vel = np.asarray(interp.vel[agent, t], dtype=np.float64)
        if not (np.isfinite(xy).all() and np.isfinite(vel).all()):
            continue
        speed = float(np.linalg.norm(vel))
        toward = (cx - xy[0]) * vel[0] + (cy - xy[1]) * vel[1] > 0.0
        if (
            speed > cfg.eta_min_speed_mps
            and toward
            and np.isfinite(dist[t])
            and float(dist[t]) / speed <= max_eta + 1e-09
        ):
            cond[t] = True
            continue
        if (
            start_obs is not None
            and start_obs >= t - 1e-09
            and (start_obs - t) * cfg.dt <= max_eta + 1e-09
        ):
            cond[t] = True
    return cond


def _paths_overlap(
    agents: Any,
    subject: int,
    opponent: int,
    subject_route: np.ndarray | None,
    opponent_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> bool | None:
    if subject_route is None or opponent_route is None:
        return None
    _, ws = _agent_size(agents, subject)
    _, wo = _agent_size(agents, opponent)
    a = LineString(subject_route).buffer(0.5 * ws, cap_style="flat")
    b = LineString(opponent_route).buffer(0.5 * wo, cap_style="flat")
    if not a.intersects(b):
        return False
    return float(a.intersection(b).area) > cfg.path_overlap_min_area_m2


def _effective_signal_series(states: np.ndarray) -> np.ndarray:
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


def _signal_masks(ctx: Any, agent: int) -> tuple[np.ndarray, np.ndarray]:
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
        eff = _effective_signal_series(states)
        red |= np.isin(eff, [int(SignalState.STOP), int(SignalState.ARROW_STOP)])
        green |= np.isin(eff, [int(SignalState.GO), int(SignalState.ARROW_GO)])
    return (red, green)


def _signal_explained_mask(red: np.ndarray, cfg: EvidenceConfig) -> np.ndarray:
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


def _stop_sign_mask(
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
    for a, _b in _runs(stop_mask):
        p = np.asarray(interp.xy[agent, a], dtype=np.float64)
        if not any(float(np.linalg.norm(p - pos)) <= cfg.stop_sign_near_m for pos in controlled):
            continue
        lo = max(0, a - int(round(cfg.stop_sign_decel_lookback_s / cfg.dt)))
        hi = min(N_STEPS - 1, a + int(round(cfg.stop_sign_normal_wait_s / cfg.dt)))
        mask[lo : hi + 1] = True
    return mask


def _launch_mask(speed: np.ndarray, valid: np.ndarray, cfg: EvidenceConfig) -> np.ndarray:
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
    for a, b in _runs(slow_mask):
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


def _bcfg(cfg: EvidenceConfig) -> behavior.BehaviorConfig:
    return behavior.BehaviorConfig(
        dt=cfg.dt,
        max_gap_s=cfg.max_gap_s,
        slow_speed_mps=cfg.slow_speed_mps,
        slow_min_duration_s=cfg.slow_min_s,
        decel_threshold_mps2=cfg.decel_mps2,
        decel_window_s=cfg.decel_window_s,
        free_flow_accel_mps2=cfg.free_flow_accel_mps2,
        free_flow_moving_speed_mps=cfg.free_flow_moving_speed_mps,
        default_speed_limit_mps=cfg.default_speed_limit_mps,
    )


def _urgency_from_passage(
    interp: kinematics.InterpolationResult,
    agent: int,
    passage: PassageInterval | None,
    region: Polygon,
    cfg: EvidenceConfig,
) -> np.ndarray:
    out = np.full(N_STEPS, np.inf, dtype=np.float64)
    centroid = region.centroid
    cx, cy = (float(centroid.x), float(centroid.y))
    for t in range(N_STEPS):
        if passage is not None and passage.start is not None:
            if t < passage.start - 1e-09:
                out[t] = passage.start - t
            elif passage.end is None or t <= passage.end + 1e-09:
                out[t] = 0.0
            continue
        if not interp.valid[agent, t]:
            continue
        xy = np.asarray(interp.xy[agent, t], dtype=np.float64)
        vel = np.asarray(interp.vel[agent, t], dtype=np.float64)
        if not (np.isfinite(xy).all() and np.isfinite(vel).all()):
            continue
        speed = float(np.linalg.norm(vel))
        if speed <= cfg.eta_min_speed_mps:
            continue
        if (cx - xy[0]) * vel[0] + (cy - xy[1]) * vel[1] <= 0.0:
            continue
        d = float(region.distance(Point(float(xy[0]), float(xy[1]))))
        out[t] = d / speed / cfg.dt
    return out


def _other_opponent_mask(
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
    current = _urgency_from_passage(interp, opponent, opp_passage, region, cfg)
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
                reg = _region_polygon(item.region)
        elif hasattr(item, "opponent"):
            other = int(item.opponent)
            if getattr(item, "region", None) is not None:
                reg = _region_polygon(item.region)
            enter = getattr(item, "opponent_enter", None)
            exit_ = getattr(item, "opponent_exit", None)
            passage = PassageInterval(
                None if enter is None else float(enter),
                None if exit_ is None else float(exit_),
                "observed" if enter is not None else None,
                "observed" if exit_ is not None else None,
                enter is not None,
            )
        elif isinstance(item, (int, np.integer)):
            other = int(item)
            if other not in (subject, opponent):
                try:
                    inside, dist = _agent_geometry(interp, ctx.scenario.agents, other, reg, cfg)
                    passage = _passage_interval(
                        interp, ctx.scenario.agents, other, reg, inside, None, cfg
                    )
                except Exception:
                    passage = None
        if other is None or other in (opponent, subject) or other in seen:
            continue
        seen.add(other)
        if not 0 <= other < len(ctx.scenario.agents.ids):
            continue
        u = _urgency_from_passage(interp, other, passage, reg, cfg)
        best_other = np.minimum(best_other, u)
    horizon = cfg.opponent_eta_s / cfg.dt + 1e-09
    explained = (best_other < current - cfg.other_opponent_margin_steps) & (best_other <= horizon)
    return explained


def _evaluate(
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
    runs = [(a, b) for a, b in _runs(remaining) if (b - a) * cfg.dt >= min_duration_s - 1e-09]
    if runs:
        return (True, runs, None)
    if counts:
        reason = max(counts.items(), key=lambda kv: (kv[1], -_REASON_PRIORITY.get(kv[0], 99)))[0]
        return (False, [], reason)
    return (False, [], outside_reason)


def _order_and_pet(
    subj: PassageInterval | None, opp: PassageInterval | None, dt: float
) -> tuple[bool | None, float | None]:
    s_enter = subj.actual_enter if subj is not None else None
    s_exit = subj.actual_exit if subj is not None else None
    o_enter = opp.actual_enter if opp is not None else None
    o_exit = opp.actual_exit if opp is not None else None
    if o_enter is None:
        return (False if s_enter is not None else None, None)
    if s_enter is None:
        return (True if o_exit is not None else None, None)
    if o_exit is not None and o_exit <= s_enter + 1e-09:
        return (True, max(0.0, (s_enter - o_exit) * dt))
    if s_exit is not None and s_exit <= o_enter + 1e-09:
        return (False, max(0.0, (o_enter - s_exit) * dt))
    if o_enter < s_enter - 1e-09:
        first = "opponent"
    elif s_enter < o_enter - 1e-09:
        first = "subject"
    elif s_exit is not None and o_exit is not None and (o_exit < s_exit):
        first = "opponent"
    else:
        first = "subject"
    if first == "opponent":
        pet = max(0.0, (s_enter - o_exit) * dt) if o_exit is not None else None
        return (True, pet)
    pet = max(0.0, (o_enter - s_exit) * dt) if s_exit is not None else None
    return (False, pet)


def _path_for_agent(
    interp: kinematics.InterpolationResult, agent: int, t_start: float, route_pts: np.ndarray | None
) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return (None, None, None)
    idx = valid[np.argmin(np.abs(valid.astype(float) - float(t_start)))]
    pos = np.asarray(interp.xy[agent, int(idx)], dtype=np.float64)
    if not np.isfinite(pos).all():
        return (None, None, None)
    vel = np.asarray(interp.vel[agent, int(idx)], dtype=np.float64)
    speed = float(np.linalg.norm(vel)) if np.isfinite(vel).all() else 0.0
    parts = [pos[None, :]]
    later = valid[valid >= idx]
    if later.size > 1:
        pts = np.asarray(interp.xy[agent, later], dtype=np.float64)
        if np.isfinite(pts).all():
            parts.append(pts[1:])
    if route_pts is not None:
        parts.append(route_pts)
    raw = np.vstack(parts)
    keep = np.ones(raw.shape[0], dtype=bool)
    if raw.shape[0] > 1:
        keep[1:] = np.linalg.norm(np.diff(raw, axis=0), axis=1) > 1e-06
    raw = raw[keep]
    return (raw if raw.shape[0] >= 2 else None, pos, speed)


def _distance_to_region(
    path_pts: np.ndarray, start_pos: np.ndarray, region: Polygon
) -> float | None:
    line = LineString(path_pts)
    s0 = float(line.project(Point(float(start_pos[0]), float(start_pos[1]))))
    inter = line.intersection(region)
    if inter.is_empty:
        return None
    coords: list[tuple[float, float]] = []
    geoms = list(getattr(inter, "geoms", [inter]))
    while geoms:
        g = geoms.pop()
        if hasattr(g, "exterior"):
            coords.extend(list(g.exterior.coords))
        elif hasattr(g, "coords"):
            coords.extend(list(g.coords))
        elif hasattr(g, "geoms"):
            geoms.extend(list(g.geoms))
    cand = []
    for c in coords:
        s = float(line.project(Point(float(c[0]), float(c[1]))))
        if s >= s0 - 1e-06:
            cand.append(s)
    if not cand:
        return None
    return max(0.0, min(cand) - s0)


def _virtual_arrival(
    ctx: Any,
    subject: int,
    t_start: float,
    region: Polygon,
    subject_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> float | None:
    path, pos, _speed = _path_for_agent(ctx.interp, subject, t_start, subject_route)
    if path is None or pos is None:
        return None
    dist = _distance_to_region(path, pos, region)
    if dist is None:
        return None
    try:
        return behavior.free_flow_arrival(
            ctx.scenario, subject, float(t_start), path, dist, None, _bcfg(cfg)
        )
    except Exception:
        return None


def _required_decel(
    ctx: Any,
    subject: int,
    region: Polygon,
    t_start: float,
    opponent_target: float | None,
    subject_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> float | None:
    if opponent_target is None or opponent_target <= t_start:
        return None
    path, pos, speed = _path_for_agent(ctx.interp, subject, t_start, subject_route)
    if path is None or pos is None or speed is None:
        return None
    dist = _distance_to_region(path, pos, region)
    if dist is None or dist <= 0.001:
        return None
    arrival = (float(opponent_target) - float(t_start)) * cfg.dt
    try:
        val = behavior.required_decel(speed, dist, arrival)
    except Exception:
        return None
    if not np.isfinite(val) or val < 0:
        return None
    return float(val)


def _min_ttc(
    interp: kinematics.InterpolationResult,
    agents: Any,
    subject: int,
    opponent: int,
    lo: int,
    hi: int,
    cfg: EvidenceConfig,
) -> float | None:
    ls, ws = _agent_size(agents, subject)
    lo_, wo = _agent_size(agents, opponent)
    hl_s, hw_s, hl_o, hw_o = (0.5 * ls, 0.5 * ws, 0.5 * lo_, 0.5 * wo)
    best: float | None = None
    for t in range(max(0, lo), min(N_STEPS - 1, hi) + 1):
        if not (bool(interp.valid[subject, t]) and bool(interp.valid[opponent, t])):
            continue
        ps = np.asarray(interp.xy[subject, t], dtype=np.float64)
        po = np.asarray(interp.xy[opponent, t], dtype=np.float64)
        vs = np.asarray(interp.vel[subject, t], dtype=np.float64)
        vo = np.asarray(interp.vel[opponent, t], dtype=np.float64)
        hs = float(interp.heading[subject, t])
        ho = float(interp.heading[opponent, t])
        if not (
            np.isfinite(ps).all() and np.isfinite(po).all() and np.isfinite(hs) and np.isfinite(ho)
        ):
            continue
        us = np.array([np.cos(hs), np.sin(hs)])
        vls = np.array([-np.sin(hs), np.cos(hs)])
        uo = np.array([np.cos(ho), np.sin(ho)])
        vlo = np.array([-np.sin(ho), np.cos(ho)])
        d = po - ps
        vr = vo - vs
        tau_lo, tau_hi = (0.0, cfg.ttc_horizon_s)
        hit = True
        for axis in (us, vls, uo, vlo):
            r = (
                abs(float(axis @ us)) * hl_s
                + abs(float(axis @ vls)) * hw_s
                + abs(float(axis @ uo)) * hl_o
                + abs(float(axis @ vlo)) * hw_o
            )
            da, va = (float(axis @ d), float(axis @ vr))
            if abs(va) <= 1e-09:
                if abs(da) > r + 1e-09:
                    hit = False
                    break
                continue
            t1, t2 = ((-r - da) / va, (r - da) / va)
            if t1 > t2:
                t1, t2 = (t2, t1)
            tau_lo, tau_hi = (max(tau_lo, t1), min(tau_hi, t2))
            if tau_lo > tau_hi + 1e-09:
                hit = False
                break
        if hit and tau_lo <= tau_hi + 1e-09 and (tau_hi >= -1e-09):
            tau = max(0.0, tau_lo)
            if best is None or tau < best:
                best = tau
    return best


def _max_decel_value(
    accel: np.ndarray, valid: np.ndarray, lo: int = 0, hi: int = N_STEPS - 1
) -> float | None:
    vals = np.asarray(accel, dtype=np.float64)[max(0, lo) : min(N_STEPS - 1, hi) + 1]
    m = np.asarray(valid, dtype=bool)[max(0, lo) : min(N_STEPS - 1, hi) + 1]
    finite = vals[m & np.isfinite(vals)]
    if finite.size == 0:
        return None
    return float(np.min(finite))


def _aborted_state(
    interp: kinematics.InterpolationResult,
    subject: int,
    subject_pass: PassageInterval | None,
    subject_route: np.ndarray | None,
    cfg: EvidenceConfig,
) -> tuple[bool, int | None]:
    valid = np.flatnonzero(np.asarray(interp.valid[subject], dtype=bool))
    if valid.size == 0:
        return (False, None)
    speed = kinematics.speed(interp.vel[subject], interp.valid[subject])
    last = int(valid[-1])
    end_speed = float(speed[last]) if np.isfinite(speed[last]) else None
    enter = subject_pass.actual_enter if subject_pass is not None else None
    exit_ = subject_pass.actual_exit if subject_pass is not None else None
    if enter is not None:
        if exit_ is not None:
            return (False, None)
        if end_speed is not None and end_speed < cfg.slow_speed_mps:
            inside_steps = valid[
                (valid >= enter - 1e-09)
                & np.isfinite(speed[valid])
                & (speed[valid] < cfg.slow_speed_mps)
            ]
            step = int(inside_steps[0]) if inside_steps.size else int(round(enter))
            return (True, step)
        if subject_route is not None:
            line = LineString(subject_route)
            pts = np.asarray(interp.xy[subject, valid], dtype=np.float64)
            if np.isfinite(pts).all() and pts.shape[0] >= 2:
                s = np.array([line.project(Point(float(p[0]), float(p[1]))) for p in pts])
                idx = np.argmax(s)
                if float(s[idx] - s[-1]) >= cfg.abort_reversal_m:
                    return (True, int(valid[idx]))
        return (False, None)
    if subject_route is not None and end_speed is not None and (end_speed < cfg.slow_speed_mps):
        line = LineString(subject_route)
        pts = np.asarray(interp.xy[subject, valid], dtype=np.float64)
        if np.isfinite(pts).all() and pts.shape[0] >= 2:
            s = np.array([line.project(Point(float(p[0]), float(p[1]))) for p in pts])
            idx = int(np.argmax(s))
            if (
                idx > 0
                and float(s[idx] - s[idx - 1]) >= cfg.abort_reversal_m
                and float(s[idx] - s[-1]) >= cfg.abort_reversal_m
            ):
                return (True, int(valid[idx]))
    return (False, None)


def assess_opponent(
    ctx: Any,
    subject: int,
    opponent: int,
    region: Any,
    *,
    subject_route: Any = None,
    opponent_route: Any = None,
    context_opponents: Sequence[Any] = (),
    config: EvidenceConfig = DEFAULT_CONFIG,
) -> OpponentAssessment:
    """Assess evidence for one opponent in one conflict region (spec 3.2-3.6)."""
    cfg = config
    scenario: Scenario = ctx.scenario
    agents = scenario.agents
    interp = ctx.interp
    region_poly = _region_polygon(region)
    subject = int(subject)
    opponent = int(opponent)
    subject_route_pts = _extract_points(subject_route)
    opponent_route_pts = _extract_points(opponent_route)
    region_arr = np.asarray(region_poly.exterior.coords[:-1], dtype=np.float64)
    result = OpponentAssessment(
        subject=subject,
        opponent=opponent,
        opponent_id=int(agents.ids[opponent]),
        subject_id=int(agents.ids[subject]),
        object_type=AgentType(int(agents.types[opponent])),
        region=region_arr,
    )
    speed_s = np.asarray(
        kinematics.speed(interp.vel[subject], interp.valid[subject]), dtype=np.float64
    )
    speed_o = np.asarray(
        kinematics.speed(interp.vel[opponent], interp.valid[opponent]), dtype=np.float64
    )
    accel_all = np.asarray(
        kinematics.longitudinal_acceleration(interp, window_s=cfg.decel_window_s, dt=cfg.dt),
        dtype=np.float64,
    )
    accel_s = accel_all[subject] if accel_all.ndim == 2 else accel_all
    accel_o = accel_all[opponent] if accel_all.ndim == 2 else accel_all
    valid_s = np.asarray(interp.valid[subject], dtype=bool)
    valid_o = np.asarray(interp.valid[opponent], dtype=bool)
    result.subject_slow_intervals = behavior.slow_intervals(interp, subject, _bcfg(cfg))
    result.subject_decel_intervals = behavior.decel_intervals(interp, subject, _bcfg(cfg))
    result.subject_stop_intervals = _runs(
        valid_s & np.isfinite(speed_s) & (speed_s < cfg.stop_speed_mps)
    )
    result.opponent_slow_intervals = behavior.slow_intervals(interp, opponent, _bcfg(cfg))
    result.opponent_decel_intervals = behavior.decel_intervals(interp, opponent, _bcfg(cfg))
    result.subject_max_decel = _max_decel_value(accel_s, valid_s)
    result.max_decel = _max_decel_value(accel_o, valid_o)
    inside_s, dist_s = _agent_geometry(interp, agents, subject, region_poly, cfg)
    inside_o, dist_o = _agent_geometry(interp, agents, opponent, region_poly, cfg)
    subj_pass = _passage_interval(
        interp, agents, subject, region_poly, inside_s, subject_route_pts, cfg
    )
    opp_pass = _passage_interval(
        interp, agents, opponent, region_poly, inside_o, opponent_route_pts, cfg
    )
    result.subject_interval = subj_pass
    result.opponent_interval = opp_pass
    overlap = _paths_overlap(agents, subject, opponent, subject_route_pts, opponent_route_pts, cfg)
    if overlap is False:
        result.eligibility_rejection = RejectionReason.NO_PATH_OVERLAP
        for ev in Evidence:
            result.rejected[ev] = RejectionReason.NO_PATH_OVERLAP
        return result
    cond_s = _condition_mask(
        interp, subject, inside_s, dist_s, subj_pass, region_poly, cfg, is_subject=True
    )
    cond_o = _condition_mask(
        interp, opponent, inside_o, dist_o, opp_pass, region_poly, cfg, is_subject=False
    )
    both = cond_s & cond_o & valid_s & valid_o
    need = int(np.ceil(cfg.min_conflict_s / cfg.dt - 1e-09))
    runs = [(a, b) for a, b in _runs(both) if b - a + 1 >= max(1, need)]
    result.conflict_runs = runs
    result.t_start = float(runs[0][0]) if runs else None
    red_s, _green_s = _signal_masks(ctx, subject)
    red_o, _green_o = (
        _signal_masks(ctx, opponent)
        if int(agents.types[opponent]) == int(AgentType.VEHICLE)
        else (np.zeros(N_STEPS, dtype=bool), np.zeros(N_STEPS, dtype=bool))
    )
    red_explained_s = _signal_explained_mask(red_s, cfg)
    red_explained_o = _signal_explained_mask(red_o, cfg)
    subject_clear = (
        subj_pass.actual_exit
        if subj_pass is not None and subj_pass.actual_exit is not None
        else float(N_STEPS - 1)
    )
    opp_red_stopped = (
        red_o & valid_o & np.isfinite(speed_o) & (speed_o < cfg.stop_speed_mps)
        if int(agents.types[opponent]) == int(AgentType.VEHICLE)
        else np.zeros(N_STEPS, dtype=bool)
    )
    held = False
    if np.any(opp_red_stopped):
        for a, b in _runs(opp_red_stopped):
            if (
                a <= subject_clear + 1e-09
                and b >= subject_clear - 1e-09
                and (b - a) * cfg.dt >= cfg.min_conflict_s - 1e-09
            ):
                held = True
                break
    if held:
        result.eligibility_rejection = RejectionReason.OPPONENT_HELD_BY_SIGNAL
        result.conflict_runs = []
        result.t_start = None
        for ev in Evidence:
            result.rejected[ev] = RejectionReason.OPPONENT_HELD_BY_SIGNAL
        return result
    if not runs:
        result.eligibility_rejection = RejectionReason.NO_CONFLICT
        reason = RejectionReason.NO_CONFLICT
        if (
            opp_pass is not None
            and opp_pass.end_basis == "observed"
            and (opp_pass.end is not None)
            and (subj_pass is None or subj_pass.actual_enter is None)
        ):
            reason = RejectionReason.OPPONENT_ALREADY_CLEARED
        for ev in Evidence:
            result.rejected[ev] = reason
        return result
    grace_steps = int(round(cfg.reaction_grace_s / cfg.dt))
    window = np.zeros(N_STEPS, dtype=bool)
    for a, b in runs:
        window[a : min(N_STEPS - 1, b + grace_steps) + 1] = True
    last_window = max(np.flatnonzero(window).tolist()) if np.any(window) else -1
    passed, pet = _order_and_pet(subj_pass, opp_pass, cfg.dt)
    result.passed_before_subject = passed
    result.pet = pet
    s_enter = subj_pass.actual_enter if subj_pass is not None else None
    o_enter = opp_pass.actual_enter if opp_pass is not None else None
    o_exit = opp_pass.actual_exit if opp_pass is not None else None
    launch_s = _launch_mask(speed_s, valid_s, cfg)
    launch_o = _launch_mask(speed_o, valid_o, cfg)
    stop_s = _stop_sign_mask(ctx, subject, interp, cfg)
    stop_o = _stop_sign_mask(ctx, opponent, interp, cfg)
    leader_s = behavior.leader_explained_mask(
        scenario, subject, config=_bcfg(cfg), route=subject_route
    )
    leader_o = behavior.leader_explained_mask(
        scenario, opponent, config=_bcfg(cfg), route=opponent_route
    )
    other_s = _other_opponent_mask(
        ctx, subject, opponent, region_poly, opp_pass, context_opponents, cfg
    )
    slow_mask_s = valid_s & np.isfinite(speed_s) & (speed_s < cfg.slow_speed_mps)
    decel_mask_s = valid_s & np.isfinite(accel_s) & (accel_s <= -cfg.decel_mps2)
    opp_slow_thr = (
        cfg.slow_speed_mps
        if int(agents.types[opponent]) == int(AgentType.VEHICLE)
        else cfg.stop_speed_mps
    )
    slow_mask_o = valid_o & np.isfinite(speed_o) & (speed_o < opp_slow_thr)
    decel_mask_o = valid_o & np.isfinite(accel_o) & (accel_o <= -cfg.decel_mps2)
    t_steps = np.arange(N_STEPS, dtype=np.float64)
    base_s_slow = valid_s & (t_steps < s_enter - 1e-09 if s_enter is not None else True)
    base_o_slow = valid_o & (t_steps < o_enter - 1e-09 if o_enter is not None else True)

    def _outside(raw_mask: np.ndarray, base: np.ndarray, opp_exit: float | None) -> RejectionReason:
        raw = raw_mask & base
        if not np.any(raw):
            return RejectionReason.OUTSIDE_CONFLICT
        steps = np.flatnonzero(raw)
        if opp_exit is not None and int(steps.min()) > opp_exit + 1e-09:
            return RejectionReason.OPPONENT_ALREADY_CLEARED
        if int(steps.min()) > last_window:
            return RejectionReason.OUTSIDE_CONFLICT
        return RejectionReason.OUTSIDE_CONFLICT

    slow_s_base = base_s_slow
    subj_slow_eval = _evaluate(
        slow_mask_s,
        slow_s_base,
        window,
        [
            (RejectionReason.RED_SIGNAL, red_explained_s),
            (RejectionReason.STOP_SIGN, stop_s),
            (RejectionReason.LAUNCHING, launch_s),
            (RejectionReason.LEADER, leader_s),
            (RejectionReason.OTHER_OPPONENT, other_s),
        ],
        cfg.slow_min_s,
        cfg,
        _outside(slow_mask_s, slow_s_base, o_exit),
    )
    if subj_slow_eval is not None:
        ok, accepted_runs, reason = subj_slow_eval
        if ok:
            result.evidence.append(Evidence.SUBJECT_STOPPED)
            wait_steps = sum((b - a + 1 for a, b in accepted_runs))
            result.wait_time = float(max(0.0, wait_steps * cfg.dt))
            for a, _b in accepted_runs:
                result.t_decision_candidates.append(int(a))
                for t in range(a, N_STEPS):
                    if (
                        valid_s[t]
                        and np.isfinite(speed_s[t])
                        and (speed_s[t] >= cfg.slow_speed_mps)
                    ):
                        result.t_decision_candidates.append(int(t))
                        break
        elif reason is not None:
            result.rejected[Evidence.SUBJECT_STOPPED] = reason
    subj_decel_eval = _evaluate(
        decel_mask_s,
        valid_s,
        window,
        [
            (RejectionReason.RED_SIGNAL, red_explained_s),
            (RejectionReason.STOP_SIGN, stop_s),
            (RejectionReason.LEADER, leader_s),
            (RejectionReason.OTHER_OPPONENT, other_s),
        ],
        0.0,
        cfg,
        _outside(decel_mask_s, valid_s, o_exit),
    )
    if subj_decel_eval is not None:
        ok, accepted_runs, reason = subj_decel_eval
        if ok:
            result.evidence.append(Evidence.SUBJECT_DECEL)
            for a, _b in accepted_runs:
                result.t_decision_candidates.append(int(a))
        elif reason is not None:
            result.rejected[Evidence.SUBJECT_DECEL] = reason
    opp_slow_eval = _evaluate(
        slow_mask_o,
        base_o_slow,
        window,
        [
            (RejectionReason.RED_SIGNAL, red_explained_o),
            (RejectionReason.STOP_SIGN, stop_o),
            (RejectionReason.LAUNCHING, launch_o),
            (RejectionReason.LEADER, leader_o),
        ],
        cfg.slow_min_s,
        cfg,
        _outside(slow_mask_o, base_o_slow, o_exit),
    )
    if opp_slow_eval is not None:
        ok, _runs_o, reason = opp_slow_eval
        if ok:
            result.evidence.append(Evidence.OPPONENT_STOPPED)
        elif reason is not None:
            result.rejected[Evidence.OPPONENT_STOPPED] = reason
    opp_decel_eval = _evaluate(
        decel_mask_o,
        valid_o,
        window,
        [
            (RejectionReason.RED_SIGNAL, red_explained_o),
            (RejectionReason.STOP_SIGN, stop_o),
            (RejectionReason.LEADER, leader_o),
        ],
        0.0,
        cfg,
        _outside(decel_mask_o, valid_o, o_exit),
    )
    if opp_decel_eval is not None:
        ok, _runs_o, reason = opp_decel_eval
        if ok:
            result.evidence.append(Evidence.OPPONENT_DECEL)
        elif reason is not None:
            result.rejected[Evidence.OPPONENT_DECEL] = reason
    if pet is not None and pet < cfg.short_pet_s - 1e-09:
        opp_arrival_delayed_by_signal = False
        if o_enter is not None:
            lo = max(0, int(np.floor(o_enter)) - int(round(3.0 / cfg.dt)))
            hi = min(N_STEPS - 1, int(np.ceil(o_enter)))
            if np.any(red_o[lo : hi + 1] & (speed_o[lo : hi + 1] < cfg.slow_speed_mps)):
                opp_arrival_delayed_by_signal = True
            if np.any(stop_o[lo : hi + 1] & (speed_o[lo : hi + 1] < cfg.slow_speed_mps)):
                result.rejected[Evidence.SHORT_PET] = RejectionReason.STOP_SIGN
                opp_arrival_delayed_by_signal = True
        subject_signal_delay: RejectionReason | None = None
        if s_enter is not None:
            pre_hi = min(N_STEPS - 1, int(np.floor(s_enter)))
            pre = np.arange(0, pre_hi + 1)
            slow_pre = slow_mask_s[pre]
            if np.any(slow_pre):
                if np.all(red_explained_s[pre][slow_pre]):
                    subject_signal_delay = RejectionReason.RED_SIGNAL
                elif np.all(stop_s[pre][slow_pre]):
                    subject_signal_delay = RejectionReason.STOP_SIGN
        for ev_op in (Evidence.OPPONENT_STOPPED, Evidence.OPPONENT_DECEL):
            rr = result.rejected.get(ev_op)
            if rr in (RejectionReason.RED_SIGNAL, RejectionReason.STOP_SIGN):
                opp_arrival_delayed_by_signal = True
                if Evidence.SHORT_PET not in result.rejected:
                    result.rejected[Evidence.SHORT_PET] = rr
        if opp_arrival_delayed_by_signal:
            if Evidence.SHORT_PET not in result.rejected:
                result.rejected[Evidence.SHORT_PET] = RejectionReason.RED_SIGNAL
        elif subject_signal_delay is not None:
            result.rejected[Evidence.SHORT_PET] = subject_signal_delay
        elif (
            subj_pass is not None
            and opp_pass is not None
            and (subj_pass.start_basis != "observed" or opp_pass.start_basis != "observed")
        ):
            result.rejected[Evidence.SHORT_PET] = RejectionReason.INFERRED_ONLY
        else:
            result.evidence.append(Evidence.SHORT_PET)
    else:
        reason_sp = None
        if pet is None and subj_pass is not None and (opp_pass is not None):
            reason_sp = RejectionReason.INFERRED_ONLY
        elif pet is not None and pet >= cfg.short_pet_s - 1e-09 and not np.any(window):
            reason_sp = RejectionReason.OUTSIDE_CONFLICT
        if reason_sp is not None:
            result.rejected[Evidence.SHORT_PET] = reason_sp
    aborted, abort_step = _aborted_state(interp, subject, subj_pass, subject_route_pts, cfg)
    if aborted:
        result.aborted = True
        in_window = abort_step is not None and (
            int(abort_step) <= last_window
            and any((a <= int(abort_step) <= b + grace_steps for a, b in runs))
        )
        if not in_window and abort_step is not None:
            result.rejected[Evidence.ABORTED] = RejectionReason.OUTSIDE_CONFLICT
        else:
            result.evidence.append(Evidence.ABORTED)
    found = set(result.evidence)
    result.evidence = [ev for ev in Evidence if ev in found]
    result.rejected = {ev: reason for ev, reason in result.rejected.items() if ev not in found}
    if passed is True and (Evidence.SUBJECT_STOPPED in found or Evidence.SUBJECT_DECEL in found):
        opp_target = opp_pass.start if opp_pass is not None and opp_pass.start is not None else None
        virtual = _virtual_arrival(
            ctx, subject, float(runs[0][0]), region_poly, subject_route_pts, cfg
        )
        if virtual is None or opp_target is None:
            result.yield_evidence = YieldEvidence.WEAK
        elif virtual <= float(opp_target) + cfg.yield_overlap_s / cfg.dt + 1e-06:
            result.yield_evidence = YieldEvidence.STRONG
        else:
            result.yield_evidence = YieldEvidence.WEAK
    target = None
    if o_exit is not None:
        target = o_exit
    elif o_enter is not None:
        target = o_enter
    result.required_decel = _required_decel(
        ctx, subject, region_poly, float(runs[0][0]), target, subject_route_pts, cfg
    )
    lo_ttc = max(0, int(runs[0][0]) - 10)
    hi_ttc = min(N_STEPS - 1, int(runs[-1][1]) + 15)
    result.min_ttc = _min_ttc(interp, agents, subject, opponent, lo_ttc, hi_ttc, cfg)
    if s_enter is not None:
        result.t_decision_candidates.append(int(round(s_enter)))
    result.t_decision_candidates = sorted(
        {int(t) for t in result.t_decision_candidates if 0 <= int(t) < N_STEPS}
    )
    if result.wait_time is None:
        result.wait_time = 0.0
    return result


def _round_step(value: float | None) -> int | None:
    if value is None or not np.isfinite(value):
        return None
    return int(np.clip(int(round(float(value))), 0, N_STEPS - 1))


def summarize(
    assessments: Iterable[OpponentAssessment], *, config: EvidenceConfig = DEFAULT_CONFIG
) -> EventSummary:
    """Keep opponents with evidence and build timing/outcome/gap summary fields."""
    all_assess = list(assessments)
    retained = [a for a in all_assess if a.evidence]
    if not retained:
        return EventSummary(num_opponents=0)
    opponents = [
        Opponent(
            id=a.opponent_id,
            object_type=a.object_type,
            passed_before_subject=a.passed_before_subject,
            pet=None if a.pet is None else max(0.0, float(a.pet)),
            min_ttc=a.min_ttc,
            max_decel=a.max_decel,
            evidence=list(a.evidence),
        )
        for a in retained
    ]
    starts = [a.t_start for a in retained if a.t_start is not None]
    t_start = _round_step(min(starts)) if starts else None
    subject_enters = [
        a.subject_interval.actual_enter
        for a in all_assess
        if a.subject_interval is not None and a.subject_interval.actual_enter is not None
    ]
    subject_exits = [
        a.subject_interval.actual_exit
        for a in all_assess
        if a.subject_interval is not None and a.subject_interval.actual_exit is not None
    ]
    subject_enter = min(subject_enters) if subject_enters else None
    subject_exit = max(subject_exits) if subject_exits else None
    t_conflict = _round_step(subject_enter)
    aborted = any(a.aborted for a in retained)
    any_yield = any(a.passed_before_subject is True for a in retained)
    if aborted:
        outcome = Outcome.ABORTED
    elif subject_enter is None:
        outcome = Outcome.UNRESOLVED
    elif any_yield:
        outcome = Outcome.YIELDED
    elif subject_exit is None:
        outcome = Outcome.UNRESOLVED
    else:
        outcome = Outcome.WENT_FIRST
    yield_ev = YieldEvidence.NONE
    if outcome == Outcome.YIELDED:
        rank = {YieldEvidence.NONE: 0, YieldEvidence.WEAK: 1, YieldEvidence.STRONG: 2}
        for a in retained:
            if a.passed_before_subject is True and rank[a.yield_evidence] > rank[yield_ev]:
                yield_ev = a.yield_evidence
    if outcome == Outcome.UNRESOLVED and subject_enter is None:
        t_decision = None
    else:
        cands = sorted({t for a in retained for t in a.t_decision_candidates if 0 <= t < N_STEPS})
        if t_start is not None:
            cands = [t for t in cands if t >= t_start]
        if cands:
            t_decision = int(cands[0])
        elif outcome != Outcome.UNRESOLVED and t_start is not None:
            t_decision = int(t_start)
        else:
            t_decision = None
    if t_conflict is not None and t_start is not None:
        t_conflict = max(t_conflict, t_start)
    if t_decision is not None and t_start is not None:
        t_decision = max(t_decision, t_start)
        if t_conflict is not None and t_decision > t_conflict:
            t_decision = t_conflict
    if (
        subject_exit is not None
        and retained
        and all(
            a.opponent_interval is not None
            and a.opponent_interval.end_basis == "observed"
            and (a.opponent_interval.end is not None)
            for a in retained
        )
    ):
        exits = [subject_exit] + [float(a.opponent_interval.end) for a in retained]
        t_end = _round_step(max(exits))
    else:
        t_end = N_STEPS - 1
    if t_end is not None:
        for v in (t_start, t_decision, t_conflict):
            if v is not None:
                t_end = max(t_end, int(v))
    pets = [a.pet for a in retained if a.pet is not None]
    ttcs = [a.min_ttc for a in retained if a.min_ttc is not None]
    s_decels = [a.subject_max_decel for a in retained if a.subject_max_decel is not None]
    reqs = [
        a.required_decel
        for a in retained
        if a.required_decel is not None
        and np.isfinite(a.required_decel)
        and (a.required_decel >= 0)
    ]
    waits = [a.wait_time for a in retained if a.wait_time is not None]
    intervals = [
        (a.opponent_interval.start, a.opponent_interval.end)
        for a in all_assess
        if a.opponent_interval is not None
        and a.opponent_interval.actual_enter is not None
        and (a.opponent_interval.actual_exit is not None)
    ]
    accepted_gap: float | None = None
    rejected_gaps: int | None = None
    if all_assess:
        if subject_enter is not None:
            passed = sorted(
                [iv for iv in intervals if iv[1] <= subject_enter + 1e-09], key=lambda iv: iv[1]
            )
            rejected_gaps = len(passed)
            nxt = min(
                (
                    iv
                    for iv in intervals
                    if iv[0] >= subject_enter - 1e-09 and iv[0] > (passed[-1][1] if passed else -1)
                ),
                key=lambda iv: iv[0],
                default=None,
            )
            if passed and nxt is not None:
                accepted_gap = max(0.0, float(nxt[0] - passed[-1][1]) * config.dt)
        else:
            rejected_gaps = sum(1 for iv in intervals if iv[1] <= float(N_STEPS - 1) + 1e-09)
            accepted_gap = None
    summary = EventSummary(
        t_start=t_start,
        t_decision=t_decision,
        t_conflict=t_conflict,
        t_end=t_end,
        outcome=outcome,
        yield_evidence=yield_ev,
        min_pet=min(pets) if pets else None,
        min_ttc=min(ttcs) if ttcs else None,
        subject_max_decel=min(s_decels) if s_decels else None,
        required_decel=max(reqs) if reqs else None,
        wait_time=max(waits) if waits else None,
        rejected_gaps=rejected_gaps,
        accepted_gap=accepted_gap,
        num_opponents=len(opponents),
        opponents=opponents,
        assessments=retained,
    )
    return summary
