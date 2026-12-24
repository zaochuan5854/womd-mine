"""Signal control that applies to a turning vehicle (spec 3.6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString

from womomine import geometry, kinematics
from womomine.context import ScenarioContext
from womomine.lanes import TurnType
from womomine.maneuvers.turns import Turn, TurnDirection, TurnStage
from womomine.signals import (
    SignalClassification,
    SignalSource,
    SignalState,
    classify_signal_control,
)
from womomine.types import AgentType

N_STEPS = kinematics.N_STEPS
DT = kinematics.DT


@dataclass(frozen=True)
class RightOfWayConfig:
    """Thresholds for collecting inputs to the 3.6 rules.

    Speeds in m/s, distances in metres, durations in seconds at 10 Hz.
    Waiting uses the spec 3.1 low-speed threshold (2 m/s) and a conservative
    0.5 s minimum so a momentary brake is not a wait.  The stop-line margin
    matches the first-version detector's 2 m tolerance for a vehicle that has
    not yet entered the intersection.
    """

    slow_speed_mps: float = 2.0
    slow_min_s: float = 0.5
    stop_line_margin_m: float = 2.0
    turned_deg_for_beyond: float = 15.0
    opposing_min_angle_deg: float = 150.0
    opposing_connector_near_m: float = 10.0
    moving_speed_mps: float = 1.0
    # Oncoming traffic this close in time to the turn shares its signal phase.
    gap_window_s: float = 3.0


DEFAULT_CONFIG = RightOfWayConfig()


def _wrap_angle(value: float | np.ndarray) -> float | np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def _gate_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, value in enumerate(np.asarray(mask, dtype=bool).tolist()):
        if value and start is None:
            start = i
        elif not value and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _lane_points(ctx: ScenarioContext, lane_id: int) -> np.ndarray:
    lane = ctx.scenario.map.lanes.get(int(lane_id))
    if lane is None:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)


def _lane_end_heading(ctx: ScenarioContext, lane_id: int) -> float | None:
    pts = _lane_points(ctx, lane_id)
    for k in range(len(pts) - 2, -1, -1):
        seg = pts[k + 1] - pts[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def _polyline_end_heading(points: np.ndarray) -> float | None:
    for k in range(len(points) - 2, -1, -1):
        seg = points[k + 1] - points[k]
        if float(np.linalg.norm(seg)) > 1e-9:
            return float(np.arctan2(seg[1], seg[0]))
    return None


def _connector_polyline(ctx: ScenarioContext, lane_ids: tuple[int, ...]) -> np.ndarray:
    parts: list[np.ndarray] = []
    for lid in lane_ids:
        pts = _lane_points(ctx, lid)
        if len(pts):
            parts.append(pts)
    if not parts:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.concatenate(parts, axis=0)
    keep = [0]
    for i in range(1, len(arr)):
        if float(np.linalg.norm(arr[i] - arr[keep[-1]])) > 1e-6:
            keep.append(i)
    return arr[keep]


def _last_valid_step(ctx: ScenarioContext, agent: int) -> int:
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool)
    finite = np.isfinite(interp.xy[agent]).all(axis=1)
    steps = np.flatnonzero(valid & finite)
    return int(steps[-1]) if steps.size else N_STEPS - 1


def _subject_connector_lanes(ctx: ScenarioContext, turn: Turn) -> tuple[int, ...]:
    if turn.connector_lanes:
        return tuple(int(v) for v in turn.connector_lanes)
    if turn.approach_lane is None:
        return ()
    graph = ctx.lane_graph
    want = TurnType.LEFT if turn.direction is TurnDirection.LEFT else TurnType.RIGHT
    seen: set[int] = set()
    stack = [int(turn.approach_lane)]
    firsts: list[int] = []
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in ctx.scenario.map.lanes:
            continue
        seen.add(cur)
        lane = ctx.scenario.map.lanes[cur]
        for nxt in lane.exit_lanes:
            nxt = int(nxt)
            if nxt not in ctx.scenario.map.lanes or nxt in seen:
                continue
            if graph.is_intersection_lane(nxt):
                try:
                    if graph.turn_type(nxt) == want and nxt not in firsts:
                        firsts.append(nxt)
                except (KeyError, ValueError):
                    continue
            else:
                stack.append(nxt)
    return tuple(sorted(firsts))


def _expected_subject_connectors(ctx: ScenarioContext, turn: Turn) -> tuple[int, ...]:
    connectors = _subject_connector_lanes(ctx, turn)
    if connectors:
        return connectors
    if turn.approach_lane is not None:
        graph = ctx.lane_graph
        want = TurnType.LEFT if turn.direction is TurnDirection.LEFT else TurnType.RIGHT
        lane = ctx.scenario.map.lanes.get(int(turn.approach_lane))
        if lane is not None:
            for nxt in lane.exit_lanes:
                nxt = int(nxt)
                if nxt in ctx.scenario.map.lanes and graph.is_intersection_lane(nxt):
                    try:
                        if graph.turn_type(nxt) == want:
                            return (nxt,)
                    except (KeyError, ValueError):
                        continue
    return ()


def _opposing_through_lanes(
    ctx: ScenarioContext, turn: Turn, config: RightOfWayConfig
) -> tuple[list[int], list[int]]:
    """Return (connector_lanes, approach_lanes) of opposing through traffic."""
    scenario = ctx.scenario
    graph = ctx.lane_graph
    subject_connectors = _expected_subject_connectors(ctx, turn)
    subject_groups = {
        graph.intersection_of(lid)
        for lid in subject_connectors
        if graph.intersection_of(lid) is not None
    }
    if not subject_groups:
        return [], []
    subject_pts = _connector_polyline(ctx, subject_connectors)
    subject_line = LineString(subject_pts) if len(subject_pts) >= 2 else None
    min_angle = np.deg2rad(config.opposing_min_angle_deg)
    connector_ids: list[int] = []
    approach_ids: list[int] = []
    for lid, lane in scenario.map.lanes.items():
        lid = int(lid)
        if not graph.is_intersection_lane(lid):
            continue
        group = graph.intersection_of(lid)
        if group not in subject_groups:
            continue
        try:
            if graph.turn_type(lid) is not TurnType.STRAIGHT:
                continue
        except (KeyError, ValueError):
            continue
        pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
        if subject_line is not None and len(pts) >= 2:
            try:
                if LineString(pts).distance(subject_line) > config.opposing_connector_near_m:
                    continue
            except Exception:
                pass
        entries: list[int] = []
        for eid in lane.entry_lanes:
            eid = int(eid)
            if eid not in scenario.map.lanes:
                continue
            if graph.is_intersection_lane(eid):
                continue
            h = _lane_end_heading(ctx, eid)
            if h is None:
                continue
            if abs(float(_wrap_angle(h - float(turn.approach_heading)))) >= min_angle:
                entries.append(eid)
        if entries:
            connector_ids.append(lid)
            approach_ids.extend(entries)
    connector_ids = sorted(set(connector_ids))
    approach_ids = sorted(set(approach_ids))
    return connector_ids, approach_ids


def _opposing_through_go(
    ctx: ScenarioContext,
    turn: Turn,
    t_ref: int,
    connector_ids: list[int],
    approach_ids: list[int],
) -> tuple[bool | None, bool]:
    """Whether opposing straight traffic has green, and whether that is recorded."""
    if turn.direction is not TurnDirection.LEFT:
        return None, False
    view = ctx.signal_view
    candidates = list(dict.fromkeys([*approach_ids, *connector_ids]))
    if not candidates:
        return None, False
    recorded: list[int] = []
    imputed: list[int] = []
    for lid in candidates:
        if not view.has_lane(int(lid)):
            continue
        state, source = view.get(int(lid), int(t_ref))
        value = int(state)
        if source is None or value <= 0:
            continue
        if source is SignalSource.RECORDED:
            recorded.append(value)
        elif source is SignalSource.IMPUTED:
            imputed.append(value)
    stop_states = {int(SignalState.STOP), int(SignalState.ARROW_STOP)}
    go_states = {int(SignalState.GO), int(SignalState.ARROW_GO)}
    for values, is_recorded in ((recorded, True), (imputed, False)):
        if any(v in stop_states for v in values):
            return False, is_recorded
        if any(v in go_states for v in values):
            return True, is_recorded
    return None, False


def _subject_signal_lane(
    ctx: ScenarioContext,
    turn: Turn,
    t_start: int,
    t_end: int,
    t_decision: int | None,
) -> tuple[int | None, np.ndarray | None, list[SignalSource | None] | None]:
    view = ctx.signal_view
    candidates: list[int] = []
    if turn.approach_lane is not None:
        candidates.append(int(turn.approach_lane))
    for lid in turn.connector_lanes:
        lid = int(lid)
        if lid not in candidates:
            candidates.append(lid)
    if not candidates:
        return None, None, None
    probe = int(t_decision if t_decision is not None else t_end)
    best: tuple[float, int] | None = None
    best_series: tuple[np.ndarray, list[SignalSource | None]] | None = None
    for order, lid in enumerate(candidates):
        states: np.ndarray | None = None
        sources: list[SignalSource | None] | None = None
        score = 0.0
        if view.has_lane(lid):
            states, sources = view.series(lid, 0, N_STEPS - 1)
            # Prefer a recorded state at the decision step, then any recorded
            # state in the relevant range, then imputed states.
            if 0 <= probe < N_STEPS:
                p_state = int(states[probe])
                p_src = sources[probe]
                if p_state > 0 and p_src is SignalSource.RECORDED:
                    score = 4.0
                elif p_state > 0 and p_src is SignalSource.IMPUTED:
                    score = 2.0
            if score < 3.0:
                lo = max(0, min(int(t_start), N_STEPS - 1))
                hi = max(lo, min(int(t_end), N_STEPS - 1))
                if any(
                    int(states[t]) > 0 and sources[t] is SignalSource.RECORDED
                    for t in range(lo, hi + 1)
                ):
                    score = max(score, 3.0)
                elif score < 1.0 and any(int(states[t]) > 0 for t in range(lo, hi + 1)):
                    score = max(score, 1.0)
            score -= order * 1e-4
        else:
            score = -1.0 - order * 1e-4
        if best is None or score > best[0]:
            best = (score, lid)
            best_series = (states, sources) if states is not None and sources is not None else None
    if best is None:
        return None, None, None
    lid = best[1]
    if best_series is not None:
        states, sources = best_series
        return lid, states, sources
    states, sources = view.series(lid, 0, N_STEPS - 1)
    return lid, states, sources


def _other_intersection_lanes(
    ctx: ScenarioContext, turn: Turn, subject_lane: int | None
) -> list[int]:
    scenario = ctx.scenario
    graph = ctx.lane_graph
    connectors = _expected_subject_connectors(ctx, turn)
    groups = {
        graph.intersection_of(lid) for lid in connectors if graph.intersection_of(lid) is not None
    }
    lanes: set[int] = set()
    if groups:
        for lid in scenario.map.lanes:
            lid = int(lid)
            if graph.intersection_of(lid) in groups:
                lanes.add(lid)
                lane = scenario.map.lanes[lid]
                lanes.update(int(e) for e in lane.entry_lanes if int(e) in scenario.map.lanes)
                lanes.update(int(e) for e in lane.exit_lanes if int(e) in scenario.map.lanes)
    if not groups:
        # Fallback: all lanes in the map (the view still excludes the subject).
        lanes.update(int(lid) for lid in scenario.map.lanes)
    if turn.approach_lane is not None:
        lanes.add(int(turn.approach_lane))
    if subject_lane is not None:
        lanes.discard(int(subject_lane))
    return sorted(lanes)


def _other_lane_has_signal(
    ctx: ScenarioContext,
    turn: Turn,
    subject_lane: int | None,
    t_ref: int,
) -> bool:
    view = ctx.signal_view
    for lid in _other_intersection_lanes(ctx, turn, subject_lane):
        if not view.has_lane(lid):
            continue
        state, source = view.get(int(lid), int(t_ref))
        if source is not None and int(state) > 0:
            return True
    return False


def _step_is_beyond_stop_line(
    ctx: ScenarioContext,
    turn: Turn,
    t: int,
    config: RightOfWayConfig,
) -> bool:
    interp = ctx.interp
    xy = np.asarray(interp.xy[turn.agent, int(t)], dtype=np.float64)
    if not np.isfinite(xy).all():
        return False
    connectors = _expected_subject_connectors(ctx, turn)
    if connectors:
        track = ctx.lane_track(turn.agent)
        lid = int(track.lane_id[int(t)])
        if lid >= 0 and lid in connectors:
            try:
                s, _d = ctx.lane_graph.project(lid, xy)
            except (KeyError, ValueError):
                s = 0.0
            if np.isfinite(s) and float(s) > config.stop_line_margin_m:
                return True
    if turn.stop_line_xy is not None:
        stop = np.asarray(turn.stop_line_xy, dtype=np.float64).reshape(2)
        fwd = np.array(
            [np.cos(turn.approach_heading), np.sin(turn.approach_heading)],
            dtype=np.float64,
        )
        signed = float(np.dot(xy - stop, fwd))
        if signed > config.stop_line_margin_m:
            return True
    h = float(interp.heading[turn.agent, int(t)])
    if np.isfinite(h):
        turned = abs(float(_wrap_angle(h - turn.approach_heading)))
        if turned >= np.deg2rad(config.turned_deg_for_beyond):
            return True
    return False


def _waiting_flags(
    ctx: ScenarioContext,
    turn: Turn,
    start_step: int,
    ref_step: int,
    config: RightOfWayConfig,
) -> tuple[bool, bool]:
    interp = ctx.interp
    agent = turn.agent
    valid = np.asarray(interp.valid[agent], dtype=bool)
    finite = np.isfinite(interp.xy[agent]).all(axis=1)
    speeds = kinematics.speed(interp.vel[agent], valid)
    lo = max(0, min(int(start_step), N_STEPS - 1))
    hi = max(lo, min(int(ref_step), N_STEPS - 1))
    slow = np.zeros(N_STEPS, dtype=bool)
    for t in range(lo, hi + 1):
        if not (valid[t] and finite[t]):
            continue
        sp = float(speeds[t]) if np.isfinite(speeds[t]) else float("nan")
        if np.isfinite(sp) and sp < config.slow_speed_mps:
            slow[t] = True
    before_mask = np.zeros(N_STEPS, dtype=bool)
    beyond_mask = np.zeros(N_STEPS, dtype=bool)
    for t in range(lo, hi + 1):
        if not slow[t]:
            continue
        if _step_is_beyond_stop_line(ctx, turn, t, config):
            beyond_mask[t] = True
        else:
            before_mask[t] = True

    def _waited(mask: np.ndarray) -> bool:
        for a, b in _gate_runs(mask):
            duration = max(0, b - a) * DT
            if duration >= config.slow_min_s - 1e-9:
                return True
        return False

    return _waited(before_mask), _waited(beyond_mask)


def _accepted_oncoming_gap(
    ctx: ScenarioContext, turn: Turn, connector_ids: list[int], config: RightOfWayConfig
) -> bool:
    """Whether opposing through traffic crossed the junction around the turn.

    Vehicles merely approaching do not count: they may be heading for a red.
    """
    if turn.direction is not TurnDirection.LEFT or turn.t_enter is None or not connector_ids:
        return False
    if turn.stage is TurnStage.WAITING:
        return False
    margin = int(round(config.gap_window_s / DT))
    turn_end = turn.t_exit if turn.t_exit is not None else turn.t_enter
    window = slice(max(0, turn.t_enter - margin), min(N_STEPS, turn_end + margin + 1))
    interp = ctx.interp
    for other in np.flatnonzero(ctx.scenario.agents.types == int(AgentType.VEHICLE)):
        if int(other) == turn.agent:
            continue
        crossing = np.isin(ctx.lane_track(int(other)).lane_id[window], connector_ids)
        moving = kinematics.speed(interp.vel[other], interp.valid[other])[window]
        if np.any(crossing & (moving >= config.moving_speed_mps)):
            return True
    return False


def turn_signal_control(
    ctx: ScenarioContext,
    turn: Turn,
    *,
    t_start: int,
    config: RightOfWayConfig | None = None,
) -> SignalClassification:
    """Control in force when the subject's front crossed the stop line.

    The state is read at ``turn.t_enter``.  If the stop line lies at the route
    start (already crossed when observation begins), ``turn.t_first`` is used.
    If the stop line was never crossed during observation, the latest known
    state during the wait counts, as before.  Later signal changes after the
    crossing never overwrite it.  The opposing-through green/red check uses the
    same step.  This function collects the inputs (subject lane, opposing
    through lanes, waiting position) and leaves the rules to
    ``signals.classify_signal_control``.
    """
    cfg = DEFAULT_CONFIG if config is None else config
    t_start_i = int(np.clip(int(t_start), 0, N_STEPS - 1))
    last_valid = _last_valid_step(ctx, turn.agent)
    crossed_at_start = (
        turn.t_enter is None
        and turn.stop_line_xy is not None
        and geometry.polyline_project(
            np.asarray(turn.route, dtype=np.float64),
            np.asarray(turn.stop_line_xy, dtype=np.float64).reshape(2),
        )[0]
        <= 1e-6
    )
    if turn.t_enter is not None:
        t_dec_i: int | None = int(np.clip(int(turn.t_enter), 0, N_STEPS - 1))
        ref_step = t_dec_i
        t_start_i = min(t_start_i, t_dec_i)
        t_end_i = max(t_start_i, t_dec_i)
    elif crossed_at_start:
        t_dec_i = int(np.clip(int(turn.t_first), 0, N_STEPS - 1))
        ref_step = t_dec_i
        t_start_i = min(t_start_i, t_dec_i)
        t_end_i = max(t_start_i, t_dec_i)
    else:
        t_dec_i = None
        ref_step = last_valid
        t_end_i = max(t_start_i, last_valid)
        # Keep the range valid when t_start is after the observed end.
        if t_start_i > t_end_i:
            t_start_i = t_end_i

    wait_end = turn.t_exit if turn.t_exit is not None else last_valid
    wait_start = int(np.clip(int(t_start), 0, N_STEPS - 1))
    wait_end = max(wait_start, int(wait_end))
    subject_lane, states, sources = _subject_signal_lane(ctx, turn, t_start_i, t_end_i, t_dec_i)
    connector_ids, approach_ids = _opposing_through_lanes(ctx, turn, cfg)
    opposing_go, opposing_recorded = _opposing_through_go(
        ctx, turn, ref_step, connector_ids, approach_ids
    )
    # The color is read at the crossing step, but trajectory inference from
    # waiting (used when no signal is recorded) still covers the wait up to the
    # end of the turn, including waiting past the stop line.
    waited_before, waited_beyond = _waiting_flags(ctx, turn, wait_start, wait_end, cfg)
    accepted_gap = _accepted_oncoming_gap(ctx, turn, connector_ids, cfg)
    other_lane = _other_lane_has_signal(ctx, turn, subject_lane, ref_step)

    if subject_lane is None or states is None:
        return classify_signal_control(
            None,
            t_start_i,
            t_end_i,
            t_decision=t_dec_i,
            is_left_turn=turn.direction is TurnDirection.LEFT,
            waited_before_stop_line=waited_before,
            waited_beyond_stop_line=waited_beyond,
            accepted_oncoming_gap=accepted_gap,
            other_lane_has_signal=other_lane,
            opposing_through_go=opposing_go,
            opposing_recorded=opposing_recorded,
        )
    return classify_signal_control(
        states,
        t_start_i,
        t_end_i,
        sources=sources,
        t_decision=t_dec_i,
        is_left_turn=turn.direction is TurnDirection.LEFT,
        waited_before_stop_line=waited_before,
        waited_beyond_stop_line=waited_beyond,
        accepted_oncoming_gap=accepted_gap,
        other_lane_has_signal=other_lane,
        opposing_through_go=opposing_go,
        opposing_recorded=opposing_recorded,
    )
