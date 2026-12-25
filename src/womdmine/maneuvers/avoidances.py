"""Obstacle avoidances of one vehicle (used by B4).

The module answers only facts about the subject: which obstacle it passed, on
which side, when, how far it shifted, whether it is still in the middle of the
manoeuvre, or whether it is waiting behind a stationary obstacle.  It does not
say who the subject met beyond the lane or whether motion changed because of
that road user.

The definition follows algorithm_design 11.8 exactly.  A pass is the first
step where the longitudinal gap to the candidate obstacle changes from
positive to non-positive.  Before that pass the subject's reference lateral
position ``d_ref`` is the position most toward the obstacle within 40 m.  The
candidate is an avoidance when:

1. the subject passed it;
2. staying at ``d_ref`` would have left less than 0.5 m between the bodies,
   and ``|d_ref| <= 1.5 m``;
3. at the pass the subject is at least 1 m farther to the other side of the
   obstacle than ``d_ref`` and at least 1 m from the lane centre;
4. the obstacle body edge reaches within 1.75 m of the lane centre (the
   obstacle width is corrected for its heading relative to the subject);
5. the obstacle is a pedestrian, cyclist, or vehicle at <= 2 m/s at the pass,
   and is not a queued car according to ``stationary``;
6. the subject heading changed at most 30 degrees between ``d_ref`` and pass;
7. if the obstacle was not stationary for the whole observation, a completed
   lane change (>= 2.3 m sideways at the pass with no return of at least half
   the shift) is excluded; that is ordinary lane changing.

When no pass is observed, only two states are returned:

* ``IN_PROGRESS``: a stationary obstacle is within 15 m and conditions 2-6
  already hold at the last observed step (with ``end_not_observed`` doubt);
* ``WAITING``: the subject is at <= 2 m/s for at least 1 s directly behind a
  non-queued stationary obstacle with no other vehicle in between (inferred
  intent, uncertainty recorded).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from womdmine import agent_facts, geometry, narrow_sections, route_extension
from womdmine.context import ScenarioContext
from womdmine.events import IntentSource
from womdmine.lane_paths import LanePath, lane_path, nearest_lane_id, path_beside
from womdmine.stationary import QueueConfig, is_in_queue, stationary_mask
from womdmine.types import AgentType

N_STEPS = 91
DT = 0.1


class AvoidanceStage(StrEnum):
    AVOIDED = "avoided"
    IN_PROGRESS = "in_progress"
    WAITING = "waiting"


@dataclass(frozen=True)
class AvoidanceConfig:
    """Thresholds with units and rationale (algorithm_design 11.8).

    Event conditions:
    * ``lookahead_m=40.0`` -- before the pass, the lateral reference is taken
      while the longitudinal gap is below 40 m (design item 2).
    * ``ref_max_offset_m=1.5`` -- the reference position must be in the
      original lane, not already in another lane (design item 2).
    * ``clearance_m=0.5`` -- at ``d_ref`` the bodies would pass closer than
      0.5 m, i.e. would collide/nearly collide (design item 2).
    * ``min_shift_m=1.0`` -- the pass is at least 1 m to the other side of
      ``d_ref`` and at least 1 m from the lane centre (design item 3).
    * ``lane_half_width_m=1.75`` -- an obstacle blocks the lane when its body
      edge is within 1.75 m of the centre (design item 4).
    * ``obstacle_max_speed_mps=2.0`` -- vehicles at <= 2 m/s are obstacles;
      faster moving cars are handled as lane changes (design item 5).
    * ``max_heading_change_deg=30.0`` -- the subject must not be turning
      between the reference and the pass (design item 6).
    * ``adjacent_lane_offset_m=2.3`` -- a completed adjacent-lane position
      with no return of at least half the shift excludes non-stationary
      obstacles as ordinary lane changes (design item 7).
    * ``in_progress_distance_m=15.0`` -- stationary obstacle distance for the
      in-progress state (design "途中").
    * ``wait_speed_mps=2.0``, ``wait_min_s=1.0`` -- spec 3.1 low-speed/stopped
      state for waiting; ``wait_lookahead_m=40.0`` bounds the obstacle ahead
      considered for the waiting state.

    Geometry for the constructed route of the waiting state (not an event
    condition): ``detour_ramp_in_m=8.0``, ``detour_ramp_out_m=10.0``,
    ``detour_plateau_margin_m=1.5``, ``detour_clearance_m=0.5``,
    ``max_detour_m=8.0``, ``route_tail_m=15.0``.  They choose where the
    inferred detour leaves and returns to the lane.
    """

    lookahead_m: float = 40.0
    ref_max_offset_m: float = 1.5
    clearance_m: float = 0.5
    min_shift_m: float = 1.0
    lane_half_width_m: float = 1.75
    obstacle_max_speed_mps: float = 2.0
    max_heading_change_deg: float = 30.0
    adjacent_lane_offset_m: float = 2.3
    in_progress_distance_m: float = 15.0
    wait_speed_mps: float = 2.0
    wait_min_s: float = 1.0
    wait_lookahead_m: float = 15.0
    wait_lateral_m: float = 2.0
    wait_subject_lateral_m: float = 2.0
    screen_distance_m: float = 45.0
    screen_lateral_m: float = 4.5
    bump_min_offset_m: float = 0.5
    return_tolerance_m: float = 0.5
    detour_ramp_in_m: float = 8.0
    detour_ramp_out_m: float = 10.0
    detour_plateau_margin_m: float = 1.5
    detour_clearance_m: float = 0.5
    max_detour_m: float = 8.0
    route_tail_m: float = 15.0


DEFAULT_CONFIG = AvoidanceConfig()
# Waiting behind a car looks the same as queueing behind it, so the first car
# at a junction without a recorded stop line counts as a queue too.  Its centre
# is about 2.5 m behind the line, or up to 10 m with a crosswalk in between.
# A completed pass needs no such guess: the movement itself shows the avoidance.
WAITING_QUEUE_CONFIG = QueueConfig(junction_entry_distance_m=10.0)
OBSTACLE_TYPES = frozenset(
    {int(AgentType.VEHICLE), int(AgentType.CYCLIST), int(AgentType.PEDESTRIAN)}
)


@dataclass(frozen=True)
class Avoidance:
    """One obstacle avoidance, in-progress movement or waiting state.

    ``side`` is the side of the lane path the vehicle moved to (towards
    positive ``d`` when "left"). ``t_ref`` is the step of the reference
    lateral position ``d_ref`` and ``t_pass`` the pass step (None unless
    stage is ``AVOIDED``). ``route`` is the observed trajectory or inferred
    detour used by B4 to find who is met in the excursion; ``bump_s_from`` /
    ``bump_s_to`` delimit the excursion on ``base_path``. ``steps`` are the
    observed steps spent out of the original lane (or waiting behind the
    obstacle).
    """

    agent: int
    obstacle: int
    stage: AvoidanceStage
    side: str
    t_ref: int
    t_pass: int | None
    t_start: int
    t_peak: int | None
    t_end: int
    t_return: int | None
    d_ref: float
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


def _source_lane(ctx: ScenarioContext, subject: int, facts, motion) -> int:
    """Nearest compatible lane at the subject's first observed moving step."""
    valid = facts.valid_xy[int(subject)]
    speed = motion.speed[int(subject)]
    moving = valid & np.isfinite(speed) & (speed > 1.0)
    for steps in (np.flatnonzero(moving), np.flatnonzero(valid)):
        if steps.size == 0:
            continue
        t = int(steps[0])
        xy = np.asarray(facts.xy[int(subject), t], dtype=np.float64)
        heading = float(ctx.interp.heading[int(subject), t])
        if not np.isfinite(heading):
            heading = float(facts.heading[int(subject)])
        lid = nearest_lane_id(
            ctx,
            xy,
            heading if np.isfinite(heading) else None,
        )
        if lid >= 0 and lid in ctx.scenario.map.lanes:
            return lid
    return -1


def _plausible_obstacles(
    ctx: ScenarioContext,
    subject: int,
    facts,
    motion,
    stationary: np.ndarray,
    config: AvoidanceConfig,
) -> list[int]:
    """Cheap spatial/speed screen before building a lane path for the subject."""
    idx = int(subject)
    if not bool(facts.valid_xy[idx].any()):
        return []
    margin = float(config.screen_distance_m)
    agents = ctx.scenario.agents
    types = np.asarray(agents.types, dtype=np.int64)
    eligible = np.isin(types, list(OBSTACLE_TYPES)) & np.isfinite(facts.minx)
    eligible[idx] = False
    box = (
        eligible
        & (facts.maxx >= float(facts.minx[idx]) - margin)
        & (facts.minx <= float(facts.maxx[idx]) + margin)
        & (facts.maxy >= float(facts.miny[idx]) - margin)
        & (facts.miny <= float(facts.maxy[idx]) + margin)
    )
    # Pedestrians and cyclists are obstacle candidates regardless of speed;
    # vehicles only when they are stopped or at some observed step <= 2 m/s.
    slow_vehicle = (
        (types == int(AgentType.VEHICLE))
        & np.isfinite(motion.min_speed)
        & (motion.min_speed <= float(config.obstacle_max_speed_mps) + 1e-9)
    )
    box &= (
        (types == int(AgentType.PEDESTRIAN))
        | (types == int(AgentType.CYCLIST))
        | slow_vehicle
        | stationary
    )
    return [int(v) for v in np.flatnonzero(box).tolist()]


def _near_in_time(
    ctx: ScenarioContext,
    subject: int,
    candidates: list[int],
    facts,
    motion,
    config: AvoidanceConfig,
) -> list[int]:
    """Vectorized screen: the candidate is near the subject's forward path."""
    if not candidates:
        return []
    idx = int(subject)
    xy = facts.xy
    valid = facts.valid_xy
    valid_s = valid[idx]
    speed = motion.speed[idx]
    vel = np.asarray(ctx.interp.vel[idx], dtype=np.float64)
    heading = np.asarray(ctx.interp.heading[idx], dtype=np.float64)
    dirs = np.zeros((N_STEPS, 2), dtype=np.float64)
    dir_ok = np.zeros(N_STEPS, dtype=bool)
    moving = valid_s & np.isfinite(speed) & (speed > 0.1)
    vel_ok = moving & np.isfinite(vel).all(axis=-1)
    dirs[vel_ok, 0] = vel[vel_ok, 0] / speed[vel_ok]
    dirs[vel_ok, 1] = vel[vel_ok, 1] / speed[vel_ok]
    dir_ok |= vel_ok
    h_ok = valid_s & ~vel_ok & np.isfinite(heading)
    dirs[h_ok, 0] = np.cos(heading[h_ok])
    dirs[h_ok, 1] = np.sin(heading[h_ok])
    dir_ok |= h_ok
    if not bool(np.any(dir_ok)):
        return list(candidates)
    cand = np.asarray(candidates, dtype=np.int64)
    delta = xy[cand] - xy[idx][None, :, :]
    both = valid[cand] & valid_s[None, :] & dir_ok[None, :]
    lon = delta[:, :, 0] * dirs[None, :, 0] + delta[:, :, 1] * dirs[None, :, 1]
    lat = np.abs(
        delta[:, :, 0] * dirs[None, :, 1] - delta[:, :, 1] * dirs[None, :, 0]
    )
    near = (
        both
        & (lon >= -2.0)
        & (lon <= float(config.lookahead_m) + 5.0)
        & (lat <= float(config.screen_lateral_m))
    )
    return [int(v) for v in cand[np.any(near, axis=1)].tolist()]


def _locate_on_path(
    ctx: ScenarioContext,
    path: LanePath,
    facts,
    agent: int,
    subject: int | None = None,
    max_raw_distance_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    s_arr = np.full(N_STEPS, np.nan, dtype=np.float64)
    d_arr = np.full(N_STEPS, np.nan, dtype=np.float64)
    valid = facts.valid_xy[int(agent)]
    if bool(np.any(valid)):
        if subject is not None and max_raw_distance_m is not None:
            s_idx = int(subject)
            both = valid & facts.valid_xy[s_idx]
            steps = np.flatnonzero(both)
            if steps.size:
                delta = (
                    np.asarray(facts.xy[int(agent), steps], dtype=np.float64)
                    - np.asarray(facts.xy[s_idx, steps], dtype=np.float64)
                )
                close = (
                    delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]
                    <= float(max_raw_distance_m) ** 2
                )
                steps = steps[close]
        else:
            steps = np.flatnonzero(valid)
        if steps.size:
            s_vals, d_vals = path.locate(
                np.asarray(facts.xy[int(agent), steps], dtype=np.float64)
            )
            s_arr[steps] = s_vals
            d_arr[steps] = d_vals
    return s_arr, d_arr


def _subject_locations(
    ctx: ScenarioContext,
    path: LanePath,
    facts,
    subject: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = facts.valid_xy[int(subject)]
    steps = np.flatnonzero(valid)
    s_sub = np.full(N_STEPS, np.nan, dtype=np.float64)
    d_sub = np.full(N_STEPS, np.nan, dtype=np.float64)
    if steps.size:
        s_vals, d_vals = path.locate(
            np.asarray(facts.xy[int(subject), steps], dtype=np.float64)
        )
        s_sub[steps] = s_vals
        d_sub[steps] = d_vals
    finite = steps[
        np.isfinite(s_sub[steps]) & np.isfinite(d_sub[steps])
    ]
    return s_sub, d_sub, finite


def _heading_change_deg(
    ctx: ScenarioContext, agent: int, t0: int, t1: int
) -> float:
    lo = max(0, int(t0))
    hi = min(N_STEPS - 1, int(t1))
    if hi <= lo:
        return 0.0
    heading = np.asarray(ctx.interp.heading[int(agent), lo : hi + 1], dtype=np.float64)
    values = heading[np.isfinite(heading)]
    if values.size < 2:
        return 0.0
    unwrapped = np.unwrap(values)
    return float(np.degrees(np.max(np.abs(unwrapped - unwrapped[0]))))


def _effective_width_m(
    ctx: ScenarioContext,
    subject: int,
    obstacle: int,
    step: int,
    facts,
) -> float:
    agents = ctx.scenario.agents
    length_o, width_o = geometry.agent_size(agents, int(obstacle))
    if int(agents.types[int(obstacle)]) != int(AgentType.VEHICLE):
        return float(width_o)
    heading = np.asarray(ctx.interp.heading, dtype=np.float64)
    hs = float(heading[int(subject), int(step)])
    ho = float(heading[int(obstacle), int(step)])
    if not (np.isfinite(hs) and np.isfinite(ho)):
        # Fall back to the observed representative heading.
        hs = float(facts.heading[int(subject)])
        ho = float(facts.heading[int(obstacle)])
    if not (np.isfinite(hs) and np.isfinite(ho)):
        return float(width_o)
    sin_diff = abs(float(np.sin(ho - hs)))
    return float(width_o) * (1.0 - sin_diff) + float(length_o) * sin_diff


def _speed_at(motion, agent: int, step: int) -> float:
    t = int(step)
    if 0 <= t < motion.speed.shape[1]:
        value = float(motion.speed[int(agent), t])
        if np.isfinite(value):
            return value
    return float("nan")


def _blocks_lane(d_obstacle: float, width_m: float, config: AvoidanceConfig) -> bool:
    return (
        abs(float(d_obstacle)) - 0.5 * float(width_m)
        <= float(config.lane_half_width_m) + 1e-9
    )


def _smoothstep(u: float) -> float:
    x = min(1.0, max(0.0, float(u)))
    return x * x * (3.0 - 2.0 * x)


def _observed_route(
    ctx: ScenarioContext,
    subject: int,
    path: LanePath,
    facts,
    s_sub: np.ndarray,
    d_sub: np.ndarray,
    valid_steps: np.ndarray,
    config: AvoidanceConfig,
) -> np.ndarray:
    """Observed trajectory, continued along the lane (or straight if off-lane)."""
    observed_raw = facts.trajectory(int(subject))
    observed = geometry.route_points(observed_raw)
    if observed is None or observed.shape[0] < 2:
        return np.asarray(path.points, dtype=np.float64)
    last_step = int(valid_steps[-1])
    heading = float(ctx.interp.heading[int(subject), last_step])
    if not np.isfinite(heading):
        delta = observed[-1] - observed[-2]
        if float(np.hypot(delta[0], delta[1])) > 1e-9:
            heading = float(np.arctan2(delta[1], delta[0]))
    if not np.isfinite(heading):
        return observed
    d_last = float(d_sub[last_step]) if np.isfinite(d_sub[last_step]) else 0.0
    if abs(d_last) <= 1.0:
        continued = route_extension.extend_along(
            observed, heading, np.asarray(path.points, dtype=np.float64), float(config.route_tail_m)
        )
    else:
        continued = route_extension.straight_on(observed, heading, float(config.route_tail_m))
    cleaned = geometry.route_points(continued)
    if cleaned is None or cleaned.shape[0] < 2:
        return observed
    return cleaned


def _detour_route(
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
    config: AvoidanceConfig,
) -> tuple[np.ndarray, float, float]:
    """Inferred detour around a stationary obstacle on ``side_sign``."""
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
    if beside is not None:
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
    n = max(3, int(np.ceil((s1 - s0) / 1.0)) + 1)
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
    route_pts = xy.copy()
    route_pts[:, 0] += -ty * offsets
    route_pts[:, 1] += tx * offsets
    cleaned = geometry.route_points(route_pts)
    if cleaned is None or cleaned.shape[0] < 2:
        cleaned = np.asarray(path.points, dtype=np.float64)
    bump_from = max(float(ramp_start), float(s0))
    bump_to = min(float(bump_end), float(s1))
    return cleaned, bump_from, bump_to


def _make_avoided(
    ctx: ScenarioContext,
    subject: int,
    obstacle: int,
    path: LanePath,
    facts,
    motion,
    s_sub: np.ndarray,
    d_sub: np.ndarray,
    s_o: np.ndarray,
    d_o: np.ndarray,
    valid_steps: np.ndarray,
    t_pass: int,
    stationary_obs: bool,
    config: AvoidanceConfig,
) -> Avoidance | None:
    agents = ctx.scenario.agents
    types = np.asarray(agents.types, dtype=np.int64)
    otype = int(types[obstacle])
    split = float(d_sub[t_pass] - d_o[t_pass])
    if not np.isfinite(split) or abs(split) < 1e-9:
        return None
    side_sign = 1.0 if split > 0.0 else -1.0

    # 5. Obstacle kind, speed and queue exclusion.
    if otype == int(AgentType.VEHICLE):
        speed_o = _speed_at(motion, obstacle, t_pass)
        if not np.isfinite(speed_o) or speed_o > float(config.obstacle_max_speed_mps) + 1e-9:
            return None
        if is_in_queue(
            ctx,
            int(obstacle),
            step=int(t_pass),
            path=path,
            s=float(s_o[t_pass]),
            d=float(d_o[t_pass]),
        ):
            return None
    elif otype not in (int(AgentType.PEDESTRIAN), int(AgentType.CYCLIST)):
        return None

    # 4. Obstacle blocks the lane.
    width_o = _effective_width_m(ctx, subject, obstacle, t_pass, facts)
    if not _blocks_lane(float(d_o[t_pass]), width_o, config):
        return None

    # 2. Reference position before pass while within 40 m.
    diff = s_o - s_sub
    prior = valid_steps[
        (valid_steps <= t_pass)
        & np.isfinite(diff[valid_steps])
        & (diff[valid_steps] < float(config.lookahead_m) - 1e-9)
    ]
    prior = prior[np.isfinite(d_sub[prior])]
    if prior.size == 0:
        return None
    q_vals = side_sign * d_sub[prior]
    j = int(np.argmin(q_vals))
    t_ref = int(prior[j])
    d_ref = float(d_sub[t_ref])
    if abs(d_ref) > float(config.ref_max_offset_m) + 1e-9:
        return None
    _ls, width_s = geometry.agent_size(agents, int(subject))
    gap_at_ref = (
        abs(d_ref - float(d_o[t_pass]))
        - 0.5 * (float(width_s) + float(width_o))
    )
    if gap_at_ref >= float(config.clearance_m) - 1e-9:
        return None

    # 3. Side shift at pass and distance from lane centre.
    shift_at_pass = side_sign * (float(d_sub[t_pass]) - d_ref)
    if shift_at_pass < float(config.min_shift_m) - 1e-9:
        return None
    if abs(float(d_sub[t_pass])) < float(config.min_shift_m) - 1e-9:
        return None

    # 6. No turning between the reference and the pass.
    if (
        _heading_change_deg(ctx, subject, t_ref, t_pass)
        > float(config.max_heading_change_deg) + 1e-9
    ):
        return None

    # 7. Non-stationary obstacle: completed lane changes are not avoidances.
    if not stationary_obs:
        peak_side = side_sign * float(d_sub[t_pass])
        if peak_side >= float(config.adjacent_lane_offset_m) - 1e-9:
            ref_side = side_sign * d_ref
            threshold = ref_side + 0.5 * (peak_side - ref_side)
            later = valid_steps[(valid_steps > t_pass) & np.isfinite(d_sub[valid_steps])]
            returned = bool(
                later.size
                and np.any(side_sign * d_sub[later] < threshold - 1e-9)
            )
            if not returned:
                return None

    # Episode / return.
    later = valid_steps[(valid_steps > t_pass) & np.isfinite(d_sub[valid_steps])]
    t_return: int | None = None
    for t in later.tolist():
        if abs(float(d_sub[t]) - d_ref) <= float(config.return_tolerance_m) + 1e-9:
            t_return = int(t)
            break
    t_end = int(t_return) if t_return is not None else int(valid_steps[-1])
    episode_steps = valid_steps[
        (valid_steps >= t_ref)
        & (valid_steps <= t_end)
        & np.isfinite(s_sub[valid_steps])
        & np.isfinite(d_sub[valid_steps])
    ]
    if episode_steps.size == 0:
        return None
    shifts = side_sign * (d_sub[episode_steps] - d_ref)
    bump_steps = episode_steps[shifts >= float(config.bump_min_offset_m) - 1e-9]
    if bump_steps.size == 0:
        bump_steps = np.asarray([t_pass], dtype=np.int64)
    out_steps = episode_steps[shifts >= float(config.min_shift_m) - 1e-9]
    if out_steps.size == 0:
        out_steps = np.asarray([t_pass], dtype=np.int64)
    s_bump = s_sub[bump_steps]
    bump_from = float(np.min(s_bump))
    bump_to = float(np.max(s_bump))
    peak_s = float(s_sub[t_pass])
    lane_id = int(path.lane_at(peak_s))
    if lane_id < 0:
        lane_id = int(path.lane_ids[0])
    offset_vals = d_sub[episode_steps]
    max_offset = float(np.max(np.abs(offset_vals)))
    side_vals = side_sign * d_sub[episode_steps]
    t_peak = int(episode_steps[int(np.argmax(side_vals))])
    route = _observed_route(
        ctx, subject, path, facts, s_sub, d_sub, valid_steps, config
    )
    return Avoidance(
        agent=int(subject),
        obstacle=int(obstacle),
        stage=AvoidanceStage.AVOIDED,
        side="left" if side_sign > 0 else "right",
        t_ref=int(t_ref),
        t_pass=int(t_pass),
        t_start=int(out_steps[0]),
        t_peak=t_peak,
        t_end=int(t_end),
        t_return=t_return,
        d_ref=float(d_ref),
        max_offset_m=max_offset,
        lane_id=lane_id,
        base_path=path,
        route=route,
        bump_s_from=bump_from,
        bump_s_to=bump_to,
        peak_s=peak_s,
        steps=tuple(int(t) for t in out_steps.tolist()),
        intent_source=IntentSource.OBSERVED,
        doubts=(),
    )


def _make_in_progress(
    ctx: ScenarioContext,
    subject: int,
    obstacle: int,
    path: LanePath,
    facts,
    motion,
    s_sub: np.ndarray,
    d_sub: np.ndarray,
    s_o: np.ndarray,
    d_o: np.ndarray,
    valid_steps: np.ndarray,
    config: AvoidanceConfig,
) -> Avoidance | None:
    t_last = int(valid_steps[-1])
    if not (
        np.isfinite(s_sub[t_last])
        and np.isfinite(d_sub[t_last])
        and np.isfinite(s_o[t_last])
        and np.isfinite(d_o[t_last])
    ):
        return None
    gap_now = float(s_o[t_last] - s_sub[t_last])
    if not (0.0 <= gap_now <= float(config.in_progress_distance_m) + 1e-9):
        return None
    agents = ctx.scenario.agents
    types = np.asarray(agents.types, dtype=np.int64)
    otype = int(types[obstacle])
    # Only stationary obstacles are returned in progress (design 11.8).
    if not bool(stationary_mask(ctx)[int(obstacle)]):
        return None
    split = float(d_sub[t_last] - d_o[t_last])
    if not np.isfinite(split) or abs(split) < 1e-9:
        return None
    side_sign = 1.0 if split > 0.0 else -1.0
    if otype == int(AgentType.VEHICLE):
        if is_in_queue(
            ctx,
            int(obstacle),
            step=t_last,
            path=path,
            s=float(s_o[t_last]),
            d=float(d_o[t_last]),
        ):
            return None
    elif otype not in (int(AgentType.PEDESTRIAN), int(AgentType.CYCLIST)):
        return None
    width_o = _effective_width_m(ctx, subject, obstacle, t_last, facts)
    if not _blocks_lane(float(d_o[t_last]), width_o, config):
        return None
    diff = s_o - s_sub
    prior = valid_steps[
        (valid_steps <= t_last)
        & np.isfinite(diff[valid_steps])
        & (diff[valid_steps] < float(config.lookahead_m) - 1e-9)
    ]
    prior = prior[np.isfinite(d_sub[prior])]
    if prior.size == 0:
        return None
    q_vals = side_sign * d_sub[prior]
    j = int(np.argmin(q_vals))
    t_ref = int(prior[j])
    d_ref = float(d_sub[t_ref])
    if abs(d_ref) > float(config.ref_max_offset_m) + 1e-9:
        return None
    _ls, width_s = geometry.agent_size(agents, int(subject))
    gap_at_ref = (
        abs(d_ref - float(d_o[t_last]))
        - 0.5 * (float(width_s) + float(width_o))
    )
    if gap_at_ref >= float(config.clearance_m) - 1e-9:
        return None
    if side_sign * (float(d_sub[t_last]) - d_ref) < float(config.min_shift_m) - 1e-9:
        return None
    if abs(float(d_sub[t_last])) < float(config.min_shift_m) - 1e-9:
        return None
    if (
        _heading_change_deg(ctx, subject, t_ref, t_last)
        > float(config.max_heading_change_deg) + 1e-9
    ):
        return None
    episode_steps = valid_steps[
        (valid_steps >= t_ref)
        & (valid_steps <= t_last)
        & np.isfinite(s_sub[valid_steps])
        & np.isfinite(d_sub[valid_steps])
    ]
    if episode_steps.size == 0:
        return None
    shifts = side_sign * (d_sub[episode_steps] - d_ref)
    bump_steps = episode_steps[shifts >= float(config.bump_min_offset_m) - 1e-9]
    if bump_steps.size == 0:
        bump_steps = np.asarray([t_last], dtype=np.int64)
    out_steps = episode_steps[shifts >= float(config.min_shift_m) - 1e-9]
    if out_steps.size == 0:
        out_steps = np.asarray([t_last], dtype=np.int64)
    s_bump = s_sub[bump_steps]
    peak_s = float(s_sub[t_last])
    lane_id = int(path.lane_at(peak_s))
    if lane_id < 0:
        lane_id = int(path.lane_ids[0])
    route = _observed_route(
        ctx, subject, path, facts, s_sub, d_sub, valid_steps, config
    )
    return Avoidance(
        agent=int(subject),
        obstacle=int(obstacle),
        stage=AvoidanceStage.IN_PROGRESS,
        side="left" if side_sign > 0 else "right",
        t_ref=int(t_ref),
        t_pass=None,
        t_start=int(out_steps[0]),
        t_peak=int(t_last),
        t_end=int(t_last),
        t_return=None,
        d_ref=float(d_ref),
        max_offset_m=float(np.max(np.abs(d_sub[episode_steps]))),
        lane_id=lane_id,
        base_path=path,
        route=route,
        bump_s_from=float(np.min(s_bump)),
        bump_s_to=float(np.max(s_bump)),
        peak_s=peak_s,
        steps=tuple(int(t) for t in out_steps.tolist()),
        intent_source=IntentSource.OBSERVED,
        doubts=("end_not_observed",),
    )


def _interposed_vehicle_mask(
    ctx: ScenarioContext,
    path: LanePath,
    subject: int,
    obstacle: int,
    facts,
    motion,
    s_sub: np.ndarray,
    s_obs: np.ndarray,
    valid_steps: np.ndarray,
) -> np.ndarray:
    """Steps where another vehicle sits between the subject and the obstacle."""
    clear = np.ones(N_STEPS, dtype=bool)
    agents = ctx.scenario.agents
    types = np.asarray(agents.types, dtype=np.int64)
    xy = facts.xy
    for other in range(len(agents.ids)):
        if other in (int(subject), int(obstacle)):
            continue
        if int(types[other]) != int(AgentType.VEHICLE):
            continue
        valid = facts.valid_xy[other, valid_steps]
        if not bool(np.any(valid)):
            continue
        steps = valid_steps[valid]
        s_vals, d_vals = path.locate(np.asarray(xy[other, steps], dtype=np.float64))
        finite = np.isfinite(s_vals) & np.isfinite(d_vals)
        if not bool(np.any(finite)):
            continue
        steps = steps[finite]
        sv = s_vals[finite]
        dv = d_vals[finite]
        subj_s = s_sub[steps]
        obs_s = s_obs[steps]
        between = (
            np.isfinite(subj_s)
            & np.isfinite(obs_s)
            & (sv > subj_s + 1e-6)
            & (sv < obs_s - 1e-6)
            & (np.abs(dv) <= 2.0)
        )
        if bool(np.any(between)):
            clear[steps[between]] = False
    return clear


def _waiting_avoidance(
    ctx: ScenarioContext,
    subject: int,
    path: LanePath,
    facts,
    motion,
    s_sub: np.ndarray,
    d_sub: np.ndarray,
    valid_steps: np.ndarray,
    candidates: list[int],
    stationary: np.ndarray,
    config: AvoidanceConfig,
) -> list[Avoidance]:
    subject_speed = motion.speed[int(subject)]
    low = (
        np.isfinite(subject_speed)
        & (subject_speed <= float(config.wait_speed_mps) + 1e-9)
    )
    low &= facts.valid_xy[int(subject)]
    wait_min_steps = max(1, int(round(float(config.wait_min_s) / DT)))
    if not any(b - a + 1 >= wait_min_steps for a, b in geometry.true_runs(low)):
        return []
    agents = ctx.scenario.agents
    types = np.asarray(agents.types, dtype=np.int64)
    finite_steps = valid_steps[
        np.isfinite(s_sub[valid_steps]) & np.isfinite(d_sub[valid_steps])
    ]
    if finite_steps.size == 0:
        return []
    traj = geometry.route_points(facts.trajectory(int(subject)))
    if traj is None or traj.shape[0] < 2:
        return []
    low_steps_idx = np.flatnonzero(low & facts.valid_xy[int(subject)])
    if low_steps_idx.size == 0:
        return []
    subj_low_xy = np.asarray(
        facts.xy[int(subject), low_steps_idx], dtype=np.float64
    )
    best: tuple[tuple[int, float, int], int, tuple[int, int], float, float] | None = None
    for other in candidates:
        if not bool(stationary[other]):
            continue
        if int(types[other]) not in OBSTACLE_TYPES:
            continue
        other_traj = facts.trajectory(int(other))
        if other_traj.shape[0] == 0:
            continue
        other_med = np.median(other_traj, axis=0)
        if float(
            np.min(
                np.hypot(
                    subj_low_xy[:, 0] - float(other_med[0]),
                    subj_low_xy[:, 1] - float(other_med[1]),
                )
            )
        ) > float(config.wait_lookahead_m) + 8.0:
            continue
        s_o, d_o = _locate_on_path(
            ctx,
            path,
            facts,
            other,
            subject=subject,
            max_raw_distance_m=float(config.wait_lookahead_m) + 20.0,
        )
        finite_o = valid_steps[
            np.isfinite(s_o[valid_steps]) & np.isfinite(d_o[valid_steps])
        ]
        if finite_o.size == 0:
            continue
        s_obs = float(np.median(s_o[finite_o]))
        d_obs = float(np.median(d_o[finite_o]))
        if abs(d_obs) > float(config.wait_lateral_m) + 1e-9:
            continue
        if not _blocks_lane(d_obs, _effective_width_m(ctx, subject, other, int(finite_o[len(finite_o) // 2]), facts), config):
            continue
        if is_in_queue(
            ctx,
            int(other),
            step=None,
            path=path,
            s=s_obs,
            d=d_obs,
            config=WAITING_QUEUE_CONFIG,
        ) or is_in_queue(ctx, int(other), config=WAITING_QUEUE_CONFIG):
            # Its own lane may bend away from the subject's path (a turn lane).
            continue
        # Never passed this obstacle.
        passed = (
            np.isfinite(s_sub[valid_steps])
            & (s_sub[valid_steps] > s_o[valid_steps] + 1.0)
        )
        if bool(np.any(passed)):
            continue
        behind = (
            np.isfinite(s_o)
            & np.isfinite(s_sub)
            & ((s_o - s_sub) > 0.0)
            & ((s_o - s_sub) <= float(config.wait_lookahead_m) + 1e-9)
        )
        candidate_wait = low & behind
        if not bool(np.any(candidate_wait)):
            continue
        clear = _interposed_vehicle_mask(
            ctx, path, subject, other, facts, motion, s_sub, s_o, valid_steps
        )
        lane_band = (
            np.isfinite(d_sub)
            & (np.abs(d_sub) <= float(config.wait_subject_lateral_m) + 1e-9)
        )
        wait_mask = candidate_wait & clear & lane_band
        for a, b in geometry.true_runs(wait_mask):
            if b - a + 1 < wait_min_steps:
                continue
            inside = np.arange(int(a), int(b) + 1, dtype=np.int64)
            gaps = (s_o - s_sub)[inside]
            gaps = gaps[np.isfinite(gaps)]
            if gaps.size == 0:
                continue
            gap = float(np.min(gaps))
            key = (-(int(b) - int(a) + 1), gap, int(other))
            if best is None or key < best[0]:
                best = (key, int(other), (int(a), int(b)), gap, float(d_obs))
    if best is None:
        return []
    _key, other, (a, b), _gap, d_obs = best
    s_o, _d_o = _locate_on_path(ctx, path, facts, other)
    finite_o = valid_steps[np.isfinite(s_o[valid_steps])]
    if finite_o.size == 0:
        return []
    s_obs = float(np.median(s_o[finite_o]))
    s_vals = s_sub[valid_steps]
    finite_s = s_vals[np.isfinite(s_vals)]
    if finite_s.size == 0:
        return []
    s_first = float(np.min(finite_s))
    s_last = float(np.max(finite_s))
    # Choose the side with more road clearance at the obstacle.
    _ls, w_s = geometry.agent_size(agents, int(subject))
    _lo, w_o = geometry.agent_size(agents, int(other))
    required = 0.5 * (float(w_s) + float(w_o)) + float(config.detour_clearance_m)
    prep = path._prepared()
    tx, ty, ok_t = geometry.prepared_tangents(prep, np.asarray([s_obs]))
    if bool(ok_t[0]):
        p_at = geometry.prepared_sample_positions(prep, np.asarray([s_obs]))[0]
        left_clear, right_clear = narrow_sections.road_edge_distances(
            ctx, p_at, np.array([tx[0], ty[0]], dtype=np.float64)
        )
    else:
        left_clear = right_clear = float("inf")
    left_score = left_clear - (required + d_obs)
    right_score = right_clear - (required - d_obs)
    # The scores are the room left beside the subject's centre; infinity means
    # no road edge nearby.  Nobody waits to go around where the body cannot fit.
    if max(left_score, right_score) < 0.5 * float(w_s):
        return []
    side_sign = 1.0 if left_score >= right_score else -1.0
    route, bump_from, bump_to = _detour_route(
        ctx,
        subject,
        other,
        path,
        traj,
        s_first,
        s_last,
        s_obs,
        d_obs,
        side_sign,
        config,
    )
    wait_steps = tuple(range(int(a), int(b) + 1))
    d_vals = d_sub[np.asarray(wait_steps, dtype=np.int64)]
    d_vals = d_vals[np.isfinite(d_vals)]
    max_offset = float(np.max(np.abs(d_vals))) if d_vals.size else 0.0
    lane_id = int(path.lane_at(s_obs))
    if lane_id < 0:
        lane_id = int(path.lane_ids[0])
    return [
        Avoidance(
            agent=int(subject),
            obstacle=int(other),
            stage=AvoidanceStage.WAITING,
            side="left" if side_sign > 0 else "right",
            t_ref=int(a),
            t_pass=None,
            t_start=int(a),
            t_peak=None,
            t_end=int(b),
            t_return=None,
            d_ref=float(np.median(d_vals)) if d_vals.size else 0.0,
            max_offset_m=max_offset,
            lane_id=lane_id,
            base_path=path,
            route=route,
            bump_s_from=float(bump_from),
            bump_s_to=float(bump_to),
            peak_s=float(s_obs),
            steps=wait_steps,
            intent_source=IntentSource.INFERRED,
            doubts=("waiting_behind_obstacle",),
        )
    ]


def _find_avoidances_compute(
    ctx: ScenarioContext,
    subject: int,
    config: AvoidanceConfig,
) -> list[Avoidance]:
    agents = ctx.scenario.agents
    idx = int(subject)
    if int(agents.types[idx]) != int(AgentType.VEHICLE):
        return []
    facts = agent_facts.agent_facts(ctx)
    motion = agent_facts.motion_facts(ctx)
    stationary = stationary_mask(ctx)
    candidates = _plausible_obstacles(
        ctx, idx, facts, motion, stationary, config
    )
    candidates = _near_in_time(ctx, idx, candidates, facts, motion, config)
    if not candidates:
        return []
    lane_id = _source_lane(ctx, idx, facts, motion)
    if lane_id < 0:
        return []
    traj = geometry.route_points(facts.trajectory(idx))
    follow = traj if traj is not None and traj.shape[0] >= 2 else None
    path = lane_path(ctx, int(lane_id), follow=follow, back_m=0.0, ahead_m=70.0)
    if not path.lane_ids or path.points.shape[0] < 2:
        return []
    s_sub, d_sub, valid_steps = _subject_locations(ctx, path, facts, idx)
    if valid_steps.size < 2:
        return []

    out: list[Avoidance] = []
    used: set[int] = set()
    in_progress: list[tuple[float, Avoidance]] = []
    max_raw = float(config.lookahead_m) + 20.0
    for other in candidates:
        s_o, d_o = _locate_on_path(
            ctx, path, facts, other, subject=idx, max_raw_distance_m=max_raw
        )
        finite_both = (
            np.isfinite(s_sub)
            & np.isfinite(s_o)
            & np.isfinite(d_sub)
            & np.isfinite(d_o)
        )
        diff = s_o - s_sub
        cross = np.flatnonzero(
            finite_both[1:]
            & finite_both[:-1]
            & (diff[:-1] > 0.0)
            & (diff[1:] <= 0.0)
        )
        if cross.size:
            for k in cross.tolist():
                t_pass = int(k + 1)
                if not finite_both[t_pass]:
                    continue
                avoided = _make_avoided(
                    ctx,
                    idx,
                    other,
                    path,
                    facts,
                    motion,
                    s_sub,
                    d_sub,
                    s_o,
                    d_o,
                    valid_steps,
                    t_pass,
                    bool(stationary[other]),
                    config,
                )
                if avoided is not None:
                    out.append(avoided)
                    used.add(other)
                    break
            continue
        if not bool(stationary[other]):
            continue
        progress = _make_in_progress(
            ctx,
            idx,
            other,
            path,
            facts,
            motion,
            s_sub,
            d_sub,
            s_o,
            d_o,
            valid_steps,
            config,
        )
        if progress is not None:
            gap = float(s_o[int(valid_steps[-1])] - s_sub[int(valid_steps[-1])])
            in_progress.append((gap, progress))
    if not out and in_progress:
        in_progress.sort(key=lambda item: (item[0], item[1].obstacle))
        out.append(in_progress[0][1])
        used.add(in_progress[0][1].obstacle)

    waiting_candidates = [
        o
        for o in candidates
        if bool(stationary[o]) and o not in used
    ]
    if waiting_candidates:
        waiting = _waiting_avoidance(
            ctx,
            idx,
            path,
            facts,
            motion,
            s_sub,
            d_sub,
            valid_steps,
            waiting_candidates,
            stationary,
            config,
        )
    else:
        waiting = []
    out.extend(waiting)
    return out


def find_avoidances(
    ctx: ScenarioContext,
    agent: int,
    config: AvoidanceConfig = DEFAULT_CONFIG,
) -> list[Avoidance]:
    """All obstacle avoidances, in-progress states and waiting states of ``agent``."""
    idx = int(agent)
    n = len(ctx.scenario.agents.ids)
    if not (0 <= idx < n):
        return []
    return list(
        ctx.memo(
            ("maneuvers.avoidances.v2", idx, config),
            lambda: _find_avoidances_compute(ctx, idx, config),
        )
    )


__all__ = [
    "Avoidance",
    "AvoidanceConfig",
    "AvoidanceStage",
    "DEFAULT_CONFIG",
    "find_avoidances",
]
