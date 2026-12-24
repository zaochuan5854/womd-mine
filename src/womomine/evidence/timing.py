"""When two agents competed for one region, and arrival margins for each side."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from womomine.context import ScenarioContext
from womomine.geometry import true_runs
from womomine.types import AgentType

from .motion import agent_motion, free_profile
from .passage import (
    RouteRegionProfile,
    _memo,
    _region_key,
    aborted_state,
    agent_geometry,
    agent_route,
    condition_mask,
    extract_points,
    order_from_passage,
    passage_interval,
    paths_overlap,
    region_polygon,
    route_projection,
    route_region_profile,
    same_place_pet,
)
from .types import N_STEPS, EvidenceConfig, PassageInterval, RejectionReason


@dataclass(frozen=True)
class Usage:
    """Occupancy of the region by one side, with the basis of its exit."""

    enter: float | None
    exit: float | None
    exit_basis: str | None  # "observed" or "predicted"
    enter_basis: str | None


@dataclass
class ArrivalModel:
    """Free-motion arrival/exit times to this region from any step ``t``."""

    ctx: ScenarioContext
    agent: int
    route_pts: np.ndarray | None
    region: Polygon
    config: EvidenceConfig

    def _profile_info(self) -> RouteRegionProfile | None:
        if getattr(self, "_profile_loaded", False):
            return getattr(self, "_profile_cache", None)
        profile = route_region_profile(
            self.ctx, self.agent, self.route_pts, self.region, self.config
        )
        self._profile_loaded = True
        self._profile_cache = profile
        return profile

    def _s_at(self, t: int) -> float | None:
        if self.route_pts is None:
            return None
        s_arr = getattr(self, "_route_s_cache", None)
        if s_arr is None:
            s_arr, _dist = route_projection(self.ctx, self.agent, self.route_pts)
            self._route_s_cache = s_arr
        step = int(max(0, min(N_STEPS - 1, int(t))))
        val = float(s_arr[step])
        if np.isfinite(val):
            return val
        valid = np.flatnonzero(np.isfinite(s_arr))
        if valid.size == 0:
            return None
        nearest = int(valid[np.argmin(np.abs(valid - step))])
        return float(s_arr[nearest])

    def usage_from(self, t: int, horizon_s: float = 12.0) -> tuple[float, float] | None:
        """(enter, exit) absolute steps if continuing freely from step ``t``."""
        cache = getattr(self, "_usage_cache", None)
        if cache is None:
            cache = {}
            self._usage_cache = cache
        cache_key = (int(t), float(horizon_s))
        if cache_key in cache:
            return cache[cache_key]
        result = self._usage_from_compute(t, horizon_s)
        cache[cache_key] = result
        return result

    def _usage_from_compute(
        self, t: int, horizon_s: float = 12.0
    ) -> tuple[float, float] | None:
        if self.route_pts is None:
            return None
        profile = self._profile_info()
        if profile is None or profile.s_enter is None or profile.s_exit is None:
            return None
        s0 = self._s_at(t)
        if s0 is None:
            return None
        free = free_profile(
            self.ctx,
            self.agent,
            self.route_pts,
            int(t),
            horizon_s=horizon_s,
            cfg=self.config,
        )
        if free is None:
            return None
        times = int(t) + np.arange(free.s.size, dtype=np.float64)
        enter = _crossing_time(free.s, times, profile.s_enter - s0, float(t))
        exit_ = _crossing_time(free.s, times, profile.s_exit - s0, float(t))
        if enter is None:
            return None
        if exit_ is None:
            exit_ = enter
        return (enter, max(enter, exit_))

    def arrival_from(self, t: int, horizon_s: float = 12.0) -> float | None:
        usage = self.usage_from(t, horizon_s=horizon_s)
        return None if usage is None else usage[0]


def _crossing_time(
    s_profile: np.ndarray, times: np.ndarray, distance: float, t0: float
) -> float | None:
    if not np.isfinite(distance):
        return None
    if distance <= 0.0:
        return t0
    i = int(np.searchsorted(s_profile, distance - 1e-9, side="left"))
    if i >= s_profile.shape[0]:
        return None
    if i == 0:
        return float(times[0])
    s_prev = float(s_profile[i - 1])
    s_now = float(s_profile[i])
    if s_now <= s_prev + 1e-12:
        return float(times[i])
    frac = (distance - s_prev) / (s_now - s_prev)
    frac = float(np.clip(frac, 0.0, 1.0))
    return float(times[i - 1] + frac * (times[i] - times[i - 1]))


@dataclass(frozen=True)
class PairTiming:
    """Spec 3.2 for one subject, one opponent and one region."""

    subject: PassageInterval | None
    opponent: PassageInterval | None
    conflict_runs: tuple[tuple[int, int], ...]  # inclusive steps where 3.2 holds
    window: np.ndarray  # (91,) conflict_runs extended by the reaction grace
    opponent_first: bool | None
    pet: float | None  # same-place observed PET in seconds
    gave_up_step: int | None  # subject had started into the region and turned back
    rejection: RejectionReason | None  # why this pair is no conflict at all
    subject_agent: int = -1
    opponent_agent: int = -1
    subject_model: ArrivalModel | None = None
    opponent_model: ArrivalModel | None = None


def _last_valid_step(ctx: Any, agent: int) -> int:
    valid = np.flatnonzero(np.asarray(ctx.interp.valid[agent], dtype=bool))
    return int(valid[-1]) if valid.size else 0


def passage_usage(
    timing: PairTiming,
    side: str,
) -> Usage:
    """Observed passage when it happened, otherwise route-predicted passage."""
    ctx = timing.subject_model.ctx if timing.subject_model is not None else None
    if side == "subject":
        passage = timing.subject
        model = timing.subject_model
    else:
        passage = timing.opponent
        model = timing.opponent_model
    enter = None
    enter_basis = None
    exit_ = None
    exit_basis = None
    if passage is not None:
        enter = (
            passage.actual_enter
            if passage.start_basis == "observed" and passage.actual_enter is not None
            else passage.start
        )
        enter_basis = (
            "observed"
            if passage.actual_enter is not None
            else ("predicted" if enter is not None else None)
        )
        if passage.actual_exit is not None:
            exit_ = passage.actual_exit
            exit_basis = "observed"
        elif passage.end is not None:
            exit_ = passage.end
            exit_basis = "predicted"
    if model is not None and (enter is None or exit_ is None):
        start_t = _last_valid_step(ctx, model.agent) if ctx is not None else 0
        usage = model.usage_from(start_t)
        if usage is None:
            usage = model.usage_from(0)
        if usage is not None:
            if enter is None:
                enter = usage[0]
                enter_basis = "predicted"
            if exit_ is None:
                exit_ = usage[1]
                exit_basis = "predicted"
    return Usage(enter, exit_, exit_basis, enter_basis)


def intervals_near(
    a_enter: float | None,
    a_exit: float | None,
    b_enter: float | None,
    b_exit: float | None,
    max_gap_steps: float,
) -> bool:
    """Condition 3: intervals overlap, or the gap between them is under the limit."""
    if None in (a_enter, a_exit, b_enter, b_exit):
        return False
    ae, ax, be, bx = float(a_enter), float(a_exit), float(b_enter), float(b_exit)
    if max(ae, be) <= min(ax, bx) + 1e-9:
        return True
    gap = max(be - ax, ae - bx)
    return bool(gap < max_gap_steps - 1e-9)


_PAIR_TIMING_CONFIG_FIELDS = (
    "dt",
    "signal_release_grace_s",
    "stop_line_tolerance_m",
    "area_eps_m2",
    "max_gap_s",
    "route_sample_m",
    "subject_eta_s",
    "opponent_eta_s",
    "subject_near_m",
    "eta_min_speed_mps",
    "path_overlap_min_area_m2",
    "pet_grid_m",
    "abort_reversal_m",
    "slow_speed_mps",
    "min_conflict_s",
    "stop_speed_mps",
    "reaction_grace_s",
    "walk_stopped_mps",
    "pedestrian_default_speed_mps",
    "pedestrian_free_accel_mps2",
)


def _paths_overlap_cached(
    ctx: ScenarioContext,
    agents: Any,
    subject: int,
    opponent: int,
    subject_route: np.ndarray | None,
    opponent_route: np.ndarray | None,
    config: EvidenceConfig,
) -> bool | None:
    if subject_route is None or opponent_route is None:
        return None
    key = (
        "evidence.paths_overlap",
        int(subject),
        int(opponent),
        subject_route,
        opponent_route,
        float(config.path_overlap_min_area_m2),
    )
    return _memo(
        ctx,
        key,
        lambda: paths_overlap(
            agents,
            subject,
            opponent,
            subject_route,
            opponent_route,
            config,
            ctx=ctx,
        ),
    )


def pair_timing(
    ctx: ScenarioContext,
    subject: int,
    opponent: int,
    region: np.ndarray,
    subject_route: np.ndarray | None,
    opponent_route: np.ndarray | None,
    config: EvidenceConfig,
) -> PairTiming:
    """Passage of both bodies through the region and the resulting conflict."""
    subject_i = int(subject)
    opponent_i = int(opponent)
    region_poly = region_polygon(region)
    subject_route_pts = extract_points(subject_route)
    opponent_route_pts = extract_points(opponent_route)
    cfg_values = tuple(float(getattr(config, name)) for name in _PAIR_TIMING_CONFIG_FIELDS)
    key = (
        "evidence.pair_timing",
        subject_i,
        opponent_i,
        _region_key(region_poly),
        subject_route_pts,
        opponent_route_pts,
        cfg_values,
    )
    return _memo(
        ctx,
        key,
        lambda: _pair_timing_compute(
            ctx,
            subject_i,
            opponent_i,
            region_poly,
            subject_route_pts,
            opponent_route_pts,
            config,
        ),
    )


def _pair_timing_compute(
    ctx: ScenarioContext,
    subject: int,
    opponent: int,
    region_poly: Polygon,
    subject_route_pts: np.ndarray | None,
    opponent_route_pts: np.ndarray | None,
    config: EvidenceConfig,
) -> PairTiming:
    scenario = ctx.scenario
    agents = scenario.agents
    interp = ctx.interp
    subject = int(subject)
    opponent = int(opponent)
    model_subject_route = agent_route(ctx, subject, subject_route_pts)
    model_opponent_route = agent_route(ctx, opponent, opponent_route_pts)
    subject_model = ArrivalModel(
        ctx, subject, model_subject_route, region_poly, config
    )
    opponent_model = ArrivalModel(
        ctx, opponent, model_opponent_route, region_poly, config
    )

    inside_s, dist_s = agent_geometry(
        ctx, subject, region_poly, config, is_subject=True
    )
    inside_o, dist_o = agent_geometry(ctx, opponent, region_poly, config)
    subj_pass = passage_interval(
        ctx, subject, region_poly, inside_s, subject_route_pts, config
    )
    opp_pass = passage_interval(
        ctx, opponent, region_poly, inside_o, opponent_route_pts, config
    )
    empty_window = np.zeros(N_STEPS, dtype=bool)

    overlap = _paths_overlap_cached(
        ctx, agents, subject, opponent, subject_route_pts, opponent_route_pts, config
    )
    if overlap is False:
        return PairTiming(
            subj_pass,
            opp_pass,
            (),
            empty_window,
            None,
            None,
            None,
            RejectionReason.NO_PATH_OVERLAP,
            subject_agent=subject,
            opponent_agent=opponent,
            subject_model=subject_model,
            opponent_model=opponent_model,
        )

    cond_s = condition_mask(
        ctx, subject, inside_s, dist_s, subj_pass, region_poly, config, is_subject=True
    )
    cond_o = condition_mask(
        ctx, opponent, inside_o, dist_o, opp_pass, region_poly, config, is_subject=False
    )
    valid_s = np.asarray(interp.valid[subject], dtype=bool)
    valid_o = np.asarray(interp.valid[opponent], dtype=bool)
    both = cond_s & cond_o & valid_s & valid_o
    need = int(np.ceil(config.min_conflict_s / config.dt - 1e-09))
    runs = [(a, b) for a, b in true_runs(both) if b - a + 1 >= max(1, need)]

    is_vehicle = int(agents.types[opponent]) in (
        int(AgentType.VEHICLE),
        int(AgentType.CYCLIST),
    )
    held = False
    if is_vehicle:
        motion_o = agent_motion(ctx, opponent, opponent_route_pts, config)
        signal_cause = motion_o.causes[RejectionReason.SIGNAL] & motion_o.valid
        speed_o = motion_o.speed
        opp_red_stopped = (
            signal_cause & np.isfinite(speed_o) & (speed_o < config.stop_speed_mps)
        )
        subject_clear = (
            subj_pass.actual_exit
            if subj_pass is not None and subj_pass.actual_exit is not None
            else float(N_STEPS - 1)
        )
        if np.any(opp_red_stopped):
            for a, b in true_runs(opp_red_stopped):
                if (
                    a <= subject_clear + 1e-09
                    and b >= subject_clear - 1e-09
                    and (b - a) * config.dt >= config.min_conflict_s - 1e-09
                ):
                    held = True
                    break
    if held:
        return PairTiming(
            subj_pass,
            opp_pass,
            (),
            empty_window,
            None,
            None,
            None,
            RejectionReason.OPPONENT_HELD_BY_SIGNAL,
            subject_agent=subject,
            opponent_agent=opponent,
            subject_model=subject_model,
            opponent_model=opponent_model,
        )
    if not runs:
        reason = RejectionReason.NO_CONFLICT
        if (
            opp_pass is not None
            and opp_pass.end_basis == "observed"
            and (opp_pass.end is not None)
            and (subj_pass is None or subj_pass.actual_enter is None)
        ):
            reason = RejectionReason.OPPONENT_ALREADY_CLEARED
        return PairTiming(
            subj_pass,
            opp_pass,
            (),
            empty_window,
            None,
            None,
            None,
            reason,
            subject_agent=subject,
            opponent_agent=opponent,
            subject_model=subject_model,
            opponent_model=opponent_model,
        )

    grace_steps = int(round(config.reaction_grace_s / config.dt))
    window = np.zeros(N_STEPS, dtype=bool)
    for a, b in runs:
        window[a : min(N_STEPS - 1, b + grace_steps) + 1] = True
    passed = order_from_passage(subj_pass, opp_pass)
    pet = same_place_pet(ctx, subject, opponent, region_poly, config)[0]
    aborted, abort_step = aborted_state(
        ctx, subject, subj_pass, subject_route_pts, config
    )
    return PairTiming(
        subj_pass,
        opp_pass,
        tuple(runs),
        window,
        passed,
        pet,
        int(abort_step) if aborted and abort_step is not None else None,
        None,
        subject_agent=subject,
        opponent_agent=opponent,
        subject_model=subject_model,
        opponent_model=opponent_model,
    )
