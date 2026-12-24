"""When two agents competed for one region, and in which order they used it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine import kinematics
from womomine.context import ScenarioContext
from womomine.geometry import true_runs
from womomine.types import AgentType

from .motion import signal_masks
from .passage import (
    aborted_state,
    agent_geometry,
    condition_mask,
    extract_points,
    order_and_pet,
    passage_interval,
    paths_overlap,
    region_polygon,
)
from .types import N_STEPS, EvidenceConfig, PassageInterval, RejectionReason


@dataclass(frozen=True)
class PairTiming:
    """Spec 3.2 for one subject, one opponent and one region."""

    subject: PassageInterval | None
    opponent: PassageInterval | None
    conflict_runs: tuple[tuple[int, int], ...]  # inclusive steps where 3.2 holds
    window: np.ndarray  # (91,) conflict_runs extended by the reaction grace
    opponent_first: bool | None
    pet: float | None  # seconds
    gave_up_step: int | None  # subject had started into the region and turned back
    rejection: RejectionReason | None  # why this pair is no conflict at all
    # Which agent each passage belongs to (needed by shared rules on either side).
    subject_agent: int = -1
    opponent_agent: int = -1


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
    scenario = ctx.scenario
    agents = scenario.agents
    interp = ctx.interp
    subject = int(subject)
    opponent = int(opponent)
    region_poly = region_polygon(region)
    subject_route_pts = extract_points(subject_route)
    opponent_route_pts = extract_points(opponent_route)

    inside_s, dist_s = agent_geometry(interp, agents, subject, region_poly, config)
    inside_o, dist_o = agent_geometry(interp, agents, opponent, region_poly, config)
    subj_pass = passage_interval(
        interp, agents, subject, region_poly, inside_s, subject_route_pts, config
    )
    opp_pass = passage_interval(
        interp, agents, opponent, region_poly, inside_o, opponent_route_pts, config
    )
    empty_window = np.zeros(N_STEPS, dtype=bool)

    overlap = paths_overlap(
        agents, subject, opponent, subject_route_pts, opponent_route_pts, config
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
        )

    cond_s = condition_mask(
        interp, subject, inside_s, dist_s, subj_pass, region_poly, config, is_subject=True
    )
    cond_o = condition_mask(
        interp, opponent, inside_o, dist_o, opp_pass, region_poly, config, is_subject=False
    )
    valid_s = np.asarray(interp.valid[subject], dtype=bool)
    valid_o = np.asarray(interp.valid[opponent], dtype=bool)
    both = cond_s & cond_o & valid_s & valid_o
    need = int(np.ceil(config.min_conflict_s / config.dt - 1e-09))
    runs = [(a, b) for a, b in true_runs(both) if b - a + 1 >= max(1, need)]

    is_vehicle = int(agents.types[opponent]) == int(AgentType.VEHICLE)
    if is_vehicle:
        red_o, _green_o = signal_masks(ctx, opponent)
    else:
        red_o = np.zeros(N_STEPS, dtype=bool)
    speed_o = np.asarray(
        kinematics.speed(interp.vel[opponent], interp.valid[opponent]), dtype=np.float64
    )
    subject_clear = (
        subj_pass.actual_exit
        if subj_pass is not None and subj_pass.actual_exit is not None
        else float(N_STEPS - 1)
    )
    opp_red_stopped = (
        red_o & valid_o & np.isfinite(speed_o) & (speed_o < config.stop_speed_mps)
        if is_vehicle
        else np.zeros(N_STEPS, dtype=bool)
    )
    held = False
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
        )

    grace_steps = int(round(config.reaction_grace_s / config.dt))
    window = np.zeros(N_STEPS, dtype=bool)
    for a, b in runs:
        window[a : min(N_STEPS - 1, b + grace_steps) + 1] = True
    passed, pet = order_and_pet(subj_pass, opp_pass, config.dt)
    aborted, abort_step = aborted_state(interp, subject, subj_pass, subject_route_pts, config)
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
    )
