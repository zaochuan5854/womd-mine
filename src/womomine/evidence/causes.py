"""Explanations by a more urgent third opponent (``other_opponent_mask``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from .passage import (
    PassageInterval,
    agent_geometry,
    extract_points,
    passage_interval,
    region_polygon,
    urgency_from_passage,
)
from .types import N_STEPS, EvidenceConfig, OpponentAssessment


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
    agents = ctx.scenario.agents
    n_agents = len(agents.ids)
    current = urgency_from_passage(interp, opponent, opp_passage, region, cfg)
    best_other = np.full(N_STEPS, np.inf, dtype=np.float64)
    seen: set[int] = set()

    def usable(other: int) -> bool:
        return 0 <= other < n_agents and other not in (subject, opponent) and other not in seen

    for item in context_opponents:
        other: int | None = None
        passage: PassageInterval | None = None
        reg = region
        u: np.ndarray | None = None
        if isinstance(item, OpponentAssessment):
            other = int(item.opponent)
            if not usable(other):
                continue
            seen.add(other)
            passage = item.opponent_interval
            if getattr(item, "region", None) is not None:
                reg = region_polygon(item.region)
            u = urgency_from_passage(interp, other, passage, reg, cfg)
        elif hasattr(item, "opponent"):
            other = int(item.opponent)
            if not usable(other):
                continue
            seen.add(other)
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
            u = urgency_from_passage(interp, other, passage, reg, cfg)
        elif hasattr(item, "agent"):
            other = int(item.agent)
            if not usable(other):
                continue
            seen.add(other)
            if getattr(item, "region", None) is not None:
                reg = region_polygon(item.region)
            route_pts = extract_points(getattr(item, "route", None))
            inside, dist = agent_geometry(interp, agents, other, reg, cfg)
            passage = passage_interval(interp, agents, other, reg, inside, route_pts, cfg)
            u = urgency_from_passage(interp, other, passage, reg, cfg)
        elif isinstance(item, (int, np.integer)):
            other = int(item)
            if not usable(other):
                continue
            seen.add(other)
            inside, dist = agent_geometry(interp, agents, other, reg, cfg)
            passage = passage_interval(interp, agents, other, reg, inside, None, cfg)
            u = urgency_from_passage(interp, other, passage, reg, cfg)
        else:
            continue
        if u is not None:
            best_other = np.minimum(best_other, u)
    horizon = cfg.opponent_eta_s / cfg.dt + 1e-09
    explained = (best_other < current - cfg.other_opponent_margin_steps) & (best_other <= horizon)
    return explained
