"""B2 detector: merging from two different approach lanes into one lane.

The detector only chooses who the subject and the possible opponents are.
Where a merge is, whether a vehicle merged, the region, the lane order and the
evidence that motion changed are answered by the shared layers:

1. ``maneuvers.merges.find_merges`` says whether and where each vehicle merges.
   A subject merge carrying ``doubts`` is not an event; it is reported through
   ``condition_near_miss`` instead.
2. An opponent uses the same ``MergeSite`` from a different approach lane and
   is immediately ahead of or behind the subject in the post-merge lane order
   (``lane_order.neighbours_in_lane`` on the downstream lane).
3. ``regions.joining_region`` gives the common area of the two paths.  When it
   is ``None`` the pair is not a merge conflict.
4. Other vehicles that could be the real reason for the subject's action (the
   vehicle ahead on the subject's approach, a vehicle ahead on the merged
   road) are handed to the evidence layer as bystanders.
5. ``encounter.assess`` applies the common conflict and evidence rules with
   ``short_pet_s=2.0``; only opponents with evidence become an ``Event``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from womomine import geometry, lane_order, maneuvers, regions
from womomine.context import ScenarioContext
from womomine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    condition_near_miss,
    evidence_near_misses,
)
from womomine.events import Event, EventType, IntentSource, NearMiss
from womomine.evidence import EvidenceConfig
from womomine.maneuvers.merges import Merge, MergeSite, MergeStage
from womomine.types import AgentType


@dataclass(frozen=True)
class B2Config:
    """Thresholds for B2 with units and rationale.

    ``min_lateral_offset_m=1.0`` separates distinct approach lanes from the
    same post-merge column: adjacent lane centres are about 3.5 m apart, while
    path/map and position errors keep a same-column pair well under 1 m.  1 m
    is below a third of a lane width and is the spec's stated limit.
    """

    min_lateral_offset_m: float = 1.0
    evidence: EvidenceConfig = field(default_factory=lambda: EvidenceConfig(short_pet_s=2.0))


CONFIG = B2Config()


@dataclass
class _Analysis:
    events: list[Event]
    near_misses: list[NearMiss]


def _site_key(site: MergeSite) -> tuple[object, ...]:
    """Hashable identity of a merge site (MergeSite holds a numpy array)."""
    return (
        int(site.downstream_lane),
        tuple(int(v) for v in site.approach_lanes),
        round(float(site.xy[0]), 2),
        round(float(site.xy[1]), 2),
    )


def _common_valid_steps(ctx: ScenarioContext, a: int, b: int) -> np.ndarray:
    interp = ctx.interp
    valid_a = np.asarray(interp.valid[a], dtype=bool) & np.isfinite(interp.xy[a]).all(axis=-1)
    valid_b = np.asarray(interp.valid[b], dtype=bool) & np.isfinite(interp.xy[b]).all(axis=-1)
    return np.flatnonzero(valid_a & valid_b)


def _order_step(ctx: ScenarioContext, subject_merge: Merge, opponent_merge: Merge) -> int | None:
    """Time at which the post-merge order of the two vehicles is read.

    When both vehicles complete a merge, use the step when the second one
    enters the downstream lane: at that moment both have merged and the order
    is fixed.  If either merge is still in progress when observation ends,
    use the last step both were observed; ``neighbours_in_lane`` on the
    downstream lane projects approach positions onto that lane, so the order
    is by distance to the merge.  If the preferred completed step is not
    jointly observed (a gap or one vehicle already gone), fall back to the
    closest jointly observed step.
    """
    a = int(subject_merge.agent)
    b = int(opponent_merge.agent)
    if (
        subject_merge.stage is MergeStage.COMPLETED
        and opponent_merge.stage is MergeStage.COMPLETED
        and subject_merge.t_merge is not None
        and opponent_merge.t_merge is not None
    ):
        preferred = int(max(subject_merge.t_merge, opponent_merge.t_merge))
        if (
            bool(ctx.interp.valid[a, preferred])
            and bool(ctx.interp.valid[b, preferred])
            and np.isfinite(ctx.interp.xy[a, preferred]).all()
            and np.isfinite(ctx.interp.xy[b, preferred]).all()
        ):
            return preferred
        steps = _common_valid_steps(ctx, a, b)
        if steps.size == 0:
            return None
        closest = np.abs(steps - preferred)
        best = steps[closest == closest.min()]
        return int(best[-1])
    steps = _common_valid_steps(ctx, a, b)
    if steps.size == 0:
        return None
    return int(steps[-1])


def _route_for(
    ctx: ScenarioContext, agent: int, site: MergeSite, merges_by_agent
) -> np.ndarray | None:
    for merge in merges_by_agent(agent):
        if _site_key(merge.site) == _site_key(site):
            return merge.route
    for route in regions.agent_routes(ctx, agent):
        points = np.asarray(route.points, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] >= 2 and np.isfinite(points).all():
            return points
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool) & np.isfinite(interp.xy[agent]).all(axis=-1)
    points = np.asarray(interp.xy[agent, valid], dtype=np.float64)
    if points.shape[0] >= 2:
        return points
    return None


def _bystanders(
    ctx: ScenarioContext,
    subject: int,
    subject_merge: Merge,
    candidate_agents: set[int],
    merges_by_agent,
) -> tuple[OpponentCandidate, ...]:
    """Vehicles ahead that may explain the subject's motion other than an opponent."""
    interp = ctx.interp
    site = subject_merge.site
    valid_steps = np.flatnonzero(
        np.asarray(interp.valid[subject], dtype=bool) & np.isfinite(interp.xy[subject]).all(axis=-1)
    )
    if valid_steps.size == 0:
        return ()
    if subject_merge.t_merge is not None:
        before = valid_steps[valid_steps < int(subject_merge.t_merge)]
        t_pre = int(before[-1]) if before.size else None
        t_post = int(subject_merge.t_merge)
    else:
        t_pre = int(valid_steps[-1])
        t_post = int(valid_steps[-1])
    queries: list[tuple[int, int]] = []
    if t_pre is not None:
        queries.append((int(subject_merge.approach_lane), t_pre))
    queries.append((int(site.downstream_lane), t_post))

    agents: list[int] = []
    for lane_id, step in queries:
        neighbours = lane_order.neighbours_in_lane(
            ctx,
            subject,
            lane_id,
            step,
            route=subject_merge.route,
        )
        ahead = neighbours.ahead
        if ahead is None:
            continue
        agent = int(ahead.agent)
        if agent == subject or agent in candidate_agents or agent in agents:
            continue
        agents.append(agent)

    out: list[OpponentCandidate] = []
    for agent in agents:
        route = _route_for(ctx, agent, site, merges_by_agent)
        if route is None:
            continue
        region = regions.crossing_region(
            ctx,
            subject,
            subject_merge.route,
            agent,
            route,
        )
        if region is None:
            continue
        out.append(OpponentCandidate(agent=agent, region=region, route=route))
    return tuple(out)


def _positions_before_merge(
    ctx: ScenarioContext, agent: int, merge: Merge
) -> np.ndarray:
    """Observed positions of ``agent`` before its merge point."""
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool) & np.isfinite(interp.xy[agent]).all(
        axis=-1
    )
    steps = np.flatnonzero(valid)
    if merge.t_merge is not None:
        steps = steps[steps < int(merge.t_merge)]
    if steps.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(interp.xy[agent, steps], dtype=np.float64).reshape(-1, 2)


def _separate_approach_lanes(
    ctx: ScenarioContext,
    subject: int,
    subject_merge: Merge,
    opponent: int,
    opponent_merge: Merge,
    config: B2Config,
) -> bool:
    """Whether the two paths are laterally apart before the merge point.

    For observed positions before each merge, measure the lateral offset of
    the subject from the opponent's route and of the opponent from the
    subject's route.  A pair that never reaches ``min_lateral_offset_m`` in
    either direction is treated as one column and not an opponent.  Points
    that project beyond a route end are ignored; if nothing can be measured
    the opponent is kept.
    """
    subject_route = np.asarray(subject_merge.route, dtype=np.float64).reshape(-1, 2)
    opponent_route = np.asarray(opponent_merge.route, dtype=np.float64).reshape(-1, 2)
    subject_pts = _positions_before_merge(ctx, subject, subject_merge)
    opponent_pts = _positions_before_merge(ctx, opponent, opponent_merge)
    parts: list[np.ndarray] = []
    if subject_pts.shape[0] and opponent_route.shape[0] >= 2:
        parts.append(geometry.polyline_lateral_offsets(subject_pts, opponent_route))
    if opponent_pts.shape[0] and subject_route.shape[0] >= 2:
        parts.append(geometry.polyline_lateral_offsets(opponent_pts, subject_route))
    offsets = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
    finite = offsets[np.isfinite(offsets)]
    if finite.size == 0:
        return True
    return bool(np.any(finite >= config.min_lateral_offset_m - 1e-9))


def _merge_near_miss_values(merge: Merge) -> dict[str, float | int | None]:
    return {
        "approach_lane": int(merge.approach_lane),
        "t_first": int(merge.t_first),
        "t_merge": None if merge.t_merge is None else int(merge.t_merge),
    }


def _build_encounter(
    ctx: ScenarioContext,
    config: B2Config,
    subject: int,
    subject_merge: Merge,
    site_merges: list[Merge],
    merges_by_agent,
) -> Encounter | None:
    site_key = _site_key(subject_merge.site)
    candidates: list[OpponentCandidate] = []
    candidate_agents: set[int] = set()
    for opponent_merge in site_merges:
        opponent = int(opponent_merge.agent)
        if opponent == subject:
            continue
        if _site_key(opponent_merge.site) != site_key:
            continue
        if int(opponent_merge.approach_lane) == int(subject_merge.approach_lane):
            continue
        if int(ctx.scenario.agents.types[opponent]) != int(AgentType.VEHICLE):
            continue
        if not _separate_approach_lanes(
            ctx, subject, subject_merge, opponent, opponent_merge, config
        ):
            continue
        t_order = _order_step(ctx, subject_merge, opponent_merge)
        if t_order is None:
            continue
        neighbours = lane_order.neighbours_in_lane(
            ctx,
            subject,
            int(subject_merge.site.downstream_lane),
            t_order,
            route=subject_merge.route,
        )
        adjacent = {int(v.agent) for v in (neighbours.ahead, neighbours.behind) if v is not None}
        if opponent not in adjacent:
            continue
        region = regions.joining_region(
            ctx,
            subject,
            subject_merge.route,
            opponent,
            opponent_merge.route,
            known_join=True,  # same merge site, different approach lanes
        )
        if region is None:
            continue
        candidates.append(
            OpponentCandidate(
                agent=opponent,
                region=region,
                route=opponent_merge.route,
            )
        )
        candidate_agents.add(opponent)
    if not candidates:
        return None
    bystanders = _bystanders(
        ctx,
        subject,
        subject_merge,
        candidate_agents,
        merges_by_agent,
    )
    return Encounter(
        type=EventType.B2,
        subject=subject,
        route=subject_merge.route,
        candidates=tuple(candidates),
        bystanders=bystanders,
        intent_source=IntentSource.OBSERVED,
        evidence_config=config.evidence,
    )


def _analyze(ctx: ScenarioContext, config: B2Config) -> _Analysis:
    agents = ctx.scenario.agents
    n_agents = len(agents.ids)

    def merges_for(agent: int) -> list[Merge]:
        return maneuvers.merges.find_merges(ctx, int(agent))

    subject_merges: dict[int, list[Merge]] = {}
    needs_sites = False
    for subject in ctx.subjects:
        idx = int(subject)
        if idx < 0 or idx >= n_agents:
            continue
        if int(agents.types[idx]) != int(AgentType.VEHICLE):
            continue
        found = merges_for(idx)
        if found:
            subject_merges[idx] = found
            if any(not m.doubts for m in found):
                needs_sites = True

    site_merges: dict[tuple[object, ...], list[Merge]] = {}
    if needs_sites:
        for agent in range(n_agents):
            if int(agents.types[agent]) != int(AgentType.VEHICLE):
                continue
            for merge in merges_for(agent):
                site_merges.setdefault(_site_key(merge.site), []).append(merge)

    events: list[Event] = []
    near_misses: list[NearMiss] = []
    for subject in sorted(subject_merges):
        for subject_merge in subject_merges[subject]:
            if subject_merge.doubts:
                empty = Encounter(
                    type=EventType.B2,
                    subject=subject,
                    route=subject_merge.route,
                    candidates=(),
                    intent_source=IntentSource.OBSERVED,
                    evidence_config=config.evidence,
                )
                values = _merge_near_miss_values(subject_merge)
                for doubt in subject_merge.doubts:
                    near_misses.append(
                        condition_near_miss(
                            ctx,
                            empty,
                            None,
                            doubt,
                            values,
                        )
                    )
                continue
            encounter = _build_encounter(
                ctx,
                config,
                subject,
                subject_merge,
                site_merges.get(_site_key(subject_merge.site), []),
                merges_for,
            )
            if encounter is None:
                continue
            assessed = assess(ctx, encounter)
            if assessed.has_evidence:
                events.append(build_event(ctx, assessed))
            near_misses.extend(evidence_near_misses(ctx, assessed))

    events.sort(
        key=lambda e: (
            e.t_start if e.t_start is not None else 999,
            e.subject_id,
            e.event_id,
        )
    )
    near_misses.sort(
        key=lambda n: (
            n.subject_id,
            -1 if n.opponent_id is None else n.opponent_id,
            tuple(n.failed_conditions),
        )
    )
    return _Analysis(events=events, near_misses=near_misses)


def _cached_analysis(ctx: ScenarioContext, config: B2Config) -> _Analysis:
    return ctx.memo(("detectors.b2.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext) -> list[Event]:
    return list(_cached_analysis(ctx, CONFIG).events)


def near_misses(ctx: ScenarioContext) -> list[NearMiss]:
    return list(_cached_analysis(ctx, CONFIG).near_misses)


__all__ = ["B2Config", "CONFIG", "detect", "near_misses"]
