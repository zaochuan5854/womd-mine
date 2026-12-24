"""B1 detector: a lane change with a vehicle ahead or behind in the target lane.

The detector answers only who the subject and the possible opponents are.
Whether the subject changed lanes, the routes, the lane order, the common
region and the evidence that motion changed come from the shared layers:

1. ``maneuvers.lane_changes.find_lane_changes`` says whether and where each
   vehicle changes lanes (completed, still in progress, or aborted).
2. Doubts are sorted by what they mean for a B1 event:

   * ``obstacle_avoidance``, ``start_not_observed``, ``end_not_observed`` and
     ``driveway`` say why the vehicle moved or how much was observed, not that
     it failed to change lanes.  They stay in.
   * ``in_intersection`` stays only when the subject's own heading stayed
     almost constant.  A lane swap while turning is excluded.
   * ``after_turn`` is a movement towards a farther lane immediately after a
     turn and is excluded.
   * ``near_merge_or_lane_end`` is documented by ``lane_changes`` as still a
     lane change, so it stays in.
   * ``not_settled`` (crossed into the target lane and stayed there but the
     final offset exceeded 20% of the lane width) is kept when it is the only
     non-reason doubt: on the dev figures such cases were completed lane
     changes that ended a little off the centre, and excluding them lost real
     events.  When another weak doubt is present, that
     doubt still excludes the movement.
   * The remaining doubts (weak swing, small lateral shift, short/long
     duration, heading change) are weak or ambiguous movements and are
     excluded.

   Excluded lane changes become ``condition_near_miss`` entries with the doubt
   name and the timing of the movement.
3. Opponents are the vehicles immediately ahead or behind the subject in the
   target lane (``lane_order.neighbours_in_lane``).  The order is read at every
   observed step from the lateral start up to the boundary crossing (or the end
   when no crossing was seen); any vehicle that is directly next to the subject
   at any of those steps and within headway 3 s or distance 15 m is a candidate.
   A vehicle that passes the subject during that window is therefore included.
   Vehicles with another vehicle in between are never returned by
   ``neighbours_in_lane``.
4. ``regions.joining_region(..., known_join=True)`` gives the short common area
   of the subject's lane-change route and the opponent's route.  ``None`` means
   no B1 conflict for that pair.
5. ``encounter.assess`` applies the shared rules with ``short_pet_s=2.0``;
   only opponents with evidence become an ``Event``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from womomine import detector_support, lane_order, maneuvers
from womomine.context import ScenarioContext
from womomine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    condition_near_miss,
    evidence_near_misses,
)
from womomine.events import Event, EventType, NearMiss
from womomine.evidence import EvidenceConfig
from womomine.maneuvers.lane_changes import LaneChange
from womomine.types import AgentType


@dataclass(frozen=True)
class B1Config:
    """Thresholds that belong to the B1 type condition (units and rationale).

    ``max_headway_s`` and ``max_distance_m`` are the spec 4 B1 opponent bound:
    a vehicle immediately ahead or behind in the target lane counts only when
    the gap is at most 3 s of headway or 15 m.  ``evidence`` passes the B1-B3
    short-PET limit of 2.0 s to the shared evidence layer.

    ``in_intersection_max_turn_deg`` separates a straight pass through an
    intersection (a normal lane change while crossing, allowed) from a lane
    swap while turning (excluded).  It is the net change of the vehicle's own
    heading over the lane-change episode.  In a check of development figures,
    straight passages that crossed or changed lanes in an intersection had a
    net heading change under about 25 deg, while turning swaps were 40 deg or
    more; 35 deg sits between them.  The lane-graph turn type alone was not
    used because the lane assignment can pick a turning connector for a
    vehicle that actually went straight.
    """

    max_headway_s: float = 3.0
    max_distance_m: float = 15.0
    in_intersection_max_turn_deg: float = 35.0
    evidence: EvidenceConfig = field(default_factory=lambda: EvidenceConfig(short_pet_s=2.0))


CONFIG = B1Config()

@dataclass
class _Analysis:
    events: list[Event]
    near_misses: list[NearMiss]


def _exclusions(
    ctx: ScenarioContext, subject: int, change: LaneChange, config: B1Config
) -> list[str]:
    """Doubts that exclude this movement from B1, with the doubt name as reason."""
    return detector_support.excluded_doubts(
        ctx,
        subject,
        change,
        in_intersection_max_turn_deg=config.in_intersection_max_turn_deg,
        exclude_after_turn=True,
    )


def _near_miss_values(change: LaneChange) -> dict[str, float | int | None]:
    return detector_support.near_miss_values(change)


def _window_steps(change: LaneChange) -> list[int]:
    return detector_support.window_steps(change)


def _within_threshold(vehicle: Any, config: B1Config) -> bool:
    return detector_support.within_threshold(
        vehicle,
        max_headway_s=config.max_headway_s,
        max_distance_m=config.max_distance_m,
    )


def _candidate_agents(
    ctx: ScenarioContext, subject: int, change: LaneChange, config: B1Config
) -> list[int]:
    found: list[int] = []
    seen: set[int] = set()
    for neighbours in lane_order.neighbours_in_lane_range(
        ctx,
        subject,
        int(change.to_lane),
        _window_steps(change),
        route=change.route,
    ):
        for vehicle in (neighbours.ahead, neighbours.behind):
            if not _within_threshold(vehicle, config):
                continue
            agent = int(vehicle.agent)
            if agent == subject or agent in seen:
                continue
            seen.add(agent)
            found.append(agent)
    return found


def _candidate_for_opponent(
    ctx: ScenarioContext,
    subject: int,
    change: LaneChange,
    opponent: int,
) -> OpponentCandidate | None:
    return detector_support.candidate_for_opponent(
        ctx,
        subject,
        change.route,
        opponent,
        detector_support.agent_route_points(ctx, opponent, int(change.to_lane)),
    )


def _minimal_encounter(subject: int, change: LaneChange, config: B1Config) -> Encounter:
    return detector_support.minimal_encounter(
        EventType.B1,
        subject,
        change.route,
        config.evidence,
    )


def _build_encounter(
    ctx: ScenarioContext,
    config: B1Config,
    subject: int,
    change: LaneChange,
) -> Encounter | None:
    candidates: list[OpponentCandidate] = []
    for opponent in _candidate_agents(ctx, subject, change, config):
        candidate = _candidate_for_opponent(ctx, subject, change, opponent)
        if candidate is None:
            continue
        candidates.append(candidate)
    if not candidates:
        return None
    return detector_support.minimal_encounter(
        EventType.B1,
        subject,
        change.route,
        config.evidence,
        tuple(candidates),
    )


def _analyze(ctx: ScenarioContext, config: B1Config) -> _Analysis:
    agents = ctx.scenario.agents
    n_agents = len(agents.ids)
    events: list[Event] = []
    near_misses: list[NearMiss] = []

    for subject in ctx.subject_indices():
        idx = int(subject)
        if idx < 0 or idx >= n_agents:
            continue
        if int(agents.types[idx]) != int(AgentType.VEHICLE):
            continue
        for change in maneuvers.lane_changes.find_lane_changes(ctx, idx):
            excluded = _exclusions(ctx, idx, change, config)
            if excluded:
                encounter = _minimal_encounter(idx, change, config)
                values = _near_miss_values(change)
                for reason in excluded:
                    near_misses.append(
                        condition_near_miss(ctx, encounter, None, reason, values)
                    )
                continue
            encounter = _build_encounter(ctx, config, idx, change)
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


def _cached_analysis(ctx: ScenarioContext, config: B1Config) -> _Analysis:
    return ctx.memo(("detectors.b1.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: B1Config = CONFIG) -> list[Event]:
    return list(_cached_analysis(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: B1Config = CONFIG) -> list[NearMiss]:
    return list(_cached_analysis(ctx, config).near_misses)


__all__ = ["B1Config", "CONFIG", "detect", "near_misses"]
