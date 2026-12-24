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
   * ``in_intersection`` stays only when the subject crossed the intersection
     almost straight (every intersection lane used is ``STRAIGHT``).  A lane
     swap while turning is excluded.
   * ``after_turn`` is a movement towards a farther lane immediately after a
     turn and is excluded.
   * ``near_merge_or_lane_end`` is documented by ``lane_changes`` as still a
     lane change, so it stays in.
   * ``not_settled`` (crossed into the target lane and stayed there but the
     final offset exceeded 20% of the lane width) is kept when it is the only
     non-reason doubt: on the dev figures such cases were completed lane
     changes that ended a little off the centre, and excluding them lost real
     events (shard 0 cases above).  When another weak doubt is present, that
     doubt still excludes the movement.
   * The remaining doubts (weak swing, small lateral shift, short/long
     duration, heading change) are weak or ambiguous movements and are
     excluded.

Doubt policy check (training shard 0, figures opened one by one):

* ``small_lateral_shift`` (4 seen: indices 0, 40, 61, 86): two were straight
  lane-keeping with only a centreline drift, one was a turn exit whose lateral
  shift was under half a wide lane, and one crossed lanes inside an
  intersection.  None was a clear lane change; excluded.
* ``weak_heading_swing`` (4 seen: indices 5, 7, 9, 21): all kept the same lane
  or followed a bend; no lane change was visible; excluded.
* ``weak_own_turn`` (4 seen: indices 5, 191, 196, 235): straight travel or a
  curved entry from a side road; excluded.
* ``not_settled`` alone (e.g. shard 0 cases of indices 25 and 37): subjects
  crossed into the target lane and stayed there slightly off centre, with a
  target-lane neighbour and short PET; these are real completed changes and
  are kept.  When combined with a turn/widening or a weak swing (indices 9, 38
  of the earlier sample), the other doubt still excludes them.
* ``heading_change`` (3 seen: indices 29, 196, 241): all turned through an
  intersection; excluded.
* ``short_duration`` (1 seen: index 241, 0.5 s): a sharp lane jump while
  turning in an intersection; excluded.
* ``long_duration``: no dev-shard-0 example; kept excluded as a slow drift
  rather than a lane change, to be rechecked on the other dev shards.
* ``after_turn`` (4 seen: indices 38, 39 (two subjects), 66): all were
  movements right after a turn; excluded.
* ``in_intersection`` (sample of excluded non-straight cases, indices 5, 8,
  21, 22, ...): a straight pass (index 5, agent 1151, heading change 2 deg)
  was wrongly rejected by lane-track turn types and is now allowed by the
  heading test; another straight pass (index 8, agent 1694) actually turned 58
  deg and is excluded; turns of 40 deg or more are excluded.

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
5. Vehicles ahead of the subject in the source lane (and similar vehicles that
   are not opponents) are handed to the evidence layer as bystanders, so a
   leader in the old lane can explain slowing.
6. ``encounter.assess`` applies the shared rules with ``short_pet_s=2.0``;
   only opponents with evidence become an ``Event``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from womomine import lane_order, maneuvers, regions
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
    heading over the lane-change episode.  In the shard 0 figure check,
    straight passages that crossed or changed lanes in an intersection had a
    net heading change under about 25 deg, while turning swaps were 40 deg or
    more; 35 deg sits between them.  The lane-graph turn type alone was not
    used because the lane assignment can pick a turning connector for a
    vehicle that actually went straight (e.g. shard 0, index 5, agent 1151).
    """

    max_headway_s: float = 3.0
    max_distance_m: float = 15.0
    in_intersection_max_turn_deg: float = 35.0
    evidence: EvidenceConfig = field(default_factory=lambda: EvidenceConfig(short_pet_s=2.0))


CONFIG = B1Config()

# Doubts that describe a reason for the movement or missing observation, not a
# failure of the movement itself.
_REASON_DOUBTS = frozenset(
    {
        "obstacle_avoidance",
        "start_not_observed",
        "end_not_observed",
        "driveway",
        "near_merge_or_lane_end",
    }
)

# Doubts that make the movement too weak or ambiguous to use as B1.
_EXCLUDED_DOUBTS = frozenset(
    {
        "small_lateral_shift",
        "short_duration",
        "long_duration",
        "heading_change",
        "weak_heading_swing",
        "weak_own_turn",
        "after_turn",
    }
)


@dataclass
class _Analysis:
    events: list[Event]
    near_misses: list[NearMiss]


def _intersection_is_straight(
    ctx: ScenarioContext, subject: int, change: LaneChange, config: B1Config
) -> bool:
    """True if the vehicle passed the intersection without turning significantly.

    The net change of its own heading over the episode is used; see
    ``in_intersection_max_turn_deg`` for why the lane-graph turn type is not
    sufficient here.
    """
    lo, hi = int(change.t_start), int(change.t_end)
    if hi <= lo:
        return True
    interp = ctx.interp
    valid = np.asarray(interp.valid[subject], dtype=bool)
    heading = np.asarray(interp.heading[subject], dtype=np.float64)
    sel = valid[lo : hi + 1] & np.isfinite(heading[lo : hi + 1])
    h = heading[lo : hi + 1][sel]
    if h.size < 2:
        return True
    # Unwrap each step's own heading; a small cumulative drift is a lane change
    # on a straight or gently curved road, not a turn.
    unwrapped = np.unwrap(h)
    # Use the largest excursion from the start, not only the endpoint: a
    # vehicle that turned and was still turning at the observation end has a
    # smaller endpoint difference than its actual turn.
    excursion = np.max(np.abs(unwrapped - unwrapped[0]))
    combined = max(abs(float(unwrapped[-1] - unwrapped[0])), float(excursion))
    return combined <= np.deg2rad(config.in_intersection_max_turn_deg) + 1e-9


def _exclusions(
    ctx: ScenarioContext, subject: int, change: LaneChange, config: B1Config
) -> list[str]:
    """Doubts that exclude this movement from B1, with the doubt name as reason."""
    excluded: list[str] = []
    for doubt in change.doubts:
        if doubt == "in_intersection":
            if not _intersection_is_straight(ctx, subject, change, config):
                excluded.append(doubt)
            continue
        if doubt in _REASON_DOUBTS or doubt == "not_settled":
            continue
        if doubt in _EXCLUDED_DOUBTS or doubt == "after_turn":
            excluded.append(doubt)
            continue
        # An unknown doubt from a lower layer is treated as excluding: the
        # detector cannot assume it means the movement is real.
        excluded.append(doubt)
    return excluded


def _near_miss_values(change: LaneChange) -> dict[str, float | int | None]:
    return {
        "t_start": int(change.t_start),
        "t_cross": None if change.t_cross is None else int(change.t_cross),
        "t_end": int(change.t_end),
        "from_lane": int(change.from_lane),
        "to_lane": int(change.to_lane),
        "lateral_shift_m": float(change.lateral_shift_m),
        "lane_width_m": float(change.lane_width_m),
    }


def _window_steps(change: LaneChange) -> list[int]:
    """Steps where the target-lane order is read.

    From the start of lateral movement to the boundary crossing.  When the body
    never crosses (aborted without reaching the boundary, or observation ends
    before crossing) the movement end is used instead.
    """
    start = int(change.t_start)
    end = int(change.t_cross) if change.t_cross is not None else int(change.t_end)
    if end < start:
        end = start
    return list(range(max(0, start), min(90, end) + 1))


def _within_threshold(vehicle: Any, config: B1Config) -> bool:
    if vehicle is None:
        return False
    # gap_m is bumper-to-bumper along the lane and negative while overlapping,
    # so a negative gap is closer than any positive limit.
    if float(vehicle.gap_m) <= config.max_distance_m + 1e-9:
        return True
    headway = vehicle.headway_s
    return headway is not None and float(headway) <= config.max_headway_s + 1e-9


def _candidate_agents(
    ctx: ScenarioContext, subject: int, change: LaneChange, config: B1Config
) -> list[int]:
    found: list[int] = []
    seen: set[int] = set()
    for t in _window_steps(change):
        neighbours = lane_order.neighbours_in_lane(
            ctx,
            subject,
            int(change.to_lane),
            t,
            route=change.route,
        )
        for vehicle in (neighbours.ahead, neighbours.behind):
            if not _within_threshold(vehicle, config):
                continue
            agent = int(vehicle.agent)
            if agent == subject or agent in seen:
                continue
            seen.add(agent)
            found.append(agent)
    return found


def _observed_points(ctx: ScenarioContext, agent: int) -> np.ndarray | None:
    interp = ctx.interp
    valid = np.asarray(interp.valid[agent], dtype=bool) & np.isfinite(interp.xy[agent]).all(
        axis=-1
    )
    steps = np.flatnonzero(valid)
    if steps.size < 2:
        return None
    pts = np.asarray(interp.xy[agent, valid], dtype=np.float64).reshape(-1, 2)
    keep = [0]
    for i in range(1, len(pts)):
        if float(np.linalg.norm(pts[i] - pts[keep[-1]])) > 1e-6:
            keep.append(i)
    if len(keep) < 2:
        return None
    return pts[keep]


def _agent_route_points(ctx: ScenarioContext, agent: int, preferred_lane: int | None) -> list[np.ndarray]:
    routes = regions.agent_routes(ctx, agent)
    ordered = []
    for route in routes:
        points = np.asarray(route.points, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] < 2 or not np.isfinite(points).all():
            continue
        lane_ids = tuple(int(v) for v in (getattr(route, "lane_ids", None) or ()))
        preferred = preferred_lane is not None and preferred_lane in lane_ids
        ordered.append((0 if preferred else 1, points))
    ordered.sort(key=lambda item: item[0])
    result = [points for _, points in ordered]
    if not result:
        observed = _observed_points(ctx, agent)
        if observed is not None:
            result.append(observed)
    return result


def _candidate_for_opponent(
    ctx: ScenarioContext,
    subject: int,
    change: LaneChange,
    opponent: int,
) -> OpponentCandidate | None:
    for route in _agent_route_points(ctx, opponent, int(change.to_lane)):
        region = regions.joining_region(
            ctx,
            subject,
            change.route,
            opponent,
            route,
            known_join=True,
        )
        if region is None:
            continue
        return OpponentCandidate(
            agent=int(opponent),
            region=np.asarray(region, dtype=np.float64),
            route=np.asarray(route, dtype=np.float64),
        )
    return None


def _bystanders(
    ctx: ScenarioContext,
    subject: int,
    change: LaneChange,
    candidate_agents: set[int],
) -> tuple[OpponentCandidate, ...]:
    """Vehicles that may explain the subject's motion other than an opponent.

    Mostly the vehicle ahead in the source lane during the movement; a slow
    vehicle there is also what ``obstacle_avoidance`` points at.
    """
    agents: list[int] = []
    seen: set[int] = set(candidate_agents)
    for t in _window_steps(change):
        neighbours = lane_order.neighbours_in_lane(
            ctx,
            subject,
            int(change.from_lane),
            t,
            route=change.route,
        )
        ahead = neighbours.ahead
        if ahead is None:
            continue
        agent = int(ahead.agent)
        if agent == subject or agent in seen:
            continue
        seen.add(agent)
        agents.append(agent)
    out: list[OpponentCandidate] = []
    for agent in agents:
        for route in _agent_route_points(ctx, agent, int(change.from_lane)):
            region = regions.crossing_region(
                ctx,
                subject,
                change.route,
                agent,
                route,
            )
            if region is None:
                continue
            out.append(
                OpponentCandidate(
                    agent=int(agent),
                    region=np.asarray(region, dtype=np.float64),
                    route=np.asarray(route, dtype=np.float64),
                )
            )
            break
    return tuple(out)


def _minimal_encounter(subject: int, change: LaneChange, config: B1Config) -> Encounter:
    return Encounter(
        type=EventType.B1,
        subject=int(subject),
        route=np.asarray(change.route, dtype=np.float64),
        candidates=(),
        intent_source=IntentSource.OBSERVED,
        evidence_config=config.evidence,
    )


def _build_encounter(
    ctx: ScenarioContext,
    config: B1Config,
    subject: int,
    change: LaneChange,
) -> Encounter | None:
    candidates: list[OpponentCandidate] = []
    candidate_agents: set[int] = set()
    for opponent in _candidate_agents(ctx, subject, change, config):
        candidate = _candidate_for_opponent(ctx, subject, change, opponent)
        if candidate is None:
            continue
        candidates.append(candidate)
        candidate_agents.add(int(opponent))
    if not candidates:
        return None
    return Encounter(
        type=EventType.B1,
        subject=int(subject),
        route=np.asarray(change.route, dtype=np.float64),
        candidates=tuple(candidates),
        bystanders=_bystanders(ctx, subject, change, candidate_agents),
        intent_source=IntentSource.OBSERVED,
        evidence_config=config.evidence,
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
