"""Shared building blocks for the lane detectors (B1, B2 and B3).

The shared layers answer whether a vehicle changed lanes, where two routes
meet, who is immediately ahead in a lane and whether motion changed.  B1 and
B3 still share the small amount of glue between those answers: sorting a
lane-change's ``doubts`` for a detector, turning a lane change into a short
condition near-miss record, reading an agent's observed route and asking
``regions.joining_region`` for a candidate's common area.

Keeping those pieces here avoids two copies drifting apart; B1's answer is
unchanged by the move.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from womomine import agent_facts, geometry, lane_paths, regions, route_extension
from womomine.context import ScenarioContext
from womomine.encounter import Encounter, OpponentCandidate
from womomine.events import Event, EventType, IntentSource, NearMiss
from womomine.evidence import EvidenceConfig
from womomine.maneuvers.lane_changes import LaneChange, LaneChangeStage

DT = 0.1
N_STEPS = 91

# Doubts that describe a reason for the movement or missing observation, not a
# failure of the movement itself.
REASON_DOUBTS = frozenset(
    {
        "obstacle_avoidance",
        "start_not_observed",
        "end_not_observed",
        "driveway",
        "near_merge_or_lane_end",
    }
)

# Doubts that make a lane change too weak or ambiguous to use as its movement.
# ``after_turn`` is handled separately because B1 excludes it while the
# cut-in detector (B3) can decide from its own figures whether it matters.
EXCLUDED_DOUBTS = frozenset(
    {
        "small_lateral_shift",
        "short_duration",
        "long_duration",
        "heading_change",
        "weak_heading_swing",
        "weak_own_turn",
    }
)


@dataclass
class Analysis:
    events: list[Event]
    near_misses: list[NearMiss]


@dataclass(frozen=True)
class RouteOption:
    """One plausible path of an agent, with the lanes its extension follows."""

    points: np.ndarray
    lane_ids: tuple[int, ...]


def intersection_is_straight(
    ctx: ScenarioContext,
    subject: int,
    change: LaneChange,
    max_turn_deg: float,
) -> bool:
    """True if the vehicle passed the intersection without turning significantly.

    The net change of its own heading over the episode is used; see the
    detector config for why the lane-graph turn type is not sufficient here.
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
    return combined <= np.deg2rad(max_turn_deg) + 1e-9


def excluded_doubts(
    ctx: ScenarioContext,
    subject: int,
    change: LaneChange,
    *,
    in_intersection_max_turn_deg: float,
    exclude_after_turn: bool = True,
) -> list[str]:
    """Doubts that exclude this movement from a lane-change event.

    The in-intersection doubt is kept when the vehicle's own heading stayed
    almost constant.  A vehicle that moved into a farther lane immediately
    after a turn is excluded for B1; callers that find such movements useful
    (see B3) can set ``exclude_after_turn=False``.  An unknown doubt from a
    lower layer is treated as excluding: the detector cannot assume it means
    the movement is real.
    """
    excluded: list[str] = []
    for doubt in change.doubts:
        if doubt == "in_intersection":
            if not intersection_is_straight(
                ctx, subject, change, in_intersection_max_turn_deg
            ):
                excluded.append(doubt)
            continue
        if doubt in REASON_DOUBTS or doubt == "not_settled":
            continue
        if doubt == "after_turn":
            if exclude_after_turn:
                excluded.append(doubt)
            continue
        if doubt in EXCLUDED_DOUBTS:
            excluded.append(doubt)
            continue
        excluded.append(doubt)
    return excluded


def near_miss_values(change: LaneChange) -> dict[str, float | int | None]:
    return {
        "t_start": int(change.t_start),
        "t_cross": None if change.t_cross is None else int(change.t_cross),
        "t_end": int(change.t_end),
        "from_lane": int(change.from_lane),
        "to_lane": int(change.to_lane),
        "lateral_shift_m": float(change.lateral_shift_m),
        "lane_width_m": float(change.lane_width_m),
    }


def window_steps(
    change: LaneChange,
    *,
    post_cross_s: float = 0.0,
    aborted_to_return: bool = False,
    n_steps: int = N_STEPS,
) -> list[int]:
    """Steps over which a lane change's target-lane order is read.

    From the start of lateral movement to the boundary crossing, optionally
    extended by ``post_cross_s`` thereafter.  When the body never crosses the
    movement end is used.  With ``aborted_to_return`` an aborted movement
    always extends to its return step.
    """
    start = int(change.t_start)
    if aborted_to_return and change.stage is LaneChangeStage.ABORTED:
        end = int(change.t_end)
    elif change.t_cross is not None:
        extra = int(round(float(post_cross_s) / DT))
        end = int(change.t_cross) + extra
    else:
        end = int(change.t_end)
    if end < start:
        end = start
    return list(range(max(0, start), min(n_steps - 1, end) + 1))


def within_threshold(
    vehicle: Any,
    *,
    max_headway_s: float,
    max_distance_m: float,
) -> bool:
    if vehicle is None:
        return False
    # gap_m is bumper-to-bumper along the lane and negative while overlapping,
    # so a negative gap is closer than any positive limit.
    if float(vehicle.gap_m) <= float(max_distance_m) + 1e-9:
        return True
    headway = vehicle.headway_s
    return headway is not None and float(headway) <= float(max_headway_s) + 1e-9


def observed_points(ctx: ScenarioContext, agent: int) -> np.ndarray | None:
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


def agent_route_options(
    ctx: ScenarioContext,
    agent: int,
    preferred_lane: int | None = None,
) -> list[RouteOption]:
    """Agent routes with those following ``preferred_lane`` first."""
    routes = regions.agent_routes(ctx, agent)
    ordered: list[tuple[int, RouteOption]] = []
    for route in routes:
        points = np.asarray(route.points, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] < 2 or not np.isfinite(points).all():
            continue
        lane_ids = tuple(int(v) for v in (getattr(route, "lane_ids", None) or ()))
        preferred = preferred_lane is not None and int(preferred_lane) in lane_ids
        ordered.append((0 if preferred else 1, RouteOption(points, lane_ids)))
    ordered.sort(key=lambda item: item[0])
    result = [option for _, option in ordered]
    if not result:
        observed = observed_points(ctx, agent)
        if observed is not None:
            result.append(RouteOption(observed, ()))
    return result


def agent_route_points(
    ctx: ScenarioContext,
    agent: int,
    preferred_lane: int | None = None,
) -> list[np.ndarray]:
    return [option.points for option in agent_route_options(ctx, agent, preferred_lane)]


def ever_laterally_apart(
    paths: Iterable[tuple[np.ndarray, np.ndarray]], min_offset_m: float
) -> bool:
    """Whether positions were ever ``min_offset_m`` beside the other's route.

    ``paths`` holds (positions, other vehicle's route) pairs.  Two vehicles
    that never were are one column: they followed each other all along,
    whatever lane numbers the matcher gave them.  Points beyond a route end are
    ignored, and a pair that cannot be measured counts as apart.
    """
    offsets = [
        geometry.polyline_lateral_offsets(points, route)
        for points, route in paths
        if len(points) and len(route) >= 2
    ]
    values = np.concatenate(offsets) if offsets else np.zeros(0, dtype=np.float64)
    values = values[np.isfinite(values)]
    return values.size == 0 or bool(np.any(values >= min_offset_m - 1e-9))


def candidate_for_opponent(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    opponent: int,
    opponent_routes: Iterable[np.ndarray],
) -> OpponentCandidate | None:
    """First opponent route that gives a joining region with the subject."""
    for route in opponent_routes:
        region = regions.joining_region(
            ctx,
            subject,
            subject_route,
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


def route_heading_difference_deg(
    route: np.ndarray,
    other_route: np.ndarray,
    point: np.ndarray,
) -> float | None:
    """Angle (0..180) between two routes where they pass ``point``.

    Vehicles are "oncoming" or "same direction" by how they head where they
    meet, not by their average heading over the scene.
    """
    angles = []
    for candidate in (route, other_route):
        pts = geometry.route_points(candidate)
        if pts is None or pts.shape[0] < 2:
            return None
        s_val, _dist = geometry.polyline_project(pts, np.asarray(point, dtype=np.float64))
        if not np.isfinite(s_val):
            return None
        tangent = geometry.polyline_tangent(pts, float(s_val))
        angles.append(float(np.arctan2(tangent[1], tangent[0])))
    return abs(float(np.degrees(float(geometry.wrap_angle(angles[0] - angles[1])))))


def lightweight_route_options(
    ctx: ScenarioContext,
    agent: int,
    extension_m: float,
    *,
    back_m: float = 80.0,
    ahead_m: float = 120.0,
) -> list[RouteOption]:
    """Observed route continued along the nearest compatible lane.

    Shared lightweight continuation for detectors that only need one plausible
    continuation (B4 opponents, C1 subject/opponent routes), built from the
    existing ``lane_paths`` geometry index and ``route_extension`` rather than
    the full HMM ``regions.agent_routes`` branch search.
    """

    def compute() -> list[RouteOption]:
        facts = agent_facts.agent_facts(ctx)
        steps = np.flatnonzero(facts.valid_xy[int(agent)])
        if steps.size == 0:
            return []
        pts = geometry.route_points(
            np.asarray(facts.xy[int(agent), steps], dtype=np.float64)
        )
        if pts is None or pts.shape[0] == 0:
            return []
        if pts.shape[0] < 2:
            return [RouteOption(pts, ())]
        last_t = int(steps[-1])
        heading = float(ctx.interp.heading[int(agent), last_t])
        if not np.isfinite(heading):
            delta = pts[-1] - pts[-2]
            if float(np.hypot(delta[0], delta[1])) > 1e-9:
                heading = float(np.arctan2(delta[1], delta[0]))
        if not np.isfinite(heading):
            return [RouteOption(pts, ())]
        lane_id = lane_paths.nearest_lane_id(ctx, pts[-1], heading)
        if lane_id >= 0 and lane_id in ctx.scenario.map.lanes:
            path = lane_paths.lane_path(
                ctx,
                int(lane_id),
                follow=None,
                back_m=float(back_m),
                ahead_m=float(ahead_m),
            )
            if path.lane_ids and path.points.shape[0] >= 2:
                s_val, dist = geometry.polyline_project(path.points, pts[-1])
                if np.isfinite(s_val) and np.isfinite(dist) and float(dist) <= 4.0:
                    extended = route_extension.extend_along(
                        pts,
                        float(heading),
                        np.asarray(path.points, dtype=np.float64),
                        float(extension_m),
                    )
                    cleaned = geometry.route_points(extended)
                    if cleaned is not None and cleaned.shape[0] >= 2:
                        return [
                            RouteOption(
                                cleaned,
                                tuple(int(v) for v in path.lane_ids),
                            )
                        ]
        straight = route_extension.straight_on(
            pts, float(heading), float(extension_m)
        )
        cleaned = geometry.route_points(straight)
        return [
            RouteOption(
                cleaned if cleaned is not None and cleaned.shape[0] >= 2 else pts,
                (),
            )
        ]

    return list(
        ctx.memo(
            (
                "detector_support.route.v1",
                int(agent),
                float(extension_m),
                float(back_m),
                float(ahead_m),
            ),
            compute,
        )
    )


def minimal_encounter(
    encounter_type: EventType,
    subject: int,
    route: np.ndarray,
    evidence_config: EvidenceConfig,
    candidates: tuple[OpponentCandidate, ...] = (),
) -> Encounter:
    return Encounter(
        type=encounter_type,
        subject=int(subject),
        route=np.asarray(route, dtype=np.float64),
        candidates=candidates,
        intent_source=IntentSource.OBSERVED,
        evidence_config=evidence_config,
    )


__all__ = [
    "Analysis",
    "EXCLUDED_DOUBTS",
    "REASON_DOUBTS",
    "RouteOption",
    "agent_route_options",
    "agent_route_points",
    "candidate_for_opponent",
    "excluded_doubts",
    "intersection_is_straight",
    "lightweight_route_options",
    "minimal_encounter",
    "near_miss_values",
    "observed_points",
    "route_heading_difference_deg",
    "window_steps",
    "within_threshold",
]
