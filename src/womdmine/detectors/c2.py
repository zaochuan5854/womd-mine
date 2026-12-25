"""C2: yielding to pedestrians/cyclists outside a turn's crosswalk approach.

Definition (docs/event_spec.md 4.C2): the opponent is a pedestrian or cyclist
that crosses, or is trying to cross, the subject vehicle's path, and the pair
is not A3.  This includes straight-through crosswalks (with or without a
signal), crossings outside crosswalks, parking lots and driveways, and
cyclists crossing a straight path.

The detector decides only *who* meets *where*.  ``vru_paths`` answers whether
a VRU crosses a given place and builds the meeting places; ``regions`` gives
the bodies' overlap; ``encounter`` / ``evidence`` decide whether motion changed
and whether a stop or wait is already explained by a signal or a pedestrian
signal.  A3 pairs are excluded with the same ``vru_paths`` conditions A3 uses:
a clear turn plus a crossing between the stop line and the turn's exit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from womdmine import detector_support, regions, vru_paths
from womdmine.context import ScenarioContext
from womdmine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    evidence_near_misses,
)
from womdmine.events import ConflictLocation, Event, EventType, IntentSource, NearMiss
from womdmine.maneuvers.turns import find_turns
from womdmine.types import AgentType


@dataclass(frozen=True)
class C2Config(vru_paths.VruPathConfig):
    """C2 thresholds, with the shared crossing rules inherited from vru_paths.

    The only C2-specific bounds decide when the subject's route needs the
    lane-connection extension (spec 3.1: only when the trajectory is cut off
    or ends stopped/low-speed).  ``end_slow_speed_mps=2.0`` and
    ``end_slow_min_s=1.0`` are the spec 3.1 low-speed/stopped state.
    """

    end_slow_speed_mps: float = 2.0
    end_slow_min_s: float = 1.0


DEFAULT_CONFIG = C2Config()


@dataclass
class _MergedPlace:
    location: ConflictLocation
    polygon: Polygon
    route: np.ndarray
    candidates: dict[int, vru_paths.VruCandidate]


def _needs_extension(ctx: ScenarioContext, subject: int, cfg: C2Config) -> bool:
    """Spec 3.1: extend the route only if the trajectory is cut off or ends slow."""
    obs = vru_paths.observed(ctx, subject)
    if obs is None or obs.steps.size == 0:
        return False
    if int(obs.steps[-1]) < 90:
        return True
    need = max(1, int(round(cfg.end_slow_min_s * 10.0)) + 1)
    if obs.steps.size < need:
        return False
    tail_steps = obs.steps[-need:]
    if int(tail_steps[-1] - tail_steps[0]) < need - 1:
        return False
    return bool(float(np.max(obs.speed[-need:])) < cfg.end_slow_speed_mps)


def _trim_to_observed(points: np.ndarray, observed_length: float) -> np.ndarray:
    if points.shape[0] < 2 or observed_length <= 1e-9:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    if observed_length >= float(cumulative[-1]) - 1e-6:
        return points
    keep = cumulative <= observed_length + 1e-6
    trimmed = points[keep]
    if trimmed.shape[0] < 2:
        return points
    return trimmed


def _subject_routes(
    ctx: ScenarioContext, subject: int, cfg: C2Config
) -> list[np.ndarray]:
    extend = _needs_extension(ctx, subject, cfg)
    routes: list[np.ndarray] = []
    for route in regions.agent_routes(ctx, subject):
        pts = np.asarray(route.points, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] >= 2 and np.isfinite(pts).all():
            if not extend:
                pts = _trim_to_observed(pts, float(route.observed_length))
            if pts.shape[0] >= 2:
                routes.append(pts)
    if routes:
        return routes
    observed = detector_support.observed_points(ctx, subject)
    if observed is None:
        return []
    return [np.asarray(observed, dtype=np.float64).reshape(-1, 2)]


def _a3_opponents(ctx: ScenarioContext, subject: int, cfg: C2Config) -> frozenset[int]:
    """Opponents that A3 would take for this subject, using the same builders."""
    excluded: set[int] = set()
    for turn in find_turns(ctx, subject):
        if turn.doubts:
            continue
        route_s = np.asarray(turn.route, dtype=np.float64)
        places = vru_paths.route_places(
            ctx,
            subject,
            route_s,
            cfg,
            location_for_crosswalk=lambda _poly: ConflictLocation.CROSSWALK,
            accept_roadway_polygon=lambda poly, tur=turn, pts=route_s: (
                vru_paths.region_before_stop_line(pts, tur.stop_line_xy, poly)
            ),
        )
        for place in places:
            for candidate in place.candidates:
                excluded.add(int(candidate.agent))
    return frozenset(excluded)


def _places_for_subject(
    ctx: ScenarioContext, subject: int, cfg: C2Config
) -> list[_MergedPlace]:
    merged: list[_MergedPlace] = []
    for route in _subject_routes(ctx, subject, cfg):
        places = vru_paths.route_places(
            ctx,
            subject,
            route,
            cfg,
            location_for_crosswalk=lambda _poly: ConflictLocation.CROSSWALK,
            require_crosswalk_overlap=True,
        )
        for place in places:
            target: _MergedPlace | None = None
            for item in merged:
                if item.location is not place.location:
                    continue
                if vru_paths.same_place(item.polygon, place.polygon, cfg):
                    target = item
                    break
            if target is None:
                target = _MergedPlace(
                    location=place.location,
                    polygon=place.polygon,
                    route=route,
                    candidates={},
                )
                merged.append(target)
            for candidate in place.candidates:
                agent = int(candidate.agent)
                if agent not in target.candidates:
                    target.candidates[agent] = candidate
    if not merged:
        return []
    excluded = _a3_opponents(ctx, subject, cfg)
    if excluded:
        for item in merged:
            for agent in tuple(item.candidates):
                if agent in excluded:
                    del item.candidates[agent]
    return [item for item in merged if item.candidates]


def _encounters(ctx: ScenarioContext, cfg: C2Config) -> list[Encounter]:
    if not vru_paths.vru_indices(ctx):
        return []
    agents = ctx.scenario.agents
    result: list[Encounter] = []
    for subject in ctx.subject_indices():
        idx = int(subject)
        if idx < 0 or idx >= len(agents.ids):
            continue
        if int(agents.types[idx]) != int(AgentType.VEHICLE):
            continue
        for place in _places_for_subject(ctx, idx, cfg):
            candidates = tuple(
                OpponentCandidate(
                    agent=int(candidate.agent),
                    region=np.asarray(candidate.region, dtype=np.float64),
                    route=(
                        None
                        if candidate.route is None
                        else np.asarray(candidate.route, dtype=np.float64)
                    ),
                    location=candidate.location,
                )
                for _agent, candidate in sorted(place.candidates.items())
            )
            result.append(
                Encounter(
                    type=EventType.C2,
                    subject=idx,
                    route=place.route,
                    candidates=candidates,
                    intent_source=IntentSource.OBSERVED,
                )
            )
    return result


def _run(
    ctx: ScenarioContext, cfg: C2Config = DEFAULT_CONFIG
) -> tuple[list[Event], list[NearMiss]]:
    events, near_misses = ctx.memo(
        ("detectors.c2.analysis", cfg), lambda: _compute_run(ctx, cfg)
    )
    return list(events), list(near_misses)


def _compute_run(
    ctx: ScenarioContext, cfg: C2Config
) -> tuple[list[Event], list[NearMiss]]:
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    for encounter in _encounters(ctx, cfg):
        assessed = assess(ctx, encounter)
        if assessed.has_evidence:
            events.append(build_event(ctx, assessed))
        else:
            near_misses.extend(evidence_near_misses(ctx, assessed))
    return events, near_misses


def detect(ctx: ScenarioContext) -> list[Event]:
    events, _near = _run(ctx)
    return events


def near_misses(ctx: ScenarioContext) -> list[NearMiss]:
    _events, near = _run(ctx)
    return near
