"""C3: entering or leaving a driveway, parking lot or curb parking position.

The detector answers only who meets whom and where.  The access fact (when,
where, which direction, which kind, route) comes from
``maneuvers.road_access``; meeting regions come from ``regions``; evidence,
outcome, pass order, censoring and event assembly come from ``encounter`` /
``evidence``.  Either side may be the vehicle that enters or leaves the road:
a road user reacting to an entering/exiting vehicle is a C3 subject too.

A pair entering the same lane uses ``regions.joining_region(known_join=True)``
and ``evidence.SAME_DIRECTION_CONFIG`` (short PET 2 s, no D1 PET); a crossing
pair uses ``regions.crossing_region`` and the default evidence config.  The
access kind is recorded in ``opponent.location`` (driveway / parking_lot /
curb).  Signal control is reported as ``uncontrolled`` with inferred source;
where a recorded red signal already explains a subject stop, the shared
evidence layer rejects that stop as signal-caused, so no type-specific check
is duplicated here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from womdmine import geometry, regions, route_extension
from womdmine.context import ScenarioContext
from womdmine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    condition_near_miss,
    evidence_near_misses,
)
from womdmine.events import (
    ConflictLocation,
    Event,
    EventType,
    IntentSource,
    NearMiss,
)
from womdmine.evidence import DEFAULT_CONFIG as CROSSING_EVIDENCE
from womdmine.evidence import SAME_DIRECTION_CONFIG, EvidenceConfig
from womdmine.maneuvers import road_access
from womdmine.maneuvers.road_access import (
    RoadAccess,
    RoadAccessConfig,
    RoadAccessKind,
    find_all_road_accesses,
)
from womdmine.signals import SignalClassification, SignalControl, SignalSource
from womdmine.types import AgentType

N_STEPS = 91


@dataclass(frozen=True)
class C3Config:
    """Thresholds for C3 pairing with units and rationale.

    * ``same_lane_offset_m=2.5`` and ``same_lane_angle_deg=75``: an opponent
      route counts as using the accessed lane when a point lies inside the
      travel-lane band used by ``road_access`` and its direction is within
      the lane matcher's heading gate.  Same lane selects joining_region and
      the same-direction evidence config.
    * ``min_opponent_speed_mps=0.3``: a non-accessor that never moves faster
      than this in the observation cannot cross the conflict region, so it is
      screened out before regions/evidence (same idea as the junction-pass
      moving-speed screen, at the lower speed scale of a stopped road user).
    * ``bbox_margin_m=20``: coarse spatial prefilter on observed boxes before
      computing opponent routes; ``route_bbox_margin_m=4`` is the body
      half-diagonal used to require actual route-box overlap before the
      region builders.  Together they only avoid work on pairs that cannot
      overlap a body-width sweep.
    * ``route_extension_m=30``: continuation of a road user's observed route
      along its lane (or straight for pedestrians) when no access route is
      supplied, matching the shared route extension scale.
    * ``evidence_crossing`` / ``evidence_same_direction`` are the shared
      evidence configurations for crossing and same-direction pairs.
    """

    same_lane_offset_m: float = 2.5
    same_lane_angle_deg: float = 75.0
    min_opponent_speed_mps: float = 0.3  # a never-moving non-accessor cannot meet
    bbox_margin_m: float = 20.0
    route_bbox_margin_m: float = 4.0  # body half-diagonal before sweep overlap
    route_extension_m: float = 30.0
    access_config: RoadAccessConfig = field(default_factory=lambda: road_access.DEFAULT_CONFIG)
    evidence_crossing: EvidenceConfig = CROSSING_EVIDENCE
    evidence_same_direction: EvidenceConfig = SAME_DIRECTION_CONFIG


CONFIG = C3Config()


@dataclass
class _Analysis:
    events: list[Event]
    near_misses: list[NearMiss]


def _uncontrolled() -> SignalClassification:
    return SignalClassification(
        control=SignalControl.UNCONTROLLED,
        source=SignalSource.INFERRED,
        state=None,
    )


def _kind_location(kind: RoadAccessKind) -> ConflictLocation:
    if kind is RoadAccessKind.DRIVEWAY:
        return ConflictLocation.DRIVEWAY
    if kind is RoadAccessKind.CURB:
        return ConflictLocation.CURB
    return ConflictLocation.PARKING_LOT


def _observed_route(ctx: ScenarioContext, agent: int) -> np.ndarray:
    interp = ctx.interp
    xy = np.asarray(interp.xy[agent], dtype=np.float64)
    valid = np.asarray(interp.valid[agent], dtype=bool) & np.isfinite(xy).all(axis=1)
    steps = np.flatnonzero(valid)
    if steps.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    pts = xy[steps]
    keep = np.ones(pts.shape[0], dtype=bool)
    if pts.shape[0] > 1:
        keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6
    return np.asarray(pts[keep], dtype=np.float64)


def _heading_at(ctx: ScenarioContext, agent: int, step: int, route: np.ndarray) -> float | None:
    h = float(ctx.interp.heading[agent, int(step)])
    if np.isfinite(h):
        return h
    if route.shape[0] >= 2:
        d = route[-1] - route[-2]
        if float(np.linalg.norm(d)) > 1e-9:
            return float(np.arctan2(d[1], d[0]))
    return None


def _nearest_lane_id(ctx: ScenarioContext, point: np.ndarray) -> int | None:
    if not np.isfinite(point).all():
        return None
    index = road_access._road_index(ctx, CONFIG.access_config)
    if index.tree is None or index.sample_lanes.size == 0:
        return None
    try:
        dist, idx = index.tree.query(point.reshape(1, 2), k=1, distance_upper_bound=8.0)
    except Exception:
        return None
    if not np.isfinite(float(dist.reshape(-1)[0])):
        return None
    si = int(idx.reshape(-1)[0])
    if si < 0 or si >= index.sample_lanes.size:
        return None
    return int(index.sample_lanes[si])


def _road_user_route(ctx: ScenarioContext, agent: int) -> np.ndarray:
    """Observed route plus a cheap lane/straight continuation (cached)."""

    def build() -> np.ndarray:
        route = _observed_route(ctx, agent)
        if route.shape[0] < 1:
            return route
        agent_type = int(ctx.scenario.agents.types[agent])
        valid = np.asarray(ctx.interp.valid[agent], dtype=bool)
        steps = np.flatnonzero(valid & np.isfinite(ctx.interp.xy[agent]).all(axis=1))
        if steps.size == 0:
            return route
        last_t = int(steps[-1])
        heading = _heading_at(ctx, agent, last_t, route)
        length = float(CONFIG.route_extension_m)
        if heading is None:
            return route
        if agent_type == int(AgentType.PEDESTRIAN):
            return route_extension.straight_on(route, heading, length)
        lane_id = _nearest_lane_id(ctx, route[-1])
        if lane_id is not None and lane_id in ctx.scenario.map.lanes:
            lane_pts = np.asarray(
                ctx.scenario.map.lanes[lane_id].centerline, dtype=np.float64
            ).reshape(-1, 2)
            prep = geometry.prepare_polyline(lane_pts)
            use_lane = prep is not None
            if use_lane and agent_type == int(AgentType.CYCLIST):
                s, _d, _c, tangent = geometry.prepared_locate_full_many(
                    prep, route[-1].reshape(1, 2)
                )
                if np.isfinite(s[0]):
                    lh = float(np.arctan2(tangent[0, 1], tangent[0, 0]))
                    diff = abs(
                        float(
                            ((heading - lh + np.pi) % (2.0 * np.pi)) - np.pi
                        )
                    )
                    # Cyclist crossing a lane at >45 degrees goes straight.
                    use_lane = diff <= np.deg2rad(45.0) + 1e-9
            if use_lane:
                return route_extension.extend_along(
                    route, float(heading), lane_pts, length
                )
        return route_extension.straight_on(route, float(heading), length)

    return ctx.memo(("detectors.c3.route", int(agent), float(CONFIG.route_extension_m)), build)


def _route_uses_lane(
    route: np.ndarray, lane_id: int, lane_pts: np.ndarray
) -> bool:
    if route.shape[0] < 2 or lane_id < 0:
        return False
    prep = geometry.prepare_polyline(lane_pts)
    if prep is None:
        return False
    s, d, closest, tangent = geometry.prepared_locate_full_many(prep, route)
    dist = np.linalg.norm(route - closest, axis=1)
    seg = np.diff(route, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    unit = np.zeros_like(seg)
    good = lens > 1e-9
    unit[good] = seg[good] / lens[good, None]
    if unit.shape[0] == 0:
        return False
    route_dir = unit.copy()
    route_dir[1:] = np.where(good[1:, None], unit[1:], unit[:-1])
    cos = np.abs(np.sum(route_dir * tangent[:-1], axis=1))
    # Also check the last point against the last segment.
    last_cos = float(
        abs(np.sum(route_dir[-1] * tangent[-1]))
        if np.isfinite(tangent[-1]).all()
        else 0.0
    )
    cos_all = np.concatenate([cos, [last_cos]])
    gate = float(np.cos(np.deg2rad(CONFIG.same_lane_angle_deg))) - 1e-9
    return bool(
        np.any(
            np.isfinite(dist)
            & (dist <= float(CONFIG.same_lane_offset_m) + 1e-9)
            & np.isfinite(cos_all)
            & (cos_all >= gate)
        )
    )


def _route_bbox(points: np.ndarray, margin: float = 0.0) -> tuple[float, float, float, float] | None:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return None
    finite = np.isfinite(pts).all(axis=1)
    if not np.any(finite):
        return None
    p = pts[finite]
    return (
        float(p[:, 0].min()) - margin,
        float(p[:, 0].max()) + margin,
        float(p[:, 1].min()) - margin,
        float(p[:, 1].max()) + margin,
    )


def _boxes_overlap(a: tuple[float, float, float, float] | None, b: tuple[float, float, float, float] | None) -> bool:
    if a is None or b is None:
        return False
    return not (a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2])


def _candidate_route_options(
    ctx: ScenarioContext,
    opponent: int,
    opponent_accesses: list[RoadAccess],
) -> list[np.ndarray]:
    if opponent_accesses:
        routes = [np.asarray(a.route, dtype=np.float64) for a in opponent_accesses]
        return [r for r in routes if r.shape[0] >= 2]
    route = _road_user_route(ctx, opponent)
    if route.shape[0] < 2:
        return []
    return [route]


def _region_for_pair(
    ctx: ScenarioContext,
    subject: int,
    subject_route: np.ndarray,
    opponent: int,
    opponent_route: np.ndarray,
    access: RoadAccess,
) -> tuple[np.ndarray | None, bool]:
    lane_id = int(access.lane_id)
    if lane_id in ctx.scenario.map.lanes:
        lane_pts = np.asarray(
            ctx.scenario.map.lanes[lane_id].centerline, dtype=np.float64
        ).reshape(-1, 2)
        same_lane = _route_uses_lane(opponent_route, lane_id, lane_pts)
    else:
        same_lane = False
    if same_lane:
        region = regions.joining_region(
            ctx,
            int(subject),
            subject_route,
            int(opponent),
            opponent_route,
            known_join=True,
        )
        if region is None:
            region = regions.crossing_region(
                ctx, int(subject), subject_route, int(opponent), opponent_route
            )
            same_lane = False
    else:
        region = regions.crossing_region(
            ctx, int(subject), subject_route, int(opponent), opponent_route
        )
    return region, same_lane


def _add_encounter(
    ctx: ScenarioContext,
    *,
    subject: int,
    subject_route: np.ndarray,
    intent_source: IntentSource,
    candidates: list[tuple[OpponentCandidate, bool]],
    evidence_crossing: EvidenceConfig,
    evidence_same_direction: EvidenceConfig,
    events: list[Event],
    near_misses: list[NearMiss],
) -> None:
    by_config: dict[bool, list[OpponentCandidate]] = {True: [], False: []}
    seen_true: set[int] = set()
    seen_false: set[int] = set()
    for cand, same_lane in candidates:
        if same_lane:
            if cand.agent in seen_true:
                continue
            seen_true.add(cand.agent)
            by_config[True].append(cand)
        else:
            if cand.agent in seen_false:
                continue
            seen_false.add(cand.agent)
            by_config[False].append(cand)
    for same_lane in (True, False):
        cands = by_config[same_lane]
        if not cands:
            continue
        encounter = Encounter(
            type=EventType.C3,
            subject=int(subject),
            route=np.asarray(subject_route, dtype=np.float64),
            candidates=tuple(cands),
            intent_source=intent_source,
            evidence_config=(
                evidence_same_direction if same_lane else evidence_crossing
            ),
        )
        assessed = assess(ctx, encounter)
        if assessed.has_evidence:
            events.append(build_event(ctx, assessed, _uncontrolled()))
        near_misses.extend(evidence_near_misses(ctx, assessed))


def _analyze(ctx: ScenarioContext, config: C3Config) -> _Analysis:
    scenario = ctx.scenario
    agents = scenario.agents
    n_agents = len(agents.ids)
    events: list[Event] = []
    near_misses: list[NearMiss] = []
    accesses = find_all_road_accesses(ctx, config.access_config)
    if not accesses:
        return _Analysis(events=[], near_misses=[])

    interp = ctx.interp
    subjects = [
        int(s)
        for s in ctx.subject_indices()
        if int(s) >= 0
        and int(s) < n_agents
        and int(agents.types[int(s)]) == int(AgentType.VEHICLE)
    ]
    allowed_opponent = {
        int(AgentType.VEHICLE),
        int(AgentType.CYCLIST),
        int(AgentType.PEDESTRIAN),
    }
    vel = np.asarray(interp.vel, dtype=np.float64)
    speed_max = np.zeros(n_agents, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        sp_all = np.hypot(vel[:, :, 0], vel[:, :, 1])
        for a_i in range(n_agents):
            vals = sp_all[a_i][np.isfinite(sp_all[a_i])]
            if vals.size:
                speed_max[a_i] = float(vals.max())
    # Observed bounding boxes for a cheap spatial prefilter.
    bboxes: dict[int, tuple[float, float, float, float]] = {}
    for a in range(n_agents):
        if int(agents.types[a]) not in allowed_opponent:
            continue
        box = _route_bbox(np.asarray(interp.xy[a], dtype=np.float64))
        if box is not None:
            bboxes[a] = box

    # Every doubted access fact is kept as a condition near miss on the
    # accessor itself rather than silently dropped.
    for accessor, accs in sorted(accesses.items()):
        for access in accs:
            for doubt in access.doubts:
                near_misses.append(
                    condition_near_miss(
                        ctx,
                        Encounter(
                            type=EventType.C3,
                            subject=int(accessor),
                            route=np.asarray(access.route, dtype=np.float64),
                            candidates=(),
                            intent_source=access.intent_source,
                            evidence_config=config.evidence_crossing,
                        ),
                        None,
                        doubt,
                        {
                            "lane_id": int(access.lane_id),
                            "t_start": int(access.t_start),
                            "t_cross": access.t_cross,
                            "t_end": int(access.t_end),
                        },
                    )
                )

    for subject in subjects:
        subject_accesses = accesses.get(subject, [])
        other_vehicles_with_access = [
            (int(a), accs)
            for a, accs in accesses.items()
            if int(a) != subject
        ]
        if subject_accesses:
            for s_access in subject_accesses:
                s_route = np.asarray(s_access.route, dtype=np.float64)
                if s_route.shape[0] < 2:
                    continue
                s_box = _route_bbox(s_route, float(config.bbox_margin_m))
                s_route_near = _route_bbox(s_route, float(config.route_bbox_margin_m))
                candidates: list[tuple[OpponentCandidate, bool]] = []
                for opponent in range(n_agents):
                    if opponent == subject:
                        continue
                    if int(agents.types[opponent]) not in allowed_opponent:
                        continue
                    o_box = bboxes.get(opponent)
                    if not _boxes_overlap(s_box, o_box):
                        continue
                    opp_accesses = accesses.get(opponent, [])
                    if (
                        not opp_accesses
                        and speed_max[opponent]
                        <= float(config.min_opponent_speed_mps) + 1e-9
                    ):
                        continue
                    routes = _candidate_route_options(ctx, opponent, opp_accesses)
                    for route in routes:
                        if route.shape[0] < 2:
                            continue
                        if not _boxes_overlap(
                            s_route_near, _route_bbox(route, float(config.route_bbox_margin_m))
                        ):
                            continue
                        region, same_lane = _region_for_pair(
                            ctx, subject, s_route, opponent, route, s_access
                        )
                        if region is None:
                            continue
                        candidates.append(
                            (
                                OpponentCandidate(
                                    agent=int(opponent),
                                    region=np.asarray(region, dtype=np.float64),
                                    route=np.asarray(route, dtype=np.float64),
                                    location=_kind_location(s_access.kind),
                                ),
                                same_lane,
                            )
                        )
                        break
                _add_encounter(
                    ctx,
                    subject=subject,
                    subject_route=s_route,
                    intent_source=s_access.intent_source,
                    candidates=candidates,
                    evidence_crossing=config.evidence_crossing,
                    evidence_same_direction=config.evidence_same_direction,
                    events=events,
                    near_misses=near_misses,
                )
        if other_vehicles_with_access:
            # Subject drives on the road and another vehicle enters/leaves.
            if subject_accesses:
                # Subject has its own access; its access encounter already
                # represents the pair.  Still include pairs with other
                # accessors not met by that route?  They are covered by the
                # generic branch above using the accessor's route options.
                pass
            else:
                s_route = _road_user_route(ctx, subject)
                if s_route.shape[0] >= 2:
                    s_box = _route_bbox(s_route, float(config.bbox_margin_m))
                    candidates = []
                    for accessor, accs in other_vehicles_with_access:
                        o_box = bboxes.get(accessor)
                        if not _boxes_overlap(s_box, o_box):
                            # The accessor's access route may extend further
                            # than its observed box; check each access box.
                            o_box = None
                            for acc in accs:
                                if _boxes_overlap(s_box, _route_bbox(acc.route, float(config.bbox_margin_m))):
                                    o_box = _route_bbox(acc.route)
                                    break
                            if o_box is None:
                                continue
                        for access in accs:
                            route = np.asarray(access.route, dtype=np.float64)
                            if route.shape[0] < 2:
                                continue
                            if not _boxes_overlap(
                                _route_bbox(s_route, float(config.route_bbox_margin_m)),
                                _route_bbox(route, float(config.route_bbox_margin_m)),
                            ):
                                continue
                            region, same_lane = _region_for_pair(
                                ctx, subject, s_route, accessor, route, access
                            )
                            if region is None:
                                continue
                            candidates.append(
                                (
                                    OpponentCandidate(
                                        agent=int(accessor),
                                        region=np.asarray(region, dtype=np.float64),
                                        route=route,
                                        location=_kind_location(access.kind),
                                    ),
                                    same_lane,
                                )
                            )
                            break
                    if candidates:
                        _add_encounter(
                            ctx,
                            subject=subject,
                            subject_route=s_route,
                            intent_source=IntentSource.OBSERVED,
                            candidates=candidates,
                            evidence_crossing=config.evidence_crossing,
                            evidence_same_direction=config.evidence_same_direction,
                            events=events,
                            near_misses=near_misses,
                        )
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


def _cached(ctx: ScenarioContext, config: C3Config) -> _Analysis:
    return ctx.memo(("detectors.c3.analysis", config), lambda: _analyze(ctx, config))


def detect(ctx: ScenarioContext, config: C3Config = CONFIG) -> list[Event]:
    return list(_cached(ctx, config).events)


def near_misses(ctx: ScenarioContext, config: C3Config = CONFIG) -> list[NearMiss]:
    return list(_cached(ctx, config).near_misses)


__all__ = ["C3Config", "CONFIG", "detect", "near_misses"]
