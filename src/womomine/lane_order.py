"""Who is directly ahead of and behind a position in a lane (B1, B2, B3).

The lane is treated as one longitudinal coordinate line continued through its
topological predecessors and successors (following ``entry_lanes`` /
``exit_lanes`` up to the configured range).  Distances are measured from the
front edge of the rear vehicle to the rear edge of the front vehicle along that
coordinate, so ``gap_m`` is negative while the two bodies overlap.  Vehicles
in parallel lanes are never part of the chain.

Lane-straddling vehicles
------------------------
A vehicle changing lanes or straddling a boundary belongs to exactly one lane
per step: the lane from its lane assignment (``ctx.lane_track``).  It is
counted only if that assigned lane is in the queried lane chain; it is never
duplicated into both lanes and it does not block a vehicle in an adjacent,
unconnected lane.  Only when the assignment is missing (``-1``) does a
geometric fallback place it, and then only within the lateral corridor of a
chain lane and with a parallel heading.  A vehicle whose assigned lane is an
adjacent lane is still excluded even if its body edge touches the queried lane.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine.context import ScenarioContext
from womomine.geometry import agent_size, wrap_angle
from womomine.types import AgentType

N_STEPS = 91
DT = 0.1


@dataclass(frozen=True)
class AdjacentVehicle:
    agent: int
    gap_m: float  # bumper to bumper along the lane; negative while overlapping
    headway_s: float | None  # gap over the rear vehicle's speed; None if it stands


@dataclass(frozen=True)
class LaneNeighbours:
    ahead: AdjacentVehicle | None
    behind: AdjacentVehicle | None


@dataclass(frozen=True)
class LaneOrderConfig:
    """Thresholds with units for lane-chain ordering."""

    chain_max_back_m: float = 120.0
    chain_max_ahead_m: float = 120.0
    chain_max_hops: int = 6
    chain_max_lanes: int = 48
    lane_corridor_fraction: float = 0.65  # lateral tolerance for fallback match
    heading_align_rad: float = np.deg2rad(50.0)
    fallback_lane_width_m: float = 3.5
    standing_speed_mps: float = 0.5  # below this a vehicle is standing


DEFAULT_CONFIG = LaneOrderConfig()


class _LaneGeom:
    __slots__ = ("points", "seg_vec", "seg_len", "seg_unit", "l2", "cum", "total_len")

    def __init__(self, centerline: np.ndarray) -> None:
        pts = np.asarray(centerline, dtype=np.float64).reshape(-1, 2)
        self.points = pts
        if len(pts) >= 2:
            seg = np.diff(pts, axis=0)
            seg_len = np.linalg.norm(seg, axis=1)
            good = seg_len > 1e-9
            unit = np.zeros_like(seg)
            unit[good] = seg[good] / seg_len[good, None]
            self.seg_vec = seg
            self.seg_len = seg_len
            self.seg_unit = unit
            self.l2 = seg_len * seg_len
            self.cum = np.concatenate(([0.0], np.cumsum(seg_len)))
            self.total_len = float(self.cum[-1])
        else:
            self.seg_vec = np.zeros((0, 2), dtype=np.float64)
            self.seg_len = np.zeros(0, dtype=np.float64)
            self.seg_unit = np.zeros((0, 2), dtype=np.float64)
            self.l2 = np.zeros(0, dtype=np.float64)
            self.cum = np.zeros(len(pts), dtype=np.float64)
            self.total_len = 0.0

    def project(self, xy: np.ndarray) -> tuple[float, float, float]:
        """Return (s, d, distance); left is positive and s extends beyond ends."""
        if len(self.points) == 0:
            return float("nan"), float("nan"), float("inf")
        point = np.asarray(xy, dtype=np.float64).reshape(2)
        if len(self.points) == 1:
            rel = point - self.points[0]
            return 0.0, 0.0, float(np.hypot(rel[0], rel[1]))
        delta = point[None, :] - self.points[:-1]
        t = np.sum(delta * self.seg_vec, axis=1) / np.maximum(self.l2, 1e-18)
        tc = np.clip(t, 0.0, 1.0)
        closest = self.points[:-1] + tc[:, None] * self.seg_vec
        diff = point[None, :] - closest
        dist2 = np.sum(diff * diff, axis=1)
        j = int(np.argmin(dist2))
        if j == 0 and t[0] < 0.0 and self.seg_len[0] > 1e-9:
            unit = self.seg_unit[0]
            rel = point - self.points[0]
            d = float(unit[0] * rel[1] - unit[1] * rel[0])
            return float(t[0] * self.seg_len[0]), d, abs(d)
        last = len(self.seg_len) - 1
        if j == last and t[last] > 1.0 and self.seg_len[last] > 1e-9:
            unit = self.seg_unit[last]
            rel = point - self.points[-1]
            s = self.total_len + float(np.dot(rel, unit))
            d = float(unit[0] * rel[1] - unit[1] * rel[0])
            return s, d, abs(d)
        unit = self.seg_unit[j]
        rel = diff[j]
        if self.seg_len[j] <= 1e-9:
            good = np.flatnonzero(self.seg_len > 1e-9)
            if good.size:
                unit = self.seg_unit[good[0]]
                rel = point - self.points[j]
        d = float(unit[0] * rel[1] - unit[1] * rel[0])
        s = float(self.cum[j] + tc[j] * self.seg_len[j])
        return s, d, float(np.sqrt(dist2[j]))

    def point_at(self, s: float) -> tuple[np.ndarray, float]:
        if len(self.points) == 0:
            return np.full(2, np.nan), float("nan")
        if len(self.points) == 1:
            return self.points[0].copy(), 0.0
        if self.total_len <= 1e-9:
            unit = self.seg_unit[0] if len(self.seg_unit) else np.array([1.0, 0.0])
            return self.points[0] + float(s) * unit, float(np.arctan2(unit[1], unit[0]))
        if s < 0.0 and self.seg_len[0] > 1e-9:
            unit = self.seg_unit[0]
            return self.points[0] + float(s) * unit, float(np.arctan2(unit[1], unit[0]))
        if s > self.total_len and self.seg_len[-1] > 1e-9:
            unit = self.seg_unit[-1]
            return (
                self.points[-1] + float(s - self.total_len) * unit,
                float(np.arctan2(unit[1], unit[0])),
            )
        seg = int(np.searchsorted(self.cum, float(s), side="right") - 1)
        seg = min(max(seg, 0), len(self.seg_vec) - 1)
        local = float(s) - float(self.cum[seg])
        unit = self.seg_unit[seg]
        if self.seg_len[seg] <= 1e-9:
            good = np.flatnonzero(self.seg_len > 1e-9)
            if good.size:
                unit = self.seg_unit[good[0]]
        xy = self.points[seg] + local * unit
        return xy, float(np.arctan2(unit[1], unit[0]))


class _GeomCache:
    def __init__(self, ctx: ScenarioContext) -> None:
        self.lanes = ctx.scenario.map.lanes
        self._cache: dict[int, _LaneGeom | None] = {}

    def get(self, lane_id: int) -> _LaneGeom | None:
        lid = int(lane_id)
        if lid in self._cache:
            return self._cache[lid]
        lane = self.lanes.get(lid)
        geom = _LaneGeom(lane.centerline) if lane is not None else None
        self._cache[lid] = geom
        return geom

    def length(self, lane_id: int) -> float:
        geom = self.get(lane_id)
        return 0.0 if geom is None else geom.total_len


def _build_chain(
    ctx: ScenarioContext, lane_id: int, cache: _GeomCache, config: LaneOrderConfig
) -> dict[int, float]:
    """Return lane_id -> chain longitudinal offset (target lane starts at 0)."""
    lanes = ctx.scenario.map.lanes
    target = int(lane_id)
    if target not in lanes:
        return {}
    offsets: dict[int, float] = {target: 0.0}
    # Predecessors (negative coordinates).
    queue: list[tuple[int, float, int]] = [(target, 0.0, 0)]
    head = 0
    while head < len(queue) and len(offsets) < config.chain_max_lanes:
        lid, off, hops = queue[head]
        head += 1
        if hops >= config.chain_max_hops:
            continue
        if off < -config.chain_max_back_m - 1e-9:
            continue
        lane = lanes.get(int(lid))
        if lane is None:
            continue
        for pred in lane.entry_lanes:
            pid = int(pred)
            if pid in offsets or pid not in lanes:
                continue
            if len(offsets) >= config.chain_max_lanes:
                break
            plen = cache.length(pid)
            noff = off - plen
            offsets[pid] = noff
            queue.append((pid, noff, hops + 1))
    # Successors (positive coordinates).
    queue = [(target, 0.0, 0)]
    head = 0
    while head < len(queue) and len(offsets) < config.chain_max_lanes:
        lid, off, hops = queue[head]
        head += 1
        if hops >= config.chain_max_hops:
            continue
        if off > config.chain_max_ahead_m + 1e-9:
            continue
        lane = lanes.get(int(lid))
        if lane is None:
            continue
        llen = cache.length(int(lid))
        for succ in lane.exit_lanes:
            sid = int(succ)
            if sid in offsets or sid not in lanes:
                continue
            if len(offsets) >= config.chain_max_lanes:
                break
            soff = off + llen
            offsets[sid] = soff
            queue.append((sid, soff, hops + 1))
    return offsets


def _motion_heading(interp: object, agent: int, t: int) -> float | None:
    vel = np.asarray(interp.vel[agent, t], dtype=np.float64)
    if np.isfinite(vel).all():
        speed = float(np.hypot(vel[0], vel[1]))
        if speed > 0.5:
            return float(np.arctan2(vel[1], vel[0]))
    heading = float(interp.heading[agent, t])
    return heading if np.isfinite(heading) else None


def _body_half_extent(
    length: float, width: float, vehicle_heading: float | None, lane_heading: float
) -> float:
    if vehicle_heading is None or not np.isfinite(vehicle_heading) or not np.isfinite(lane_heading):
        return 0.5 * length
    delta = abs(float(wrap_angle(vehicle_heading - lane_heading)))
    return 0.5 * (length * abs(np.cos(delta)) + width * abs(np.sin(delta)))


def _vehicle_position_on_chain(
    ctx: ScenarioContext,
    other: int,
    t: int,
    chain: dict[int, float],
    cache: _GeomCache,
    config: LaneOrderConfig,
) -> tuple[int, float, float] | None:
    """Return (lane_id, chain_coord, half_extent) for another vehicle at t."""
    interp = ctx.interp
    if not bool(interp.valid[other, t]):
        return None
    xy = np.asarray(interp.xy[other, t], dtype=np.float64)
    if not np.isfinite(xy).all():
        return None
    track = ctx.lane_track(other)
    lane_arr = getattr(track, "lane_id", None)
    lid = -1
    if lane_arr is not None and t < len(lane_arr):
        lid = int(lane_arr[t])
    used_lane: int | None = None
    used_s = 0.0
    if lid >= 0:
        if lid not in chain:
            return None
        geom = cache.get(lid)
        if geom is None:
            return None
        s, _d, _dist = geom.project(xy)
        if not np.isfinite(s):
            return None
        used_lane, used_s = lid, float(s)
    else:
        # Assignment missing: geometric fallback only within a narrow corridor
        # of a chain lane and with a parallel heading.
        heading = _motion_heading(interp, other, t)
        if heading is None:
            return None
        corridor = config.lane_corridor_fraction * config.fallback_lane_width_m
        cos_gate = float(np.cos(config.heading_align_rad))
        best: tuple[float, int, float] | None = None
        for clid in chain:
            geom = cache.get(clid)
            if geom is None:
                continue
            s, d, dist = geom.project(xy)
            if not np.isfinite(s) or not np.isfinite(dist):
                continue
            if s < -0.3 or s > geom.total_len + 0.3:
                continue
            if dist > corridor:
                continue
            s_clamped = float(np.clip(s, 0.0, geom.total_len))
            _p, lane_h = geom.point_at(s_clamped)
            if not np.isfinite(lane_h):
                continue
            dh = abs(float(wrap_angle(heading - lane_h)))
            if np.cos(dh) < cos_gate:
                continue
            if best is None or dist < best[0]:
                best = (dist, clid, s)
        if best is None:
            return None
        _dist, used_lane, used_s = best
    assert used_lane is not None
    geom = cache.get(used_lane)
    if geom is None:
        return None
    _p, lane_h = geom.point_at(used_s)
    length, width = agent_size(ctx.scenario.agents, other)
    heading = _motion_heading(interp, other, t)
    half_extent = _body_half_extent(length, width, heading, lane_h)
    return used_lane, float(chain[used_lane] + used_s), half_extent


def neighbours_in_lane(
    ctx: ScenarioContext,
    agent: int,
    lane_id: int,
    t: int,
    config: LaneOrderConfig = DEFAULT_CONFIG,
    *,
    route: np.ndarray | None = None,
) -> LaneNeighbours:
    """Nearest vehicle on each side of ``agent``'s projection onto ``lane_id``.

    The lane is continued through its predecessors and successors. ``agent``
    itself need not be in the lane, so this also answers "who would be next to
    me if I moved over now". Vehicles in other lanes are never returned.

    ``route`` is where ``agent`` goes. Where the lane forks ahead, only vehicles
    on the branch it takes are ahead of it; otherwise a car on the other branch
    would hide the real one. (Accepted but not applied yet.) Behind, vehicles
    from every joining lane count, because any of them can be the next one.

    Gap measurement and lane-straddling rules are documented in the module
    docstring: vehicles assigned to a lane outside the chain are excluded, and
    a straddling vehicle is counted only in its assigned lane. ``headway_s`` is
    the gap divided by the rear vehicle's speed (the queried agent for
    ``ahead``, the behind vehicle for ``behind``); it is ``None`` if that rear
    vehicle stands (< ``standing_speed_mps``, default 0.5 m/s).
    """
    scenario = ctx.scenario
    idx = int(agent)
    step = int(t)
    n = len(scenario.agents.ids)
    if not (0 <= idx < n) or not (0 <= step < N_STEPS):
        return LaneNeighbours(None, None)
    interp = ctx.interp
    if not bool(interp.valid[idx, step]):
        return LaneNeighbours(None, None)
    agent_xy = np.asarray(interp.xy[idx, step], dtype=np.float64)
    if not np.isfinite(agent_xy).all():
        return LaneNeighbours(None, None)

    cache = _GeomCache(ctx)
    target_geom = cache.get(int(lane_id))
    if target_geom is None:
        return LaneNeighbours(None, None)
    chain = _build_chain(ctx, int(lane_id), cache, config)
    if not chain:
        return LaneNeighbours(None, None)

    # Project the queried agent onto the target lane (it may be beside it).
    agent_s, _agent_d, _agent_dist = target_geom.project(agent_xy)
    if not np.isfinite(agent_s):
        return LaneNeighbours(None, None)
    _ap, agent_lane_heading = target_geom.point_at(agent_s)
    agent_length, agent_width = agent_size(scenario.agents, idx)
    agent_heading = _motion_heading(interp, idx, step)
    agent_half = _body_half_extent(agent_length, agent_width, agent_heading, agent_lane_heading)
    agent_coord = float(agent_s)
    agent_front = agent_coord + agent_half
    agent_rear = agent_coord - agent_half
    agent_speed = _speed_at(interp, idx, step)

    ahead: tuple[float, int, float, float] | None = None  # (gap, other, coord, half)
    behind: tuple[float, int, float, float] | None = None
    for other in range(n):
        if other == idx:
            continue
        if int(scenario.agents.types[other]) != int(AgentType.VEHICLE):
            continue
        pos = _vehicle_position_on_chain(ctx, other, step, chain, cache, config)
        if pos is None:
            continue
        _lane_used, coord, half = pos
        if coord >= agent_coord:
            gap = (coord - half) - agent_front
            if (
                ahead is None
                or gap < ahead[0] - 1e-12
                or (abs(gap - ahead[0]) <= 1e-12 and other < ahead[1])
            ):
                ahead = (float(gap), other, float(coord), float(half))
        else:
            gap = agent_rear - (coord + half)
            if (
                behind is None
                or gap < behind[0] - 1e-12
                or (abs(gap - behind[0]) <= 1e-12 and other < behind[1])
            ):
                behind = (float(gap), other, float(coord), float(half))

    ahead_vehicle: AdjacentVehicle | None = None
    if ahead is not None:
        gap, other, _c, _h = ahead
        headway = _headway(gap, agent_speed, config.standing_speed_mps)
        ahead_vehicle = AdjacentVehicle(agent=int(other), gap_m=gap, headway_s=headway)

    behind_vehicle: AdjacentVehicle | None = None
    if behind is not None:
        gap, other, _c, _h = behind
        speed = _speed_at(interp, other, step)
        headway = _headway(gap, speed, config.standing_speed_mps)
        behind_vehicle = AdjacentVehicle(agent=int(other), gap_m=gap, headway_s=headway)

    return LaneNeighbours(ahead=ahead_vehicle, behind=behind_vehicle)


def _speed_at(interp: object, agent: int, t: int) -> float | None:
    vel = np.asarray(interp.vel[agent, t], dtype=np.float64)
    if not np.isfinite(vel).all():
        return None
    return float(np.hypot(vel[0], vel[1]))


def _headway(gap_m: float, speed: float | None, standing_speed: float) -> float | None:
    if speed is None or not np.isfinite(speed) or speed < standing_speed:
        return None
    return float(gap_m / speed)


__all__ = [
    "AdjacentVehicle",
    "DEFAULT_CONFIG",
    "LaneNeighbours",
    "LaneOrderConfig",
    "neighbours_in_lane",
]
