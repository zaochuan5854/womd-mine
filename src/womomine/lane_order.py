"""Who is directly ahead of and behind a position in a lane (B1, B2, B3).

The lane is treated as one continuous centreline :class:`LanePath` through its
topological predecessors and successors. Distances are measured from the front
edge of the rear vehicle to the rear edge of the front vehicle along that
coordinate, so ``gap_m`` is negative while the two bodies overlap. Vehicles in
parallel lanes are never part of the chain.

Lane-straddling vehicles
------------------------
A vehicle changing lanes or straddling a boundary belongs to exactly one lane
per step: the lane from its lane assignment (``ctx.lane_track``). It is
counted only if that assigned lane is in the queried lane chain; it is never
duplicated into both lanes and it does not block a vehicle in an adjacent,
unconnected lane. Only when the assignment is missing (``-1``) does a
geometric fallback place it, and then only within the lateral corridor of a
chain lane and with a parallel heading. A vehicle whose assigned lane is an
adjacent lane is still excluded even if its body edge touches the queried lane.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from womomine import geometry
from womomine.context import ScenarioContext
from womomine.geometry import agent_size, wrap_angle
from womomine.lane_paths import LanePath, lane_path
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


def _single_path(
    ctx: ScenarioContext, lane_id: int, cache: dict[int, LanePath | None]
) -> LanePath | None:
    lid = int(lane_id)
    if lid in cache:
        return cache[lid]
    path = lane_path(ctx, lid, back_m=0.0, ahead_m=0.0)
    cache[lid] = path if path.lane_ids else None
    return cache[lid]


def _path_length(path: LanePath) -> float:
    pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return geometry.polyline_length(pts)


def _tangent_heading(path: LanePath, s: float) -> float | None:
    pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return None
    tan = geometry.polyline_tangent(pts, float(s))
    if tan is None or not np.isfinite(tan).all():
        return None
    return float(np.arctan2(tan[1], tan[0]))


def _build_back_offsets(
    ctx: ScenarioContext,
    lane_id: int,
    cache: dict[int, LanePath | None],
    config: LaneOrderConfig,
) -> dict[int, float]:
    """Return lane_id -> coordinate of that lane's start relative to lane_id start."""
    lanes_map = ctx.scenario.map.lanes
    target = int(lane_id)
    if target not in lanes_map:
        return {}
    offsets: dict[int, float] = {target: 0.0}
    queue: list[tuple[int, float, int]] = [(target, 0.0, 0)]
    head = 0
    while head < len(queue) and len(offsets) < config.chain_max_lanes:
        lid, off, hops = queue[head]
        head += 1
        if hops >= config.chain_max_hops:
            continue
        if off < -config.chain_max_back_m - 1e-9:
            continue
        lane = lanes_map.get(int(lid))
        if lane is None:
            continue
        for pred in lane.entry_lanes:
            pid = int(pred)
            if pid in offsets or pid not in lanes_map:
                continue
            if len(offsets) >= config.chain_max_lanes:
                break
            path = _single_path(ctx, pid, cache)
            if path is None:
                continue
            plen = _path_length(path)
            noff = off - plen
            offsets[pid] = noff
            queue.append((pid, noff, hops + 1))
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


def _extended_locate(path: LanePath, xy: np.ndarray) -> tuple[float, float] | None:
    s, d = path.locate(xy)
    if np.isfinite(s) and np.isfinite(d):
        return float(s), float(d)
    pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2 or not np.isfinite(xy).all():
        return None
    s_arr, _dist = geometry.polyline_arclengths(pts, xy.reshape(1, 2))
    if not np.isfinite(s_arr[0]):
        return None
    total = geometry.polyline_length(pts)
    si = float(np.clip(s_arr[0], 0.0, total))
    tan = geometry.polyline_tangent(pts, si)
    if tan is None:
        return None
    delta = xy - geometry.polyline_sample_positions(pts, [si])[0]
    along = float(np.dot(delta, tan))
    lateral = float(tan[0] * delta[1] - tan[1] * delta[0])
    if si <= 1e-9 and along < 0.0:
        return along, lateral
    if si >= total - 1e-9 and along > 0.0:
        return total + along, lateral
    return si, lateral


def _position_on_forward(xy: np.ndarray, path: LanePath) -> tuple[float, float] | None:
    loc = _extended_locate(path, xy)
    if loc is None:
        return None
    s, _d = loc
    heading = _tangent_heading(path, float(np.clip(s, 0.0, _path_length(path))))
    if heading is None:
        return None
    return float(s), heading


def _position_on_lane(xy: np.ndarray, path: LanePath) -> tuple[float, float] | None:
    loc = _extended_locate(path, xy)
    if loc is None:
        return None
    s, _d = loc
    heading = _tangent_heading(path, float(np.clip(s, 0.0, _path_length(path))))
    if heading is None:
        return None
    return float(s), heading


def _vehicle_position_on_chain(
    ctx: ScenarioContext,
    other: int,
    t: int,
    forward: LanePath,
    forward_index: dict[int, tuple[int, float]],
    back_offsets: dict[int, float],
    cache: dict[int, LanePath | None],
    config: LaneOrderConfig,
) -> tuple[float, float] | None:
    """Return (chain coordinate, lane heading) for another vehicle at t."""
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
    if lid >= 0:
        if lid in forward_index:
            pos = _position_on_forward(xy, forward)
            if pos is None:
                return None
            coord, lane_heading = pos
            return float(coord), lane_heading
        if lid in back_offsets:
            single = _single_path(ctx, lid, cache)
            if single is None:
                return None
            pos = _position_on_lane(xy, single)
            if pos is None:
                return None
            s_lane, lane_heading = pos
            return float(back_offsets[lid] + s_lane), lane_heading
        return None

    # Assignment missing: geometric fallback within a narrow corridor of a
    # chain lane and with a parallel heading.
    heading = _motion_heading(interp, other, t)
    if heading is None:
        return None
    corridor = config.lane_corridor_fraction * config.fallback_lane_width_m
    cos_gate = float(np.cos(config.heading_align_rad))
    chain_lanes = list(forward_index) + [
        lid_b for lid_b in back_offsets if lid_b not in forward_index
    ]
    best: tuple[float, float, float] | None = None  # (distance, coord, lane_heading)
    for clid in chain_lanes:
        single = _single_path(ctx, int(clid), cache)
        if single is None:
            continue
        loc_ext = _extended_locate(single, xy)
        if loc_ext is None:
            continue
        s_val, d_val = loc_ext
        total_len = _path_length(single)
        if s_val < -0.3 or s_val > total_len + 0.3:
            continue
        dist = abs(float(d_val))
        if dist > corridor:
            continue
        lane_heading = _tangent_heading(single, float(s_val))
        if lane_heading is None:
            continue
        dh = abs(float(wrap_angle(heading - lane_heading)))
        if np.cos(dh) < cos_gate:
            continue
        if int(clid) in forward_index:
            index, lane_start = forward_index[int(clid)]
            _ = index
            coord = lane_start + float(s_val)
        else:
            coord = back_offsets[int(clid)] + float(s_val)
        if best is None or dist < best[0]:
            best = (dist, float(coord), float(lane_heading))
    if best is None:
        return None
    return best[1], best[2]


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

    The lane is continued through its predecessors and successors as a
    :class:`LanePath`. ``agent`` itself need not be in the lane, so this also
    answers "who would be next to me if I moved over now". Vehicles in other
    lanes are never returned.

    ``route`` is where ``agent`` goes. Where the lane forks ahead, only vehicles
    on the branch it takes are ahead of it; otherwise a car on the other branch
    would hide the real one. Behind, vehicles from every joining lane count,
    because any of them can be the next one.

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

    forward = lane_path(
        ctx,
        int(lane_id),
        follow=route,
        back_m=0.0,
        ahead_m=float(config.chain_max_ahead_m),
    )
    if not forward.lane_ids:
        return LaneNeighbours(None, None)
    forward_total = _path_length(forward)
    agent_loc = _extended_locate(forward, agent_xy)
    if agent_loc is None:
        return LaneNeighbours(None, None)
    s_agent, _d_agent = agent_loc
    agent_coord = float(s_agent)
    agent_lane_heading = _tangent_heading(forward, agent_coord)
    if agent_lane_heading is None:
        return LaneNeighbours(None, None)
    agent_length, agent_width = agent_size(scenario.agents, idx)
    agent_heading = _motion_heading(interp, idx, step)
    agent_half = _body_half_extent(agent_length, agent_width, agent_heading, agent_lane_heading)
    agent_front = agent_coord + agent_half
    agent_rear = agent_coord - agent_half
    agent_speed = _speed_at(interp, idx, step)

    cache: dict[int, LanePath | None] = {}
    forward_index: dict[int, tuple[int, float]] = {
        int(lid): (i, float(s0))
        for i, (lid, s0) in enumerate(zip(forward.lane_ids, forward.lane_start_s, strict=True))
    }
    back_offsets = _build_back_offsets(ctx, int(lane_id), cache, config)
    _ = forward_total

    ahead: tuple[float, int, float, float] | None = None
    behind: tuple[float, int, float, float] | None = None
    for other in range(n):
        if other == idx:
            continue
        if int(scenario.agents.types[other]) != int(AgentType.VEHICLE):
            continue
        pos = _vehicle_position_on_chain(
            ctx,
            other,
            step,
            forward,
            forward_index,
            back_offsets,
            cache,
            config,
        )
        if pos is None:
            continue
        coord, other_lane_heading = pos
        length, width = agent_size(scenario.agents, other)
        other_heading = _motion_heading(interp, other, step)
        half = _body_half_extent(length, width, other_heading, other_lane_heading)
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
