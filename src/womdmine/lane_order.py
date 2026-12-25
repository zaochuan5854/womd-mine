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
from typing import Any

import numpy as np

from womdmine import geometry
from womdmine.context import ScenarioContext
from womdmine.geometry import agent_size, wrap_angle
from womdmine.lane_paths import LanePath, _lane_data, lane_path
from womdmine.types import AgentType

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
    def __hash__(self) -> int:
        cached = getattr(self, "_hash_cache", None)
        if cached is not None:
            return cached
        value = hash(
            tuple(getattr(self, name) for name in self.__dataclass_fields__)
        )
        object.__setattr__(self, "_hash_cache", value)
        return value




DEFAULT_CONFIG = LaneOrderConfig()


def _single_path(
    ctx: ScenarioContext, lane_id: int, cache: dict[int, LanePath | None]
) -> LanePath | None:
    lid = int(lane_id)
    if lid in cache:
        return cache[lid]
    path = _lane_data(ctx).single_path(lid)
    cache[lid] = path
    return path


def _path_length(path: LanePath) -> float:
    prep = path._prepared()
    if prep.points.shape[0] < 2:
        return 0.0
    return prep.total


def _tangent_heading(path: LanePath, s: float) -> float | None:
    prep = path._prepared()
    if prep.points.shape[0] < 2:
        return None
    return geometry.prepared_heading(prep, float(s))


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


def _extended_locate_heading(
    path: LanePath, xy: np.ndarray
) -> tuple[float, float, float] | None:
    prep = path._prepared()
    if prep.points.shape[0] < 2:
        return None
    return geometry.prepared_extended_locate(prep, xy)


def _position_on_forward(xy: np.ndarray, path: LanePath) -> tuple[float, float] | None:
    loc = _extended_locate_heading(path, xy)
    if loc is None:
        return None
    s, _d, heading = loc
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
            single = cache.get(lid)
            if single is None:
                return None
            pos = _position_on_forward(xy, single)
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
    bx, by = float(xy[0]), float(xy[1])
    pad = corridor + 0.3 + 1e-6
    for clid in chain_lanes:
        single = cache.get(clid)
        if single is None:
            continue
        sprep = single._prepared()
        if (
            bx < sprep.minx - pad
            or bx > sprep.maxx + pad
            or by < sprep.miny - pad
            or by > sprep.maxy + pad
        ):
            continue
        loc_ext = geometry.prepared_extended_locate(sprep, xy)
        if loc_ext is None:
            continue
        s_val, d_val, lane_heading = loc_ext
        total_len = sprep.total
        if s_val < -0.3 or s_val > total_len + 0.3:
            continue
        dist = abs(float(d_val))
        if dist > corridor:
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
    key = ("lane_order.neighbours_in_lane", idx, int(lane_id), step, config, route)
    return ctx.memo(
        key,
        lambda: _neighbours_in_lane_impl(ctx, idx, int(lane_id), step, config, route),
    )


def neighbours_in_lane_range(
    ctx: ScenarioContext,
    agent: int,
    lane_id: int,
    steps: Any,
    config: LaneOrderConfig = DEFAULT_CONFIG,
    *,
    route: np.ndarray | None = None,
) -> list[LaneNeighbours]:
    """``neighbours_in_lane`` for each step of a window, sharing the path."""
    idx = int(agent)
    step_list = [int(t) for t in steps]
    key = (
        "lane_order.neighbours_in_lane_range",
        idx,
        int(lane_id),
        tuple(step_list),
        config,
        route,
    )
    return ctx.memo(
        key,
        lambda: _neighbours_in_lane_range_impl(
            ctx, idx, int(lane_id), step_list, config, route
        ),
    )


def _motion_headings(
    interp: object, agent: int, times: np.ndarray
) -> np.ndarray:
    """``_motion_heading`` at each step as float array (NaN where None)."""
    if times.size == 0:
        return np.zeros(0, dtype=np.float64)
    vel = np.asarray(interp.vel[agent, times], dtype=np.float64)
    heading = np.asarray(interp.heading[agent, times], dtype=np.float64)
    finite_vel = np.isfinite(vel).all(axis=1)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    use_vel = finite_vel & (speed > 0.5)
    out = np.full(times.size, np.nan, dtype=np.float64)
    if np.any(use_vel):
        out[use_vel] = np.arctan2(vel[use_vel, 1], vel[use_vel, 0])
    use_heading = (~use_vel) & np.isfinite(heading)
    out[use_heading] = heading[use_heading]
    return out


def _neighbours_in_lane_impl(
    ctx: ScenarioContext,
    idx: int,
    lane_id: int,
    step: int,
    config: LaneOrderConfig,
    route: np.ndarray | None,
) -> LaneNeighbours:
    return _neighbours_in_lane_range_impl(ctx, idx, lane_id, [step], config, route)[0]


def _neighbours_in_lane_range_impl(
    ctx: ScenarioContext,
    idx: int,
    lane_id: int,
    steps: list[int],
    config: LaneOrderConfig,
    route: np.ndarray | None,
) -> list[LaneNeighbours]:
    scenario = ctx.scenario
    n = len(scenario.agents.ids)
    interp = ctx.interp
    out = [LaneNeighbours(None, None) for _ in steps]
    if not steps or not (0 <= idx < n):
        return out
    step_arr = np.asarray(steps, dtype=np.int64)
    in_range = (step_arr >= 0) & (step_arr < N_STEPS)
    agent_xy = np.full((len(steps), 2), np.nan, dtype=np.float64)
    agent_valid = np.zeros(len(steps), dtype=bool)
    if np.any(in_range):
        idx_ok = np.flatnonzero(in_range)
        sub = step_arr[idx_ok]
        valid_here = np.asarray(interp.valid[idx, sub], dtype=bool)
        xy_here = np.asarray(interp.xy[idx, sub], dtype=np.float64)
        finite_xy = np.isfinite(xy_here).all(axis=1)
        keep = valid_here & finite_xy
        chosen = idx_ok[keep]
        agent_xy[chosen] = xy_here[keep]
        agent_valid[chosen] = True
    if not np.any(agent_valid):
        return out

    forward = lane_path(
        ctx,
        int(lane_id),
        follow=route,
        back_m=0.0,
        ahead_m=float(config.chain_max_ahead_m),
    )
    if not forward.lane_ids:
        return out

    forward_prep = forward._prepared()
    agent_s = np.full(len(steps), np.nan, dtype=np.float64)
    agent_lane_heading = np.full(len(steps), np.nan, dtype=np.float64)
    agent_ok = np.zeros(len(steps), dtype=bool)
    if forward_prep.points.shape[0] >= 2 and forward_prep.finite and forward_prep.locate_valid:
        valid_idx = np.flatnonzero(agent_valid)
        s_vals, _d, h_vals, positions_ok = geometry.prepared_extended_locate_many(
            forward_prep, agent_xy[valid_idx]
        )
        agent_s[valid_idx] = s_vals
        agent_lane_heading[valid_idx] = h_vals
        agent_ok[valid_idx] = positions_ok
    if not np.any(agent_ok):
        return out

    agent_length, agent_width = agent_size(scenario.agents, idx)
    agent_headings = _motion_headings(interp, idx, step_arr)
    agent_half = np.full(len(steps), 0.5 * agent_length, dtype=np.float64)
    for j in np.flatnonzero(agent_ok):
        heading = None
        if np.isfinite(agent_headings[j]):
            heading = float(agent_headings[j])
        agent_half[j] = _body_half_extent(
            agent_length, agent_width, heading, float(agent_lane_heading[j])
        )
    agent_front = agent_s + agent_half
    agent_rear = agent_s - agent_half
    agent_speed = np.full(len(steps), np.nan, dtype=np.float64)
    valid_steps_ok = np.flatnonzero(agent_ok)
    if valid_steps_ok.size:
        vel_agent = np.asarray(
            interp.vel[idx, step_arr[valid_steps_ok]], dtype=np.float64
        )
        finite_agent = np.isfinite(vel_agent).all(axis=1)
        if bool(np.any(finite_agent)):
            agent_speed[valid_steps_ok[finite_agent]] = np.hypot(
                vel_agent[finite_agent, 0], vel_agent[finite_agent, 1]
            )
    agent_speed_obj = np.array(
        [
            float(agent_speed[j]) if np.isfinite(agent_speed[j]) else None
            for j in range(len(steps))
        ],
        dtype=object,
    )

    cache: dict[int, LanePath | None] = {}
    forward_index: dict[int, tuple[int, float]] = {
        int(lid): (i, float(s0))
        for i, (lid, s0) in enumerate(zip(forward.lane_ids, forward.lane_start_s, strict=True))
    }
    back_offsets = ctx.memo(
        ("lane_order.back_offsets", int(lane_id), config),
        lambda: _build_back_offsets(ctx, int(lane_id), {}, config),
    )
    chain_lanes = list(forward_index) + [
        lid_b for lid_b in back_offsets if lid_b not in forward_index
    ]
    for clid in chain_lanes:
        _single_path(ctx, int(clid), cache)
    chain_info: list[tuple[int, object, float]] = []
    for clid in chain_lanes:
        single = cache.get(int(clid))
        if single is None:
            continue
        offset = (
            float(forward_index[int(clid)][1])
            if int(clid) in forward_index
            else float(back_offsets[int(clid)])
        )
        chain_info.append((int(clid), single._prepared(), offset))
    corridor = config.lane_corridor_fraction * config.fallback_lane_width_m
    cos_gate = float(np.cos(config.heading_align_rad))
    pad = corridor + 0.3 + 1e-6
    custom_track = getattr(ctx, "_match_lanes_fn", None) is not None
    if chain_info:
        chain_minx = np.asarray(
            [float(prep.minx) for _c, prep, _o in chain_info], dtype=np.float64
        )
        chain_maxx = np.asarray(
            [float(prep.maxx) for _c, prep, _o in chain_info], dtype=np.float64
        )
        chain_miny = np.asarray(
            [float(prep.miny) for _c, prep, _o in chain_info], dtype=np.float64
        )
        chain_maxy = np.asarray(
            [float(prep.maxy) for _c, prep, _o in chain_info], dtype=np.float64
        )

    ahead_gap = np.full(len(steps), np.inf, dtype=np.float64)
    ahead_other = np.full(len(steps), -1, dtype=np.int64)
    behind_gap = np.full(len(steps), np.inf, dtype=np.float64)
    behind_other = np.full(len(steps), -1, dtype=np.int64)
    candidate_steps = np.flatnonzero(agent_ok)
    sub_steps = step_arr[candidate_steps]
    xy_sub_all = ctx.xy64()[:, sub_steps]
    valid_sub_all = ctx.valid_xy_mask()[:, sub_steps]
    if not custom_track and chain_info:
        xs = xy_sub_all[..., 0]
        ys = xy_sub_all[..., 1]
        near_pt = np.any(
            (
                (xs[:, :, None] >= chain_minx[None, None, :] - 6.0)
                & (xs[:, :, None] <= chain_maxx[None, None, :] + 6.0)
                & (ys[:, :, None] >= chain_miny[None, None, :] - 6.0)
                & (ys[:, :, None] <= chain_maxy[None, None, :] + 6.0)
            ),
            axis=2,
        )
        near_others = (near_pt & valid_sub_all).any(axis=1)
        near_others[idx] = False
    else:
        near_others = np.ones(len(scenario.agents.ids), dtype=np.bool_)
        near_others[idx] = False
    # Motion headings for every vehicle over the candidate steps (same rule
    # as _motion_headings, computed once for the whole scene slice).
    vel_all = ctx.vel64()[:, sub_steps]
    heading_all = ctx.heading64()[:, sub_steps]
    speed_all = np.hypot(vel_all[..., 0], vel_all[..., 1])
    use_vel = np.isfinite(vel_all).all(axis=2) & (speed_all > 0.5)
    motion_all = np.full(speed_all.shape, np.nan, dtype=np.float64)
    if bool(np.any(use_vel)):
        motion_all[use_vel] = np.arctan2(
            vel_all[use_vel, 1], vel_all[use_vel, 0]
        )
    use_head = (~use_vel) & np.isfinite(heading_all)
    motion_all[use_head] = heading_all[use_head]

    for other in range(n):
        if other == idx or not bool(near_others[other]):
            continue
        if int(scenario.agents.types[other]) != int(AgentType.VEHICLE):
            continue
        valid_o = valid_sub_all[other]
        if not bool(np.any(valid_o)):
            continue
        xy_o = xy_sub_all[other]
        track = ctx.lane_track(other)
        lane_arr = getattr(track, "lane_id", None)
        if lane_arr is not None and len(lane_arr) >= N_STEPS:
            lids = np.asarray(lane_arr, dtype=np.int64).reshape(-1)[sub_steps]
        else:
            lids = np.full(sub_steps.size, -1, dtype=np.int64)
            if lane_arr is not None:
                for k, t in enumerate(sub_steps.tolist()):
                    if t < len(lane_arr):
                        lids[k] = int(lane_arr[t])
        coords = np.full(candidate_steps.size, np.nan, dtype=np.float64)
        lane_headings = np.full(candidate_steps.size, np.nan, dtype=np.float64)
        pos_ok = np.zeros(candidate_steps.size, dtype=bool)
        locals_ok = np.flatnonzero(valid_o)
        # Positions assigned to lanes on the chain.
        fwd_rows = np.array(
            [
                k
                for k in locals_ok.tolist()
                if lids[k] >= 0 and int(lids[k]) in forward_index
            ],
            dtype=np.int64,
        )
        if fwd_rows.size and forward_prep.points.shape[0] >= 2 and forward_prep.finite and forward_prep.locate_valid:
            s_v, _d, h_v, ok_v = geometry.prepared_extended_locate_many(
                forward_prep, xy_o[fwd_rows]
            )
            coords[fwd_rows[ok_v]] = s_v[ok_v]
            lane_headings[fwd_rows[ok_v]] = h_v[ok_v]
            pos_ok[fwd_rows[ok_v]] = True
        back_rows = [
            k
            for k in locals_ok.tolist()
            if lids[k] >= 0
            and int(lids[k]) not in forward_index
            and int(lids[k]) in back_offsets
        ]
        if back_rows:
            grouped: dict[int, list[int]] = {}
            for k in back_rows:
                grouped.setdefault(int(lids[k]), []).append(k)
            for lid_b, rows in grouped.items():
                single = cache.get(int(lid_b))
                if single is None:
                    continue
                prep = single._prepared()
                if prep.points.shape[0] < 2 or not prep.finite or not prep.locate_valid:
                    continue
                row_idx = np.asarray(rows, dtype=np.int64)
                s_v, _d, h_v, ok_v = geometry.prepared_extended_locate_many(
                    prep, xy_o[row_idx]
                )
                good_rows = row_idx[ok_v]
                coords[good_rows] = back_offsets[int(lid_b)] + s_v[ok_v]
                lane_headings[good_rows] = h_v[ok_v]
                pos_ok[good_rows] = True
        # Missing lane assignment: geometric fallback within a narrow corridor.
        other_headings = motion_all[other]
        fallback_rows = np.array(
            [k for k in locals_ok.tolist() if lids[k] < 0], dtype=np.int64
        )
        for k in fallback_rows.tolist():
            if not np.isfinite(other_headings[k]):
                continue
            heading = float(other_headings[k])
            bx, by = float(xy_o[k, 0]), float(xy_o[k, 1])
            best: tuple[float, float, float] | None = None
            for _clid, sprep, offset in chain_info:
                if (
                    bx < sprep.minx - pad
                    or bx > sprep.maxx + pad
                    or by < sprep.miny - pad
                    or by > sprep.maxy + pad
                ):
                    continue
                loc_ext = geometry.prepared_extended_locate(sprep, xy_o[k])
                if loc_ext is None:
                    continue
                s_val, d_val, lane_heading = loc_ext
                total_len = sprep.total
                if s_val < -0.3 or s_val > total_len + 0.3:
                    continue
                dist = abs(float(d_val))
                if dist > corridor:
                    continue
                dh = abs(float(wrap_angle(heading - lane_heading)))
                if np.cos(dh) < cos_gate:
                    continue
                coord = offset + float(s_val)
                if best is None or dist < best[0]:
                    best = (dist, float(coord), float(lane_heading))
            if best is not None:
                coords[k], lane_headings[k] = best[1], best[2]
                pos_ok[k] = True
        if not np.any(pos_ok):
            continue
        other_length, other_width = agent_size(scenario.agents, other)
        lanes_here = np.flatnonzero(pos_ok)
        for k in lanes_here.tolist():
            coord = float(coords[k])
            other_lane_heading = float(lane_headings[k])
            other_heading = (
                float(other_headings[k]) if np.isfinite(other_headings[k]) else None
            )
            half = _body_half_extent(
                other_length, other_width, other_heading, other_lane_heading
            )
            j = int(candidate_steps[k])
            if coord >= float(agent_s[j]):
                gap = (coord - half) - float(agent_front[j])
                if (
                    int(ahead_other[j]) < 0
                    or gap < float(ahead_gap[j]) - 1e-12
                    or (
                        abs(gap - float(ahead_gap[j])) <= 1e-12
                        and other < int(ahead_other[j])
                    )
                ):
                    ahead_gap[j] = gap
                    ahead_other[j] = other
            else:
                gap = float(agent_rear[j]) - (coord + half)
                if (
                    int(behind_other[j]) < 0
                    or gap < float(behind_gap[j]) - 1e-12
                    or (
                        abs(gap - float(behind_gap[j])) <= 1e-12
                        and other < int(behind_other[j])
                    )
                ):
                    behind_gap[j] = gap
                    behind_other[j] = other

    for j in range(len(steps)):
        if not bool(agent_ok[j]):
            continue
        ahead_vehicle: AdjacentVehicle | None = None
        if int(ahead_other[j]) >= 0:
            gap = float(ahead_gap[j])
            speed = agent_speed_obj[j]
            headway = _headway(
                gap,
                None if speed is None else float(speed),
                config.standing_speed_mps,
            )
            ahead_vehicle = AdjacentVehicle(
                agent=int(ahead_other[j]), gap_m=gap, headway_s=headway
            )
        behind_vehicle: AdjacentVehicle | None = None
        if int(behind_other[j]) >= 0:
            gap = float(behind_gap[j])
            speed = _speed_at(interp, int(behind_other[j]), int(steps[j]))
            headway = _headway(gap, speed, config.standing_speed_mps)
            behind_vehicle = AdjacentVehicle(
                agent=int(behind_other[j]), gap_m=gap, headway_s=headway
            )
        out[j] = LaneNeighbours(ahead=ahead_vehicle, behind=behind_vehicle)
    return out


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
