"""Conflict detection between a subject vehicle and all other agents.

Two complementary methods are implemented (docs/algorithm_design.md 4.3):

1. Realized conflicts: every pair of valid times ``(t_i, t_j)`` of the subject
   and an opponent is tested for oriented-rectangle overlap.  This deliberately
   compares different times: an interaction exists when both vehicles occupy
   the same place, not only when their boxes overlap simultaneously.  Circle
   pre-filtering followed by a vectorized separating-axis test keeps this
   cheap.  When the overlap pairs form several time-pair components (for
   example a crossing followed later by same-lane following), the earliest
   component is used as the first conflict region.
2. Potential conflicts (only when ``paths`` is supplied): for opponents without
   a realized conflict, swept areas of the observed trajectories plus the
   supplied :class:`CandidatePath` extensions are intersected.  This catches a
   vehicle waiting until the end of the observation, which never reaches the
   conflict region in the realized trajectory.

Times in :class:`Conflict` enter/exit fields are step indices (10 Hz, steps
0..90) with fractional interpolation between steps.  ``pet`` is seconds and is
kept signed: when both vehicles occupy the region during overlapping intervals,
the later enter is earlier than the earlier exit and ``pet <= 0``.  A negative
value therefore records temporal overlap rather than being clamped to zero,
so callers can still compare it against thresholds such as PET < 1 s.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon

from womomine import kinematics
from womomine.types import AgentType, Scenario

if TYPE_CHECKING:
    from womomine.lanes import CandidatePath


PathProvider = Callable[[int, int], list["CandidatePath"]]


class ConflictKind(StrEnum):
    CROSSING = "CROSSING"
    MERGING = "MERGING"
    ONCOMING = "ONCOMING"
    FOLLOWING = "FOLLOWING"
    OTHER = "OTHER"


@dataclass
class Conflict:
    subject: int  # index into scenario.agents
    opponent: int  # index into scenario.agents
    kind: ConflictKind
    realized: bool
    region: np.ndarray  # (P, 2) polygon vertices of the conflict region
    subject_enter: float | None  # step index
    subject_exit: float | None  # step index
    opponent_enter: float | None  # step index
    opponent_exit: float | None  # step index
    pet: float | None  # seconds (signed; see module docstring)
    first: Literal["subject", "opponent"] | None
    # Whether the kind classification had enough observed history (before the
    # conflict region) to distinguish following from merging.
    kind_confident: bool = True
    # For potential conflicts: lane ids of the candidate path(s) that produced
    # the conflict. None means the observed trajectory only.
    subject_path_lanes: list[int] | None = None
    opponent_path_lanes: list[int] | None = None
    path_ambiguous: bool = False


@dataclass(frozen=True)
class ConflictConfig:
    """Thresholds with units and rationale (initial values, to be tuned)."""

    dt: float = kinematics.DT
    max_gap_s: float = 0.5  # interpolate observation gaps <= 0.5 s (spec ch. 6)
    overlap_eps_m: float = 1e-4  # penetration below 0.1 mm counts as touching
    area_eps_m2: float = 1e-4  # minimum positive overlap area for interval tests
    # Grazing contacts with a smaller swept conflict region are not reported
    # as realized conflicts (0.05 m^2 is roughly a 5 cm x 1 m sliver).
    min_realized_region_area_m2: float = 0.05
    # Spec 3.2 time condition.
    subject_near_distance_m: float = 30.0
    subject_max_eta_s: float = 3.0
    opponent_max_eta_s: float = 6.0
    min_condition_duration_s: float = 0.5
    eta_min_speed_mps: float = 0.1
    # Classification (approx. 1-3 s before entering / after leaving).
    moving_speed_mps: float = 0.3  # use velocity direction above this speed
    heading_same_rad: float = np.pi / 4.0  # 45 degrees (merge curves / lane changes)
    heading_opposite_rad: float = 3.0 * np.pi / 4.0  # 135 degrees
    same_column_lateral_m: float = 2.0  # same-lane lateral tolerance
    pre_direction_start_s: float = 1.0
    pre_direction_end_s: float = 3.0
    post_direction_start_s: float = 0.5
    post_direction_end_s: float = 2.5
    pre_position_lookback_s: float = 2.0
    fallback_pre_distance_m: float = 12.0
    # Lane-based following / merging classification.
    lane_continuity_max_gap_m: float = 1.0  # end(A)-start(B) for same lane
    lane_continuity_max_angle_rad: float = np.deg2rad(35.0)
    fallback_lateral_m: float = 2.0  # same-column tolerance without lanes
    fallback_min_simultaneous_steps: int = 3
    same_path_join_point_tol_m: float = 0.01  # centerline proximity for join point
    # A candidate path whose lane projection starts more than half a lane width
    # laterally from the last observed position is a lane-matching mismatch,
    # not a plausible continuation of the observed vehicle.
    path_start_max_lateral_m: float = 2.5
    # A candidate path extension that initially heads opposite to the recent
    # observed motion is likewise not a plausible continuation.
    path_start_max_back_angle_rad: float = np.deg2rad(100.0)
    # For FOLLOWING/MERGING the conflict region is clipped to a short slice at
    # the first place the two routes join.  A 1 m slice approximates a point
    # (so PET is rear-clears-point to next-front-arrives) while keeping a
    # polygon larger than min_realized_region_area_m2 for normal car widths.
    same_path_region_length_m: float = 1.0
    # Potential conflicts / swept areas.
    path_buffer_quad_segs: int = 4
    potential_bbox_margin_m: float = 0.05
    potential_region_min_area_m2: float = 0.01


DEFAULT_CONFIG = ConflictConfig()

_AGENT_DEFAULT_SIZE = {
    int(AgentType.VEHICLE): (4.5, 1.9),
    int(AgentType.PEDESTRIAN): (0.6, 0.6),
    int(AgentType.CYCLIST): (1.8, 0.6),
    int(AgentType.OTHER): (1.0, 1.0),
    int(AgentType.UNSET): (1.0, 1.0),
}


@dataclass
class _Boxes:
    steps: np.ndarray  # (T,) int step indices
    centers: np.ndarray  # (T, 2) float64
    headings: np.ndarray  # (T,) float64
    u: np.ndarray  # (T, 2) forward unit vector
    v: np.ndarray  # (T, 2) left unit vector
    half_l: float
    half_w: float
    corners: np.ndarray  # (T, 4, 2) float64


def _agent_size(agents: Any, agent: int) -> tuple[float, float]:
    size = np.asarray(agents.size[agent], dtype=np.float64).reshape(2)
    fallback = _AGENT_DEFAULT_SIZE.get(int(agents.types[agent]), (4.5, 1.9))
    length = float(size[0]) if np.isfinite(size[0]) and size[0] > 0 else fallback[0]
    width = float(size[1]) if np.isfinite(size[1]) and size[1] > 0 else fallback[1]
    return length, width


def _box_corners(
    centers: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    half_l: float,
    half_w: float,
) -> np.ndarray:
    c = centers
    ul = u * half_l
    vl = v * half_w
    return np.stack(
        [
            c + ul + vl,
            c - ul + vl,
            c - ul - vl,
            c + ul - vl,
        ],
        axis=1,
    )


def _make_boxes(
    interp: kinematics.InterpolationResult,
    agent: int,
    agents: Any,
    config: ConflictConfig = DEFAULT_CONFIG,
) -> _Boxes:
    valid = np.asarray(interp.valid[agent], dtype=bool)
    steps = np.flatnonzero(valid)
    length, width = _agent_size(agents, agent)
    half_l = 0.5 * length
    half_w = 0.5 * width
    if steps.size == 0:
        empty = np.zeros((0, 2), dtype=np.float64)
        return _Boxes(
            steps=steps,
            centers=empty,
            headings=np.zeros((0,), dtype=np.float64),
            u=empty,
            v=empty,
            half_l=half_l,
            half_w=half_w,
            corners=np.zeros((0, 4, 2), dtype=np.float64),
        )
    xy = np.asarray(interp.xy[agent, steps], dtype=np.float64)
    heading = np.asarray(interp.heading[agent, steps], dtype=np.float64)
    u = np.stack([np.cos(heading), np.sin(heading)], axis=1)
    v = np.stack([-np.sin(heading), np.cos(heading)], axis=1)
    corners = _box_corners(xy, u, v, half_l, half_w)
    return _Boxes(
        steps=steps,
        centers=xy,
        headings=heading,
        u=u,
        v=v,
        half_l=half_l,
        half_w=half_w,
        corners=corners,
    )


def _box_geoms(boxes: _Boxes) -> np.ndarray:
    if boxes.steps.size == 0:
        return np.zeros((0,), dtype=object)
    return np.asarray(shapely.polygons(boxes.corners))


def _overlap_pairs(
    sb: _Boxes,
    ob: _Boxes,
    config: ConflictConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (subject step index, opponent step index) arrays that overlap."""
    if sb.steps.size == 0 or ob.steps.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    cs = sb.centers
    co = ob.centers
    radius_sum = np.hypot(sb.half_l, sb.half_w) + np.hypot(ob.half_l, ob.half_w)
    # Cheap trajectory bounding-box rejection before allocating the pair grid.
    if (
        float(np.max(cs[:, 0]) + radius_sum) < float(np.min(co[:, 0]))
        or float(np.max(co[:, 0]) + radius_sum) < float(np.min(cs[:, 0]))
        or float(np.max(cs[:, 1]) + radius_sum) < float(np.min(co[:, 1]))
        or float(np.max(co[:, 1]) + radius_sum) < float(np.min(cs[:, 1]))
    ):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    dx = cs[:, None, 0] - co[None, :, 0]
    dy = cs[:, None, 1] - co[None, :, 1]
    d2 = dx * dx + dy * dy
    cand_i, cand_j = np.nonzero(d2 <= radius_sum * radius_sum)
    if cand_i.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    d = co[cand_j] - cs[cand_i]
    us = sb.u[cand_i]
    vs = sb.v[cand_i]
    uo = ob.u[cand_j]
    vo = ob.v[cand_j]
    hs_l, hs_w = sb.half_l, sb.half_w
    ho_l, ho_w = ob.half_l, ob.half_w

    def depth_axis(axis: np.ndarray) -> np.ndarray:
        proj_d = np.abs(np.sum(d * axis, axis=1))
        proj_s = np.abs(np.sum(axis * us, axis=1)) * hs_l + np.abs(
            np.sum(axis * vs, axis=1)
        ) * hs_w
        proj_o = np.abs(np.sum(axis * uo, axis=1)) * ho_l + np.abs(
            np.sum(axis * vo, axis=1)
        ) * ho_w
        return proj_s + proj_o - proj_d

    depth = np.minimum.reduce(
        [depth_axis(us), depth_axis(vs), depth_axis(uo), depth_axis(vo)]
    )
    keep = depth > config.overlap_eps_m
    if not np.any(keep):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return sb.steps[cand_i[keep]], ob.steps[cand_j[keep]]


def _select_first_cluster(
    subj_steps: np.ndarray,
    opp_steps: np.ndarray,
    config: ConflictConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the earliest connected component of the overlap-pair grid."""
    if subj_steps.size == 0:
        return subj_steps, opp_steps
    n = 91
    grid = np.zeros((n, n), dtype=bool)
    grid[subj_steps, opp_steps] = True
    labels, count = ndimage.label(grid, structure=np.ones((3, 3), dtype=int))
    if count <= 1:
        return subj_steps, opp_steps
    best_label = 1
    best_score: tuple[float, float] | None = None
    for lab in range(1, count + 1):
        ii, jj = np.nonzero(labels == lab)
        if ii.size == 0:
            continue
        # "First" = earliest time at which both have passed the same place.
        score = (float(np.min(np.maximum(ii, jj))), float(np.min(ii + jj)))
        if best_score is None or score < best_score:
            best_score = score
            best_label = lab
    keep = labels[subj_steps, opp_steps] == best_label
    return subj_steps[keep], opp_steps[keep]


def _largest_polygon(geom: Any) -> Polygon | None:
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        if geom.area > 0:
            return geom
        return None
    parts = [p for p in shapely.get_parts(geom) if isinstance(p, Polygon) and p.area > 0]
    if not parts:
        return None
    return max(parts, key=lambda p: p.area)


def _region_from_cluster(
    sb: _Boxes,
    ob: _Boxes,
    subj_steps: np.ndarray,
    opp_steps: np.ndarray,
    config: ConflictConfig,
) -> Polygon | None:
    """Swept-strip intersection for the selected overlap-pair cluster.

    For each agent, the boxes participating in the cluster span a contiguous
    time range; sweeping its rectangle along that range and intersecting the
    two swept areas gives the same conflict region as the union of pairwise
    box intersections, but with only two buffered strips and one intersection.
    """
    if subj_steps.size == 0 or opp_steps.size == 0:
        return None

    def sweep_boxes(boxes: _Boxes, steps: np.ndarray) -> Polygon | None:
        lo, hi = int(np.min(steps)), int(np.max(steps))
        sel = (boxes.steps >= lo) & (boxes.steps <= hi)
        if not np.any(sel):
            return None
        centers = boxes.centers[sel]
        headings = boxes.headings[sel]
        if centers.shape[0] == 1:
            return _box_at_pose(
                centers[0], float(headings[0]), boxes.half_l, boxes.half_w
            )
        # If all selected centers coincide, fall back to the oriented box.
        if float(np.max(np.linalg.norm(centers - centers[0], axis=1))) < 1e-6:
            return _box_at_pose(
                centers[0], float(headings[0]), boxes.half_l, boxes.half_w
            )
        poly = _path_sweep(centers, boxes.half_l, boxes.half_w, config)
        if poly is not None:
            return poly
        return _box_at_pose(centers[0], float(headings[0]), boxes.half_l, boxes.half_w)

    s_sweep = sweep_boxes(sb, subj_steps)
    o_sweep = sweep_boxes(ob, opp_steps)
    if s_sweep is None or o_sweep is None:
        return None
    region = s_sweep.intersection(o_sweep)
    return _largest_polygon(shapely.make_valid(region))


def _polygon_to_array(poly: Polygon) -> np.ndarray:
    return np.asarray(poly.exterior.coords, dtype=np.float64)


def _box_at_pose(
    center: np.ndarray,
    heading: float,
    half_l: float,
    half_w: float,
) -> Polygon:
    u = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    v = np.array([-np.sin(heading), np.cos(heading)], dtype=np.float64)
    corners = _box_corners(
        np.asarray(center, dtype=np.float64).reshape(1, 2),
        u.reshape(1, 2),
        v.reshape(1, 2),
        half_l,
        half_w,
    )[0]
    return Polygon(corners)


def _interp_pose(
    boxes: _Boxes,
    pos_a: int,
    pos_b: int,
    tau: float,
) -> tuple[np.ndarray, float]:
    """Linearly interpolate pose between two adjacent step samples."""
    ca, cb = boxes.centers[pos_a], boxes.centers[pos_b]
    ha, hb = boxes.headings[pos_a], boxes.headings[pos_b]
    center = ca * (1.0 - tau) + cb * tau
    delta = ((hb - ha + np.pi) % (2.0 * np.pi)) - np.pi
    heading = ha + tau * delta
    return center, float(heading)


def _overlap_area_at(
    boxes: _Boxes,
    region_poly: Polygon,
    pos_a: int,
    pos_b: int,
    tau: float,
) -> float:
    center, heading = _interp_pose(boxes, pos_a, pos_b, tau)
    box = _box_at_pose(center, heading, boxes.half_l, boxes.half_w)
    return float(box.intersection(region_poly).area)


def _region_interval(
    boxes: _Boxes,
    geoms: np.ndarray,
    region_poly: Polygon,
    config: ConflictConfig,
) -> tuple[float | None, float | None]:
    """First enter and matching exit step of the box intersecting ``region_poly``."""
    if boxes.steps.size == 0:
        return None, None
    minx, miny, maxx, maxy = region_poly.bounds
    margin = float(np.hypot(boxes.half_l, boxes.half_w))
    centers = boxes.centers
    near = (
        (centers[:, 0] >= minx - margin)
        & (centers[:, 0] <= maxx + margin)
        & (centers[:, 1] >= miny - margin)
        & (centers[:, 1] <= maxy + margin)
    )
    inside = np.zeros(boxes.steps.shape, dtype=bool)
    if np.any(near):
        areas = shapely.area(shapely.intersection(geoms[near], region_poly))
        inside[near] = areas > config.area_eps_m2
    if not np.any(inside):
        return None, None
    steps = boxes.steps
    pos = np.flatnonzero(inside)
    # Runs of consecutive step indices.
    runs: list[tuple[int, int]] = []
    run_start = 0
    for k in range(1, pos.size + 1):
        if k == pos.size or steps[pos[k]] != steps[pos[k - 1]] + 1:
            runs.append((int(pos[run_start]), int(pos[k - 1])))
            run_start = k
    # The conflict region is the first cluster; use the first overlapping run.
    first_pos, last_pos = runs[0]
    first_step = int(steps[first_pos])
    last_step = int(steps[last_pos])
    step_to_pos = {int(st): k for k, st in enumerate(steps.tolist())}

    # Entry.
    prev_step = first_step - 1
    if prev_step in step_to_pos:
        prev_pos = step_to_pos[prev_step]
        if not inside[prev_pos]:
            lo, hi = 0.0, 1.0
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                if _overlap_area_at(boxes, region_poly, prev_pos, first_pos, mid) > config.area_eps_m2:
                    hi = mid
                else:
                    lo = mid
            enter = prev_step + 0.5 * (lo + hi)
        else:
            enter = float(first_step)
    else:
        enter = float(first_step)

    # Exit.
    next_step = last_step + 1
    if next_step <= 90 and next_step in step_to_pos:
        next_pos = step_to_pos[next_step]
        if not inside[next_pos]:
            lo, hi = 0.0, 1.0
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                if _overlap_area_at(boxes, region_poly, last_pos, next_pos, mid) > config.area_eps_m2:
                    lo = mid
                else:
                    hi = mid
            exit_step: float | None = last_step + 0.5 * (lo + hi)
        else:
            exit_step = float(last_step)
    else:
        exit_step = None
    return enter, exit_step


def _first_and_pet(
    enter_s: float | None,
    exit_s: float | None,
    enter_o: float | None,
    exit_o: float | None,
    dt: float = kinematics.DT,
) -> tuple[Literal["subject", "opponent"] | None, float | None]:
    # Passage order is based on arrival (first entry) into the conflict region;
    # when both arrive at the same step, the earlier exit breaks the tie.
    if enter_s is not None and enter_o is not None:
        if enter_s < enter_o - 1e-9:
            first: Literal["subject", "opponent"] | None = "subject"
        elif enter_o < enter_s - 1e-9:
            first = "opponent"
        elif exit_s is not None and exit_o is not None:
            if exit_s < exit_o:
                first = "subject"
            elif exit_o < exit_s:
                first = "opponent"
            else:
                first = "subject"
        else:
            first = "subject"
    elif enter_s is not None:
        first = "subject"
    elif enter_o is not None:
        first = "opponent"
    elif exit_s is not None:
        first = "subject"
    elif exit_o is not None:
        first = "opponent"
    else:
        first = None

    if first == "subject":
        if exit_s is not None and enter_o is not None:
            return first, float((enter_o - exit_s) * dt)
        return first, None
    if first == "opponent":
        if exit_o is not None and enter_s is not None:
            return first, float((enter_s - exit_o) * dt)
        return first, None
    return None, None


def _make_region_array(poly: Polygon) -> np.ndarray:
    return _polygon_to_array(poly)


# ---------------------------------------------------------------------------
# Time-condition check (spec 3.2)


def _agent_condition_array(
    interp: kinematics.InterpolationResult,
    agent: int,
    region_poly: Polygon,
    enter_step: float | None,
    exit_step: float | None,
    config: ConflictConfig,
    *,
    is_subject: bool,
) -> np.ndarray:
    """Per-step eligibility (spec 3.2) for one agent.

    ETA is distance / current speed and is treated as infinite when the speed
    is at or below ``eta_min_speed_mps`` (a stopped car), when moving away, or
    for a slow car before it resumes.  In that case the subject still qualifies
    through the 30 m distance rule (only before passing the region), and both
    sides can qualify through their actual observed arrival step (if they move
    again and reach the region within the respective 3 s / 6 s horizon).
    """
    n = interp.valid.shape[1]
    out = np.zeros(n, dtype=bool)
    valid = np.asarray(interp.valid[agent], dtype=bool)
    if not np.any(valid):
        return out
    steps = np.flatnonzero(valid)
    xy = np.asarray(interp.xy[agent, steps], dtype=np.float64)
    vel = np.asarray(interp.vel[agent, steps], dtype=np.float64)
    pts = shapely.points(xy)
    dist = np.asarray(shapely.distance(pts, region_poly), dtype=np.float64)
    centroid = region_poly.centroid
    cx, cy = float(centroid.x), float(centroid.y)
    speed = np.linalg.norm(vel, axis=1)
    dt = config.dt
    enter_time = None if enter_step is None else float(enter_step) * dt
    near_m = config.subject_near_distance_m
    max_eta = config.subject_max_eta_s if is_subject else config.opponent_max_eta_s
    eps = 1e-9

    inside = dist <= eps
    if enter_step is not None:
        upper = exit_step if exit_step is not None else 1e9
        inside |= (float(enter_step) - 1e-6 <= steps) & (steps <= upper)
    toward = (cx - xy[:, 0]) * vel[:, 0] + (cy - xy[:, 1]) * vel[:, 1] > 0.0
    eta = np.full(steps.shape, np.inf, dtype=np.float64)
    moving_toward = (speed > config.eta_min_speed_mps) & toward & ~inside
    eta[moving_toward] = dist[moving_toward] / speed[moving_toward]

    actual = np.full(steps.shape, np.inf, dtype=np.float64)
    if enter_time is not None:
        future = enter_time >= steps * dt - eps
        actual[future] = enter_time - steps[future] * dt

    cond = inside | (eta <= max_eta + eps) | (actual <= max_eta + eps)
    if is_subject:
        not_past = (
            np.ones(steps.shape, dtype=bool)
            if exit_step is None
            else steps <= float(exit_step) + eps
        )
        cond |= (dist <= near_m) & not_past
    out[steps[cond]] = True
    return out


def _both_condition_mask(
    interp: kinematics.InterpolationResult,
    subject: int,
    opponent: int,
    region_poly: Polygon,
    enter_s: float | None,
    exit_s: float | None,
    enter_o: float | None,
    exit_o: float | None,
    config: ConflictConfig,
) -> np.ndarray:
    cond_s = _agent_condition_array(
        interp,
        subject,
        region_poly,
        enter_s,
        exit_s,
        config,
        is_subject=True,
    )
    cond_o = _agent_condition_array(
        interp,
        opponent,
        region_poly,
        enter_o,
        exit_o,
        config,
        is_subject=False,
    )
    return (
        cond_s
        & cond_o
        & np.asarray(interp.valid[subject], dtype=bool)
        & np.asarray(interp.valid[opponent], dtype=bool)
    )


def _time_condition_holds(
    interp: kinematics.InterpolationResult,
    subject: int,
    opponent: int,
    region_poly: Polygon,
    enter_s: float | None,
    exit_s: float | None,
    enter_o: float | None,
    exit_o: float | None,
    config: ConflictConfig,
) -> bool:
    both = _both_condition_mask(
        interp, subject, opponent, region_poly, enter_s, exit_s, enter_o, exit_o, config
    )
    need = int(np.ceil(config.min_condition_duration_s / config.dt - 1e-9))
    if need <= 1:
        return bool(np.any(both))
    run = 0
    for val in both.tolist():
        if val:
            run += 1
            if run >= need:
                return True
        else:
            run = 0
    return False


# ---------------------------------------------------------------------------
# Kind classification


def _unit(vec: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-9:
        return None
    return vec / norm


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    cross = float(a[0] * b[1] - a[1] * b[0])
    dot = float(a[0] * b[0] + a[1] * b[1])
    return float(abs(np.arctan2(cross, dot)))


def _extract_points(path: Any) -> np.ndarray | None:
    if path is None:
        return None
    pts = getattr(path, "points", path)
    try:
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if arr.shape[0] < 1 or not np.all(np.isfinite(arr)):
        return None
    # Remove consecutive duplicates.
    if arr.shape[0] == 1:
        return arr
    keep = np.ones(arr.shape[0], dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(arr, axis=0), axis=1) > 1e-9
    arr = arr[keep]
    return arr if arr.shape[0] >= 1 else None


def _polyline_project(
    points: np.ndarray,
    target: np.ndarray,
) -> tuple[float, float]:
    """Return (arclength, distance) of closest point on polyline to target."""
    if points.shape[0] == 1:
        return 0.0, float(np.linalg.norm(points[0] - target))
    seg = np.diff(points, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    best_s = 0.0
    best_d = np.inf
    for k in range(len(seg)):
        l2 = float(seg_len[k] * seg_len[k])
        if l2 <= 1e-18:
            t = 0.0
        else:
            t = float((target - points[k]) @ seg[k]) / l2
            t = min(1.0, max(0.0, t))
        proj = points[k] + t * seg[k]
        d = float(np.linalg.norm(target - proj))
        if d < best_d:
            best_d = d
            best_s = float(cum[k] + t * seg_len[k])
    return best_s, best_d


def _polyline_sample(points: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray | None]:
    """Return position and unit tangent at arclength ``s`` (end-extrapolated)."""
    if points.shape[0] == 1:
        return points[0].copy(), None
    raw_seg = np.diff(points, axis=0)
    raw_len = np.linalg.norm(raw_seg, axis=1)
    keep = raw_len > 1e-9
    seg_idx = np.flatnonzero(keep)
    if seg_idx.size == 0:
        return points[0].copy(), None
    seg = raw_seg[keep]
    seg_len = raw_len[keep]
    # Rebuild the vertex sequence of the non-degenerate segments.
    vertex_idx = np.concatenate([seg_idx, [int(seg_idx[-1]) + 1]])
    pts = points[vertex_idx]
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if s <= 0.0:
        k = 0
        local = s
    elif s >= total:
        k = len(seg) - 1
        local = s - float(cum[k])
    else:
        k = int(np.searchsorted(cum, s, side="right") - 1)
        k = min(max(k, 0), len(seg) - 1)
        local = s - float(cum[k])
    tangent = _unit(seg[k])
    pos = pts[k] + seg[k] * (local / seg_len[k])
    return pos, tangent


def _average_direction(
    interp: kinematics.InterpolationResult,
    agent: int,
    start_step: float,
    end_step: float,
    config: ConflictConfig,
) -> np.ndarray | None:
    n = interp.valid.shape[1]
    lo = max(0, int(np.floor(start_step)))
    hi = min(n - 1, int(np.ceil(end_step)))
    if lo > hi:
        return None
    valid = np.asarray(interp.valid[agent], dtype=bool)
    acc = np.zeros(2, dtype=np.float64)
    used = 0
    for t in range(lo, hi + 1):
        if not valid[t]:
            continue
        if t < start_step - 1e-9 or t > end_step + 1e-9:
            continue
        vel = np.asarray(interp.vel[agent, t], dtype=np.float64)
        sp = float(np.linalg.norm(vel))
        if sp >= config.moving_speed_mps:
            acc += vel / sp
            used += 1
    if used:
        return _unit(acc)
    # Fallback: stored heading of valid samples in the window.
    for t in range(lo, hi + 1):
        if not valid[t]:
            continue
        h = float(interp.heading[agent, t])
        if np.isfinite(h):
            return np.array([np.cos(h), np.sin(h)], dtype=np.float64)
    return None


def _nearest_valid_step(
    interp: kinematics.InterpolationResult,
    agent: int,
    target_step: float,
    *,
    before: bool = False,
) -> int | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    if before:
        cand = valid[valid <= target_step + 1e-9]
        if cand.size:
            return int(cand[-1])
        return int(valid[0])
    closest = valid[np.argmin(np.abs(valid - target_step))]
    return int(closest)


@dataclass
class _ApproachInfo:
    pre_heading: np.ndarray | None
    post_heading: np.ndarray | None
    pre_position: np.ndarray | None
    pre_observed: bool = False
    post_observed: bool = False


def _first_valid_step(interp: kinematics.InterpolationResult, agent: int) -> int | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    return int(valid[0]) if valid.size else None


def _last_valid_step_for(
    interp: kinematics.InterpolationResult, agent: int
) -> int | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    return int(valid[-1]) if valid.size else None


def _approach_info(
    interp: kinematics.InterpolationResult,
    agent: int,
    enter_step: float | None,
    exit_step: float | None,
    region_poly: Polygon,
    fallback_points: np.ndarray | None,
    config: ConflictConfig,
) -> _ApproachInfo:
    dt = config.dt
    pre_heading: np.ndarray | None = None
    post_heading: np.ndarray | None = None
    pre_position: np.ndarray | None = None
    pre_observed = False
    post_observed = False
    first_valid = _first_valid_step(interp, agent)
    last_valid = _last_valid_step_for(interp, agent)

    if enter_step is not None:
        t_enter = float(enter_step)
        pre_heading = _average_direction(
            interp,
            agent,
            t_enter - config.pre_direction_end_s / dt,
            t_enter - config.pre_direction_start_s / dt,
            config,
        )
        if pre_heading is None:
            pre_heading = _average_direction(
                interp,
                agent,
                max(0.0, t_enter - config.pre_direction_end_s / dt),
                t_enter,
                config,
            )
        pre_observed = (
            first_valid is not None
            and t_enter > float(first_valid) + 1e-6
            and pre_heading is not None
        )
        target_pre = t_enter - config.pre_position_lookback_s / dt
        step_pre = _nearest_valid_step(interp, agent, target_pre, before=True)
        if step_pre is not None:
            pre_position = np.asarray(interp.xy[agent, step_pre], dtype=np.float64)

    if exit_step is not None:
        t_exit = float(exit_step)
        post_heading = _average_direction(
            interp,
            agent,
            t_exit + config.post_direction_start_s / dt,
            t_exit + config.post_direction_end_s / dt,
            config,
        )
        if post_heading is None:
            post_heading = _average_direction(
                interp,
                agent,
                t_exit,
                min(90.0, t_exit + config.post_direction_end_s / dt),
                config,
            )
        post_observed = (
            last_valid is not None
            and t_exit < float(last_valid) - 1e-6
            and post_heading is not None
        )
        if pre_heading is None and exit_step is not None:
            # Last resort for a vehicle already inside at the start.
            step = _nearest_valid_step(interp, agent, t_exit, before=True)
            if step is not None:
                pre_heading = _average_direction(interp, agent, step, step, config)
                if pre_heading is None:
                    h = float(interp.heading[agent, step])
                    if np.isfinite(h):
                        pre_heading = np.array([np.cos(h), np.sin(h)], dtype=np.float64)
    else:
        # Observation ended while the vehicle was still inside the region.
        valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
        if valid.size:
            last = int(valid[-1])
            post_heading = _average_direction(interp, agent, last, last, config)
            if post_heading is None:
                h = float(interp.heading[agent, last])
                if np.isfinite(h):
                    post_heading = np.array([np.cos(h), np.sin(h)], dtype=np.float64)
            post_observed = post_heading is not None

    # Fallback to supplied CandidatePath geometry for missing pieces.
    if fallback_points is not None and (
        pre_heading is None or post_heading is None or pre_position is None
    ):
        pts = np.asarray(fallback_points, dtype=np.float64).reshape(-1, 2)
        centroid = np.asarray([region_poly.centroid.x, region_poly.centroid.y], dtype=np.float64)
        s0, _ = _polyline_project(pts, centroid)
        if pre_heading is None:
            _, tan = _polyline_sample(pts, max(0.0, s0 - 1.0))
            pre_heading = tan
        if post_heading is None:
            _, tan = _polyline_sample(pts, s0 + 1.0)
            post_heading = tan
        if pre_position is None:
            pos, _ = _polyline_sample(pts, max(0.0, s0 - config.fallback_pre_distance_m))
            pre_position = pos

    return _ApproachInfo(
        pre_heading, post_heading, pre_position, pre_observed, post_observed
    )


def _unit_xy(xy: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] < 2:
        return None
    delta = arr[-1] - arr[0]
    return _unit(delta)


def _lane_heading_at_start(pts: np.ndarray) -> np.ndarray | None:
    for k in range(len(pts) - 1):
        d = pts[k + 1] - pts[k]
        u = _unit(d)
        if u is not None:
            return u
    return None


def _lane_heading_at_end(pts: np.ndarray) -> np.ndarray | None:
    for k in range(len(pts) - 2, -1, -1):
        d = pts[k + 1] - pts[k]
        u = _unit(d)
        if u is not None:
            return u
    return None


def _lane_map_for(scenario: Scenario, graph: Any) -> dict[int, Any]:
    if graph is not None:
        candidate = getattr(graph, "_lanes", None)
        if isinstance(candidate, dict) and candidate:
            return candidate
    return {int(k): v for k, v in scenario.map.lanes.items()}


def _lane_runs(track: Any) -> list[tuple[int, int, int]]:
    if track is None:
        return []
    seq = getattr(track, "sequence", None)
    out: list[tuple[int, int, int]] = []
    if seq:
        for item in seq:
            try:
                lid, a, b = item
                lid_i = int(lid)
                a_i, b_i = int(a), int(b)
            except (TypeError, ValueError):
                continue
            if lid_i >= 0 and b_i >= a_i:
                out.append((lid_i, a_i, b_i))
        if out:
            return out
    lane_arr = getattr(track, "lane_id", None)
    if lane_arr is None:
        return []
    arr = np.asarray(lane_arr).reshape(-1)
    start: int | None = None
    prev: int | None = None
    for step, value in enumerate(arr.tolist()):
        lid = int(value)
        if lid < 0:
            if prev is not None and start is not None:
                out.append((prev, start, step - 1))
                prev = None
                start = None
            continue
        if prev is None:
            prev, start = lid, step
        elif lid != prev:
            out.append((prev, start, step - 1))
            prev, start = lid, step
    if prev is not None and start is not None:
        out.append((prev, start, len(arr) - 1))
    return out


def _lane_continuous(
    lane_map: dict[int, Any],
    prev_lane: int,
    next_lane: int,
    config: ConflictConfig,
) -> bool:
    """True when prev_lane continues exactly into next_lane (same lane path).

    Map readers split a continuous lane into several lane segments; a segment
    chain with matching end/start geometry and a successor link is the same
    path, whereas a parallel lane change or a Y-merge is not.
    """
    if prev_lane == next_lane:
        return True
    a = lane_map.get(int(prev_lane))
    b = lane_map.get(int(next_lane))
    if a is None or b is None:
        return False
    if int(next_lane) not in {int(v) for v in a.exit_lanes}:
        return False
    pa = np.asarray(a.centerline, dtype=np.float64).reshape(-1, 2)
    pb = np.asarray(b.centerline, dtype=np.float64).reshape(-1, 2)
    if pa.shape[0] < 1 or pb.shape[0] < 1:
        return False
    gap = float(np.linalg.norm(pa[-1] - pb[0]))
    if gap > config.lane_continuity_max_gap_m:
        return False
    ha = _lane_heading_at_end(pa)
    hb = _lane_heading_at_start(pb)
    return not (
        ha is not None
        and hb is not None
        and _angle_between(ha, hb) > config.lane_continuity_max_angle_rad
    )


def _lane_pred_count(lane_map: dict[int, Any], lane_id: int) -> int:
    lane = lane_map.get(int(lane_id))
    if lane is None:
        return 0
    return len(
        {
            int(v)
            for v in lane.entry_lanes
            if int(v) in lane_map and int(v) != int(lane_id)
        }
    )


def _chain_back(
    lane_map: dict[int, Any],
    runs: list[tuple[int, int, int]],
    idx: int,
    config: ConflictConfig,
    *,
    accept_previous: bool = False,
) -> tuple[list[int], int | None, bool]:
    """Return (continuous chain ending at idx, immediate predecessor, changed)."""
    chain = [runs[idx][0]]
    changed = False
    incoming: int | None = None
    j = idx - 1
    accepted = False
    while j >= 0:
        p = runs[j][0]
        c = chain[0]
        if p == c:
            j -= 1
            continue
        if (accept_previous and not accepted) or _lane_continuous(
            lane_map, p, c, config
        ):
            chain.insert(0, p)
            accepted = False
            j -= 1
        else:
            changed = True
            incoming = p
            break
    return chain, incoming, changed


def _classify_same_direction_lanes(
    track_s: Any,
    track_o: Any,
    lane_map: dict[int, Any],
    region_poly: Polygon,
    enter_s: float | None,
    enter_o: float | None,
    config: ConflictConfig,
) -> tuple[ConflictKind, bool] | None:
    runs_s = _lane_runs(track_s)
    runs_o = _lane_runs(track_o)
    if not runs_s or not runs_o:
        return None
    shared = {r[0] for r in runs_s} & {r[0] for r in runs_o}
    if not shared:
        return None
    centroid = np.asarray([region_poly.centroid.x, region_poly.centroid.y], dtype=np.float64)
    ref_enter = None
    if enter_s is not None and enter_o is not None:
        ref_enter = 0.5 * (float(enter_s) + float(enter_o))
    elif enter_s is not None:
        ref_enter = float(enter_s)
    elif enter_o is not None:
        ref_enter = float(enter_o)

    lane_points_cache: dict[int, np.ndarray | None] = {}

    def lane_distance(lid: int) -> float:
        if lid not in lane_points_cache:
            lane = lane_map.get(int(lid))
            if lane is None:
                lane_points_cache[lid] = None
            else:
                lane_points_cache[lid] = np.asarray(
                    lane.centerline, dtype=np.float64
                ).reshape(-1, 2)
        pts = lane_points_cache[lid]
        if pts is None or pts.shape[0] == 0:
            return 1e9
        # Coarse distance to lane midpoint/vertices.
        if pts.shape[0] == 1:
            return float(np.linalg.norm(pts[0] - centroid))
        _, d = _polyline_project(pts, centroid)
        return d

    best: tuple[tuple[float, ...], int, int] | None = None
    for i, (lid, a_s, b_s) in enumerate(runs_s):
        if lid not in shared:
            continue
        for j, (lid_o, a_o, b_o) in enumerate(runs_o):
            if lid_o != lid:
                continue
            overlap = min(b_s, b_o) - max(a_s, a_o)
            if overlap > 0:
                # Prefer lanes where both actually travel together, and the
                # earliest such shared lane along the routes.
                joint_time = float(max(a_s, a_o))
                score: tuple[float, ...] = (0.0, joint_time, lane_distance(lid), i, j)
            else:
                gap = float(max(a_s, a_o) - min(b_s, b_o))
                if ref_enter is not None:
                    time_dist = abs(0.5 * (a_s + b_s + a_o + b_o) - ref_enter)
                else:
                    time_dist = abs(0.5 * (a_s + b_s + a_o + b_o) - 45.0)
                score = (1.0, gap, time_dist, lane_distance(lid), i, j)
            if best is None or score < best[0]:
                best = (score, i, j)
    if best is None:
        return None
    _, i_best, j_best = best
    chain_s, incoming_s, changed_s = _chain_back(
        lane_map, runs_s, i_best, config
    )
    chain_o, incoming_o, changed_o = _chain_back(
        lane_map, runs_o, j_best, config
    )

    if changed_s and changed_o and incoming_s == incoming_o:
        # Both changed into the shared lane from the same previous lane: they
        # were on the same path before as well (e.g. successive lane changes).
        chain_s, _, _ = _chain_back(
            lane_map, runs_s, i_best, config, accept_previous=True
        )
        chain_o, _, _ = _chain_back(
            lane_map, runs_o, j_best, config, accept_previous=True
        )
        changed_s = changed_o = False
    if changed_s or changed_o:
        # At least one agent came from a different lane/approach into the
        # shared lane: a merge or lane change, not simple following.
        return ConflictKind.MERGING, True

    # Compare continuous upstream chains ending at the shared lane.
    k = 0
    while (
        k < len(chain_s)
        and k < len(chain_o)
        and chain_s[-1 - k] == chain_o[-1 - k]
    ):
        k += 1
    if k == min(len(chain_s), len(chain_o)):
        # One chain is a suffix of the other (or they are equal).  This is the
        # same lane path unless the shorter chain starts at a Y-merge lane
        # and the longer chain arrives through one of several predecessors.
        if len(chain_s) != len(chain_o):
            shorter = chain_s if len(chain_s) < len(chain_o) else chain_o
            junction_lane = shorter[0]
            if _lane_pred_count(lane_map, junction_lane) > 1:
                # The shorter side started downstream of a merge junction, so its
                # upstream branch was not observed. Any merge happened before the
                # observation; what is visible is one vehicle behind the other.
                return ConflictKind.FOLLOWING, False
        return ConflictKind.FOLLOWING, True
    # Different upstream branches joined at the shared lane: merging.
    return ConflictKind.MERGING, True


def _fallback_same_direction_kind(
    interp: kinematics.InterpolationResult,
    subject: int,
    opponent: int,
    info_s: _ApproachInfo,
    info_o: _ApproachInfo,
    config: ConflictConfig,
) -> tuple[ConflictKind, bool]:
    """Same-direction classification without lane information."""
    lateral = None
    if info_s.pre_position is not None and info_o.pre_position is not None:
        rel = info_o.pre_position - info_s.pre_position
        if info_s.pre_heading is not None:
            lateral = float(
                abs(
                    info_s.pre_heading[0] * rel[1]
                    - info_s.pre_heading[1] * rel[0]
                )
            )
    if lateral is not None and lateral < config.fallback_lateral_m:
        confident = bool(info_s.pre_observed and info_o.pre_observed)
        return ConflictKind.FOLLOWING, confident
    # Check simultaneous observed lateral separation.  Vehicles already in the
    # region at observation start have no "before" window, but side-by-side
    # observation still distinguishes same-lane following from a lane change.
    valid_s = np.asarray(interp.valid[subject], dtype=bool)
    valid_o = np.asarray(interp.valid[opponent], dtype=bool)
    both = np.flatnonzero(valid_s & valid_o)
    if both.size >= config.fallback_min_simultaneous_steps:
        lateral_vals: list[float] = []
        heading_s = info_s.pre_heading
        for step in both.tolist():
            p_s = np.asarray(interp.xy[subject, step], dtype=np.float64)
            p_o = np.asarray(interp.xy[opponent, step], dtype=np.float64)
            vel = np.asarray(interp.vel[subject, step], dtype=np.float64)
            u = _unit(vel)
            if u is None and heading_s is not None:
                u = heading_s
            if u is None:
                continue
            rel = p_o - p_s
            lateral_vals.append(float(abs(u[0] * rel[1] - u[1] * rel[0])))
        if lateral_vals:
            arr = np.asarray(lateral_vals, dtype=np.float64)
            # Use the early part to see whether they approached from separate
            # lateral positions; median avoids single noisy poses.
            early = arr[: max(1, min(len(arr), 10))]
            if float(np.median(early)) < config.fallback_lateral_m:
                return ConflictKind.FOLLOWING, True
            if float(np.median(arr)) >= config.fallback_lateral_m:
                return ConflictKind.MERGING, True
    if lateral is not None:
        return ConflictKind.MERGING, bool(info_s.pre_observed and info_o.pre_observed)
    # No usable positions/directions: cannot separate the two cases.
    return ConflictKind.MERGING, bool(
        info_s.pre_observed and info_o.pre_observed
    )


def _classify_kind(
    interp: kinematics.InterpolationResult,
    subject: int,
    opponent: int,
    region_poly: Polygon,
    enter_s: float | None,
    exit_s: float | None,
    enter_o: float | None,
    exit_o: float | None,
    fallback_s: np.ndarray | None,
    fallback_o: np.ndarray | None,
    config: ConflictConfig,
    *,
    lane_track_s: Any | None = None,
    lane_track_o: Any | None = None,
    lane_map: dict[int, Any] | None = None,
) -> tuple[ConflictKind, bool]:
    info_s = _approach_info(
        interp, subject, enter_s, exit_s, region_poly, fallback_s, config
    )
    info_o = _approach_info(
        interp, opponent, enter_o, exit_o, region_poly, fallback_o, config
    )
    pre_s, post_s = info_s.pre_heading, info_s.post_heading
    pre_o, post_o = info_o.pre_heading, info_o.post_heading
    if pre_s is None or pre_o is None or post_s is None or post_o is None:
        return ConflictKind.OTHER, False

    before_angle = _angle_between(pre_s, pre_o)
    after_angle = _angle_between(post_s, post_o)

    before_opposite = before_angle > config.heading_opposite_rad
    after_opposite = after_angle > config.heading_opposite_rad
    after_same_heading = after_angle < config.heading_same_rad

    if before_opposite and after_opposite:
        return ConflictKind.ONCOMING, bool(
            info_s.pre_observed and info_o.pre_observed
        )
    lateral = None
    if info_s.pre_position is not None and info_o.pre_position is not None:
        rel = info_o.pre_position - info_s.pre_position
        lateral = float(abs(pre_s[0] * rel[1] - pre_s[1] * rel[0]))
    before_same_heading = before_angle < config.heading_same_rad
    before_same_column = (
        before_same_heading
        and lateral is not None
        and lateral < config.same_column_lateral_m
    )

    if after_same_heading:
        # Same direction after the region: decide FOLLOWING versus MERGING
        # from the lane routes when available, otherwise from lateral motion.
        if lane_map is not None:
            lane_result = _classify_same_direction_lanes(
                lane_track_s,
                lane_track_o,
                lane_map,
                region_poly,
                enter_s,
                enter_o,
                config,
            )
            if lane_result is not None:
                return lane_result
        if before_same_column:
            return ConflictKind.FOLLOWING, bool(
                info_s.pre_observed and info_o.pre_observed
            )
        return _fallback_same_direction_kind(
            interp, subject, opponent, info_s, info_o, config
        )
    if before_same_column:
        return ConflictKind.FOLLOWING, bool(
            info_s.pre_observed and info_o.pre_observed
        )
    if before_opposite:
        # e.g. oncoming straight vehicle versus a turning vehicle
        return ConflictKind.CROSSING, bool(
            info_s.pre_observed and info_o.pre_observed
        )
    if (
        config.heading_same_rad <= before_angle <= config.heading_opposite_rad
        or config.heading_same_rad <= after_angle <= config.heading_opposite_rad
    ):
        return ConflictKind.CROSSING, bool(
            info_s.pre_observed and info_o.pre_observed
        )
    return ConflictKind.OTHER, bool(info_s.pre_observed and info_o.pre_observed)


def _motion_direction(
    interp: kinematics.InterpolationResult,
    agent: int,
    ref_step: float | None,
    config: ConflictConfig,
    fallback_points: np.ndarray | None = None,
) -> np.ndarray | None:
    """Unit direction of travel of ``agent`` near ``ref_step``."""
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    ref = float(valid[0]) if ref_step is None else float(ref_step)
    dt = config.dt
    lo = ref - 1.0 / dt
    hi = ref + 2.0 / dt
    acc = np.zeros(2, dtype=np.float64)
    used = 0
    for step in valid.tolist():
        if step < lo - 1e-9 or step > hi + 1e-9:
            continue
        vel = np.asarray(interp.vel[agent, step], dtype=np.float64)
        sp = float(np.linalg.norm(vel))
        if sp >= config.moving_speed_mps:
            acc += vel / sp
            used += 1
    if used:
        u = _unit(acc)
        if u is not None:
            return u
    nearest = int(valid[np.argmin(np.abs(valid - ref))])
    h = float(interp.heading[agent, nearest])
    if np.isfinite(h):
        return np.array([np.cos(h), np.sin(h)], dtype=np.float64)
    if fallback_points is not None:
        pts = _extract_points(fallback_points)
        if pts is not None and pts.shape[0] >= 2:
            return _lane_heading_at_start(pts)
    return None


def _observed_runs_linestrings(
    interp: kinematics.InterpolationResult, agent: int
) -> list[LineString]:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size < 2:
        return []
    lines: list[LineString] = []
    start = 0
    for k in range(1, valid.size + 1):
        if k == valid.size or valid[k] != valid[k - 1] + 1:
            run = valid[start:k]
            if run.size >= 2:
                pts = np.asarray(interp.xy[agent, run], dtype=np.float64)
                keep = np.ones(pts.shape[0], dtype=bool)
                keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9
                pts = pts[keep]
                if pts.shape[0] >= 2:
                    lines.append(LineString(pts))
            start = k
    return lines


def _trajectory_join_point(
    interp: kinematics.InterpolationResult,
    agent_a: int,
    agent_b: int,
    poly: Polygon,
    direction: np.ndarray,
    config: ConflictConfig,
) -> np.ndarray | None:
    """Earliest point where the two observed centerlines meet near ``poly``."""
    u = _unit(np.asarray(direction, dtype=np.float64))
    if u is None:
        return None
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)
    p_min = float(np.min(coords @ u))
    p_max = float(np.max(coords @ u))
    lines_a = _observed_runs_linestrings(interp, agent_a)
    lines_b = _observed_runs_linestrings(interp, agent_b)
    if not lines_a or not lines_b:
        return None
    tol = config.same_path_join_point_tol_m

    def collect(points_lines: list[LineString], target_lines: list[LineString]) -> list[np.ndarray]:
        found: list[np.ndarray] = []
        for line in points_lines:
            for pt in np.asarray(line.coords, dtype=np.float64):
                if not np.isfinite(pt).all():
                    continue
                p_val = float(pt @ u)
                if p_val < p_min - 1.0 or p_val > p_max + 1.0:
                    continue
                if poly.distance(Point(float(pt[0]), float(pt[1]))) > 1.0:
                    continue
                point = Point(float(pt[0]), float(pt[1]))
                if any(target_line.distance(point) <= tol for target_line in target_lines):
                    found.append(pt)
        return found

    candidates = collect(lines_a, lines_b) + collect(lines_b, lines_a)
    if not candidates:
        return None
    return min(candidates, key=lambda pt: float(pt @ u))


def _restrict_same_path_region(
    poly: Polygon,
    direction: np.ndarray | None,
    max_length_m: float,
    config: ConflictConfig,
    *,
    min_area_m2: float = 0.0,
    join_point: np.ndarray | None = None,
    join_shift_min_m: float = 0.0,
) -> Polygon:
    """Clip a FOLLOWING/MERGING region to a short slice at its upstream end.

    The slice keeps the full cross-section of the conflict region and limits
    its extent along ``direction`` to roughly one vehicle length, so the exit
    time reflects the leading vehicle's rear clearing the join point rather
    than the end of a long shared lane.
    """
    if direction is None or max_length_m <= 0.0:
        return poly
    u = _unit(np.asarray(direction, dtype=np.float64))
    if u is None:
        return poly
    v = np.array([-u[1], u[0]], dtype=np.float64)
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)
    p = coords @ u
    q = coords @ v
    p_min = float(np.min(p))
    p_max = float(np.max(p))
    q_min = float(np.min(q))
    q_max = float(np.max(q))
    p_start = p_min
    if join_point is not None:
        p_join = float(np.asarray(join_point, dtype=np.float64).reshape(2) @ u)
        if p_join > p_min + join_shift_min_m:
            p_start = max(p_min, p_join - 0.5 * config.same_path_region_length_m)
    span = p_max - p_start
    if span <= config.same_path_region_length_m + 1e-6:
        return poly
    q_lo = q_min - 1.0
    q_hi = q_max + 1.0
    lengths: list[float] = []
    length = config.same_path_region_length_m
    cap = max(float(max_length_m), config.same_path_region_length_m)
    while length < cap - 1e-9:
        lengths.append(length)
        length *= 2.0
    lengths.append(cap)
    best: Polygon | None = None
    for length in lengths:
        p_hi = p_start + min(length, span)
        corners = np.array(
            [
                p_start * u + q_lo * v,
                p_hi * u + q_lo * v,
                p_hi * u + q_hi * v,
                p_start * u + q_hi * v,
            ],
            dtype=np.float64,
        )
        clipped = poly.intersection(Polygon(corners))
        candidate = _largest_polygon(shapely.make_valid(clipped))
        if candidate is None or candidate.area <= config.area_eps_m2:
            continue
        best = candidate
        if candidate.area >= min_area_m2 or min_area_m2 <= 0.0:
            return candidate
        if p_hi >= p_max - 1e-9:
            break
    return best if best is not None else poly


# ---------------------------------------------------------------------------
# Potential conflicts from CandidatePath sweeps


def _sweep_endpoint_extension(points: np.ndarray, half_l: float) -> np.ndarray | None:
    if points.shape[0] < 2:
        return None
    seg = np.diff(points, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    keep = lens > 1e-9
    if not np.any(keep):
        return None
    first_k = int(np.flatnonzero(keep)[0])
    last_k = int(np.flatnonzero(keep)[-1])
    u0 = seg[first_k] / lens[first_k]
    u1 = seg[last_k] / lens[last_k]
    out = points.copy()
    out[0] = points[0] - u0 * half_l
    out[-1] = points[-1] + u1 * half_l
    return out


def _path_sweep(
    points: np.ndarray,
    half_l: float,
    half_w: float,
    config: ConflictConfig,
) -> Polygon | None:
    extended = _sweep_endpoint_extension(points, half_l)
    if extended is None:
        return None
    line = LineString(extended)
    if line.is_empty:
        return None
    geom = line.buffer(
        half_w,
        cap_style="flat",
        join_style="round",
        quad_segs=config.path_buffer_quad_segs,
    )
    return _largest_polygon(geom)


def _observed_sweep(
    interp: kinematics.InterpolationResult,
    agent: int,
    half_l: float,
    half_w: float,
    config: ConflictConfig,
) -> Any | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    polys: list[Any] = []
    # Split into contiguous runs so long gaps are never bridged.
    run_start = 0
    for k in range(1, valid.size + 1):
        if k == valid.size or valid[k] != valid[k - 1] + 1:
            run = valid[run_start:k]
            if run.size == 1:
                t = int(run[0])
                xy = np.asarray(interp.xy[agent, t], dtype=np.float64)
                h = float(interp.heading[agent, t])
                polys.append(_box_at_pose(xy, h, half_l, half_w))
            else:
                pts = np.asarray(interp.xy[agent, run], dtype=np.float64)
                poly = _path_sweep(pts, half_l, half_w, config)
                if poly is not None:
                    polys.append(poly)
            run_start = k
    if not polys:
        return None
    return shapely.union_all(polys)


@dataclass
class _PathOption:
    points: np.ndarray
    lane_ids: list[int]
    source: str | None


@dataclass
class _RouteSweep:
    points: np.ndarray | None
    geom: Any
    bounds: tuple[float, float, float, float]
    lane_ids: list[int] | None = None


@dataclass
class _AgentRouteEntry:
    supplied_id: int
    last_step: int
    options: list[_PathOption]
    obs_bbox: tuple[float, float, float, float] | None
    supplied: Any = None
    option_bboxes: list[tuple[float, float, float, float] | None] = field(
        default_factory=list
    )
    routes: list[_RouteSweep] | None = None


def _bounds_of_points(points: np.ndarray, margin: float) -> tuple[float, float, float, float]:
    return (
        float(np.min(points[:, 0]) - margin),
        float(np.min(points[:, 1]) - margin),
        float(np.max(points[:, 0]) + margin),
        float(np.max(points[:, 1]) + margin),
    )


def _bounds_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _options_from_supplied(supplied: Any) -> list[_PathOption]:
    result: list[_PathOption] = []
    if not supplied:
        return result
    for path in supplied:
        pts = _extract_points(path)
        if pts is not None and pts.shape[0] >= 2:
            lane_ids = [int(v) for v in (getattr(path, "lane_ids", None) or [])]
            source = getattr(path, "source", None)
            result.append(_PathOption(pts, lane_ids, None if source is None else str(source)))
    return result


def _path_options(paths: PathProvider, agent: int, t: int) -> list[_PathOption]:
    try:
        supplied = paths(agent, t)
    except (KeyError, IndexError):
        return []
    return _options_from_supplied(supplied)


def _path_candidates(paths: PathProvider, agent: int, t: int) -> list[np.ndarray]:
    return [opt.points for opt in _path_options(paths, agent, t)]


def _last_valid_step(interp: kinematics.InterpolationResult, agent: int) -> int | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    return int(valid[-1])


_ROUTE_CACHE: dict[
    int, tuple[weakref.ReferenceType[Any], float, dict[Any, _AgentRouteEntry]]
] = {}


def _route_cache_for(
    scenario: Scenario, config: ConflictConfig
) -> dict[Any, _AgentRouteEntry]:
    key = id(scenario)
    cached = _ROUTE_CACHE.get(key)
    if cached is not None and cached[0]() is scenario and cached[1] == config.max_gap_s:
        return cached[2]
    cache: dict[Any, _AgentRouteEntry] = {}

    def _cleanup(ref: weakref.ReferenceType[Any], cache_key: int = key) -> None:
        current = _ROUTE_CACHE.get(cache_key)
        if current is not None and current[0] is ref:
            _ROUTE_CACHE.pop(cache_key, None)

    try:
        ref = weakref.ref(scenario, _cleanup)
    except TypeError:  # pragma: no cover - defensive
        return cache
    _ROUTE_CACHE[key] = (ref, config.max_gap_s, cache)
    return cache


def _provider_key(paths: PathProvider) -> tuple[int, int | None, int | None]:
    owner = getattr(paths, "__self__", None)
    func = getattr(paths, "__func__", None)
    if owner is not None:
        return (
            id(owner),
            id(func) if func is not None else None,
            id(type(owner)),
        )
    return (id(paths), None, None)


def _observed_bbox(
    interp: kinematics.InterpolationResult,
    agent: int,
    half_l: float,
    half_w: float,
) -> tuple[float, float, float, float] | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    xy = np.asarray(interp.xy[agent, valid], dtype=np.float64)
    margin = half_l + half_w + 1e-3
    return (
        float(np.min(xy[:, 0]) - margin),
        float(np.min(xy[:, 1]) - margin),
        float(np.max(xy[:, 0]) + margin),
        float(np.max(xy[:, 1]) + margin),
    )


def _points_sweep_bbox(
    points: np.ndarray,
    half_l: float,
    half_w: float,
) -> tuple[float, float, float, float] | None:
    extended = _sweep_endpoint_extension(points, half_l)
    if extended is None:
        return None
    margin = half_w + 1e-3
    return (
        float(np.min(extended[:, 0]) - margin),
        float(np.min(extended[:, 1]) - margin),
        float(np.max(extended[:, 0]) + margin),
        float(np.max(extended[:, 1]) + margin),
    )


def _observed_end_direction(
    interp: kinematics.InterpolationResult, agent: int, last_step: int
) -> np.ndarray | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size >= 2:
        recent = valid[-min(5, int(valid.size)) :]
        disp = np.asarray(interp.xy[agent, int(recent[-1])], dtype=np.float64) - np.asarray(
            interp.xy[agent, int(recent[0])], dtype=np.float64
        )
        if float(np.linalg.norm(disp)) >= 0.05:
            u = _unit(disp)
            if u is not None:
                return u
    heading = float(interp.heading[agent, int(last_step)])
    if np.isfinite(heading):
        return np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    return None


def _option_plausible(
    option: _PathOption,
    direction: np.ndarray | None,
    config: ConflictConfig,
) -> bool:
    if direction is None or option.points.shape[0] < 2:
        return True
    u = _unit(np.asarray(direction, dtype=np.float64))
    if u is None:
        return True
    delta = option.points[1] - option.points[0]
    lateral = abs(float(u[0] * delta[1] - u[1] * delta[0]))
    if lateral > config.path_start_max_lateral_m:
        return False
    # Direction of the path a few metres along (skipping the initial lateral
    # projection to the lane centreline).
    if option.source == "straight" or option.points.shape[0] < 3:
        path_dir = _unit(delta)
    else:
        base = option.points[1]
        offsets = np.linalg.norm(option.points[1:] - base, axis=1)
        if float(np.max(offsets)) >= 1.5:
            k = 1 + int(np.argmax(offsets >= 1.5))
        else:
            k = option.points.shape[0] - 1
        path_dir = _unit(option.points[k] - base)
    if path_dir is not None:
        cos_angle = float(u[0] * path_dir[0] + u[1] * path_dir[1])
        if cos_angle < np.cos(config.path_start_max_back_angle_rad):
            return False
    return True


def _get_agent_route_entry(
    interp: kinematics.InterpolationResult,
    agent: int,
    paths: PathProvider,
    config: ConflictConfig,
    cache: dict[Any, _AgentRouteEntry],
    half_l: float,
    half_w: float,
) -> _AgentRouteEntry | None:
    last_step = _last_valid_step(interp, agent)
    if last_step is None:
        return None
    try:
        supplied = paths(agent, last_step)
    except (KeyError, IndexError):
        supplied = []
    key = (
        _provider_key(paths),
        int(agent),
        round(float(half_l), 6),
        round(float(half_w), 6),
        int(config.path_buffer_quad_segs),
        float(config.path_start_max_lateral_m),
        float(config.path_start_max_back_angle_rad),
    )
    cached = cache.get(key)
    if (
        cached is not None
        and cached.last_step == last_step
        and cached.supplied is supplied
        and cached.supplied_id == id(supplied)
    ):
        return cached
    direction = _observed_end_direction(interp, agent, last_step)
    options = [
        option
        for option in _options_from_supplied(supplied)
        if _option_plausible(option, direction, config)
    ]
    entry = _AgentRouteEntry(
        supplied_id=id(supplied),
        last_step=last_step,
        options=options,
        obs_bbox=_observed_bbox(interp, agent, half_l, half_w),
        supplied=supplied,
        option_bboxes=[
            _points_sweep_bbox(option.points, half_l, half_w)
            for option in options
        ],
    )
    cache[key] = entry
    return entry


def _ensure_entry_routes(
    entry: _AgentRouteEntry,
    interp: kinematics.InterpolationResult,
    agent: int,
    config: ConflictConfig,
    half_l: float,
    half_w: float,
) -> list[_RouteSweep]:
    if entry.routes is not None:
        return entry.routes
    obs = _observed_sweep(interp, agent, half_l, half_w, config)
    routes: list[_RouteSweep] = []
    if not entry.options:
        if obs is not None:
            b = obs.bounds
            routes.append(
                _RouteSweep(
                    None,
                    obs,
                    (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    None,
                )
            )
    else:
        for option in entry.options:
            p_sweep = _path_sweep(option.points, half_l, half_w, config)
            if p_sweep is None:
                continue
            geom = p_sweep if obs is None else shapely.union_all([obs, p_sweep])
            geom = _largest_polygon_if_needed(geom)
            if geom is None:
                continue
            b = geom.bounds
            routes.append(
                _RouteSweep(
                    option.points,
                    geom,
                    (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    option.lane_ids,
                )
            )
    entry.routes = routes
    return routes


def _entry_overlaps_bounds(
    entry: _AgentRouteEntry, bounds_list: list[tuple[float, float, float, float]]
) -> bool:
    bboxes: list[tuple[float, float, float, float]] = []
    if entry.obs_bbox is not None:
        bboxes.append(entry.obs_bbox)
    bboxes.extend(bb for bb in entry.option_bboxes if bb is not None)
    if not bboxes:
        return False
    return any(
        _bounds_overlap(bb, bounds) for bb in bboxes for bounds in bounds_list
    )


def _subject_route_sweeps(
    interp: kinematics.InterpolationResult,
    scenario: Scenario,
    subject: int,
    paths: PathProvider,
    config: ConflictConfig,
    boxes_s: _Boxes,
    route_cache: dict[Any, _AgentRouteEntry] | None = None,
) -> list[_RouteSweep]:
    del scenario
    half_l, half_w = boxes_s.half_l, boxes_s.half_w
    if route_cache is None:
        route_cache = {}
    entry = _get_agent_route_entry(
        interp, subject, paths, config, route_cache, half_l, half_w
    )
    if entry is None:
        return []
    return _ensure_entry_routes(entry, interp, subject, config, half_l, half_w)


def _largest_polygon_if_needed(geom: Any) -> Any | None:
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom
    parts = [p for p in shapely.get_parts(geom) if isinstance(p, Polygon) and p.area > 0]
    if not parts:
        return None
    return shapely.union_all(parts)


def _bbox_distance_to_points(
    bounds: tuple[float, float, float, float], xy: np.ndarray
) -> float:
    dx = np.maximum(np.maximum(bounds[0] - xy[:, 0], 0.0), xy[:, 0] - bounds[2])
    dy = np.maximum(np.maximum(bounds[1] - xy[:, 1], 0.0), xy[:, 1] - bounds[3])
    return float(np.min(np.hypot(dx, dy)))


def _track_for(
    lane_tracks: Callable[[int], Any] | None, agent: int
) -> Any | None:
    if lane_tracks is None:
        return None
    try:
        return lane_tracks(int(agent))
    except (KeyError, IndexError, ValueError):
        return None


def _find_potential(
    interp: kinematics.InterpolationResult,
    scenario: Scenario,
    subject: int,
    opponent: int,
    paths: PathProvider,
    config: ConflictConfig,
    subject_routes: list[_RouteSweep],
    boxes_s: _Boxes,
    boxes_o: _Boxes,
    s_geoms: np.ndarray,
    o_geoms: np.ndarray,
    *,
    route_cache: dict[Any, _AgentRouteEntry] | None = None,
    lane_tracks: Callable[[int], Any] | None = None,
    lane_map: dict[int, Any] | None = None,
) -> Conflict | None:
    if not subject_routes:
        return None
    half_l_o, half_w_o = boxes_o.half_l, boxes_o.half_w
    if route_cache is None:
        route_cache = {}
    entry = _get_agent_route_entry(
        interp, opponent, paths, config, route_cache, half_l_o, half_w_o
    )
    if entry is None:
        return None
    subject_bounds = [r.bounds for r in subject_routes]
    if not _entry_overlaps_bounds(entry, subject_bounds):
        return None
    all_opp_routes = _ensure_entry_routes(
        entry, interp, opponent, config, half_l_o, half_w_o
    )
    opp_routes = [
        route
        for route in all_opp_routes
        if any(_bounds_overlap(route.bounds, bounds) for bounds in subject_bounds)
    ]
    if not opp_routes:
        return None

    def _distinct_lane_keys(routes: list[_RouteSweep]) -> set[tuple[int, ...] | None]:
        keys: set[tuple[int, ...] | None] = set()
        for route in routes:
            if route.points is None:
                keys.add(None)
            else:
                keys.add(tuple(route.lane_ids or []))
        return keys

    path_ambiguous = (
        len(_distinct_lane_keys(subject_routes)) > 1
        or len(_distinct_lane_keys(opp_routes)) > 1
    )

    last_valid_s = _last_valid_step(interp, subject)
    last_xy_s = (
        np.asarray(interp.xy[subject, last_valid_s], dtype=np.float64)
        if last_valid_s is not None
        else np.zeros(2, dtype=np.float64)
    )
    valid_s = np.flatnonzero(np.asarray(interp.valid[subject], dtype=bool))
    valid_o = np.flatnonzero(np.asarray(interp.valid[opponent], dtype=bool))
    xy_s = np.asarray(interp.xy[subject, valid_s], dtype=np.float64)
    xy_o = np.asarray(interp.xy[opponent, valid_o], dtype=np.float64)
    vel_s = np.asarray(interp.vel[subject, valid_s], dtype=np.float64)
    vel_o = np.asarray(interp.vel[opponent, valid_o], dtype=np.float64)
    max_speed_s = float(np.max(np.linalg.norm(vel_s, axis=1))) if vel_s.size else 0.0
    max_speed_o = float(np.max(np.linalg.norm(vel_o, axis=1))) if vel_o.size else 0.0
    reach_s = max(
        config.subject_near_distance_m,
        max_speed_s * config.subject_max_eta_s,
        float(np.hypot(boxes_s.half_l, boxes_s.half_w)),
    )
    reach_o = max(
        max_speed_o * config.opponent_max_eta_s,
        float(np.hypot(boxes_o.half_l, boxes_o.half_w)),
    )
    candidate_pairs: list[tuple[float, Polygon, _RouteSweep, _RouteSweep]] = []
    for sr in subject_routes:
        for opp_route in opp_routes:
            if not _bounds_overlap(sr.bounds, opp_route.bounds):
                continue
            if sr.points is None and opp_route.points is None:
                # No CandidatePath extension on either side is available.
                continue
            overlap_bounds = (
                max(sr.bounds[0], opp_route.bounds[0]),
                max(sr.bounds[1], opp_route.bounds[1]),
                min(sr.bounds[2], opp_route.bounds[2]),
                min(sr.bounds[3], opp_route.bounds[3]),
            )
            if _bbox_distance_to_points(overlap_bounds, xy_s) > reach_s:
                continue
            if _bbox_distance_to_points(overlap_bounds, xy_o) > reach_o:
                continue
            region = sr.geom.intersection(opp_route.geom)
            poly = _largest_polygon(shapely.make_valid(region))
            if poly is None or poly.area < config.potential_region_min_area_m2:
                continue
            pb = poly.bounds
            if _bbox_distance_to_points(pb, xy_s) > reach_s:
                continue
            if _bbox_distance_to_points(pb, xy_o) > reach_o:
                continue
            score = float(poly.distance(Point(last_xy_s)))
            candidate_pairs.append((score, poly, sr, opp_route))
    if not candidate_pairs:
        return None
    candidate_pairs.sort(key=lambda item: item[0])

    for _, poly, sr, opp_route in candidate_pairs:
        enter_s, exit_s = _region_interval(boxes_s, s_geoms, poly, config)
        enter_o, exit_o = _region_interval(boxes_o, o_geoms, poly, config)
        if not _time_condition_holds(
            interp, subject, opponent, poly, enter_s, exit_s, enter_o, exit_o, config
        ):
            continue
        first, pet = _first_and_pet(enter_s, exit_s, enter_o, exit_o, config.dt)
        lane_track_s = _track_for(lane_tracks, subject)
        lane_track_o = _track_for(lane_tracks, opponent)
        kind, confident = _classify_kind(
            interp,
            subject,
            opponent,
            poly,
            enter_s,
            exit_s,
            enter_o,
            exit_o,
            sr.points,
            opp_route.points,
            config,
            lane_track_s=lane_track_s,
            lane_track_o=lane_track_o,
            lane_map=lane_map,
        )
        if kind in (ConflictKind.MERGING, ConflictKind.FOLLOWING):
            direction_agent = (
                subject if first in (None, "subject") else opponent
            )
            ref_step = (
                enter_s
                if direction_agent == subject and enter_s is not None
                else (
                    exit_s
                    if direction_agent == subject and exit_s is not None
                    else (
                        enter_o
                        if enter_o is not None
                        else exit_o
                    )
                )
            )
            direction = _motion_direction(
                interp,
                direction_agent,
                ref_step,
                config,
                sr.points if direction_agent == subject else opp_route.points,
            )
            lead_len = _agent_size(scenario.agents, direction_agent)[0]
            restricted = _restrict_same_path_region(
                poly,
                direction,
                max(lead_len, config.same_path_region_length_m),
                config,
                min_area_m2=config.potential_region_min_area_m2,
            )
            if restricted.area > config.area_eps_m2:
                poly = restricted
                enter_s, exit_s = _region_interval(boxes_s, s_geoms, poly, config)
                enter_o, exit_o = _region_interval(boxes_o, o_geoms, poly, config)
                first, pet = _first_and_pet(
                    enter_s, exit_s, enter_o, exit_o, config.dt
                )
        return Conflict(
            subject=subject,
            opponent=opponent,
            kind=kind,
            realized=False,
            region=_make_region_array(poly),
            subject_enter=enter_s,
            subject_exit=exit_s,
            opponent_enter=enter_o,
            opponent_exit=exit_o,
            pet=pet,
            first=first,
            kind_confident=confident,
            subject_path_lanes=(
                list(sr.lane_ids) if sr.points is not None and sr.lane_ids is not None else None
            ),
            opponent_path_lanes=(
                list(opp_route.lane_ids)
                if opp_route.points is not None and opp_route.lane_ids is not None
                else None
            ),
            path_ambiguous=path_ambiguous,
        )
    return None


# ---------------------------------------------------------------------------
# Per-scenario cache for interpolation and per-agent boxes.  Scenario objects
# from the cache/reader are treated as immutable; callers that modify an
# Agents object must build a new Scenario (id/agents identity changes).

_INTERP_CACHE: dict[
    int,
    tuple[weakref.ReferenceType[Any], float, Any, kinematics.InterpolationResult, dict[int, _Boxes]],
] = {}


def _cached_scenario_data(
    scenario: Scenario, config: ConflictConfig
) -> tuple[kinematics.InterpolationResult, dict[int, _Boxes]]:
    key = id(scenario)
    entry = _INTERP_CACHE.get(key)
    if (
        entry is not None
        and entry[0]() is scenario
        and entry[1] == config.max_gap_s
        and entry[2] is scenario.agents
    ):
        return entry[3], entry[4]
    interp = kinematics.interpolate(scenario, max_gap_s=config.max_gap_s)
    boxes: dict[int, _Boxes] = {}

    def _cleanup(ref: weakref.ReferenceType[Any], cache_key: int = key) -> None:
        current = _INTERP_CACHE.get(cache_key)
        if current is not None and current[0] is ref:
            _INTERP_CACHE.pop(cache_key, None)

    _INTERP_CACHE[key] = (
        weakref.ref(scenario, _cleanup),
        config.max_gap_s,
        scenario.agents,
        interp,
        boxes,
    )
    return interp, boxes


def _boxes_for_agent(
    scenario: Scenario,
    interp: kinematics.InterpolationResult,
    boxes: dict[int, _Boxes],
    agent: int,
    config: ConflictConfig,
) -> _Boxes:
    cached = boxes.get(agent)
    if cached is None:
        cached = _make_boxes(interp, agent, scenario.agents, config)
        boxes[agent] = cached
    return cached


# ---------------------------------------------------------------------------
# Public API


def find_conflicts(
    scenario: Scenario,
    subject: int,
    paths: PathProvider | None = None,
    config: ConflictConfig = DEFAULT_CONFIG,
    lane_tracks: Callable[[int], Any] | None = None,
    graph: Any = None,
) -> list[Conflict]:
    """Find conflicts of ``subject`` (an agent index) with all other agents.

    ``paths`` is an optional callable ``(agent, t) -> list[CandidatePath]``
    (T2 ``future_paths``).  When omitted only realized conflicts are returned.
    When supplied, the provider is called at the agent's last valid step for
    potential conflicts that the realized test did not find.

    ``lane_tracks`` (index -> LaneTrack) and ``graph`` (``LaneGraph``) are
    optional; when supplied, same-direction conflicts are classified by where
    the two lane routes first join (FOLLOWING versus MERGING).  Without them
    the observed lateral displacement is used instead.
    """
    agents = scenario.agents
    n = int(len(agents.ids))
    if subject < 0 or subject >= n:
        raise IndexError(f"subject index {subject} out of range for {n} agents")
    interp, boxes_cache = _cached_scenario_data(scenario, config)
    boxes_s = _boxes_for_agent(scenario, interp, boxes_cache, subject, config)
    if boxes_s.steps.size == 0:
        return []
    s_geoms = _box_geoms(boxes_s)
    subject_routes: list[_RouteSweep] | None = None
    conflicts: list[Conflict] = []
    lane_map = (
        _lane_map_for(scenario, graph)
        if lane_tracks is not None or graph is not None
        else None
    )
    track_cache: dict[int, Any] = {}

    def get_track(agent: int) -> Any | None:
        if lane_tracks is None:
            return None
        if agent not in track_cache:
            track_cache[agent] = _track_for(lane_tracks, agent)
        return track_cache[agent]

    for opponent in range(n):
        if opponent == subject:
            continue
        if not np.any(interp.valid[opponent]):
            continue
        boxes_o = _boxes_for_agent(scenario, interp, boxes_cache, opponent, config)
        pairs_i, pairs_j = _overlap_pairs(boxes_s, boxes_o, config)
        realized_conflict: Conflict | None = None
        if pairs_i.size:
            first_i, first_j = _select_first_cluster(pairs_i, pairs_j, config)
            poly = _region_from_cluster(
                boxes_s, boxes_o, first_i, first_j, config
            )
            if poly is not None and poly.area >= config.min_realized_region_area_m2:
                o_geoms = _box_geoms(boxes_o)
                enter_s, exit_s = _region_interval(boxes_s, s_geoms, poly, config)
                enter_o, exit_o = _region_interval(boxes_o, o_geoms, poly, config)
                if _time_condition_holds(
                    interp,
                    subject,
                    opponent,
                    poly,
                    enter_s,
                    exit_s,
                    enter_o,
                    exit_o,
                    config,
                ):
                    first, pet = _first_and_pet(enter_s, exit_s, enter_o, exit_o, config.dt)
                    kind, confident = _classify_kind(
                        interp,
                        subject,
                        opponent,
                        poly,
                        enter_s,
                        exit_s,
                        enter_o,
                        exit_o,
                        None,
                        None,
                        config,
                        lane_track_s=get_track(subject) if lane_map is not None else None,
                        lane_track_o=get_track(opponent) if lane_map is not None else None,
                        lane_map=lane_map,
                    )
                    valid_region = True
                    if kind in (ConflictKind.MERGING, ConflictKind.FOLLOWING):
                        direction_agent = (
                            subject if first in (None, "subject") else opponent
                        )
                        if direction_agent == subject:
                            ref_step = (
                                enter_s if enter_s is not None else exit_s
                            )
                        else:
                            ref_step = (
                                enter_o if enter_o is not None else exit_o
                            )
                        direction = _motion_direction(
                            interp, direction_agent, ref_step, config
                        )
                        lead_len = _agent_size(agents, direction_agent)[0]
                        join_point = None
                        if direction is not None:
                            join_point = _trajectory_join_point(
                                interp,
                                subject,
                                opponent,
                                poly,
                                direction,
                                config,
                            )
                        restricted = _restrict_same_path_region(
                            poly,
                            direction,
                            max(lead_len, config.same_path_region_length_m),
                            config,
                            min_area_m2=config.min_realized_region_area_m2,
                            join_point=join_point,
                            join_shift_min_m=0.75 * lead_len,
                        )
                        if (
                            restricted.area < config.min_realized_region_area_m2
                        ):
                            valid_region = False
                        else:
                            poly = restricted
                            enter_s, exit_s = _region_interval(
                                boxes_s, s_geoms, poly, config
                            )
                            enter_o, exit_o = _region_interval(
                                boxes_o, o_geoms, poly, config
                            )
                            first, pet = _first_and_pet(
                                enter_s,
                                exit_s,
                                enter_o,
                                exit_o,
                                config.dt,
                            )
                    if valid_region:
                        realized_conflict = Conflict(
                            subject=subject,
                            opponent=opponent,
                            kind=kind,
                            realized=True,
                            region=_make_region_array(poly),
                            subject_enter=enter_s,
                            subject_exit=exit_s,
                            opponent_enter=enter_o,
                            opponent_exit=exit_o,
                            pet=pet,
                            first=first,
                            kind_confident=confident,
                        )
        if realized_conflict is not None:
            conflicts.append(realized_conflict)
            continue
        if paths is not None:
            if subject_routes is None:
                subject_routes = _subject_route_sweeps(
                    interp,
                    scenario,
                    subject,
                    paths,
                    config,
                    boxes_s,
                    route_cache=_route_cache_for(scenario, config),
                )
            o_geoms = _box_geoms(boxes_o)
            potential = _find_potential(
                interp,
                scenario,
                subject,
                opponent,
                paths,
                config,
                subject_routes,
                boxes_s,
                boxes_o,
                s_geoms,
                o_geoms,
                route_cache=_route_cache_for(scenario, config),
                lane_tracks=get_track if lane_tracks is not None else None,
                lane_map=lane_map,
            )
            if potential is not None:
                conflicts.append(potential)
    return conflicts
