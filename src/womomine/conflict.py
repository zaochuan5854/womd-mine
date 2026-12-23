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
from dataclasses import dataclass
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


@dataclass(frozen=True)
class ConflictConfig:
    """Thresholds with units and rationale (initial values, to be tuned)."""

    dt: float = kinematics.DT
    max_gap_s: float = 0.5  # interpolate observation gaps <= 0.5 s (spec ch. 6)
    overlap_eps_m: float = 1e-4  # penetration below 0.1 mm counts as touching
    area_eps_m2: float = 1e-4  # minimum positive overlap area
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
    areas = shapely.area(shapely.intersection(geoms, region_poly))
    inside = areas > config.area_eps_m2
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
            for _ in range(8):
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
            for _ in range(8):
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

    for k, step in enumerate(steps.tolist()):
        t_s = float(step) * dt
        inside = dist[k] <= 1e-9
        if (
            not inside
            and enter_step is not None
            and enter_step - 1e-6 <= step <= (exit_step if exit_step is not None else 1e9)
        ):
            inside = True
        if inside:
            eta: float | None = 0.0
        elif speed[k] > config.eta_min_speed_mps:
            # Approaching only if velocity points generally toward the region.
            toward = (cx - xy[k, 0]) * vel[k, 0] + (cy - xy[k, 1]) * vel[k, 1] > 0.0
            eta = float(dist[k] / speed[k]) if toward else None
        else:
            eta = None

        actual_arrival = None
        if enter_time is not None and enter_time >= t_s - 1e-9:
            actual_arrival = enter_time - t_s
        cond = inside
        if is_subject:
            not_past_region = exit_step is None or step <= exit_step + 1e-9
            if inside or (dist[k] <= near_m and not_past_region):
                cond = True
            if eta is not None and eta <= max_eta + 1e-9:
                cond = True
            if actual_arrival is not None and actual_arrival <= max_eta + 1e-9:
                cond = True
        else:
            if eta is not None and eta <= max_eta + 1e-9:
                cond = True
            if actual_arrival is not None and actual_arrival <= max_eta + 1e-9:
                cond = True
        out[int(step)] = cond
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

    return _ApproachInfo(pre_heading, post_heading, pre_position)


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
) -> ConflictKind:
    info_s = _approach_info(
        interp, subject, enter_s, exit_s, region_poly, fallback_s, config
    )
    info_o = _approach_info(
        interp, opponent, enter_o, exit_o, region_poly, fallback_o, config
    )
    pre_s, post_s = info_s.pre_heading, info_s.post_heading
    pre_o, post_o = info_o.pre_heading, info_o.post_heading
    if pre_s is None or pre_o is None or post_s is None or post_o is None:
        return ConflictKind.OTHER

    before_angle = _angle_between(pre_s, pre_o)
    after_angle = _angle_between(post_s, post_o)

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
    after_same_heading = after_angle < config.heading_same_rad
    before_opposite = before_angle > config.heading_opposite_rad
    after_opposite = after_angle > config.heading_opposite_rad

    if before_same_column:
        return ConflictKind.FOLLOWING
    if after_same_heading:
        # Came from a different direction or lane, leaves in the same direction.
        return ConflictKind.MERGING
    if before_opposite and after_opposite:
        return ConflictKind.ONCOMING
    if before_opposite:
        # e.g. oncoming straight vehicle versus a turning vehicle
        return ConflictKind.CROSSING
    if (
        config.heading_same_rad <= before_angle <= config.heading_opposite_rad
        or config.heading_same_rad <= after_angle <= config.heading_opposite_rad
    ):
        return ConflictKind.CROSSING
    return ConflictKind.OTHER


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
class _RouteSweep:
    points: np.ndarray | None
    geom: Any
    bounds: tuple[float, float, float, float]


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


def _path_candidates(paths: PathProvider, agent: int, t: int) -> list[np.ndarray]:
    result: list[np.ndarray] = []
    try:
        supplied = paths(agent, t)
    except (KeyError, IndexError):
        return result
    if not supplied:
        return result
    for path in supplied:
        pts = _extract_points(path)
        if pts is not None and pts.shape[0] >= 2:
            result.append(pts)
    return result


def _last_valid_step(interp: kinematics.InterpolationResult, agent: int) -> int | None:
    valid = np.flatnonzero(np.asarray(interp.valid[agent], dtype=bool))
    if valid.size == 0:
        return None
    return int(valid[-1])


def _subject_route_sweeps(
    interp: kinematics.InterpolationResult,
    scenario: Scenario,
    subject: int,
    paths: PathProvider,
    config: ConflictConfig,
    boxes_s: _Boxes,
) -> list[_RouteSweep]:
    half_l = 0.5 * _agent_size(scenario.agents, subject)[0]
    half_w = 0.5 * _agent_size(scenario.agents, subject)[1]
    obs = _observed_sweep(interp, subject, half_l, half_w, config)
    valid = np.flatnonzero(np.asarray(interp.valid[subject], dtype=bool))
    if valid.size == 0:
        return []
    last_xy = np.asarray(interp.xy[subject, int(valid[-1])], dtype=np.float64)
    last_step = int(valid[-1])
    path_points = _path_candidates(paths, subject, last_step)
    routes: list[_RouteSweep] = []
    if not path_points:
        if obs is not None:
            b = obs.bounds
            routes.append(_RouteSweep(None, obs, (float(b[0]), float(b[1]), float(b[2]), float(b[3]))))
        return routes
    margin = np.hypot(half_l, half_w) + config.potential_bbox_margin_m
    for pts in path_points:
        p_sweep = _path_sweep(pts, half_l, half_w, config)
        if p_sweep is None:
            continue
        geom = p_sweep if obs is None else shapely.union_all([obs, p_sweep])
        geom = _largest_polygon_if_needed(geom)
        if geom is None:
            continue
        b = geom.bounds
        routes.append(_RouteSweep(pts, geom, (float(b[0]), float(b[1]), float(b[2]), float(b[3]))))
    del last_xy, boxes_s, margin
    return routes


def _largest_polygon_if_needed(geom: Any) -> Any | None:
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom
    parts = [p for p in shapely.get_parts(geom) if isinstance(p, Polygon) and p.area > 0]
    if not parts:
        return None
    return shapely.union_all(parts)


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
) -> Conflict | None:
    if not subject_routes:
        return None
    half_l_o, half_w_o = boxes_o.half_l, boxes_o.half_w
    obs_o = _observed_sweep(interp, opponent, half_l_o, half_w_o, config)
    last_step_o = _last_valid_step(interp, opponent)
    if last_step_o is None:
        return None
    path_points_o = _path_candidates(paths, opponent, last_step_o)
    # Candidate route sweeps for the opponent, quickly bbox-filtered.
    opp_routes: list[tuple[np.ndarray | None, Any, tuple[float, float, float, float]]] = []
    if not path_points_o:
        if obs_o is None:
            return None
        b = obs_o.bounds
        opp_routes.append((None, obs_o, (float(b[0]), float(b[1]), float(b[2]), float(b[3]))))
    else:
        for pts in path_points_o:
            p_sweep = _path_sweep(pts, half_l_o, half_w_o, config)
            if p_sweep is None:
                continue
            geom_o = p_sweep if obs_o is None else shapely.union_all([obs_o, p_sweep])
            geom_o = _largest_polygon_if_needed(geom_o)
            if geom_o is None:
                continue
            b = geom_o.bounds
            bounds_o = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            if not any(_bounds_overlap(r.bounds, bounds_o) for r in subject_routes):
                continue
            opp_routes.append((pts, geom_o, bounds_o))
        if not opp_routes:
            return None

    last_valid_s = _last_valid_step(interp, subject)
    last_xy_s = (
        np.asarray(interp.xy[subject, last_valid_s], dtype=np.float64)
        if last_valid_s is not None
        else np.zeros(2, dtype=np.float64)
    )
    candidate_pairs: list[tuple[float, Polygon, np.ndarray | None, np.ndarray | None]] = []
    for sr in subject_routes:
        for opp_pts, opp_geom, opp_bounds in opp_routes:
            if not _bounds_overlap(sr.bounds, opp_bounds):
                continue
            if sr.points is None and opp_pts is None:
                # No CandidatePath extension on either side is available.
                continue
            region = sr.geom.intersection(opp_geom)
            poly = _largest_polygon(shapely.make_valid(region))
            if poly is None or poly.area < config.potential_region_min_area_m2:
                continue
            score = float(poly.distance(Point(last_xy_s)))
            candidate_pairs.append((score, poly, sr.points, opp_pts))
    if not candidate_pairs:
        return None
    candidate_pairs.sort(key=lambda item: item[0])

    for _, poly, pts_s, pts_o in candidate_pairs:
        enter_s, exit_s = _region_interval(boxes_s, s_geoms, poly, config)
        enter_o, exit_o = _region_interval(boxes_o, o_geoms, poly, config)
        if not _time_condition_holds(
            interp, subject, opponent, poly, enter_s, exit_s, enter_o, exit_o, config
        ):
            continue
        first, pet = _first_and_pet(enter_s, exit_s, enter_o, exit_o, config.dt)
        kind = _classify_kind(
            interp,
            subject,
            opponent,
            poly,
            enter_s,
            exit_s,
            enter_o,
            exit_o,
            pts_s,
            pts_o,
            config,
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
) -> list[Conflict]:
    """Find conflicts of ``subject`` (an agent index) with all other agents.

    ``paths`` is an optional callable ``(agent, t) -> list[CandidatePath]``
    (T2 ``future_paths``).  When omitted only realized conflicts are returned.
    When supplied, the provider is called at the agent's last valid step for
    potential conflicts that the realized test did not find.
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
            if poly is not None and poly.area > config.area_eps_m2:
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
                    kind = _classify_kind(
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
                    )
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
                    )
        if realized_conflict is not None:
            conflicts.append(realized_conflict)
            continue
        if paths is not None:
            if subject_routes is None:
                subject_routes = _subject_route_sweeps(
                    interp, scenario, subject, paths, config, boxes_s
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
            )
            if potential is not None:
                conflicts.append(potential)
    return conflicts
