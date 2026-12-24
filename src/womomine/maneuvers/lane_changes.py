"""Lane changes and lane-change attempts (used by B1 and B3).

The detector answers one question at a time:

* where did the body move sideways relative to a lane centreline,
* which lane is actually beside the starting lane at the boundary crossing,
* whether the movement is a lane change or a fork / merge / curve / jitter,
* whether it finished, was still under way when observation ended, or returned.

Doubtful cases are kept rather than silently dropped.  ``LaneChange.doubts``
contains the names of checks that were missed only slightly.  The check names
and their tolerance bands are:

``"small_lateral_shift"``
    Completed: lateral shift < 0.60 lane width but >= 0.45 lane width
    (0.75 of the clear threshold).  Aborted: shift < max(0.80 m, 0.25 lane
    width) but >= 90% of that clear threshold (so normal lane-keeping wobble
    is still discarded).  In-progress: shift < 0.50 lane width but >= 0.35
    lane width.
``"short_duration"``
    Completed/aborted duration below the clear minimum (0.6 s completed,
    1.0 s aborted) but at least 0.75 of it (0.45 s / 0.75 s); in-progress
    below 0.5 s but at least 0.4 s (0.8 of it).  Tiny flickers below that are
    clearly lane-assignment jitter and are not returned.
``"long_duration"``
    Duration above the clear maximum (9 s completed, 8 s aborted) but within
    2 s of it.  Slower drifts beyond that are not a lane change.
``"heading_change"``
    Heading change no more than 10 degrees (about one third of the 30 degree
    clear limit) beyond the limit; larger heading changes are turns/curves.
``"near_merge_or_lane_end"``
    The source lane ends 5-10 m after the crossing and shares its downstream
    lane with another approach lane (a connected merge, owned by ``merges``).
    Less than 5 m is clearly the merge.  An ending lane with no shared
    downstream lane is not excluded: a real adjacent-lane move before its end
    is returned as a lane change.
``"not_settled"``
    The body crossed into the target lane and stayed there, but its lateral
    offset from the target centre stayed between 0.20 and 0.35 lane widths
    instead of settling inside 0.20 widths.
``"obstacle_avoidance"``
    A slow/stopped object was in the source lane ahead.  A strong, close
    obstacle with a clearly partial detour (< 0.60 lane width) is rejected as
    obstacle avoidance; a weaker/farther object, or a nearly full-width detour
    that returned, is kept as an aborted attempt with this doubt.
``"driveway"``
    The movement happened within 3 m of a driveway polygon.  A path starting
    or ending inside/within 1.5 m of a driveway is rejected as driveway access;
    passing within 3 m is kept with this doubt so the upper layer can decide.

Checks that are structurally decisive (intersection connectors, direct merge
or lane continuation, no adjacent lane, lane-assignment jitter, crossing before
observation, or a missing crossed boundary for a completed change) are not
returned at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from womomine.context import ScenarioContext
from womomine.geometry import agent_size, wrap_angle
from womomine.types import AgentType, LaneType

N_STEPS = 91
DT = 0.1

DOUBT_NAMES: tuple[str, ...] = (
    "small_lateral_shift",
    "short_duration",
    "long_duration",
    "heading_change",
    "near_merge_or_lane_end",
    "not_settled",
    "obstacle_avoidance",
    "driveway",
)


class LaneChangeStage(StrEnum):
    COMPLETED = "completed"  # settled in the target lane
    IN_PROGRESS = "in_progress"  # observation ended while moving across
    ABORTED = "aborted"  # started to move across and returned


@dataclass(frozen=True)
class LaneChange:
    """One lane change of one agent. Steps are 0..90.

    The body follows path A, then moves away from A and towards the separate
    path B beside it by the same movement. All positions are measured against
    ``lane_paths.LanePath``. A centreline that bends, a lane that widens, and
    lanes that fork from or join each other are not movements of the vehicle.
    """

    agent: int
    stage: LaneChangeStage
    side: str  # "left" or "right"
    from_lane: int
    to_lane: int  # lane of path B at the moment the boundary is (or would be) crossed
    t_start: int  # lateral movement begins
    t_cross: int | None  # body centre crosses the lane boundary
    t_end: int  # settled, returned, or last observed step
    lateral_shift_m: float  # largest shift toward the target lane
    lane_width_m: float
    route: np.ndarray  # observed path, extended along the target lane
    left_censored: bool  # movement was already under way when first observed
    # Why this might not be a lane change; empty for a clear case. Possible
    # reasons for a real movement (obstacle ahead, driveway, just after a turn,
    # inside an intersection) are reported here too, never used to drop it.
    doubts: tuple[str, ...]


@dataclass(frozen=True)
class LaneChangeConfig:
    """Thresholds with units (initial values, tuned on training shards only)."""

    dt: float = DT
    fallback_lane_width_m: float = 3.5
    min_lane_width_m: float = 2.0
    max_lane_width_m: float = 6.5
    min_target_separation_m: float = 0.75  # a new lane may just be opening
    target_search_m: float = 8.0  # lane may start this far ahead/behind point
    lateral_fraction_min: float = 0.60
    lateral_doubt_fraction: float = 0.45  # 0.75 of clear threshold
    start_offset_fraction: float = 0.10
    settle_fraction: float = 0.20
    settle_doubt_fraction: float = 0.35
    min_change_s: float = 0.6
    min_change_doubt_s: float = 0.45
    max_change_s: float = 9.0
    max_change_extra_s: float = 2.0
    max_pre_s: float = 8.0
    max_post_s: float = 9.0
    max_heading_change_rad: float = np.deg2rad(30.0)
    heading_doubt_extra_rad: float = np.deg2rad(10.0)
    heading_pre_s: float = 2.0
    heading_post_s: float = 1.0
    recent_turn_lookback_s: float = 1.5
    min_remaining_after_cross_m: float = 10.0
    remaining_doubt_m: float = 5.0
    max_assignment_gap_steps: int = 2
    left_censor_steps: int = 2
    settle_steps: int = 3
    aborted_shift_m: float = 0.8
    aborted_shift_fraction: float = 0.25  # clear threshold also scales with lane width
    aborted_doubt_scale: float = 0.90  # doubt band is 90% of the clear threshold
    aborted_min_s: float = 1.0
    aborted_doubt_min_s: float = 0.75
    aborted_max_s: float = 8.0
    aborted_extra_s: float = 2.0
    in_progress_shift_fraction: float = 0.50
    in_progress_doubt_fraction: float = 0.35
    in_progress_min_s: float = 0.5
    in_progress_doubt_min_s: float = 0.4
    in_progress_settle_window_s: float = 1.5
    obstacle_lookahead_m: float = 30.0
    obstacle_clear_ahead_m: float = 20.0
    obstacle_clear_lateral_fraction: float = 0.50
    obstacle_lateral_fraction: float = 0.75
    obstacle_speed_mps: float = 2.5
    driveway_buffer_m: float = 3.0
    driveway_clear_buffer_m: float = 1.5
    route_extension_m: float = 30.0
    route_sample_step_m: float = 2.0
    start_offset_min_m: float = 0.20
    center_return_min_m: float = 0.25
    min_observed_motion_m: float = 0.35
    left_censored_progress_fraction: float = 0.25


DEFAULT_CONFIG = LaneChangeConfig()


# ---------------------------------------------------------------------------
# Lane geometry and small helpers


def _wrap(angle: float) -> float:
    return float(wrap_angle(float(angle)))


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
        """Return (s, d, distance); s extends beyond both lane ends."""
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


def _lane_runs(track: object) -> list[tuple[int, int, int]]:
    return [
        (int(lid), int(start), int(end))
        for lid, start, end in getattr(track, "sequence", ())
        if int(lid) >= 0
    ]


def _neighbor_side(lane: object, other_lane: int) -> str | None:
    if any(int(n.lane_id) == int(other_lane) for n in lane.left_neighbors):
        return "left"
    if any(int(n.lane_id) == int(other_lane) for n in lane.right_neighbors):
        return "right"
    return None


# ---------------------------------------------------------------------------
# Per-agent detector


class _LaneChangeDetector:
    def __init__(
        self,
        ctx: ScenarioContext,
        agent: int,
        config: LaneChangeConfig = DEFAULT_CONFIG,
    ) -> None:
        self.ctx = ctx
        self.scenario = ctx.scenario
        self.agent = int(agent)
        self.config = config
        self.graph = ctx.lane_graph
        self.interp = ctx.interp
        self.track = ctx.lane_track(self.agent)
        self.agents = self.scenario.agents
        self.valid = np.asarray(self.interp.valid[self.agent], dtype=bool)
        self.xy = self.interp.xy[self.agent]
        self.geom = _GeomCache(ctx)
        self.runs = _lane_runs(self.track)
        valid_steps = np.flatnonzero(self.valid & np.isfinite(self.xy).all(axis=-1))
        self.first_valid = int(valid_steps[0]) if valid_steps.size else None
        self.last_valid = int(valid_steps[-1]) if valid_steps.size else None
        self._driveways = self._build_driveways()
        self._agent_length, self._agent_width = agent_size(self.agents, self.agent)

    # -- small geometry questions -----------------------------------------

    def _build_driveways(self) -> list[object]:
        from shapely.geometry import Polygon

        out: list[object] = []
        for poly in self.scenario.map.driveways.values():
            pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
            if len(pts) < 3 or not np.isfinite(pts).all():
                continue
            try:
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty:
                    out.append(p)
            except Exception:
                continue
        return out

    def _xy_at(self, step: int) -> np.ndarray | None:
        if step < 0 or step >= N_STEPS:
            return None
        if not bool(self.valid[step]):
            return None
        p = np.asarray(self.xy[step], dtype=np.float64)
        return p if np.isfinite(p).all() else None

    def _nearest_valid(self, step: int) -> int | None:
        steps = np.flatnonzero(self.valid & np.isfinite(self.xy).all(axis=-1))
        if steps.size == 0:
            return None
        return int(steps[np.argmin(np.abs(steps - int(step)))])

    def _is_intersection(self, lane_id: int) -> bool:
        try:
            return bool(self.graph.is_intersection_lane(int(lane_id)))
        except Exception:
            return False

    def _heading_change(self, start: int, end: int) -> float:
        pre = int(round(self.config.heading_pre_s / DT))
        post = int(round(self.config.heading_post_s / DT))
        lo = max(0, int(start) - pre)
        hi = min(N_STEPS - 1, int(end) + post)
        steps = [t for t in range(lo, hi + 1) if bool(self.valid[t])]
        if len(steps) < 2:
            return 0.0
        h = np.asarray(self.interp.heading[self.agent, steps], dtype=np.float64)
        if not np.all(np.isfinite(h)):
            return 0.0
        return float(np.unwrap(h)[-1] - np.unwrap(h)[0])

    def _recent_intersection(self, step: int) -> bool:
        look = max(1, int(round(self.config.recent_turn_lookback_s / DT)))
        lo = max(0, int(step) - look)
        for t in range(lo, min(N_STEPS - 1, int(step)) + 1):
            lid = int(self.track.lane_id[t])
            if lid >= 0 and self._is_intersection(lid):
                return True
        return False

    def _select_target_lane(
        self, from_lane: int, side_sign: int, t_select: int
    ) -> tuple[int, float] | None:
        """Nearest parallel lane on ``side_sign`` (+1 left, -1 right) at a time."""
        step = self._nearest_valid(t_select)
        if step is None:
            return None
        ref_xy = self._xy_at(step)
        if ref_xy is None:
            return None
        src = self.geom.get(from_lane)
        if src is None or src.total_len <= 1e-9:
            return None
        s_src, _d_src, _ = src.project(ref_xy)
        xy_src, h_src = src.point_at(s_src)
        if not np.isfinite(xy_src).all() or not np.isfinite(h_src):
            return None
        fwd = np.array([np.cos(h_src), np.sin(h_src)], dtype=np.float64)
        left = np.array([-np.sin(h_src), np.cos(h_src)], dtype=np.float64)
        src_lane = self.scenario.map.lanes.get(int(from_lane))
        neighbor_ids: set[int] = set()
        if src_lane is not None:
            entries = src_lane.left_neighbors if side_sign > 0 else src_lane.right_neighbors
            neighbor_ids = {int(n.lane_id) for n in entries}
        agent_vehicle = int(self.agents.types[self.agent]) == int(AgentType.VEHICLE)
        best: tuple[float, int, int] | None = None
        for lid, lane in self.scenario.map.lanes.items():
            lid_i = int(lid)
            if lid_i == int(from_lane):
                continue
            if self._is_intersection(lid_i):
                continue
            if agent_vehicle and int(lane.type) == int(LaneType.BIKE_LANE):
                continue
            cg = self.geom.get(lid_i)
            if cg is None or cg.total_len <= 1e-9:
                continue
            s_c, _d_c, dist_c = cg.project(xy_src)
            if not np.isfinite(s_c) or not np.isfinite(dist_c):
                continue
            # The lane must be present alongside the reference point (allow a
            # newly opening lane to start a short distance ahead).
            if s_c < -self.config.target_search_m or s_c > cg.total_len + 2.0:
                continue
            xy_c, h_c = cg.point_at(s_c)
            if not np.isfinite(xy_c).all() or not np.isfinite(h_c):
                continue
            delta = xy_c - xy_src
            lateral = float(np.dot(delta, left))
            longitudinal = float(np.dot(delta, fwd))
            if side_sign * lateral <= 0.0:
                continue
            sep = abs(lateral)
            if sep < self.config.min_target_separation_m or sep > self.config.max_lane_width_m:
                continue
            if abs(longitudinal) > self.config.target_search_m:
                continue
            dh = abs(_wrap(h_c - h_src))
            if dh > np.deg2rad(60.0):
                continue
            # A merge/lane-end continuation is not an adjacent lane change.
            score = (sep, 0 if lid_i in neighbor_ids else 1, lid_i)
            if best is None or score < best:
                best = score
        if best is None:
            return None
        target = int(best[2])
        return target, float(best[0])

    def _lane_separation(self, from_lane: int, to_lane: int, xy_ref: np.ndarray) -> float:
        """Lateral centre-to-centre separation near ``xy_ref``."""
        src = self.geom.get(from_lane)
        dst = self.geom.get(to_lane)
        if src is None or dst is None:
            return 0.0
        s_src, _d, _ = src.project(xy_ref)
        xy_src, h_src = src.point_at(s_src)
        if not np.isfinite(xy_src).all():
            return 0.0
        s_dst, _d_dst, dist = dst.project(xy_src)
        if not np.isfinite(s_dst) or not np.isfinite(dist):
            return 0.0
        xy_dst, _h = dst.point_at(s_dst)
        left = np.array([-np.sin(h_src), np.cos(h_src)], dtype=np.float64)
        sep = abs(float(np.dot(xy_dst - xy_src, left)))
        if not np.isfinite(sep) or sep <= 0.0:
            return 0.0
        return sep

    def _validated_target_lane(
        self, from_lane: int, side_sign: int, t_select: int
    ) -> tuple[int, float] | None:
        selected = self._select_target_lane(from_lane, side_sign, t_select)
        if selected is None:
            return None
        target_lane, width = selected
        if (
            width < self.config.min_lane_width_m - 1e-9
            or width > self.config.max_lane_width_m + 1e-9
        ):
            step = self._nearest_valid(t_select)
            xy_ref = self._xy_at(step) if step is not None else None
            if xy_ref is not None:
                width2 = self._lane_separation(from_lane, target_lane, xy_ref)
                if (
                    self.config.min_lane_width_m - 1e-9
                    <= width2
                    <= self.config.max_lane_width_m + 1e-9
                ):
                    width = width2
        if not (
            self.config.min_lane_width_m - 1e-9 <= width <= self.config.max_lane_width_m + 1e-9
        ):
            return None
        return target_lane, width

    def _source_merge_state(self, from_lane: int, xy_ref: np.ndarray) -> tuple[str, float]:
        """Return (state, remaining_m) for source lane end/merge topology.

        Only lanes that share a downstream lane with another approach lane are
        merges (``merges`` owns those).  A lane that merely ends (turn pocket,
        driveway bay) does not make an adjacent-lane move a non-lane-change;
        only the connected-merge case is excluded near its end.
        """
        lane = self.scenario.map.lanes.get(int(from_lane))
        if lane is None:
            return "reject", 0.0
        geom = self.geom.get(from_lane)
        if geom is None:
            return "reject", 0.0
        s_a, _d, _ = geom.project(xy_ref)
        remaining = geom.total_len - float(s_a)
        if remaining >= self.config.min_remaining_after_cross_m - 1e-9:
            return "ok", remaining
        exits = [int(v) for v in lane.exit_lanes if int(v) in self.scenario.map.lanes]
        shared_downstream = False
        for sid in exits:
            succ = self.scenario.map.lanes[sid]
            entries = [e for e in succ.entry_lanes if int(e) in self.scenario.map.lanes]
            if len(entries) >= 2:
                shared_downstream = True
                break
        if not shared_downstream:
            # Unconnected lane end: do not exclude an adjacent-lane move.
            return "ok", remaining
        if remaining < self.config.remaining_doubt_m:
            return "reject", remaining
        if remaining < self.config.min_remaining_after_cross_m:
            return "doubt", remaining
        return "ok", remaining

    def _obstacle_state(self, from_lane: int, start: int, end: int, width: float) -> str:
        """Detect a slow/stopped object ahead in the source lane.

        Returns "none", "dubious" or "clear".  "clear" means a strong, close,
        aligned obstacle; the caller still decides with the detour size.
        """
        geom = self.geom.get(from_lane)
        if geom is None:
            return "none"
        probe = sorted({int(start), int((start + end) // 2), int(end)})
        any_weak = False
        strong = False
        n = len(self.agents.ids)
        for other in range(n):
            if other == self.agent:
                continue
            if int(self.agents.types[other]) not in (
                int(AgentType.VEHICLE),
                int(AgentType.CYCLIST),
                int(AgentType.PEDESTRIAN),
            ):
                continue
            for t in probe:
                if not bool(self.interp.valid[other, t]):
                    continue
                p_s = self._xy_at(t)
                if p_s is None:
                    continue
                p_o = np.asarray(self.interp.xy[other, t], dtype=np.float64)
                if not np.isfinite(p_o).all():
                    continue
                s_s, _d_s, _ = geom.project(p_s)
                s_o, d_o, dist_o = geom.project(p_o)
                if not np.isfinite(s_o) or not np.isfinite(d_o):
                    continue
                ahead = float(s_o - s_s)
                if ahead <= 1.0 or ahead > self.config.obstacle_lookahead_m:
                    continue
                if dist_o > self.config.max_lane_width_m:
                    continue
                # A vehicle in a neighbouring lane has a lateral centre offset
                # of about one lane width; only the source lane counts.
                if abs(d_o) > self.config.obstacle_lateral_fraction * width:
                    continue
                vel = np.asarray(self.interp.vel[other, t], dtype=np.float64)
                if not np.isfinite(vel).all():
                    continue
                if float(np.linalg.norm(vel)) > self.config.obstacle_speed_mps:
                    continue
                any_weak = True
                if (
                    ahead <= self.config.obstacle_clear_ahead_m
                    and abs(d_o) <= self.config.obstacle_clear_lateral_fraction * width
                ):
                    strong = True
        if strong:
            return "clear"
        if any_weak:
            return "dubious"
        return "none"

    def _driveway_state(self, points: list[np.ndarray], stage: str) -> str:
        """Return "none", "dubious" or "clear" for driveway proximity."""
        if not self._driveways or not points:
            return "none"
        from shapely.geometry import Point

        valid_pts = [np.asarray(p, dtype=np.float64) for p in points if np.isfinite(p).all()]
        if not valid_pts:
            return "none"
        dists = []
        for p in valid_pts:
            pt = Point(float(p[0]), float(p[1]))
            dists.append(min(float(poly.distance(pt)) for poly in self._driveways))
        min_dist = min(dists)
        if min_dist <= 0.5:
            return "clear"
        # Starting or ending right at a driveway is a pull-in/pull-out.
        endpoint_dist = min(dists[0], dists[-1]) if len(dists) >= 2 else dists[0]
        if (
            endpoint_dist <= self.config.driveway_clear_buffer_m
            and stage == LaneChangeStage.ABORTED
        ):
            return "clear"
        if min_dist <= self.config.driveway_clear_buffer_m and stage == LaneChangeStage.ABORTED:
            return "clear"
        if min_dist <= self.config.driveway_buffer_m:
            return "dubious"
        return "none"

    def _heading_doubt_or_reject(self, start: int, end: int) -> str | None:
        delta = abs(self._heading_change(start, end))
        if delta <= self.config.max_heading_change_rad + 1e-9:
            return None
        if delta <= (
            self.config.max_heading_change_rad + self.config.heading_doubt_extra_rad + 1e-9
        ):
            return "doubt"
        return "reject"

    def _duration_doubt(
        self, duration: float, min_s: float, doubt_min_s: float, max_s: float, extra_max_s: float
    ) -> tuple[str | None, bool]:
        """Return (doubt_name or None, reject)."""
        if duration < min_s - 1e-9:
            if duration >= doubt_min_s - 1e-9:
                return "short_duration", False
            return None, True
        if duration > max_s + 1e-9:
            if duration <= max_s + extra_max_s + 1e-9:
                return "long_duration", False
            return None, True
        return None, False

    def _aborted_shift_thresholds(self, width: float) -> tuple[float, float]:
        clear = max(self.config.aborted_shift_m, self.config.aborted_shift_fraction * width)
        return clear, clear * self.config.aborted_doubt_scale

    def _in_progress_shift_thresholds(self, width: float) -> tuple[float, float]:
        return (
            self.config.in_progress_shift_fraction * width,
            self.config.in_progress_doubt_fraction * width,
        )

    # -- route ------------------------------------------------------------

    def _observed_route(self, start: int, end: int) -> np.ndarray:
        pts: list[np.ndarray] = []
        for t in range(max(0, int(start)), min(N_STEPS - 1, int(end)) + 1):
            p = self._xy_at(t)
            if p is None:
                continue
            if not pts or float(np.linalg.norm(p - pts[-1])) > 1e-9:
                pts.append(p)
        if not pts:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray(pts, dtype=np.float64)

    def _append_lane_extension(
        self, route: np.ndarray, lane_id: int, last_xy: np.ndarray
    ) -> np.ndarray:
        if len(route) == 0:
            return route
        geom = self.geom.get(lane_id)
        if geom is None or geom.total_len <= 1e-9:
            return route
        s_last, _d, _ = geom.project(last_xy)
        if not np.isfinite(s_last):
            return route
        start_s = float(np.clip(s_last, 0.0, geom.total_len))
        end_s = min(geom.total_len, start_s + self.config.route_extension_m)
        if end_s <= start_s + 1e-6:
            return route
        step = max(0.5, self.config.route_sample_step_m)
        n = max(1, int(np.ceil((end_s - start_s) / step)))
        ss = np.linspace(start_s, end_s, n + 1)
        ext = np.asarray([geom.point_at(float(sv))[0] for sv in ss], dtype=np.float64)
        if len(ext) and float(np.linalg.norm(ext[0] - route[-1])) <= 1e-6:
            ext = ext[1:]
        if len(ext) == 0:
            return route
        return np.vstack([route, ext])

    def _route_for(
        self,
        stage: LaneChangeStage,
        from_lane: int,
        to_lane: int,
        t_start: int,
        t_end: int,
    ) -> np.ndarray:
        route = self._observed_route(t_start, t_end)
        if len(route) == 0:
            p = self._xy_at(self._nearest_valid(t_end) or 0)
            if p is None:
                return route
            route = np.asarray([p], dtype=np.float64)
        # Completed and in-progress trajectories continue into/along the target
        # lane.  An aborted attempt has returned to its source lane, so its
        # extension follows the source lane (which is where the vehicle goes).
        ext_lane = from_lane if stage == LaneChangeStage.ABORTED else to_lane
        return self._append_lane_extension(route, int(ext_lane), route[-1])

    # -- public collection ------------------------------------------------

    def find(self) -> list[LaneChange]:
        if self.first_valid is None or self.runs == []:
            return []
        changes: list[LaneChange] = []
        skip_transition: set[int] = set()
        for i in range(len(self.runs) - 1):
            if i in skip_transition:
                continue
            change, skip_next = self._transition_change(i)
            if skip_next:
                skip_transition.add(i + 1)
            if change is not None:
                changes.append(change)
        changes.extend(self._same_lane_attempts())
        changes.sort(key=lambda c: (c.t_start, c.t_end, c.from_lane, c.to_lane))
        return self._deduplicate(changes)

    def _deduplicate(self, changes: list[LaneChange]) -> list[LaneChange]:
        out: list[LaneChange] = []
        for ch in changes:
            duplicate = False
            for prev in out:
                overlap = min(ch.t_end, prev.t_end) - max(ch.t_start, prev.t_start)
                if overlap < 0:
                    continue
                if (
                    (ch.from_lane == prev.from_lane and ch.t_start == prev.t_start)
                    or (ch.to_lane == prev.to_lane and abs(ch.t_start - prev.t_start) <= 3)
                    or (
                        ch.from_lane == prev.from_lane
                        and ch.side == prev.side
                        and overlap
                        >= 0.5 * min(ch.t_end - ch.t_start + 1, prev.t_end - prev.t_start + 1)
                    )
                ):
                    duplicate = True
                    break
            if not duplicate:
                out.append(ch)
        return out

    # -- lane-transition path --------------------------------------------

    def _build_transition_profile(
        self,
        src_lane: int,
        target_lane: int,
        side_sign: int,
        width: float,
        window_lo: int,
        window_hi: int,
        return_run_start: int | None,
        return_run_end: int | None,
    ) -> dict[int, float]:
        profile: dict[int, float] = {}
        src_geom = self.geom.get(src_lane)
        dst_geom = self.geom.get(target_lane)
        if src_geom is None or dst_geom is None:
            return profile
        for t in range(window_lo, window_hi + 1):
            p = self._xy_at(t)
            if p is None:
                continue
            lid = int(self.track.lane_id[t])
            in_return = (
                return_run_start is not None
                and return_run_end is not None
                and return_run_start <= t <= return_run_end
            )
            if lid == src_lane or in_return:
                _s, d_s, _ = src_geom.project(p)
                if np.isfinite(d_s):
                    profile[t] = float(side_sign * d_s)
            else:
                _s, d_t, _ = dst_geom.project(p)
                if np.isfinite(d_t):
                    profile[t] = float(width + side_sign * d_t)
        return profile

    def _transition_change(self, run_idx: int) -> tuple[LaneChange | None, bool]:
        cfg = self.config
        src_lane, a_start, a_end = self.runs[run_idx]
        dst_lane, b_start, b_end = self.runs[run_idx + 1]
        gap_steps = b_start - a_end - 1
        if gap_steps > cfg.max_assignment_gap_steps or b_start < a_start:
            return None, False
        try:
            if self._is_intersection(src_lane) or self._is_intersection(dst_lane):
                return None, False
        except Exception:
            return None, False
        if self._recent_intersection(b_start):
            return None, False
        pre_steps = int(round(cfg.max_pre_s / DT))
        post_steps = int(round(cfg.max_post_s / DT))
        window_lo = max(self.first_valid, b_start - pre_steps, a_start)
        window_hi = min(self.last_valid, b_start + post_steps)
        if window_hi < window_lo:
            return None, False

        # Raw signed lateral offset from the source centreline over the window.
        src_geom = self.geom.get(src_lane)
        if src_geom is None:
            return None, False
        raw: dict[int, float] = {}
        for t in range(window_lo, window_hi + 1):
            p = self._xy_at(t)
            if p is None:
                continue
            _s, d_s, dist = src_geom.project(p)
            if not np.isfinite(d_s):
                continue
            # Ignore points physically far away from the source lane line (e.g.
            # an unrelated parallel lane after the source has ended).
            if dist > cfg.max_lane_width_m * 2.5:
                continue
            raw[int(t)] = float(d_s)
        if len(raw) < 4:
            return None, False
        vals = np.asarray(list(raw.values()), dtype=np.float64)
        pos_extent = max(float(np.max(vals)), 0.0)
        neg_extent = max(float(-np.min(vals)), 0.0)
        side_sign = 1 if pos_extent >= neg_extent else -1
        side = "left" if side_sign > 0 else "right"
        fallback_half = 0.5 * cfg.fallback_lane_width_m
        # Provisional target selection at/after the approximate boundary crossing.
        toward_sorted = sorted(raw)
        first_obs_val = side_sign * raw[min(raw)]
        if first_obs_val >= fallback_half:
            t_prov = min(raw)
        else:
            crossed_prov = [t for t in toward_sorted if side_sign * raw[t] >= fallback_half]
            if crossed_prov:
                t_prov = crossed_prov[0]
            else:
                t_prov = max(toward_sorted, key=lambda t: side_sign * raw[t])
        selected = self._validated_target_lane(src_lane, side_sign, t_prov)
        if selected is None:
            return None, False
        target_lane, width = selected

        # Identify a return run to the source lane (for aborted A->B->A).
        return_idx: int | None = None
        for j in range(run_idx + 2, len(self.runs)):
            r_lane, r_start, r_end = self.runs[j]
            prev_end = self.runs[j - 1][2]
            if r_start - prev_end - 1 > cfg.max_assignment_gap_steps:
                break
            if r_lane == src_lane:
                return_idx = j
                break
            # Stop looking beyond another separate lane transition.
            if r_start > b_start + post_steps:
                break
        return_start = self.runs[return_idx][1] if return_idx is not None else None
        return_end = self.runs[return_idx][2] if return_idx is not None else None

        profile = self._build_transition_profile(
            src_lane,
            target_lane,
            side_sign,
            width,
            window_lo,
            window_hi,
            return_start,
            return_end,
        )
        if len(profile) < 4:
            return None, False

        # Determine the target again at the actual crossing position once the
        # profile gives us a lane width.
        half_width = 0.5 * width
        sorted_t = sorted(profile)
        first_t = min(profile)
        first_val = profile[first_t]
        near_center = [abs(v) for v in profile.values() if abs(v) <= max(0.5, 0.18 * width)]
        already_displaced = not near_center and abs(first_val) > cfg.start_offset_fraction * width

        def choose_start(prof: dict[int, float]) -> tuple[int | None, float, bool]:
            nonlocal first_val
            sorted_times = sorted(prof)
            if not sorted_times:
                return None, 0.0, False
            pre_times = [t for t in sorted_times if t <= a_end]
            pre_vals = [prof[t] for t in pre_times] or [prof[sorted_times[0]]]
            min_val = min(pre_vals)
            stable_tol = max(0.15, 0.08 * width)
            stable = [v for v in pre_vals if v <= min_val + stable_tol]
            baseline = float(np.median(stable)) if stable else float(min_val)
            start_offset = max(cfg.start_offset_min_m, cfg.start_offset_fraction * width)
            first_time = sorted_times[0]
            first_value = prof[first_time]
            if already_displaced:
                return int(first_time), 0.0, True
            if first_value > baseline + start_offset:
                return int(first_time), baseline, True
            crossing_times = [t for t in sorted_times if prof[t] >= half_width]
            ref = crossing_times[0] if crossing_times else max(sorted_times, key=lambda t: prof[t])
            below = [t for t in sorted_times if t <= ref and prof[t] <= baseline + start_offset]
            if below:
                last_below = max(below)
                after = [t for t in sorted_times if t > last_below]
                if after:
                    return int(after[0]), baseline, False
                return None, baseline, False
            return int(first_time), baseline, True

        start_step, baseline, already_moving = choose_start(profile)
        if start_step is None:
            return None, False

        # Re-select target at the actual crossing if possible.
        provisional_cross = [t for t in sorted_t if t >= start_step and profile[t] >= half_width]
        if provisional_cross:
            t_cross_guess = provisional_cross[0]
        else:
            t_cross_guess = max((t for t in sorted_t if t >= start_step), key=lambda t: profile[t])
        if t_cross_guess != t_prov:
            reselected = self._validated_target_lane(src_lane, side_sign, t_cross_guess)
            if reselected is not None:
                new_target, new_width = reselected
                if new_target != target_lane or abs(new_width - width) > 0.25:
                    target_lane, width = new_target, new_width
                    if width > 1e-6:
                        profile = self._build_transition_profile(
                            src_lane,
                            target_lane,
                            side_sign,
                            width,
                            window_lo,
                            window_hi,
                            return_start,
                            return_end,
                        )
                        if len(profile) < 4:
                            return None, False
                        start_step, baseline, already_moving = choose_start(profile)
                        if start_step is None:
                            return None, False

        half_width = 0.5 * width
        sorted_t = sorted(profile)
        first_valid = self.first_valid if self.first_valid is not None else 0
        p_first = profile.get(first_valid)
        if already_displaced or (p_first is not None and p_first >= half_width):
            # Crossing already happened before the first observed sample.
            p_early = p_first if p_first is not None else profile[min(profile)]
            t_cross: int | None = None if p_early >= half_width else None
        else:
            t_cross = None
        # Crossing time is observed only if we had a sample before/at crossing.
        crossed = [t for t in sorted_t if t >= start_step and profile[t] >= half_width]
        if crossed:
            if (
                p_first is not None
                and p_first >= half_width
                and start_step <= first_valid + cfg.left_censor_steps
            ):
                t_cross = None
            else:
                t_cross = int(crossed[0])
        left_censored = bool(
            start_step <= first_valid + cfg.left_censor_steps
            and (
                (
                    p_first is not None
                    and p_first > baseline + max(cfg.start_offset_min_m, 0.08 * width)
                )
                or already_displaced
            )
        )

        peak_step = max((t for t in sorted_t if t >= start_step), key=lambda t: profile[t])
        peak_val = float(profile[peak_step])

        # Target-side range (exclude a return-to-source tail).
        target_limit = window_hi
        if return_start is not None:
            target_limit = min(target_limit, return_start - 1)
        target_times = [t for t in sorted_t if t >= start_step and t <= target_limit]

        # Settle check.
        settle_tol = cfg.settle_fraction * width
        settle_times_steps = max(1, int(cfg.settle_steps))
        settle_t: int | None = None
        settle_doubt_t: int | None = None
        candidate_start = max(t_cross, b_start) if t_cross is not None else max(start_step, b_start)
        for idx_t, t in enumerate(target_times):
            if t < candidate_start:
                continue
            if abs(profile[t] - width) <= settle_tol:
                ok = True
                for k in range(settle_times_steps):
                    if idx_t + k >= len(target_times):
                        ok = False
                        break
                    u = target_times[idx_t + k]
                    if u != t + k or abs(profile[u] - width) > settle_tol:
                        ok = False
                        break
                if ok:
                    settle_t = int(t)
                    break
        if settle_t is None:
            doubt_tol = cfg.settle_doubt_fraction * width
            for idx_t, t in enumerate(target_times):
                if t < candidate_start:
                    continue
                if abs(profile[t] - width) <= doubt_tol:
                    ok = True
                    for k in range(settle_times_steps):
                        if idx_t + k >= len(target_times):
                            ok = False
                            break
                        u = target_times[idx_t + k]
                        if u != t + k or abs(profile[u] - width) > doubt_tol:
                            ok = False
                            break
                    if ok:
                        settle_doubt_t = int(t)
                        break

        # Return check: look for return to the source baseline after the peak.
        return_tol = max(cfg.center_return_min_m, 0.18 * width)
        return_t: int | None = None
        if return_idx is not None and return_start is not None:
            for t in range(return_start, min(window_hi, return_end or window_hi) + 1):
                if t in profile and profile[t] <= baseline + return_tol:
                    return_t = int(t)
                    break
            if return_t is None:
                return_t = int(return_start)
        else:
            after_peak = [
                t
                for t in sorted_t
                if t > peak_step and t >= start_step and profile[t] <= baseline + return_tol
            ]
            # Only treat as a return if the body had moved appreciably first.
            if after_peak and peak_val - baseline >= self._aborted_shift_thresholds(width)[1]:
                # A settled completed change followed much later by a return is
                # actually two changes; settlement wins below.
                return_t = int(after_peak[0])

        # Decide the stage.
        stage: LaneChangeStage | None = None
        end_step: int | None = None
        doubts: list[str] = []
        if settle_t is not None and (return_t is None or settle_t <= return_t):
            stage = LaneChangeStage.COMPLETED
            end_step = settle_t
        elif return_t is not None:
            stage = LaneChangeStage.ABORTED
            end_step = return_t
        elif settle_doubt_t is not None:
            stage = LaneChangeStage.COMPLETED
            end_step = settle_doubt_t
            doubts.append("not_settled")
        elif t_cross is not None:
            # Crossed into the target lane but did not reach the centre.
            last_target = target_times[-1] if target_times else peak_step
            since_cross = int(self.last_valid) - int(t_cross) if self.last_valid is not None else 0
            settle_window = max(1, int(round(cfg.in_progress_settle_window_s / DT)))
            if target_limit < (self.last_valid or N_STEPS - 1):
                stage = LaneChangeStage.COMPLETED
                end_step = int(target_limit)
                doubts.append("not_settled")
            elif (
                self.last_valid is not None
                and last_target >= self.last_valid - 1
                and since_cross > settle_window
            ):
                stage = LaneChangeStage.COMPLETED
                end_step = int(self.last_valid)
                doubts.append("not_settled")
            elif self.last_valid is not None and last_target >= self.last_valid - 1:
                stage = LaneChangeStage.IN_PROGRESS
                end_step = int(self.last_valid)
            else:
                return None, False
        else:
            # Never crossed the boundary; only an observation-end attempt is
            # a lane-change candidate.
            last_target = target_times[-1] if target_times else peak_step
            if self.last_valid is not None and last_target >= self.last_valid - 1:
                stage = LaneChangeStage.IN_PROGRESS
                end_step = int(self.last_valid)
            else:
                return None, False

        if end_step is None:
            return None, False

        observed_vals = [profile[t] for t in sorted_t if start_step <= t <= end_step]
        if len(observed_vals) < 2 or (
            max(observed_vals) - min(observed_vals) < cfg.min_observed_motion_m - 1e-9
        ):
            return None, False

        # Shift, duration and structural checks.
        if stage == LaneChangeStage.ABORTED:
            shift = float(
                max(profile[t] for t in sorted_t if start_step <= t <= end_step) - baseline
            )
            duration = (end_step - start_step) * DT
            doubt, reject = self._duration_doubt(
                duration,
                cfg.aborted_min_s,
                cfg.aborted_doubt_min_s,
                cfg.aborted_max_s,
                cfg.aborted_extra_s,
            )
            if reject:
                return None, False
            if doubt:
                doubts.append(doubt)
            clear_shift, doubt_shift = self._aborted_shift_thresholds(width)
            if shift < clear_shift - 1e-9:
                if shift >= doubt_shift - 1e-9:
                    doubts.append("small_lateral_shift")
                else:
                    return None, False
        else:
            shift = float(
                max(profile[t] for t in sorted_t if start_step <= t <= end_step) - baseline
            )
            duration = (end_step - start_step) * DT
            if stage == LaneChangeStage.COMPLETED:
                if not left_censored:
                    doubt, reject = self._duration_doubt(
                        duration,
                        cfg.min_change_s,
                        cfg.min_change_doubt_s,
                        cfg.max_change_s,
                        cfg.max_change_extra_s,
                    )
                    if reject:
                        return None, False
                    if doubt:
                        doubts.append(doubt)
                min_shift = cfg.lateral_fraction_min * width
                doubt_shift = cfg.lateral_doubt_fraction * width
                if shift < min_shift - 1e-9:
                    if shift >= doubt_shift - 1e-9:
                        doubts.append("small_lateral_shift")
                    else:
                        return None, False
            else:  # IN_PROGRESS
                doubt, reject = self._duration_doubt(
                    duration,
                    cfg.in_progress_min_s,
                    cfg.in_progress_doubt_min_s,
                    cfg.max_change_s,
                    cfg.max_change_extra_s,
                )
                if reject:
                    return None, False
                if doubt:
                    doubts.append(doubt)
                min_shift, doubt_shift = self._in_progress_shift_thresholds(width)
                if shift < min_shift - 1e-9:
                    if shift >= doubt_shift - 1e-9:
                        doubts.append("small_lateral_shift")
                    else:
                        return None, False
                if t_cross is None and left_censored:
                    p_start = profile.get(first_valid)
                    if p_start is not None:
                        progress = peak_val - p_start
                        if progress < cfg.left_censored_progress_fraction * width - 1e-9:
                            return None, False

        heading_state = self._heading_doubt_or_reject(start_step, end_step)
        if heading_state == "reject":
            return None, False
        if heading_state == "doubt":
            doubts.append("heading_change")

        xy_ref = self._xy_at(
            self._nearest_valid(t_cross if t_cross is not None else peak_step) or 0
        )
        if xy_ref is None:
            return None, False
        merge_state, _remaining = self._source_merge_state(src_lane, xy_ref)
        if merge_state == "reject":
            return None, False
        if merge_state == "doubt":
            doubts.append("near_merge_or_lane_end")

        # Obstacle avoidance and driveway handling.
        if stage == LaneChangeStage.ABORTED:
            obstacle = self._obstacle_state(src_lane, start_step, end_step, width)
            if obstacle == "clear":
                if shift < cfg.lateral_fraction_min * width:
                    return None, False
                doubts.append("obstacle_avoidance")
            elif obstacle == "dubious":
                doubts.append("obstacle_avoidance")
        elif stage == LaneChangeStage.IN_PROGRESS:
            obstacle = self._obstacle_state(src_lane, start_step, end_step, width)
            if obstacle in ("clear", "dubious"):
                doubts.append("obstacle_avoidance")

        path_points = []
        for t in {
            start_step,
            peak_step,
            end_step,
            t_cross if t_cross is not None else end_step,
        }:
            p = self._xy_at(t)
            if p is not None:
                path_points.append(p)
        driveway = self._driveway_state(path_points, str(stage))
        if driveway == "clear":
            return None, False
        if driveway == "dubious":
            doubts.append("driveway")

        # Left censor also if the first valid sample is already past the centre.
        if (
            self.first_valid is not None
            and self.first_valid in profile
            and profile[self.first_valid] >= half_width
            and start_step <= self.first_valid + cfg.left_censor_steps
        ):
            left_censored = True

        stage_route = self._route_for(stage, src_lane, target_lane, start_step, end_step)
        change = LaneChange(
            agent=self.agent,
            stage=stage,
            side=side,
            from_lane=int(src_lane),
            to_lane=int(target_lane),
            t_start=int(start_step),
            t_cross=None if t_cross is None else int(t_cross),
            t_end=int(end_step),
            lateral_shift_m=float(shift),
            lane_width_m=float(width),
            route=stage_route,
            left_censored=left_censored,
            doubts=tuple(dict.fromkeys(doubts)),
        )
        skip_next = bool(
            stage == LaneChangeStage.ABORTED
            and return_idx is not None
            and return_idx == run_idx + 2
        )
        return change, skip_next

    # -- same-lane lateral excursions ------------------------------------

    def _same_lane_attempts(self) -> list[LaneChange]:
        cfg = self.config
        out: list[LaneChange] = []
        if self.first_valid is None or self.last_valid is None:
            return out
        for run_idx, (lane, r_start, r_end) in enumerate(self.runs):
            if self._is_intersection(lane):
                continue
            lane_obj = self.scenario.map.lanes.get(int(lane))
            if lane_obj is None:
                continue
            geom = self.geom.get(lane)
            if geom is None:
                continue
            # d relative to the lane centreline for valid steps of this run.
            dvals: dict[int, float] = {}
            for t in range(max(r_start, self.first_valid), min(r_end, self.last_valid) + 1):
                p = self._xy_at(t)
                if p is None:
                    continue
                _s, d, dist = geom.project(p)
                if np.isfinite(d):
                    dvals[int(t)] = float(d)
            if len(dvals) < 3:
                continue
            min_steps = max(3, int(round(cfg.aborted_doubt_min_s * 0.5 / DT)))
            if len(dvals) < min_steps:
                continue
            finite_vals = np.asarray(list(dvals.values()), dtype=np.float64)
            center = float(np.median(finite_vals))
            times_sorted = sorted(dvals)
            for side_sign, side in ((1, "left"), (-1, "right")):
                x = {t: float(side_sign * dvals[t]) for t in times_sorted}
                # Group at the doubtful (slightly smaller) threshold so that a
                # near-miss excursion is returned with a doubt instead of being
                # silently discarded.  The clear/aborted threshold is applied
                # after the duration and return checks.
                threshold = center + cfg.aborted_shift_m * cfg.aborted_doubt_scale
                above = [t for t in times_sorted if x[t] >= threshold - 1e-9]
                if not above:
                    continue
                # Group contiguous threshold crossings (allow one-step dips).
                groups: list[list[int]] = []
                cur = [above[0]]
                for t in above[1:]:
                    if t - cur[-1] <= 2:
                        cur.append(t)
                    else:
                        groups.append(cur)
                        cur = [t]
                groups.append(cur)
                for grp in groups:
                    peak_t = max(grp, key=lambda t: x[t])
                    peak_val = float(x[peak_t])
                    # Find the departure step: walk back to near the source centre.
                    walk_from = min(grp)
                    pos = times_sorted.index(walk_from)
                    start_offset = max(
                        cfg.start_offset_min_m,
                        cfg.start_offset_fraction * cfg.fallback_lane_width_m,
                    )
                    while pos > 0:
                        prev_t = times_sorted[pos - 1]
                        if prev_t not in dvals or times_sorted[pos] - prev_t > 2:
                            break
                        if x[prev_t] <= center + start_offset:
                            break
                        pos -= 1
                    onset_t = times_sorted[pos]
                    left_censored = bool(
                        onset_t <= (self.first_valid or 0) + cfg.left_censor_steps
                        and x[onset_t]
                        > center + max(cfg.start_offset_min_m, 0.08 * cfg.fallback_lane_width_m)
                        and (not dvals_before(dvals, onset_t))
                    )
                    # Search for a return to near the source centre after the peak.
                    return_t: int | None = None
                    return_tol = max(cfg.center_return_min_m, 0.10 * cfg.fallback_lane_width_m)
                    for t in times_sorted:
                        if t <= peak_t:
                            continue
                        if t < return_tol_time(onset_t, peak_t):
                            continue
                        if x[t] <= center + return_tol:
                            return_t = int(t)
                            break
                    # Nothing returned: an observation-end or a settled move
                    # into the adjacent lane without a lane-id transition.
                    no_return_stage: LaneChangeStage | None = None
                    no_return_end: int | None = None
                    if return_t is None:
                        t_ref = max(times_sorted, key=lambda t: x[t])
                        selected = self._validated_target_lane(lane, side_sign, t_ref)
                        if selected is None:
                            continue
                        target_lane, width = selected
                        # Did it settle in the adjacent lane even though the
                        # lane assignment never switched?
                        settle_tol = cfg.settle_fraction * width
                        settle_steps = max(1, int(cfg.settle_steps))
                        start_search = [t for t in times_sorted if t >= onset_t]
                        for k, t in enumerate(start_search):
                            if abs(x[t] - width) > settle_tol:
                                continue
                            ok = True
                            for j in range(settle_steps):
                                if k + j >= len(start_search) or start_search[k + j] != t + j:
                                    ok = False
                                    break
                                if abs(x[start_search[k + j]] - width) > settle_tol:
                                    ok = False
                                    break
                            if ok:
                                no_return_stage = LaneChangeStage.COMPLETED
                                no_return_end = int(t)
                                break
                        if no_return_stage is None:
                            is_last = run_idx == len(self.runs) - 1
                            if is_last and r_end >= self.last_valid - 1:
                                no_return_stage = LaneChangeStage.IN_PROGRESS
                                no_return_end = int(self.last_valid)
                            else:
                                continue
                    else:
                        # Fall through to the return/aborted path.
                        target_lane = lane
                        width = cfg.fallback_lane_width_m

                    # Determine target lane while measuring (for returns too).
                    # For returns, select at the crossing or the peak.
                    t_ref = peak_t
                    selected = self._validated_target_lane(lane, side_sign, t_ref)
                    if selected is None:
                        continue
                    target_lane, width = selected
                    # Crossing time where the body centre actually crossed the
                    # boundary, using the measured lane width.
                    half_width = 0.5 * width
                    x_abs = {t: side_sign * dvals[t] for t in times_sorted}
                    crossed = [
                        t
                        for t in times_sorted
                        if onset_t
                        <= t
                        <= (
                            return_t if return_t is not None else (no_return_end or self.last_valid)
                        )
                        and x_abs[t] >= half_width
                    ]
                    if crossed:
                        if (
                            self.first_valid is not None
                            and crossed[0] <= self.first_valid
                            and x_abs[self.first_valid] >= half_width
                            and not dvals_before(dvals, onset_t)
                        ):
                            t_cross = None
                        else:
                            t_cross = int(crossed[0])
                    else:
                        t_cross = None
                    if return_t is not None:
                        stage = LaneChangeStage.ABORTED
                        end_step = int(return_t)
                        duration = (end_step - onset_t) * DT
                        doubt, reject = self._duration_doubt(
                            duration,
                            cfg.aborted_min_s,
                            cfg.aborted_doubt_min_s,
                            cfg.aborted_max_s,
                            cfg.aborted_extra_s,
                        )
                        if reject:
                            continue
                        doubts: list[str] = []
                        if doubt:
                            doubts.append(doubt)
                        shift_val = float(
                            max(x[t] for t in times_sorted if onset_t <= t <= end_step) - center
                        )
                        clear_shift, doubt_shift = self._aborted_shift_thresholds(width)
                        if shift_val < clear_shift - 1e-9:
                            if shift_val >= doubt_shift - 1e-9:
                                doubts.append("small_lateral_shift")
                            else:
                                continue
                    else:
                        stage = no_return_stage
                        end_step = int(no_return_end)
                        if stage is None or end_step is None:
                            continue
                        # Recompute no-return crossing using the selected target if
                        # the first selection differed.
                        if t_cross is None:
                            crossed2 = [
                                t
                                for t in times_sorted
                                if onset_t <= t <= end_step and x_abs[t] >= half_width
                            ]
                            if crossed2:
                                t_cross = int(crossed2[0])
                        duration = (end_step - onset_t) * DT
                        doubts = []
                        if stage == LaneChangeStage.COMPLETED:
                            if not left_censored:
                                doubt, reject = self._duration_doubt(
                                    duration,
                                    cfg.min_change_s,
                                    cfg.min_change_doubt_s,
                                    cfg.max_change_s,
                                    cfg.max_change_extra_s,
                                )
                                if reject:
                                    continue
                                if doubt:
                                    doubts.append(doubt)
                            shift_val = float(
                                max(x[t] for t in times_sorted if onset_t <= t <= end_step) - center
                            )
                            if shift_val < cfg.lateral_fraction_min * width - 1e-9:
                                if shift_val >= cfg.lateral_doubt_fraction * width - 1e-9:
                                    doubts.append("small_lateral_shift")
                                else:
                                    continue
                        else:
                            doubt, reject = self._duration_doubt(
                                duration,
                                cfg.in_progress_min_s,
                                cfg.in_progress_doubt_min_s,
                                cfg.max_change_s,
                                cfg.max_change_extra_s,
                            )
                            if reject:
                                continue
                            if doubt:
                                doubts.append(doubt)
                            shift_val = float(
                                max(x[t] for t in times_sorted if onset_t <= t <= end_step) - center
                            )
                            min_shift, doubt_shift = self._in_progress_shift_thresholds(width)
                            if shift_val < min_shift - 1e-9:
                                if shift_val >= doubt_shift - 1e-9:
                                    doubts.append("small_lateral_shift")
                                else:
                                    continue
                            if t_cross is None and left_censored:
                                p_start = x.get(
                                    self.first_valid if self.first_valid is not None else onset_t
                                )
                                if p_start is not None:
                                    progress = peak_val - p_start
                                    if (
                                        progress
                                        < cfg.left_censored_progress_fraction * width - 1e-9
                                    ):
                                        continue

                    # Ensure the attempted movement truly departs from the
                    # lane centre.  A left-censored sample that is already
                    # displaced and only returns towards the centre is not an
                    # observed lane-change attempt (it is centering / drift).
                    if peak_t <= onset_t and not left_censored:
                        continue
                    if onset_t == r_start and x[onset_t] > center + 0.30:
                        outward_rise = peak_val - x[onset_t]
                        if peak_t <= onset_t or outward_rise < max(0.30, 0.5 * (peak_val - center)):
                            continue

                    heading_state = self._heading_doubt_or_reject(onset_t, end_step)
                    if heading_state == "reject":
                        continue
                    if heading_state == "doubt":
                        doubts.append("heading_change")

                    xy_ref = self._xy_at(self._nearest_valid(peak_t) or peak_t)
                    if xy_ref is None:
                        continue
                    merge_state, _rem = self._source_merge_state(lane, xy_ref)
                    if merge_state == "reject":
                        continue
                    if merge_state == "doubt":
                        doubts.append("near_merge_or_lane_end")

                    if stage == LaneChangeStage.ABORTED:
                        obstacle = self._obstacle_state(lane, onset_t, end_step, width)
                        if obstacle == "clear":
                            if shift_val < cfg.lateral_fraction_min * width:
                                continue
                            doubts.append("obstacle_avoidance")
                        elif obstacle == "dubious":
                            doubts.append("obstacle_avoidance")
                    elif stage == LaneChangeStage.IN_PROGRESS:
                        obstacle = self._obstacle_state(lane, onset_t, end_step, width)
                        if obstacle in ("clear", "dubious"):
                            doubts.append("obstacle_avoidance")

                    path_points = []
                    for t in {
                        onset_t,
                        peak_t,
                        end_step,
                        t_cross if t_cross is not None else end_step,
                    }:
                        p = self._xy_at(t)
                        if p is not None:
                            path_points.append(p)
                    driveway = self._driveway_state(path_points, str(stage))
                    if driveway == "clear":
                        continue
                    if driveway == "dubious":
                        doubts.append("driveway")

                    route = self._route_for(stage, lane, target_lane, onset_t, end_step)
                    out.append(
                        LaneChange(
                            agent=self.agent,
                            stage=stage,
                            side=side,
                            from_lane=int(lane),
                            to_lane=int(target_lane),
                            t_start=int(onset_t),
                            t_cross=None if t_cross is None else int(t_cross),
                            t_end=int(end_step),
                            lateral_shift_m=float(shift_val),
                            lane_width_m=float(width),
                            route=route,
                            left_censored=left_censored,
                            doubts=tuple(dict.fromkeys(doubts)),
                        )
                    )
        return out


def dvals_before(dvals: dict[int, float], step: int) -> bool:
    """True if there is any observed sample strictly before ``step``."""
    return any(t < step for t in dvals)


def return_tol_time(onset_t: int, peak_t: int) -> int:
    """Earliest time from which a return to the source centre may be counted."""
    return max(onset_t + 1, peak_t)


def find_lane_changes(ctx: ScenarioContext, agent: int) -> list[LaneChange]:
    """Lane changes of ``agent`` in time order, for subjects and opponents alike.

    A lane-id change alone is not a lane change: real lateral motion between
    neighbouring lanes is required. Forks, connectors and lanes that end or
    join another lane (see ``merges``) are not lane changes.
    """
    scenario = ctx.scenario
    idx = int(agent)
    n = len(scenario.agents.ids)
    if not (0 <= idx < n):
        return []
    if int(scenario.agents.types[idx]) != int(AgentType.VEHICLE):
        return []
    return _LaneChangeDetector(ctx, idx, DEFAULT_CONFIG).find()


__all__ = [
    "DEFAULT_CONFIG",
    "DOUBT_NAMES",
    "LaneChange",
    "LaneChangeConfig",
    "LaneChangeStage",
    "find_lane_changes",
]
