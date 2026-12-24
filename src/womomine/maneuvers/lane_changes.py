"""Lane changes and lane-change attempts (used by B1 and B3).

The detector answers one question at a time:

* when the heading relative to a lane path swung away and returned parallel
  (``heading_swings``),
* where the body moved sideways relative to that continuous lane path,
* which separate lane runs beside it at the boundary crossing,
* whether the movement leaves one path and approaches the other by the same
  amount, or is only a bend, a widening, a fork/merge or jitter,
* whether it finished, was still under way when observation ended, or returned.

A movement is a lane change only when the relative heading newly grew
(``grew``) on both the source and target paths, the vehicle itself turned
(``own_turn_rad``), and the lateral position moved from the source path towards
the adjacent target path by comparable amounts.  A heading that only decays
after a turn is not a lane change.

Doubtful cases are kept rather than silently dropped.  ``LaneChange.doubts``
contains the names of checks that were missed only slightly or reasons that
should be reported without erasing the movement.  The check names and their
meanings are:

``"small_lateral_shift"``
    Completed: lateral shift < 0.60 lane width but >= 0.45 lane width.
    In-progress: shift < 0.50 lane width but >= 0.35 lane width.
    Aborted: the body side passed the lane boundary but by less than the
    0.30 m clearance for a clear abort.
``"short_duration"``
    Completed/aborted duration below the clear minimum (0.6 s completed,
    1.0 s aborted) but at least 0.75 of it (0.45 s / 0.75 s); in-progress
    below 0.5 s but at least 0.4 s.  Tiny flickers below that are not
    returned.
``"long_duration"``
    Duration above the clear maximum (9 s completed, 8 s aborted) but within
    2 s of it.  Slower drifts beyond that are not a lane change.
``"heading_change"``
    Peak of the relative heading swing above 60 degrees (up to 70 degrees);
    larger swings are turns/curves rather than a lane change.
``"weak_heading_swing"``
    The new heading swing grew less than the clear 0.03 rad (but at least
    0.015 rad).  Kept with this reason rather than dropped.
``"weak_own_turn"``
    The vehicle's own heading changed by less than the clear 0.02 rad (but
    at least 0.01 rad) while the relative swing grew.  Kept with this reason.
``"start_not_observed"``
    The observation began while the heading swing was already under way.
    Also recorded in ``LaneChange.left_censored``.
``"end_not_observed"``
    The observation ended before the heading returned parallel.  Also
    recorded through ``LaneChangeStage.IN_PROGRESS``.
``"near_merge_or_lane_end"``
    Retained for callers that inspect the documented list.  A lane ending or
    merging ahead of a boundary crossed between two separate lanes is still a
    lane change; it is not rejected or treated as an abort.
``"not_settled"``
    The body crossed into the target lane and stayed there, but its lateral
    offset from the target centre stayed above 0.20 lane widths instead of
    settling inside 0.20 widths.
``"obstacle_avoidance"``
    A slow/stopped object was in the source lane ahead during the movement.
    Reported as a reason; the movement is not dropped.
``"driveway"``
    The movement happened within 3 m of a driveway polygon.  Reported as a
    reason; the movement is not dropped.
``"after_turn"``
    The vehicle had just completed a left/right/U turn (a non-straight
    intersection connector) and moved towards a farther lane before settling
    in the entry lane.  A lane change after driving settled in a lane, or
    after crossing an intersection straight, does not carry this doubt.
``"in_intersection"``
    The movement or its boundary crossing took place on a lane that
    ``LaneGraph`` marks as part of an intersection.  Reported, never dropped.

Structural exclusions (no separate beside lane at the crossing, the crossing
outside the beside range, a fork/merge rather than two parallel lanes, a
single path moving with the road, heading that only decays after a turn, or
lateral jitter without a real lateral shift) are not returned at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from womomine import geometry, route_extension
from womomine.context import ScenarioContext
from womomine.geometry import agent_size, wrap_angle
from womomine.heading_swings import (
    DEFAULT_CONFIG as HEADING_SWING_CONFIG,
)
from womomine.heading_swings import (
    HeadingSwing,
    HeadingSwingConfig,
    heading_swings,
)
from womomine.lane_paths import Beside, LanePath, lane_path, path_beside
from womomine.types import AgentType

N_STEPS = 91
DT = 0.1

DOUBT_NAMES: tuple[str, ...] = (
    "small_lateral_shift",
    "short_duration",
    "long_duration",
    "heading_change",
    "weak_heading_swing",
    "weak_own_turn",
    "start_not_observed",
    "end_not_observed",
    "near_merge_or_lane_end",
    "not_settled",
    "obstacle_avoidance",
    "driveway",
    "after_turn",
    "in_intersection",
)

# Doubts that leave no evidence of an aborted change.
UNCLEAR_SWING = frozenset(
    {
        "weak_heading_swing",
        "weak_own_turn",
        "start_not_observed",
        "small_lateral_shift",
        "in_intersection",
    }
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
    """Thresholds with units, tuned on training shards only."""

    dt: float = DT
    fallback_lane_width_m: float = 3.5
    min_lane_width_m: float = 2.0
    max_lane_width_m: float = 6.5
    # Both the source and target path must show a newly growing heading swing.
    # 11.1's independent 3-shard check gave 0.03 rad (82/96 clear detections,
    # 39/41 misses without a preceding turn); on dev shard 0 reference moves
    # the 10th/5th percentiles were 0.026/0.018 rad, so 0.015 keeps weak
    # swings with "weak_heading_swing" instead of dropping them.
    min_growth_rad: float = 0.03
    growth_doubt_rad: float = 0.012
    # The vehicle's own heading must change, not only the path under it.  A
    # car going straight through a branching lane has own_turn_rad near 0.
    # We check the magnitude: on a curving road the road turn can dominate
    # while the vehicle still turns relative to the road.  Dev reference
    # |own_turn_rad| 10th/5th percentiles were 0.019/0.012 rad.
    min_own_turn_rad: float = 0.02
    own_turn_doubt_rad: float = 0.01
    max_start_offset_fraction: float = 0.60  # source path centre to start
    lateral_fraction_min: float = 0.60
    lateral_doubt_fraction: float = 0.45  # 0.75 of clear threshold
    settle_fraction: float = 0.20
    settle_doubt_fraction: float = 0.35
    min_change_s: float = 0.6
    min_change_doubt_s: float = 0.45
    max_change_s: float = 9.0
    max_change_extra_s: float = 2.0
    # Dev reference peak relative headings: 95th percentile 0.72 rad (41 deg),
    # 99th 1.01 rad (58 deg); 60 deg flags the tail without dropping it.
    max_heading_change_rad: float = np.deg2rad(60.0)
    heading_doubt_extra_rad: float = np.deg2rad(10.0)
    recent_turn_lookback_s: float = 2.5
    recent_turn_rad: float = np.deg2rad(40.0)  # own heading, from before a change to its end
    max_shift_fraction: float = 1.5
    after_turn_settle_s: float = 0.5
    # Allow for the heading smoothing lag (~0.3 s at road speed).
    after_turn_start_tolerance_m: float = 3.0
    left_censor_steps: int = 2
    settle_steps: int = 3
    return_gap_s: float = 0.5
    return_min_decrease_fraction: float = 0.20
    aborted_body_clearance_m: float = 0.30  # body side passes boundary by this
    aborted_min_s: float = 1.0
    aborted_doubt_min_s: float = 0.75
    aborted_max_s: float = 8.0
    aborted_extra_s: float = 2.0
    in_progress_shift_fraction: float = 0.50
    in_progress_doubt_fraction: float = 0.35
    in_progress_min_s: float = 0.5
    in_progress_doubt_min_s: float = 0.4
    obstacle_lookahead_m: float = 30.0
    obstacle_lateral_fraction: float = 0.75
    obstacle_speed_mps: float = 2.5
    driveway_buffer_m: float = 3.0
    route_extension_m: float = 30.0
    min_observed_motion_m: float = 0.35
    # Cheap screen before the expensive beside lookup; final body-clearance and
    # lateral-shift thresholds still decide below.
    min_swing_lateral_m: float = 0.25
    # Lateral fallback when the heading swing is weak or missing: start and
    # end near lane centres, and a decay-only swing from a large initial angle
    # is still treated as a turn exit, not a lane change.
    lateral_center_fraction: float = 0.25
    lateral_min_peak_fraction: float = 0.50
    lateral_settle_steps: int = 3
    max_decay_start_rad: float = 0.20
    left_censored_progress_fraction: float = 0.25
    same_movement_min_ratio: float = 0.50
    heading_config: HeadingSwingConfig = HEADING_SWING_CONFIG


DEFAULT_CONFIG = LaneChangeConfig()


def _wrap(angle: float) -> float:
    return float(wrap_angle(float(angle)))


def _path_length(path: LanePath) -> float:
    pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return geometry.polyline_length(pts)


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
        self.xy = np.asarray(self.interp.xy[self.agent], dtype=np.float64)
        valid_steps = np.flatnonzero(self.valid & np.isfinite(self.xy).all(axis=-1))
        self.valid_steps = valid_steps
        self.first_valid = int(valid_steps[0]) if valid_steps.size else None
        self.last_valid = int(valid_steps[-1]) if valid_steps.size else None
        self._driveways = self._build_driveways()
        self._agent_length, self._agent_width = agent_size(self.agents, self.agent)
        traj = [self.xy[int(t)] for t in valid_steps]
        cleaned = geometry.route_points(np.asarray(traj, dtype=np.float64)) if traj else None
        self.traj_pts = cleaned if cleaned is not None else np.zeros((0, 2), dtype=np.float64)
        self._path_cache: dict[int, LanePath] = {}
        self._single_cache: dict[int, LanePath] = {}
        self._beside_cache: dict[tuple[tuple[int, ...], int, str], Beside | None] = {}
        self._swing_cache: dict[tuple[tuple[int, ...], int], tuple[HeadingSwing, ...]] = {}
        self._driveway_polys: list[object] = self._driveways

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
        p = self.xy[step]
        return p if np.isfinite(p).all() else None

    def _is_intersection(self, lane_id: int) -> bool:
        try:
            return bool(self.graph.is_intersection_lane(int(lane_id)))
        except Exception:
            return False

    def _single_path(self, lane_id: int) -> LanePath | None:
        lid = int(lane_id)
        cached = self._single_cache.get(lid)
        if cached is not None:
            return cached
        path = lane_path(self.ctx, lid, back_m=0.0, ahead_m=0.0)
        if not path.lane_ids:
            return None
        self._single_cache[lid] = path
        return path

    def _own_turn_span(self, t0: int, t1: int) -> float:
        if int(t1) <= int(t0):
            return 0.0
        valid = np.asarray(self.interp.valid[self.agent], dtype=bool)
        heading = np.asarray(self.interp.heading[self.agent], dtype=np.float64)
        lo = max(0, int(t0))
        hi = min(len(heading) - 1, int(t1))
        sel = valid[lo : hi + 1] & np.isfinite(heading[lo : hi + 1])
        if not np.any(sel):
            return 0.0
        h = heading[lo : hi + 1][sel]
        if len(h) < 2:
            return 0.0
        return float(np.unwrap(h)[-1] - np.unwrap(h)[0])

    def _beside(self, path: LanePath, s: float, side: str) -> Beside | None:
        key = (tuple(path.lane_ids), int(round(float(s) * 10.0)), side)
        if key in self._beside_cache:
            return self._beside_cache[key]
        result = path_beside(
            self.ctx,
            path,
            float(s),
            side,
            follow=self.traj_pts if len(self.traj_pts) >= 2 else None,
        )
        self._beside_cache[key] = result
        return result

    def _swings(self, path: LanePath) -> tuple[HeadingSwing, ...]:
        key = (tuple(path.lane_ids), int(round(_path_length(path) * 10.0)))
        cached = self._swing_cache.get(key)
        if cached is not None:
            return cached
        result = heading_swings(self.ctx, self.agent, path, self.config.heading_config)
        self._swing_cache[key] = result
        return result

    def _nearby_lane_ids(self, xy: np.ndarray, radius: float) -> list[int]:
        out: list[int] = []
        target = np.asarray(xy, dtype=np.float64).reshape(1, 2)
        for lid, lane in self.scenario.map.lanes.items():
            pts = np.asarray(lane.centerline, dtype=np.float64).reshape(-1, 2)
            if pts.shape[0] < 2 or not np.isfinite(pts).all():
                continue
            dist = geometry.polyline_distances(target, pts)[0]
            if np.isfinite(dist) and dist <= radius:
                out.append(int(lid))
        return out

    def _candidate_lane_ids(self) -> list[int]:
        ids: set[int] = set()
        lane_arr = getattr(self.track, "lane_id", None)
        if lane_arr is not None:
            for t in self.valid_steps.tolist():
                lid = int(lane_arr[int(t)])
                if lid >= 0:
                    ids.add(lid)
        # A few geometric fallbacks at the ends and middle in case the lane
        # matcher stayed off-lane around the movement.
        if self.valid_steps.size:
            picks = {
                int(self.valid_steps[0]),
                int(self.valid_steps[len(self.valid_steps) // 2]),
                int(self.valid_steps[-1]),
            }
            for t in sorted(picks):
                p = self._xy_at(t)
                if p is None:
                    continue
                for lid in self._nearby_lane_ids(p, self.config.max_lane_width_m * 1.5):
                    ids.add(lid)
        return sorted(ids)

    # -- lateral profiles --------------------------------------------------

    def _location_map(self, path: LanePath) -> dict[int, tuple[float, float]]:
        out: dict[int, tuple[float, float]] = {}
        if not self.valid_steps.size:
            return out
        xy = self.xy[self.valid_steps]
        s_arr, d_arr = path.locate(xy)
        for t, s_val, d_val in zip(
            self.valid_steps.tolist(), s_arr.tolist(), d_arr.tolist(), strict=True
        ):
            if np.isfinite(s_val) and np.isfinite(d_val):
                out[int(t)] = (float(s_val), float(d_val))
        return out

    def _duration_doubt(
        self, duration: float, min_s: float, doubt_min_s: float, max_s: float, extra_max_s: float
    ) -> tuple[str | None, bool]:
        if duration < min_s - 1e-9:
            if duration >= doubt_min_s - 1e-9:
                return "short_duration", False
            return None, True
        if duration > max_s + 1e-9:
            if duration <= max_s + extra_max_s + 1e-9:
                return "long_duration", False
            return None, True
        return None, False

    def _obstacle_doubt(
        self, path: LanePath, s_self: dict[int, float], start: int, end: int, width: float
    ) -> bool:
        cfg = self.config
        probes = sorted({int(start), int((start + end) // 2), int(end)})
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
            for t in probes:
                if not bool(self.interp.valid[other, t]):
                    continue
                p_o = np.asarray(self.interp.xy[other, t], dtype=np.float64)
                if not np.isfinite(p_o).all():
                    continue
                s_own = s_self.get(int(t))
                if s_own is None:
                    continue
                s_o, d_o = path.locate(p_o)
                if not np.isfinite(s_o) or not np.isfinite(d_o):
                    continue
                ahead = float(s_o - s_own)
                if ahead <= 1.0 or ahead > cfg.obstacle_lookahead_m:
                    continue
                if abs(float(d_o)) > cfg.obstacle_lateral_fraction * width:
                    continue
                vel = np.asarray(self.interp.vel[other, t], dtype=np.float64)
                if not np.isfinite(vel).all():
                    continue
                if float(np.linalg.norm(vel)) > cfg.obstacle_speed_mps:
                    continue
                return True
        return False

    def _driveway_doubt(self, points: list[np.ndarray]) -> bool:
        if not self._driveway_polys or not points:
            return False
        from shapely.geometry import Point

        for p in points:
            if not np.isfinite(p).all():
                continue
            pt = Point(float(p[0]), float(p[1]))
            for poly in self._driveway_polys:
                if float(poly.distance(pt)) <= self.config.driveway_buffer_m + 1e-9:
                    return True
        return False

    def _intersection_doubt(
        self, path: LanePath, s_vals: dict[int, float], times: list[int]
    ) -> bool:
        for t in times:
            s = s_vals.get(int(t))
            if s is None:
                continue
            lid = path.lane_at(float(s))
            if lid >= 0 and self._is_intersection(lid):
                return True
        return False

    def _after_turn_doubt(
        self, path: LanePath, s_vals: dict[int, float], onset_t: int, width: float
    ) -> bool:
        cfg = self.config
        if not path.lane_ids:
            return False
        start_s = s_vals.get(int(onset_t))
        if start_s is None:
            return False
        lane_starts = path.lane_start_s
        turn_end_s: float | None = None
        for idx, lid in enumerate(path.lane_ids):
            if not self._is_intersection(int(lid)):
                continue
            try:
                tt = self.graph.turn_type(int(lid))
            except Exception:
                continue
            if str(tt) == "STRAIGHT":
                continue
            lane_end = (
                float(lane_starts[idx + 1]) if idx + 1 < len(lane_starts) else _path_length(path)
            )
            if lane_end <= start_s + cfg.after_turn_start_tolerance_m and (
                turn_end_s is None or lane_end >= turn_end_s
            ):
                turn_end_s = lane_end
        if turn_end_s is None:
            return False
        exit_t: int | None = None
        finite_s = sorted((t, s) for t, s in s_vals.items() if t >= int(onset_t) - 200)
        for t, s in finite_s:
            if t < 0:
                continue
            if s >= turn_end_s - 1e-6:
                exit_t = int(t)
                break
        if exit_t is None:
            for t in sorted(s_vals):
                if s_vals[t] >= turn_end_s - 1e-6 and t <= onset_t:
                    exit_t = int(t)
                    break
        if exit_t is None:
            return False
        look_steps = max(1, int(round(cfg.recent_turn_lookback_s / DT)))
        if int(onset_t) - exit_t > look_steps:
            return False
        settle_tol = cfg.settle_fraction * width
        settle_steps = max(1, int(round(cfg.after_turn_settle_s / DT)))
        loc_map = self._location_map(path)
        run = 0
        for t in range(exit_t, int(onset_t)):
            entry = loc_map.get(int(t))
            if entry is None:
                run = 0
                continue
            d = entry[1]
            if np.isfinite(d) and abs(d) <= settle_tol:
                run += 1
                if run >= settle_steps:
                    return False
            else:
                run = 0
        return True

    # -- route -------------------------------------------------------------

    def _observed_route(self, start: int, end: int) -> np.ndarray:
        pts: list[np.ndarray] = []
        for t in range(max(0, int(start)), min(N_STEPS - 1, int(end)) + 1):
            p = self._xy_at(t)
            if p is None:
                continue
            if not pts or float(np.linalg.norm(p - pts[-1])) > 1e-6:
                pts.append(p)
        if not pts:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray(pts, dtype=np.float64)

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
            p = self._xy_at(int(t_end))
            if p is None:
                return route
            route = np.asarray([p], dtype=np.float64)
        ext_lane = from_lane if stage is LaneChangeStage.ABORTED else to_lane
        ext_path = self._single_path(int(ext_lane))
        if ext_path is None:
            return route
        lane_pts = np.asarray(ext_path.points, dtype=np.float64).reshape(-1, 2)
        if len(lane_pts) < 2:
            return route
        heading = float(self.interp.heading[self.agent, int(t_end)])
        return route_extension.extend_along(
            route, heading, lane_pts, self.config.route_extension_m
        )

    # -- main detection ----------------------------------------------------

    def find(self) -> list[LaneChange]:
        if self.first_valid is None or self.valid_steps.size < 2:
            return []
        changes: list[LaneChange] = []
        candidate_ids = self._candidate_lane_ids()
        if not candidate_ids:
            return []
        max_dist = (
            float(geometry.polyline_length(self.traj_pts)) if len(self.traj_pts) >= 2 else 0.0
        )
        span = max(120.0, max_dist + 60.0)
        seen_paths: set[tuple[tuple[int, ...], int]] = set()
        for lid in candidate_ids:
            path = self._path_cache.get(lid)
            if path is None:
                path = lane_path(
                    self.ctx,
                    int(lid),
                    follow=self.traj_pts if len(self.traj_pts) >= 2 else None,
                    back_m=span,
                    ahead_m=span,
                )
                self._path_cache[lid] = path
            if not path.lane_ids or len(path.points) < 2:
                continue
            key = (tuple(path.lane_ids), int(round(_path_length(path))))
            if key in seen_paths:
                continue
            seen_paths.add(key)
            changes.extend(c for c in self._changes_on_path(path) if self._is_supported(c))
        changes.sort(key=lambda c: (c.t_start, c.t_end, c.from_lane, c.to_lane))
        return self._deduplicate(changes)

    def _is_supported(self, change: LaneChange) -> bool:
        """Whether the doubts still leave a reason to call this a lane change."""
        doubts = set(change.doubts)
        if change.stage is LaneChangeStage.ABORTED:
            # Nothing but the swing out and back tells it from drifting in the lane.
            return not doubts & UNCLEAR_SWING
        # Two lanes in one go is fine, but not when nobody saw it start.
        too_far = change.lateral_shift_m > self.config.max_shift_fraction * change.lane_width_m
        if too_far and "start_not_observed" in doubts:
            return False
        if "weak_heading_swing" not in doubts:
            return True
        # Without a swing only the position speaks, and that also changes when
        # a wide turn ends in a farther lane.
        before = change.t_start - int(round(self.config.recent_turn_lookback_s / DT))
        turned = abs(self._own_turn_span(before, change.t_end))
        return "small_lateral_shift" not in doubts and turned <= self.config.recent_turn_rad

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
                        >= 0.5
                        * min(
                            ch.t_end - ch.t_start + 1,
                            prev.t_end - prev.t_start + 1,
                        )
                    )
                ):
                    duplicate = True
                    break
            if not duplicate:
                out.append(ch)
        return out

    def _changes_on_path(self, path: LanePath) -> list[LaneChange]:
        loc = self._location_map(path)
        if len(loc) < 2:
            return []
        s_by_t = {t: sd[0] for t, sd in loc.items()}
        d_by_t = {t: sd[1] for t, sd in loc.items()}
        swings = self._swings(path)
        consumed: set[int] = set()
        out: list[LaneChange] = []
        gap_steps = max(1, int(round(self.config.return_gap_s / DT)))
        accepted: set[int] = set()
        for i, sw in enumerate(swings):
            if i in consumed:
                continue
            growth = sw.peak_rad - sw.start_rad
            decay_only = not sw.grew and not sw.start_observed
            if not decay_only and (not sw.grew or growth < self.config.growth_doubt_rad - 1e-9):
                continue
            if decay_only and sw.peak_rad < self.config.growth_doubt_rad - 1e-9:
                continue
            own_val = (
                self._own_turn_span(sw.t_start, sw.t_end)
                if decay_only
                else sw.own_turn_rad
            )
            if abs(own_val) < self.config.own_turn_doubt_rad - 1e-9:
                continue
            if (
                sw.peak_rad
                > self.config.max_heading_change_rad
                + self.config.heading_doubt_extra_rad
                + 1e-9
            ):
                continue
            side_sign = 1.0 if sw.side == "left" else -1.0
            q_vals = [
                side_sign * d_by_t[t]
                for t in d_by_t
                if sw.t_start <= t <= sw.t_end
            ]
            if len(q_vals) < 2 or max(q_vals) - q_vals[0] < self.config.min_swing_lateral_m - 1e-9:
                continue
            # An opposite swing immediately after an accepted change, or after
            # a swing that started far from this path (it was arriving from
            # the target lane), is its return half rather than a new change.
            if i > 0:
                prev = swings[i - 1]
                if prev.side != sw.side and -1 <= sw.t_start - prev.t_end <= gap_steps:
                    d_prev = d_by_t.get(int(prev.t_start))
                    prev_off = (
                        abs((1.0 if prev.side == "left" else -1.0) * d_prev)
                        if d_prev is not None
                        else float("inf")
                    )
                    prev_bad_start = (
                        prev_off
                        > self.config.max_start_offset_fraction
                        * self.config.fallback_lane_width_m
                        + 1e-9
                    )
                    if i - 1 in accepted or prev_bad_start:
                        continue
            result = self._evaluate_swing(
                path, s_by_t, d_by_t, swings, i, consumed
            )
            if result is not None:
                out.append(result)
                accepted.add(i)
        out.extend(self._lateral_candidates(path, s_by_t, d_by_t, swings, out))
        return out

    def _lateral_candidates(
        self,
        path: LanePath,
        s_by_t: dict[int, float],
        d_by_t: dict[int, float],
        swings: tuple[HeadingSwing, ...],
        existing: list[LaneChange],
    ) -> list[LaneChange]:
        """Center-to-center lateral movements with weak or no heading swing.

        These are kept with ``weak_heading_swing``; decay-only turn exits and
        road forks/curves are still rejected by the same target checks.
        """
        cfg = self.config
        out: list[LaneChange] = []
        times = sorted(t for t in self.valid_steps.tolist() if int(t) in d_by_t and int(t) in s_by_t)
        if len(times) < 3:
            return out
        used: set[int] = set()
        fallback_width = cfg.fallback_lane_width_m
        for side, side_sign in (("left", 1.0), ("right", -1.0)):
            idx = 0
            while idx < len(times):
                t0 = times[idx]
                if t0 in used:
                    idx += 1
                    continue
                d0 = float(side_sign * d_by_t[t0])
                center0 = cfg.lateral_center_fraction * fallback_width
                if abs(d0) > center0 + 1e-9:
                    idx += 1
                    continue
                j = idx
                peak_val = d0
                peak_idx = idx
                while j < len(times):
                    t = times[j]
                    if j > idx and t > times[idx] + 90:
                        break
                    q = float(side_sign * d_by_t[t])
                    if q > peak_val:
                        peak_val = q
                        peak_idx = j
                    j += 1
                if peak_val < cfg.lateral_min_peak_fraction * fallback_width:
                    idx += 1
                    continue
                # refine with the actual target path beside the peak
                t_peak_candidate = times[peak_idx]
                s_peak = s_by_t.get(t_peak_candidate)
                beside = self._beside(path, float(s_peak), side) if s_peak is not None else None
                if beside is None:
                    idx += 1
                    continue
                width = float(beside.separation_m)
                if not np.isfinite(width) or width < cfg.min_lane_width_m or width > cfg.max_lane_width_m:
                    idx += 1
                    continue
                center_tol = cfg.lateral_center_fraction * width
                if abs(d0) > center_tol + 1e-9:
                    idx += 1
                    continue
                # find start: last time near source centre before leaving
                start_i = idx
                while start_i + 1 <= peak_idx:
                    t_next = times[start_i + 1]
                    if abs(float(d_by_t[t_next])) > center_tol + 1e-9:
                        break
                    start_i += 1
                t_start = times[start_i]
                # peak q using real width
                peak_val = float(side_sign * d_by_t[t_start])
                peak_i = start_i
                for k in range(start_i, min(len(times), peak_idx + 30)):
                    t = times[k]
                    if t > t_start + 90:
                        break
                    q = float(side_sign * d_by_t[t])
                    if q > peak_val:
                        peak_val = q
                        peak_i = k
                if peak_val < cfg.lateral_min_peak_fraction * width:
                    idx += 1
                    continue
                t_cross_guess = times[peak_i]
                # choose t_peak where lateral position is near mid/peak (inside beside range)
                s_peak = s_by_t.get(t_cross_guess)
                if s_peak is None:
                    idx += 1
                    continue
                beside_probe = self._beside(path, float(s_peak), side)
                if beside_probe is None:
                    idx += 1
                    continue
                # heading gate: decay-only swing from an observed start is a turn exit
                skip = False
                for sw in swings:
                    if sw.side != side:
                        continue
                    if sw.t_end < t_start - 2 or sw.t_start > times[min(len(times)-1, peak_i)] + 10:
                        continue
                    if not sw.grew and sw.start_observed:
                        skip = True
                        break
                    if not sw.grew and sw.start_rad > cfg.max_decay_start_rad + 1e-9:
                        skip = True
                        break
                if skip:
                    idx += 1
                    continue
                # determine end from lateral settle in target / return / observation end
                bpath = beside_probe.path
                settle_steps = max(1, int(cfg.lateral_settle_steps))
                end_i = None
                end_observed = False
                run = 0
                tgt_center_tol = cfg.lateral_center_fraction * width
                for k in range(peak_i, len(times)):
                    t = times[k]
                    if t > t_start + 90:
                        break
                    q = float(side_sign * d_by_t[t])
                    loc_b = self._xy_at(t)
                    db = None
                    if loc_b is not None:
                        s_b, d_b = bpath.locate(loc_b)
                        if np.isfinite(s_b) and np.isfinite(d_b):
                            db = abs(float(d_b))
                    if (db is not None and db <= tgt_center_tol + 1e-9):
                        run += 1
                        if run >= settle_steps:
                            end_i = k - settle_steps + 1
                            end_observed = True
                            break
                    else:
                        run = 0
                    # returned close to source centre after moving out
                    if q <= center_tol + 1e-9 and k > peak_i + 2 and max(float(side_sign * d_by_t[times[m]]) for m in range(peak_i, k + 1)) >= 0.5 * width:
                        end_i = k
                        end_observed = True
                        break
                if end_i is None:
                    end_i = len(times) - 1
                    end_observed = False
                t_end = times[end_i]
                t_peak = times[min(peak_i, end_i)]
                # skip if an existing change already covers this episode
                covered = False
                for ch in existing + out:
                    if ch.side != side:
                        continue
                    overlap = min(ch.t_end, t_end) - max(ch.t_start, t_start)
                    if overlap > 0 and overlap >= 0.3 * max(1, t_end - t_start):
                        covered = True
                        break
                if covered:
                    idx += 1
                    if idx <= peak_i:
                        idx = peak_i + 1
                    continue
                pseudo = HeadingSwing(
                    side=side,
                    t_start=int(t_start),
                    t_peak=int(t_peak),
                    t_end=int(t_end),
                    start_rad=0.0,
                    peak_rad=0.0,
                    end_rad=0.0,
                    own_turn_rad=0.0,
                    grew=False,
                    start_observed=not (
                        t_start <= (self.first_valid if self.first_valid is not None else 0) + 1
                        and abs(float(d_by_t[t_start])) > center_tol
                    ),
                    end_observed=end_observed,
                )
                # require actual lateral move from center towards target
                q_series = [float(side_sign * d_by_t[t]) for t in times if t_start <= t <= t_end]
                if len(q_series) < 2 or max(q_series) - q_series[0] < 0.5 * width:
                    idx = max(idx + 1, peak_i + 1)
                    continue
                result = self._evaluate_swing(
                    path,
                    s_by_t,
                    d_by_t,
                    (pseudo,),
                    0,
                    set(),
                    lateral_fallback=True,
                )
                if (
                    result is not None
                    and "in_intersection" not in result.doubts
                    and result.lateral_shift_m <= 1.35 * result.lane_width_m + 1e-9
                ):
                    out.append(result)
                    for k in range(idx, min(len(times), end_i + 1)):
                        used.add(times[k])
                    idx = max(idx + 1, end_i + 1)
                else:
                    idx = max(idx + 1, peak_i + 1)
        return out

    def _beside_candidates(
        self, path: LanePath, s_by_t: dict[int, float], swing: HeadingSwing
    ) -> list[Beside]:
        side = swing.side
        mid = int(round(0.5 * (swing.t_start + swing.t_peak)))
        probes = [swing.t_peak, mid, swing.t_end, swing.t_start]
        seen: set[tuple[tuple[int, ...], int]] = set()
        out: list[Beside] = []
        for t in probes:
            s = s_by_t.get(int(t))
            if s is None:
                continue
            beside = self._beside(path, float(s), side)
            if beside is None:
                continue
            key = (tuple(beside.path.lane_ids), int(round(beside.separation_m * 10.0)))
            if key in seen:
                continue
            seen.add(key)
            out.append(beside)
        return out

    def _evaluate_swing(
        self,
        path: LanePath,
        s_by_t: dict[int, float],
        d_by_t: dict[int, float],
        swings: tuple[HeadingSwing, ...],
        index: int,
        consumed: set[int],
        lateral_fallback: bool = False,
    ) -> LaneChange | None:
        swing = swings[index]
        side = swing.side
        mid = int(round(0.5 * (swing.t_start + swing.t_peak)))
        probes = [swing.t_peak, mid, swing.t_end, swing.t_start]
        seen: set[tuple[tuple[int, ...], int]] = set()
        for t in probes:
            s = s_by_t.get(int(t))
            if s is None:
                continue
            beside = self._beside(path, float(s), side)
            if beside is None:
                continue
            key = (tuple(beside.path.lane_ids), int(round(beside.separation_m * 10.0)))
            if key in seen:
                continue
            seen.add(key)
            width = float(beside.separation_m)
            if not np.isfinite(width):
                continue
            if width < self.config.min_lane_width_m or width > self.config.max_lane_width_m:
                continue
            result = self._evaluate_target(
                path, s_by_t, d_by_t, swings, index, consumed, beside,
                lateral_fallback=lateral_fallback,
            )
            if result is not None:
                return result
        return None

    def _evaluate_target(
        self,
        path: LanePath,
        s_by_t: dict[int, float],
        d_by_t: dict[int, float],
        swings: tuple[HeadingSwing, ...],
        index: int,
        consumed: set[int],
        beside0: Beside,
        lateral_fallback: bool = False,
    ) -> LaneChange | None:
        cfg = self.config
        swing = swings[index]
        side = swing.side
        side_sign = 1.0 if side == "left" else -1.0
        bpath = beside0.path

        def qa_at(t: int) -> float | None:
            d = d_by_t.get(int(t))
            return None if d is None else float(side_sign * d)

        def qb_series(times: list[int]) -> dict[int, float | None]:
            out: dict[int, float | None] = {int(t): None for t in times}
            if not times:
                return out
            arr = self.xy[np.asarray(times, dtype=np.int64)]
            s_arr, d_arr = bpath.locate(arr)
            for t, s_val, d_val in zip(times, s_arr.tolist(), d_arr.tolist(), strict=True):
                if np.isfinite(s_val) and np.isfinite(d_val):
                    out[int(t)] = float(side_sign * d_val)
            return out

        # Source position at the start of the swing must be near the source
        # path's centre; otherwise this path is a neighbouring path, not the
        # lane the vehicle left.
        qa_start = qa_at(swing.t_start)
        if qa_start is None:
            return None
        width0 = float(beside0.separation_m)
        if abs(qa_start) > cfg.max_start_offset_fraction * width0 + 1e-9:
            return None

        # Look for an opposite swing that brings the vehicle back: the same
        # episode is then an aborted attempt rather than a completed change.
        gap_steps = max(1, int(round(cfg.return_gap_s / DT)))
        return_index: int | None = None
        next_index = index + 1
        if next_index < len(swings) and next_index not in consumed:
            nxt = swings[next_index]
            next_growth = nxt.peak_rad - nxt.start_rad
            if (
                nxt.side != side
                and nxt.grew
                and next_growth >= cfg.growth_doubt_rad - 1e-9
                and nxt.t_start <= swing.t_end + gap_steps
                and nxt.t_start >= swing.t_start
            ):
                qa_end_swing = qa_at(swing.t_end)
                qa_end_next = qa_at(nxt.t_end)
                end_pair = qb_series([int(swing.t_end), int(nxt.t_end)])
                qb_end_swing = end_pair.get(int(swing.t_end))
                qb_end_next = end_pair.get(int(nxt.t_end))
                if (
                    qa_end_swing is not None
                    and qa_end_next is not None
                    and qb_end_swing is not None
                    and qb_end_next is not None
                    and qa_end_next
                    < qa_end_swing - cfg.return_min_decrease_fraction * width0
                    and qb_end_next
                    < qb_end_swing - cfg.return_min_decrease_fraction * width0
                ):
                    # A dwell settled in the target lane separates two real
                    # lane changes from an out-and-back attempt.
                    span_times = [
                        int(t)
                        for t in self.valid_steps.tolist()
                        if swing.t_end <= int(t) <= nxt.t_start
                    ]
                    qb_dwell = qb_series(span_times)
                    settle_tol = cfg.settle_fraction * width0
                    settle_steps = max(1, int(cfg.settle_steps))
                    run = 0
                    dwell = False
                    for t in span_times:
                        qb = qb_dwell.get(t)
                        if qb is not None and abs(qb) <= settle_tol + 1e-9:
                            run += 1
                            if run >= settle_steps:
                                dwell = True
                                break
                        else:
                            run = 0
                    if not dwell:
                        return_index = next_index

        episode_end_t = swing.t_end
        stage: LaneChangeStage
        doubts: list[str] = []
        if return_index is not None:
            ret = swings[return_index]
            episode_end_t = ret.t_end
            if ret.end_observed:
                stage = LaneChangeStage.ABORTED
            else:
                stage = LaneChangeStage.IN_PROGRESS
                doubts.append("end_not_observed")
            if not (swing.start_observed and ret.end_observed):
                pass
        elif not swing.end_observed:
            stage = LaneChangeStage.IN_PROGRESS
            doubts.append("end_not_observed")
        else:
            # Heading is parallel again: the lateral position decides whether
            # the body reached the target lane or returned towards the source.
            qa_end = qa_at(swing.t_end)
            if qa_end is None:
                return None
            if qa_end >= 0.5 * width0 - 1e-9:
                stage = LaneChangeStage.COMPLETED
            else:
                stage = LaneChangeStage.ABORTED

        # Times of the episode and lateral profile on both paths.
        times = [
            int(t)
            for t in self.valid_steps.tolist()
            if swing.t_start <= int(t) <= episode_end_t
        ]
        if len(times) < 2:
            return None
        qa_vals: dict[int, float] = {}
        for t in times:
            qa = qa_at(t)
            if qa is not None:
                qa_vals[t] = qa
        if len(qa_vals) < 2:
            return None
        qb_vals = qb_series(times)
        common = [t for t in times if t in qa_vals and qb_vals.get(t) is not None]
        if len(common) < 2:
            return None
        first_t = common[0]
        peak_t = max(qa_vals, key=lambda t: qa_vals[t])
        peak_val = float(qa_vals[peak_t])
        shift = peak_val
        if shift < cfg.min_observed_motion_m - 1e-9:
            return None
        delta_a = float(peak_val - qa_vals[first_t])
        qb_peak = qb_vals.get(peak_t)
        qb_first = qb_vals.get(first_t)
        if qb_peak is None or qb_first is None:
            return None
        delta_b = float(qb_peak - qb_first)
        if delta_a <= 1e-6 or delta_b <= 1e-6:
            return None
        ratio = min(delta_a, delta_b) / max(delta_a, delta_b)
        if ratio < cfg.same_movement_min_ratio - 1e-9:
            return None

        # Crossing of the boundary between A and B: q_A + q_B = 0.
        q_sum = {t: qa_vals[t] + float(qb_vals[t]) for t in common}
        crossed = [t for t in common if q_sum[t] >= -1e-9]
        already_crossed = bool(
            q_sum.get(int(swing.t_start), -1.0) >= -1e-9
            and self.first_valid is not None
            and swing.t_start <= self.first_valid + cfg.left_censor_steps
        )
        if already_crossed:
            t_cross: int | None = None
        elif crossed:
            t_cross = int(crossed[0])
        else:
            t_cross = None

        ref_t = int(t_cross) if t_cross is not None else int(peak_t)
        s_ref = s_by_t.get(ref_t)
        if s_ref is None:
            s_ref = s_by_t.get(peak_t)
        if s_ref is None:
            return None
        beside = self._beside(path, float(s_ref), side)
        if beside is None:
            return None
        if not (beside.s_from - 1e-4 <= float(s_ref) <= beside.s_to + 1e-4):
            return None
        width = float(beside.separation_m)
        if not np.isfinite(width) or width < cfg.min_lane_width_m or width > cfg.max_lane_width_m:
            return None
        bpath = beside.path
        qb_vals = qb_series(times)
        common = [t for t in times if t in qa_vals and qb_vals.get(t) is not None]
        if len(common) < 2 or qb_vals.get(peak_t) is None:
            return None
        delta_b = float(qb_vals[peak_t] - qb_vals[common[0]])
        if delta_a <= 1e-6 or delta_b <= 1e-6:
            return None
        ratio = min(delta_a, delta_b) / max(delta_a, delta_b)
        if ratio < cfg.same_movement_min_ratio - 1e-9:
            return None

        from_lane = path.lane_at(float(s_ref))
        to_lane = -1
        ref_xy = self._xy_at(ref_t)
        if ref_xy is not None:
            s_b_ref, _d_b_ref = bpath.locate(ref_xy)
            if np.isfinite(s_b_ref):
                to_lane = bpath.lane_at(float(s_b_ref))
        if to_lane < 0:
            pose = geometry.polyline_sample(path.points, float(s_ref))
            if pose[0] is not None and np.isfinite(pose[0]).all():
                s_b_ref, _ = bpath.locate(pose[0])
                if np.isfinite(s_b_ref):
                    to_lane = bpath.lane_at(float(s_b_ref))
        if from_lane < 0 or to_lane < 0 or from_lane == to_lane:
            return None

        # Heading requirements: a swing on the source and target paths, and
        # the vehicle itself turned.  A decay-only swing is kept only when its
        # start was not observed (observation began during the movement).
        if lateral_fallback:
            doubts.append("weak_heading_swing")
            own_val = self._own_turn_span(swing.t_start, swing.t_end)
            if abs(own_val) < cfg.min_own_turn_rad - 1e-9:
                doubts.append("weak_own_turn")
        else:
            decay_only = not swing.grew and not swing.start_observed
            growth = swing.peak_rad - swing.start_rad
            if decay_only or growth < cfg.min_growth_rad - 1e-9:
                doubts.append("weak_heading_swing")
            own_val = (
                self._own_turn_span(swing.t_start, swing.t_end)
                if decay_only
                else swing.own_turn_rad
            )
            if abs(own_val) < cfg.own_turn_doubt_rad - 1e-9:
                return None
            if abs(own_val) < cfg.min_own_turn_rad - 1e-9:
                doubts.append("weak_own_turn")
            target_swings = self._swings(bpath)
            target_ok = False
            target_weak = False
            for ts in target_swings:
                if ts.side != side:
                    continue
                if ts.t_end < swing.t_start - 2 or ts.t_start > episode_end_t + 2:
                    continue
                if ts.t_peak < swing.t_start - 5 or ts.t_peak > episode_end_t + 5:
                    continue
                g = ts.peak_rad - ts.start_rad
                if ts.grew and g >= cfg.min_growth_rad - 1e-9:
                    target_ok = True
                    break
                if max(g, ts.peak_rad) >= cfg.growth_doubt_rad - 1e-9:
                    target_weak = True
            if not target_ok:
                if target_weak:
                    doubts.append("weak_heading_swing")
                else:
                    return None

        left_censored = not swing.start_observed
        if left_censored:
            doubts.append("start_not_observed")
        if return_index is None and not swing.end_observed and "end_not_observed" not in doubts:
            doubts.append("end_not_observed")

        # Duration and lateral-shift checks by stage.  For an out-and-back
        # attempt the duration of the move away is the heading swing until it
        # is parallel again at the farthest point; the return is its own swing.
        if stage is LaneChangeStage.ABORTED and return_index is not None:
            duration = (swing.t_end - swing.t_start) * DT
        elif stage is LaneChangeStage.ABORTED:
            duration = (episode_end_t - swing.t_start) * DT
        else:
            duration = (episode_end_t - swing.t_start) * DT
        if stage is LaneChangeStage.ABORTED:
            doubt, reject = self._duration_doubt(
                duration,
                cfg.aborted_min_s,
                cfg.aborted_doubt_min_s,
                cfg.aborted_max_s,
                cfg.aborted_extra_s,
            )
            if reject:
                return None
            if doubt:
                doubts.append(doubt)
            clearance = float(peak_val + 0.5 * self._agent_width - 0.5 * width)
            if clearance < -1e-9:
                return None
            if clearance < cfg.aborted_body_clearance_m - 1e-9:
                doubts.append("small_lateral_shift")
        elif stage is LaneChangeStage.COMPLETED:
            if not left_censored:
                doubt, reject = self._duration_doubt(
                    duration,
                    cfg.min_change_s,
                    cfg.min_change_doubt_s,
                    cfg.max_change_s,
                    cfg.max_change_extra_s,
                )
                if reject:
                    return None
                if doubt:
                    doubts.append(doubt)
            else:
                doubt, reject = self._duration_doubt(
                    duration, 0.0, 0.0, cfg.max_change_s, cfg.max_change_extra_s
                )
                if reject:
                    return None
                if doubt:
                    doubts.append(doubt)
            min_shift = cfg.lateral_fraction_min * width
            doubt_shift = cfg.lateral_doubt_fraction * width
            if shift < min_shift - 1e-9:
                if shift >= doubt_shift - 1e-9:
                    doubts.append("small_lateral_shift")
                else:
                    return None
            qb_end = qb_vals.get(int(episode_end_t))
            if qb_end is not None and abs(qb_end) > cfg.settle_fraction * width + 1e-9:
                doubts.append("not_settled")
        else:  # IN_PROGRESS
            doubt, reject = self._duration_doubt(
                duration,
                cfg.in_progress_min_s,
                cfg.in_progress_doubt_min_s,
                cfg.max_change_s,
                cfg.max_change_extra_s,
            )
            if reject:
                return None
            if doubt:
                doubts.append(doubt)
            min_shift = cfg.in_progress_shift_fraction * width
            doubt_shift = cfg.in_progress_doubt_fraction * width
            if shift < min_shift - 1e-9:
                if shift >= doubt_shift - 1e-9:
                    doubts.append("small_lateral_shift")
                else:
                    return None
            if return_index is None and t_cross is None and left_censored:
                progress = peak_val - qa_start
                if progress < cfg.left_censored_progress_fraction * width - 1e-9:
                    return None

        # Peak relative heading: a turn/curve is larger than a lane change.
        if not lateral_fallback and swing.peak_rad > cfg.max_heading_change_rad + cfg.heading_doubt_extra_rad + 1e-9:
            return None
        if swing.peak_rad > cfg.max_heading_change_rad + 1e-9:
            doubts.append("heading_change")

        # Structural and informational doubts.
        s_self_probe = {t: s_by_t[t] for t in s_by_t if swing.t_start <= t <= episode_end_t}
        if self._obstacle_doubt(path, s_self_probe, swing.t_start, episode_end_t, width):
            doubts.append("obstacle_avoidance")
        path_points: list[np.ndarray] = []
        for t in {swing.t_start, swing.t_peak, episode_end_t, ref_t}:
            p = self._xy_at(t)
            if p is not None:
                path_points.append(p)
        if self._driveway_doubt(path_points):
            doubts.append("driveway")
        core_times = [swing.t_start, swing.t_peak, episode_end_t]
        if t_cross is not None:
            core_times.append(int(t_cross))
        if self._intersection_doubt(path, s_by_t, core_times):
            doubts.append("in_intersection")
        if self._after_turn_doubt(path, s_by_t, swing.t_peak, width):
            doubts.append("after_turn")

        route = self._route_for(stage, int(from_lane), int(to_lane), swing.t_start, episode_end_t)
        if return_index is not None:
            consumed.add(return_index)
        return LaneChange(
            agent=self.agent,
            stage=stage,
            side=side,
            from_lane=int(from_lane),
            to_lane=int(to_lane),
            t_start=int(swing.t_start),
            t_cross=None if t_cross is None else int(t_cross),
            t_end=int(episode_end_t),
            lateral_shift_m=float(shift),
            lane_width_m=float(width),
            route=route,
            left_censored=left_censored,
            doubts=tuple(dict.fromkeys(doubts)),
        )


def find_lane_changes(ctx: ScenarioContext, agent: int) -> list[LaneChange]:
    """Lane changes of ``agent`` in time order, for subjects and opponents alike.

    A lane-id change alone is not a lane change: real lateral motion away from
    one continuous lane path and towards a separate adjacent path is required.
    Forks, connectors and lanes that end or join another lane (see ``merges``)
    are not lane changes.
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
