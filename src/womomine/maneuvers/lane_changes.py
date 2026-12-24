"""Lane changes and lane-change attempts (used by B1 and B3).

The detector answers one question at a time:

* where did the body move sideways relative to a continuous lane path,
* which separate lane runs beside it at the boundary crossing,
* whether the movement leaves one path and approaches the other by the same
  amount, or is only a bend, a widening, a fork/merge or jitter,
* whether it finished, was still under way when observation ended, or returned.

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
    below 0.5 s but at least 0.4 s.  Tiny flickers below that are clearly
    lane-assignment jitter and are not returned.
``"long_duration"``
    Duration above the clear maximum (9 s completed, 8 s aborted) but within
    2 s of it.  Slower drifts beyond that are not a lane change.
``"heading_change"``
    Change of heading relative to the road direction (not absolute heading)
    no more than 10 degrees (one third of the 30 degree clear limit) beyond
    the limit; larger changes are turns/curves.
``"near_merge_or_lane_end"``
    Retained for callers that inspect the documented list.  A lane ending or
    merging ahead of a boundary crossed between two separate lanes is still a
    lane change; it is not rejected or treated as an abort.
``"not_settled"``
    The body crossed into the target lane and stayed there, but its lateral
    offset from the target centre stayed between 0.20 and 0.35 lane widths
    instead of settling inside 0.20 widths.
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
single path moving with the road, or lane-assignment jitter without lateral
motion) are not returned at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from womomine import geometry
from womomine.context import ScenarioContext
from womomine.geometry import agent_size, wrap_angle
from womomine.lane_paths import Beside, LanePath, lane_path, path_beside
from womomine.types import AgentType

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
    "after_turn",
    "in_intersection",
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
    recent_turn_lookback_s: float = 2.5
    after_turn_settle_s: float = 0.5
    min_remaining_after_cross_m: float = 10.0
    remaining_doubt_m: float = 5.0
    max_assignment_gap_steps: int = 2
    left_censor_steps: int = 2
    settle_steps: int = 3
    aborted_shift_m: float = 0.8
    aborted_shift_fraction: float = 0.25  # old shift reference (kept for tuning)
    aborted_doubt_scale: float = 0.90  # doubt band is 90% of the clear threshold
    aborted_body_clearance_m: float = 0.30  # body side passes boundary by this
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
    same_movement_min_ratio: float = 0.50
    min_observed_motion_fraction: float = 0.10


DEFAULT_CONFIG = LaneChangeConfig()


def _wrap(angle: float) -> float:
    return float(wrap_angle(float(angle)))


def _path_length(path: LanePath) -> float:
    pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return geometry.polyline_length(pts)


def _path_heading(path: LanePath, s: float) -> float | None:
    pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return None
    tan = geometry.polyline_tangent(pts, float(s))
    if tan is None or not np.isfinite(tan).all():
        return None
    return float(np.arctan2(tan[1], tan[0]))


def _lane_runs(track: object) -> list[tuple[int, int, int]]:
    return [
        (int(lid), int(start), int(end))
        for lid, start, end in getattr(track, "sequence", ())
        if int(lid) >= 0
    ]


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
        self.heading = np.asarray(self.interp.heading[self.agent], dtype=np.float64)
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

    def _locate_on(self, path: LanePath, t: int) -> tuple[float, float] | None:
        p = self._xy_at(t)
        if p is None:
            return None
        s, d = path.locate(p)
        if not np.isfinite(s) or not np.isfinite(d):
            return None
        return float(s), float(d)

    def _heading_change_relative(
        self, path: LanePath, s_vals: dict[int, float], start: int, end: int
    ) -> float:
        cfg = self.config
        pre = int(round(cfg.heading_pre_s / DT))
        post = int(round(cfg.heading_post_s / DT))
        lo = max(0, int(start) - pre)
        hi = min(N_STEPS - 1, int(end) + post)
        errors: list[float] = []
        for t in range(lo, hi + 1):
            if not bool(self.valid[t]):
                continue
            h = float(self.heading[t])
            if not np.isfinite(h):
                continue
            s = s_vals.get(t)
            if s is None:
                continue
            lh = _path_heading(path, s)
            if lh is None:
                continue
            errors.append(_wrap(h - lh))
        if len(errors) < 2:
            return 0.0
        arr = np.unwrap(np.asarray(errors, dtype=np.float64))
        return float(arr[-1] - arr[0])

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
            if lane_end <= start_s + 0.5 and (turn_end_s is None or lane_end >= turn_end_s):
                turn_end_s = lane_end
        if turn_end_s is None:
            return False
        # First observed time after leaving that turning connector.
        exit_t: int | None = None
        finite_s = sorted((t, s) for t, s in s_vals.items() if t >= int(onset_t) - 200)
        for t, s in finite_s:
            if t < 0:
                continue
            if s >= turn_end_s - 1e-6:
                exit_t = int(t)
                break
        if exit_t is None:
            # Look before onset as well in case the whole trajectory is past it.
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
        run = 0
        for t in range(exit_t, int(onset_t)):
            loc = self._locate_on(path, t)
            if loc is not None and abs(loc[1]) <= settle_tol:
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
        total = geometry.polyline_length(lane_pts)
        if total <= 1e-9:
            return route
        s_last, _d = ext_path.locate(route[-1])
        if not np.isfinite(s_last):
            s_vals, _dist = geometry.polyline_arclengths(lane_pts, route[-1].reshape(1, 2))
            s_last = float(s_vals[0]) if np.isfinite(s_vals[0]) else 0.0
        start_s = float(np.clip(s_last, 0.0, total))
        end_s = min(total, start_s + self.config.route_extension_m)
        if end_s <= start_s + 1e-6:
            return route
        step = max(0.5, self.config.route_sample_step_m)
        n = max(1, int(np.ceil((end_s - start_s) / step)))
        ss = np.linspace(start_s, end_s, n + 1)
        ext = geometry.polyline_sample_positions(lane_pts, ss)
        if len(ext) and float(np.linalg.norm(ext[0] - route[-1])) <= 1e-6:
            ext = ext[1:]
        if len(ext) == 0:
            return route
        return np.vstack([route, ext])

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
            changes.extend(self._changes_on_path(path))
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
        s_by_t: dict[int, float] = {}
        d_by_t: dict[int, float] = {}
        if self.valid_steps.size:
            step_xy = self.xy[self.valid_steps]
            s_arr, d_arr = path.locate(step_xy)
            for t, s_val, d_val in zip(
                self.valid_steps.tolist(), s_arr.tolist(), d_arr.tolist(), strict=True
            ):
                if np.isfinite(s_val) and np.isfinite(d_val):
                    s_by_t[int(t)] = float(s_val)
                    d_by_t[int(t)] = float(d_val)
        if len(s_by_t) < 2:
            return []
        runs: list[list[int]] = []
        cur: list[int] = []
        for t in self.valid_steps.tolist():
            ti = int(t)
            if ti in s_by_t and (not cur or ti == cur[-1] + 1):
                cur.append(ti)
            elif ti in s_by_t:
                runs.append(cur)
                cur = [ti]
        if cur:
            runs.append(cur)
        out: list[LaneChange] = []
        for run in runs:
            if len(run) < 2:
                continue
            for side_sign, side in ((1.0, "left"), (-1.0, "right")):
                q = {t: side_sign * d_by_t[t] for t in run}
                out.extend(self._detect_side(path, run, s_by_t, q, side, side_sign))
        return out

    def _peaks(self, run: list[int], q: dict[int, float]) -> list[int]:
        vals = [q[t] for t in run]
        n = len(vals)
        peaks: list[int] = []
        for i in range(n):
            v = vals[i]
            left_ok = i == 0 or (v > vals[i - 1] + 1e-9 or (v == vals[i - 1] and i == 0))
            right_ok = i == n - 1 or v >= vals[i + 1] - 1e-9
            if left_ok and right_ok:
                if i > 0 and vals[i] == vals[i - 1]:
                    continue
                peaks.append(i)
        # Also include the last index when still rising into observation end.
        if n and (not peaks or peaks[-1] != n - 1) and (n == 1 or vals[-1] > vals[-2] + 1e-9):
            peaks.append(n - 1)
        return peaks

    def _detect_side(
        self,
        path: LanePath,
        run: list[int],
        s_by_t: dict[int, float],
        q: dict[int, float],
        side: str,
        side_sign: float,
    ) -> list[LaneChange]:
        cfg = self.config
        vals = [q[t] for t in run]
        n = len(vals)
        if n < 2:
            return []
        pre_steps = int(round(cfg.max_pre_s / DT))
        stable_tol = max(0.15, 0.08 * cfg.fallback_lane_width_m)
        start_offset_default = max(
            cfg.start_offset_min_m, cfg.start_offset_fraction * cfg.fallback_lane_width_m
        )
        out: list[LaneChange] = []
        for p_idx in self._peaks(run, q):
            peak_val = float(vals[p_idx])
            w_idx = max(0, p_idx - pre_steps)
            segment = vals[w_idx : p_idx + 1]
            if not segment:
                continue
            min_val = min(segment)
            stable = [v for v in segment if v <= min_val + stable_tol]
            baseline = float(np.median(stable)) if stable else float(min_val)
            if peak_val < baseline + start_offset_default - 1e-9:
                continue
            if peak_val <= 0.0:
                continue
            if abs(baseline) > 0.5 * cfg.max_lane_width_m + 1e-9:
                continue
            # Onset: first step after the last value near the baseline.
            onset_idx = w_idx
            for j in range(p_idx, w_idx - 1, -1):
                if vals[j] <= baseline + start_offset_default + 1e-9:
                    onset_idx = min(j + 1, p_idx)
                    break
                onset_idx = j
            if onset_idx > p_idx:
                onset_idx = p_idx
            # Left-censored start already displaced from the source centre.
            first_in_run_t = int(run[0])
            if (
                first_in_run_t == self.first_valid
                and q[first_in_run_t] > start_offset_default - 1e-9
                and peak_val - q[first_in_run_t] >= start_offset_default - 1e-9
            ):
                onset_idx = 0
                baseline = float(q[first_in_run_t])
            changes = self._evaluate_episode(
                path,
                run,
                onset_idx,
                p_idx,
                s_by_t,
                d_by_t={t: (q[t] * side_sign) for t in run},
                q=q,
                side=side,
                side_sign=side_sign,
                baseline=baseline,
            )
            if changes is not None:
                out.append(changes)
        return out

    def _evaluate_episode(
        self,
        path: LanePath,
        run: list[int],
        onset_idx: int,
        peak_idx_candidate: int,
        s_by_t: dict[int, float],
        d_by_t: dict[int, float],
        q: dict[int, float],
        side: str,
        side_sign: float,
        baseline: float,
    ) -> LaneChange | None:
        cfg = self.config
        onset_t = int(run[onset_idx])
        peak_candidate_t = int(run[peak_idx_candidate])
        cfg = self.config
        onset_t = int(run[onset_idx])
        peak_candidate_t = int(run[peak_idx_candidate])
        probe_times: list[int] = []
        middle = int(round(0.5 * (onset_t + peak_candidate_t)))
        for t in [peak_candidate_t, onset_t, middle]:
            if t not in probe_times and t >= onset_t:
                probe_times.append(t)
        seen_candidates: set[tuple[tuple[int, ...], int]] = set()
        for probe_t in probe_times:
            s_probe = s_by_t.get(probe_t)
            if s_probe is None:
                continue
            candidate_beside = self._beside(path, float(s_probe), side)
            if candidate_beside is None:
                continue
            candidate_width = float(candidate_beside.separation_m)
            if not np.isfinite(candidate_width):
                continue
            if candidate_width < cfg.min_lane_width_m or candidate_width > cfg.max_lane_width_m:
                continue
            key = (tuple(candidate_beside.path.lane_ids), int(round(candidate_width * 10.0)))
            if key in seen_candidates:
                continue
            seen_candidates.add(key)
            result = self._evaluate_target(
                path,
                run,
                onset_idx,
                peak_idx_candidate,
                s_by_t,
                q,
                side,
                side_sign,
                baseline,
                candidate_beside,
            )
            if result is not None:
                return result
        return None

    def _evaluate_target(
        self,
        path: LanePath,
        run: list[int],
        onset_idx: int,
        peak_idx_candidate: int,
        s_by_t: dict[int, float],
        q: dict[int, float],
        side: str,
        side_sign: float,
        baseline: float,
        beside0: Beside,
    ) -> LaneChange | None:
        cfg = self.config
        onset_t = int(run[onset_idx])
        width = float(beside0.separation_m)
        if abs(baseline) > 0.5 * width + 1e-9:
            return None
        bpath = beside0.path
        bpath = beside0.path

        def q_b_map_for(path_b: LanePath, times: list[int]) -> dict[int, float | None]:
            out: dict[int, float | None] = {t: None for t in times}
            if not times:
                return out
            arr = self.xy[np.asarray(times, dtype=np.int64)]
            s_arr, d_arr = path_b.locate(arr)
            for t, s_val, d_val in zip(times, s_arr.tolist(), d_arr.tolist(), strict=True):
                if np.isfinite(s_val) and np.isfinite(d_val):
                    out[t] = float(side_sign * d_val)
            return out

        def q_b_at(t: int) -> float | None:
            loc = self._locate_on(bpath, int(t))
            if loc is None:
                return None
            return float(side_sign * loc[1])

        def s_b_at(t: int) -> float | None:
            loc = self._locate_on(bpath, int(t))
            return None if loc is None else float(loc[0])

        # Times after onset in the same contiguous valid trajectory run.
        after = [int(t) for t in run if int(t) >= onset_t]
        if not after:
            return None
        q_b_map = q_b_map_for(bpath, after)
        first_b_finite = next((t for t in after if q_b_map[t] is not None), None)
        if first_b_finite is None:
            return None

        # Boundary between A and B: q_A + q_B = 0 (equal lateral distance).
        q_sum = {t: q[t] + q_b_map[t] for t in after if q_b_map.get(t) is not None}
        crossed_pairs = [t for t in after if q_sum.get(t, -1.0) >= -1e-9]
        already_crossed = bool(
            q_sum.get(onset_t, -1.0) >= -1e-9
            and onset_t <= self.first_valid + cfg.left_censor_steps
        )
        if already_crossed:
            t_cross: int | None = None
            first_cross_t: int | None = onset_t
        elif crossed_pairs:
            first_cross_t = int(crossed_pairs[0])
            t_cross = first_cross_t
        else:
            first_cross_t = None
            t_cross = None

        # Return to the source baseline after the movement.  A return means
        # the body moves back towards A (away from B); a path that merges into
        # the same downstream lane reduces both distances without a return.
        return_tol = max(cfg.center_return_min_m, 0.10 * width)
        peak_val_series = max(q[t] for t in after)
        peak_t = max(after, key=lambda t: q[t])
        return_t: int | None = None
        if peak_val_series - baseline >= max(cfg.aborted_shift_m * 0.5, 0.2 * width):
            qb_running = float("-inf")
            for t in after:
                qb_now = q_b_map.get(t)
                if qb_now is not None:
                    qb_running = max(qb_running, qb_now)
                if t <= peak_t:
                    continue
                if q[t] <= baseline + return_tol and (
                    qb_now is None or qb_running - qb_now >= max(0.25, 0.10 * width)
                ):
                    return_t = int(t)
                    break

        # Settlement in target path B.
        settle_steps = max(1, int(cfg.settle_steps))
        settle_tol = cfg.settle_fraction * width
        settle_doubt_tol = cfg.settle_doubt_fraction * width

        def find_settle(tol: float) -> int | None:
            if first_cross_t is None:
                return None
            seq = [t for t in after if t >= first_cross_t]
            idx = 0
            while idx <= len(seq) - settle_steps:
                ok = True
                for k in range(settle_steps):
                    if idx + k >= len(seq) or seq[idx + k] != seq[idx] + k:
                        ok = False
                        break
                    qb = q_b_map.get(seq[idx + k])
                    if qb is None or abs(qb) > tol + 1e-9:
                        ok = False
                        break
                if ok:
                    return int(seq[idx])
                idx += 1
            return None

        settle_t = find_settle(settle_tol)
        settle_doubt_t = find_settle(settle_doubt_tol) if settle_t is None else None

        # Decide stage and end time.
        stage: LaneChangeStage | None = None
        end_t: int | None = None
        doubts: list[str] = []
        last_t = int(after[-1])
        if settle_t is not None and (return_t is None or settle_t <= return_t):
            stage = LaneChangeStage.COMPLETED
            end_t = settle_t
        elif return_t is not None:
            stage = LaneChangeStage.ABORTED
            end_t = return_t
        elif settle_doubt_t is not None and (return_t is None or settle_doubt_t <= return_t):
            stage = LaneChangeStage.COMPLETED
            end_t = settle_doubt_t
            doubts.append("not_settled")
        elif first_cross_t is not None:
            crossed_t = t_cross if t_cross is not None else first_cross_t
            since_cross = last_t - int(crossed_t)
            settle_window = int(round(cfg.in_progress_settle_window_s / DT))
            qb_positions = [
                q_b_map[t] for t in after if t >= int(crossed_t) and q_b_map.get(t) is not None
            ]
            last_target = after[-1]
            if (
                qb_positions
                and since_cross > settle_window
                and abs(qb_positions[-1]) <= settle_doubt_tol
            ):
                stage = LaneChangeStage.COMPLETED
                end_t = last_t
                doubts.append("not_settled")
            elif after[-1] >= self.last_valid - 1:
                stage = LaneChangeStage.IN_PROGRESS
                end_t = last_t
            elif (
                since_cross > settle_window
                and qb_positions
                and abs(qb_positions[-1]) <= 0.5 * width
            ):
                stage = LaneChangeStage.COMPLETED
                end_t = last_t
                doubts.append("not_settled")
            else:
                return None
            _ = last_target
        else:
            # Never reached the boundary.
            if return_t is not None:
                stage = LaneChangeStage.ABORTED
                end_t = return_t
            elif after[-1] >= self.last_valid - 1:
                stage = LaneChangeStage.IN_PROGRESS
                end_t = last_t
            else:
                return None
        if stage is None or end_t is None:
            return None

        active_times = [t for t in after if onset_t <= t <= end_t]
        if len(active_times) < 2:
            return None
        # Recompute peak within the active episode.
        peak_t = max(active_times, key=lambda t: q[t])
        peak_val = float(q[peak_t])
        shift = float(peak_val)
        if shift < cfg.min_observed_motion_m - 1e-9:
            return None
        # Both paths must see the same movement: A distance grows and B
        # distance grows towards B (i.e. B distance shrinks) by comparable amounts.
        first_b_t = next((t for t in active_times if q_b_map.get(t) is not None), None)
        qb_peak = q_b_map.get(peak_t)
        qb_first = q_b_map.get(first_b_t) if first_b_t is not None else None
        if qb_peak is None or qb_first is None or first_b_t is None:
            return None
        qa_first = q.get(first_b_t)
        if qa_first is None:
            return None
        delta_a = float(peak_val - qa_first)
        delta_b = float(qb_peak - qb_first)
        if delta_a <= 1e-6 or delta_b <= 1e-6:
            return None
        ratio = min(delta_a, delta_b) / max(delta_a, delta_b)
        if ratio < cfg.same_movement_min_ratio - 1e-9:
            return None

        # Reference time and the beside lane actually present there.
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
        bpath = beside.path
        width = float(beside.separation_m)
        if not np.isfinite(width) or width < cfg.min_lane_width_m or width > cfg.max_lane_width_m:
            return None
        # Recompute q_B against the confirmed target path.
        q_b_map = q_b_map_for(bpath, after)
        if q_b_map.get(peak_t) is None:
            return None
        q_b_peak = q_b_map.get(peak_t)
        q_b_first = q_b_map.get(first_b_t)
        if q_b_peak is None or q_b_first is None:
            return None
        delta_b = float(q_b_peak - q_b_first)
        if delta_a <= 1e-6 or delta_b <= 1e-6:
            return None
        ratio = min(delta_a, delta_b) / max(delta_a, delta_b)
        if ratio < cfg.same_movement_min_ratio - 1e-9:
            return None

        # Lane ids at the crossing (or would-be crossing) time.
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

        # Duration / shift checks by stage.
        duration = (end_t - onset_t) * DT
        left_censored = bool(
            onset_t <= (self.first_valid or 0) + cfg.left_censor_steps
            and (
                q[onset_t] > baseline + max(cfg.start_offset_min_m, 0.08 * width)
                or onset_t == self.first_valid
            )
        )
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
            min_shift = cfg.lateral_fraction_min * width
            doubt_shift = cfg.lateral_doubt_fraction * width
            if shift < min_shift - 1e-9:
                if shift >= doubt_shift - 1e-9:
                    doubts.append("small_lateral_shift")
                else:
                    return None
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
            if t_cross is None and left_censored:
                p_start = q.get(self.first_valid if self.first_valid is not None else onset_t)
                if p_start is not None:
                    progress = peak_val - p_start
                    if progress < cfg.left_censored_progress_fraction * width - 1e-9:
                        return None

        # Heading change relative to the road direction.
        heading_delta = abs(
            self._heading_change_relative(
                path,
                {t: s_by_t[t] for t in s_by_t},
                onset_t,
                end_t,
            )
        )
        if heading_delta > cfg.max_heading_change_rad + cfg.heading_doubt_extra_rad + 1e-9:
            return None
        if heading_delta > cfg.max_heading_change_rad + 1e-9:
            doubts.append("heading_change")

        # Structural and informational doubts.
        s_self_probe = {t: s_by_t[t] for t in s_by_t if t in active_times or onset_t <= t <= end_t}
        if self._obstacle_doubt(path, s_self_probe, onset_t, end_t, width):
            doubts.append("obstacle_avoidance")
        path_points: list[np.ndarray] = []
        for t in {onset_t, peak_t, end_t, ref_t}:
            p = self._xy_at(t)
            if p is not None:
                path_points.append(p)
        if self._driveway_doubt(path_points):
            doubts.append("driveway")
        core_times = [onset_t, peak_t, end_t] + ([int(t_cross)] if t_cross is not None else [])
        if self._intersection_doubt(path, s_by_t, core_times):
            doubts.append("in_intersection")
        if self._after_turn_doubt(path, s_by_t, onset_t, width):
            doubts.append("after_turn")

        route = self._route_for(stage, int(from_lane), int(to_lane), onset_t, end_t)
        return LaneChange(
            agent=self.agent,
            stage=stage,
            side=side,
            from_lane=int(from_lane),
            to_lane=int(to_lane),
            t_start=int(onset_t),
            t_cross=None if t_cross is None else int(t_cross),
            t_end=int(end_t),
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
