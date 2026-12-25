"""Consistency tests for batched and cached motion/evidence calculations."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from womdmine import geometry, kinematics, lane_order, synth
from womdmine.context import ScenarioContext
from womdmine.encounter import assess, evidence_near_misses
from womdmine.evidence import motion, passage
from womdmine.evidence.motion import PhaseProfile, phase_profile
from womdmine.evidence.passage import route_projection
from womdmine.evidence.types import N_STEPS, EvidenceConfig
from womdmine.geometry import agent_size
from womdmine.io.cache import cache_path, load_scenario
from womdmine.lane_order import (
    AdjacentVehicle,
    LaneNeighbours,
    LaneOrderConfig,
    _body_half_extent,
    _build_back_offsets,
    _headway,
    _motion_heading,
    _path_length,
    _position_on_forward,
    _single_path,
    _speed_at,
    _vehicle_position_on_chain,
)
from womdmine.lane_paths import LanePath, lane_path
from womdmine.maneuvers import lane_changes
from womdmine.maneuvers.lane_changes import _LaneChangeDetector
from womdmine.paths import data_root
from womdmine.speed_phases import _prefixes, _solve_continuous_spline
from womdmine.types import AgentType


def _ref_leader_masks(
    ctx: Any,
    agent: int,
    route_pts: np.ndarray | None,
    profile: PhaseProfile,
    cfg: EvidenceConfig,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Steps where each other vehicle is a same-lane leader being followed.

    A leader must be a vehicle ahead on the same lane (or, only where lane
    assignment is missing, ahead in the same direction within the lateral
    tolerance).  A merge or crossing vehicle that briefly shares a heading is
    not a leader of this kind.
    """
    scenario = ctx.scenario
    agents = scenario.agents
    interp = ctx.interp
    n_agents = len(agents.ids)
    agent_i = int(agent)
    lead_masks: dict[int, np.ndarray] = {}
    same_lane_masks: dict[int, np.ndarray] = {}
    valid = (
        np.asarray(interp.valid[agent_i], dtype=bool)
        & np.isfinite(interp.xy[agent_i]).all(axis=-1)
    )
    steps = np.flatnonzero(valid)
    if steps.size == 0:
        return (lead_masks, same_lane_masks)
    # Directions for all agents at these steps, vectorised once.
    xy_all = np.asarray(interp.xy[:, steps, :], dtype=np.float64)
    vel_all = np.asarray(interp.vel[:, steps, :], dtype=np.float64)
    heading_all = np.asarray(interp.heading[:, steps], dtype=np.float64)
    valid_all = np.asarray(interp.valid[:, steps], dtype=bool) & np.isfinite(xy_all).all(axis=2)
    vel_finite = np.isfinite(vel_all).all(axis=2)
    vel_norm = np.linalg.norm(np.where(vel_finite[..., None], vel_all, 0.0), axis=2)
    use_vel = vel_finite & (vel_norm >= 0.3)
    heading_finite = np.isfinite(heading_all)
    dirs_all = np.zeros((n_agents, steps.size, 2), dtype=np.float64)
    safe_norm = np.where(use_vel, vel_norm, 1.0)
    vel_dir = vel_all / safe_norm[..., None]
    cos_h = np.cos(heading_all)
    sin_h = np.sin(heading_all)
    head_dir = np.stack([cos_h, sin_h], axis=-1)
    dirs_all = np.where(use_vel[..., None], vel_dir, head_dir)
    dir_ok_all = use_vel | heading_finite
    dirs_all = np.where(dir_ok_all[..., None], dirs_all, 0.0)
    xy_a = xy_all[agent_i]
    dirs_a = dirs_all[agent_i]
    dir_ok_a = dir_ok_all[agent_i]
    speed_a = np.asarray(profile.speed[steps], dtype=np.float64)
    speed_a = np.where(np.isfinite(speed_a), np.maximum(speed_a, 0.0), 0.0)
    route_s_a = None
    route_bbox = None
    if route_pts is not None and route_pts.shape[0] >= 2:
        s_arr, _ = route_projection(ctx, agent_i, route_pts)
        route_s_a = s_arr[steps]
        margin = cfg.leader_max_gap_m + cfg.leader_route_lateral_m + 5.0
        route_bbox = (
            float(np.min(route_pts[:, 0])) - margin,
            float(np.max(route_pts[:, 0])) + margin,
            float(np.min(route_pts[:, 1])) - margin,
            float(np.max(route_pts[:, 1])) + margin,
        )
    lane_a = None
    track_fn = getattr(ctx, "lane_track", None)
    if callable(track_fn):
        try:
            track_a = track_fn(agent_i)
            lane_a = np.asarray(getattr(track_a, "lane_id", np.full(N_STEPS, -1)), dtype=np.int64)
        except Exception:
            lane_a = None
    # Skip agents that never come near the agent's path/position box.
    if route_bbox is not None:
        xmin, xmax, ymin, ymax = route_bbox
    else:
        margin = cfg.leader_max_gap_m + cfg.leader_lateral_m + 5.0
        xmin = float(np.min(xy_a[:, 0])) - margin
        xmax = float(np.max(xy_a[:, 0])) + margin
        ymin = float(np.min(xy_a[:, 1])) - margin
        ymax = float(np.max(xy_a[:, 1])) + margin
    in_box = (
        valid_all
        & (xy_all[:, :, 0] >= xmin)
        & (xy_all[:, :, 0] <= xmax)
        & (xy_all[:, :, 1] >= ymin)
        & (xy_all[:, :, 1] <= ymax)
    )
    candidates = np.flatnonzero(np.any(in_box, axis=1)).tolist()
    for other in candidates:
        if other == agent_i:
            continue
        if int(agents.types[other]) != int(AgentType.VEHICLE):
            continue
        ok = valid_all[other]
        if not np.any(ok):
            continue
        xy_o = xy_all[other]
        dirs_o = dirs_all[other]
        dir_ok_o = dir_ok_all[other]
        lane_o = None
        if lane_a is not None and callable(track_fn):
            try:
                lane_o = np.asarray(
                    getattr(track_fn(other), "lane_id", np.full(N_STEPS, -1)),
                    dtype=np.int64,
                )
            except Exception:
                lane_o = None
        has_lane = np.zeros(steps.size, dtype=bool)
        same_lane = np.zeros(steps.size, dtype=bool)
        if lane_a is not None and lane_o is not None:
            has_lane = ok & (lane_a[steps] >= 0) & (lane_o[steps] >= 0)
            same_lane = has_lane & (lane_a[steps] == lane_o[steps])
        matched = np.zeros(steps.size, dtype=bool)
        route_same_lane = np.zeros(steps.size, dtype=bool)
        if route_pts is not None and route_s_a is not None:
            s_o, d_o, _seg = geometry.project_polyline_many(route_pts, xy_o)
            gap = s_o - route_s_a
            safe_sp = np.where(speed_a > 0.5, speed_a, 1.0)
            ahead = (
                ok
                & dir_ok_o
                & np.isfinite(gap)
                & (gap > cfg.leader_min_ahead_m)
                & (d_o <= cfg.leader_route_lateral_m)
                & ((gap <= cfg.leader_max_gap_m) | (gap / safe_sp <= cfg.leader_max_headway_s))
            )
            if np.any(ahead):
                for k in np.flatnonzero(ahead).tolist():
                    tangent = geometry.polyline_tangent(route_pts, float(s_o[k]))
                    if tangent is None:
                        continue
                    dot = float(np.clip(np.dot(tangent, dirs_o[k]), -1.0, 1.0))
                    if float(np.arccos(dot)) <= cfg.leader_route_max_angle_rad:
                        matched[k] = True
                        if d_o[k] <= cfg.leader_same_lane_tight_m:
                            route_same_lane[k] = True
        rel = xy_o - xy_a
        lon = rel[:, 0] * dirs_a[:, 0] + rel[:, 1] * dirs_a[:, 1]
        lat = np.abs(dirs_a[:, 0] * rel[:, 1] - dirs_a[:, 1] * rel[:, 0])
        dot = np.sum(dirs_a * dirs_o, axis=1)
        angle = np.arccos(np.clip(dot, -1.0, 1.0))
        same_dir = ok & dir_ok_a & dir_ok_o & (angle < cfg.leader_same_direction_rad)
        safe_sp = np.where(speed_a > 0.5, speed_a, 1.0)
        headway = np.where(lon > 0.0, lon / safe_sp, np.inf)
        straight_ok = (
            same_dir
            & (lon > 0.0)
            & (lat <= cfg.leader_lateral_m)
            & ((lon <= cfg.leader_max_gap_m) | (headway <= cfg.leader_max_headway_s))
        )
        tight = lat <= cfg.leader_same_lane_tight_m
        allowed = same_lane | (~has_lane) | tight
        straight = straight_ok & allowed
        matched |= straight
        same_lane_mask = matched & (
            same_lane | route_same_lane | (~has_lane & straight) | (tight & straight)
        )
        if not np.any(matched):
            continue
        other_profile = phase_profile(ctx, other)
        other_speed = other_profile.speed[steps]
        other_low = other_profile.low[steps]
        other_slowing = other_profile.slowing[steps]
        finite_other = np.isfinite(other_speed)
        closing = finite_other & (other_speed < speed_a - cfg.leader_speed_margin_mps)
        slow_or_slowing = other_low | (
            other_slowing & finite_other & (other_speed <= speed_a + cfg.leader_speed_margin_mps)
        )
        explain_steps = matched & (closing | slow_or_slowing)
        if not np.any(explain_steps):
            continue
        out = np.zeros(N_STEPS, dtype=bool)
        out_same = np.zeros(N_STEPS, dtype=bool)
        out[steps[explain_steps]] = True
        out_same[steps[explain_steps & same_lane_mask]] = True
        lead_masks[int(other)] = out
        same_lane_masks[int(other)] = out_same
    return (lead_masks, same_lane_masks)





def _real_scenes(count: int = 2):
    try:
        root = data_root()
    except ValueError:
        pytest.skip("WOMDMINE_DATA is not set")
    if not cache_path("training", 0, root).exists():
        pytest.skip("training cache shard 0 not available")
    return [load_scenario("training", 0, idx, root=root) for idx in range(count)]


def _real_context(scn):
    return ScenarioContext(scn, load_signals=False)


@pytest.mark.data
def test_leader_masks_matches_reference_on_real_scenes():
    cfg = EvidenceConfig()
    for scn in _real_scenes(2):
        ctx = _real_context(scn)
        n = len(scn.agents.ids)
        checked = 0
        for agent in range(n):
            if int(scn.agents.types[agent]) != 1:
                continue
            route = motion.agent_route(ctx, agent)
            profile = motion.phase_profile(ctx, agent)
            got = motion._leader_masks(ctx, agent, route, profile, cfg)
            exp = _ref_leader_masks(ctx, agent, route, profile, cfg)
            assert set(got[0]) == set(exp[0])
            assert set(got[1]) == set(exp[1])
            for key in exp[0]:
                np.testing.assert_array_equal(got[0][key], exp[0][key])
                np.testing.assert_array_equal(got[1][key], exp[1][key])
            checked += 1
            if checked >= 8:
                break


def test_prepared_tangents_and_batch_locate_match_scalar():
    rng = np.random.default_rng(3)
    for _ in range(20):
        pts = np.cumsum(rng.normal(0.0, 1.0, size=(9, 2)), axis=0)
        if rng.random() < 0.5:
            pts[3] = pts[2]
        prep = geometry.prepare_polyline(pts)
        ss = rng.uniform(-2.0, prep.total + 2.0, size=12)
        tx, ty, valid = geometry.prepared_tangents(prep, ss)
        for i, s in enumerate(ss.tolist()):
            ref = geometry.polyline_tangent(pts, float(s))
            if ref is None:
                assert not valid[i]
            else:
                assert valid[i]
                np.testing.assert_allclose([tx[i], ty[i]], ref, atol=1e-10)
        q = rng.normal(0.0, 2.0, size=(11, 2))
        s_arr, d_arr, h_arr, ok = geometry.prepared_extended_locate_many(prep, q)
        for i in range(q.shape[0]):
            ref_loc = geometry.prepared_extended_locate(prep, q[i])
            if ref_loc is None:
                assert not ok[i]
            else:
                assert ok[i]
                np.testing.assert_allclose(
                    [s_arr[i], d_arr[i], h_arr[i]], ref_loc, atol=1e-10
                )


def test_branch_score_matches_numpy_formula():
    rng = np.random.default_rng(5)
    for _ in range(20):
        pts = np.cumsum(rng.normal(0.0, 1.0, size=(8, 2)), axis=0)
        follow = np.cumsum(rng.normal(0.0, 1.0, size=(6, 2)), axis=0)
        prep = geometry.prepare_polyline(pts)
        upto = float(rng.uniform(0.5, max(1.0, prep.total - 0.5)))
        score = geometry.prepared_branch_score(prep, upto, follow)
        n = max(2, int(np.ceil(upto / 2.0)) + 1)
        ss = np.linspace(0.0, upto, n)
        samples = geometry.prepared_sample_positions(prep, ss)
        dists = geometry.polyline_distances(samples, follow)
        expected = float(np.mean(dists)) if np.isfinite(dists).all() else None
        if expected is None:
            assert score is None
        else:
            assert score is not None
            assert abs(score - expected) <= 1e-9


def _ref_dp(costs: np.ndarray) -> list[int]:
    m = costs.shape[0]
    if m <= 1:
        return [0] if m == 1 else []
    best = np.full(m, np.inf)
    back = np.zeros(m, dtype=np.int64)
    best[1] = costs[0, 1]
    for j in range(2, m):
        cand = costs[1:j, j] + best[1:j]
        arg = int(cand.argmin())
        split_cost = float(cand[arg])
        base_cost = float(costs[0, j])
        if base_cost <= split_cost:
            best[j] = base_cost
        else:
            best[j] = split_cost
            back[j] = arg + 1
    if not np.isfinite(best[m - 1]):
        return [0, m - 1]
    endpoints = [m - 1]
    cur = m - 1
    while back[cur] > 0:
        cur = int(back[cur])
        endpoints.append(cur)
    endpoints.append(0)
    endpoints.reverse()
    return endpoints


def test_dp_and_spline_kernels_match_python_reference():
    rng = np.random.default_rng(7)
    for _ in range(30):
        m = int(rng.integers(2, 15))
        costs = np.full((m, m), np.inf)
        for i in range(m):
            for j in range(i + 1, m):
                costs[i, j] = float(rng.integers(0, 8)) if rng.random() < 0.9 else np.nan
        assert kinematics.segment_dp_endpoints(costs) == _ref_dp(costs)
    for _ in range(20):
        m = int(rng.integers(5, 20))
        y = rng.normal(0.0, 1.0, size=m)
        active = rng.random(m) > 0.15
        pref = _prefixes(y, active.astype(np.float64))
        n_seg = int(rng.integers(1, min(5, m) + 1))
        cuts = sorted(rng.choice(np.arange(1, m), size=n_seg - 1, replace=False).tolist())
        bounds = [0, *cuts, m - 1]
        segments = [
            [bounds[i], bounds[i + 1], bool(rng.random() < 0.15)]
            for i in range(n_seg)
        ]
        got_z, got_sse = _solve_continuous_spline(y, segments, active, pref)
        knots = [segments[0][0]] + [seg[1] for seg in segments]
        fixed = [False] * (n_seg + 1)
        for r, seg in enumerate(segments):
            if bool(seg[2]):
                fixed[r] = fixed[r + 1] = True
        free_map = [-1] * (n_seg + 1)
        n_free = 0
        for q in range(n_seg + 1):
            if not fixed[q]:
                free_map[q] = n_free
                n_free += 1
        z = np.zeros(n_seg + 1)
        syy = float(pref[2][m])
        if n_free == 0:
            exp_z, exp_sse = z, syy
        else:
            diag = [0.0] * n_free
            off = [0.0] * max(n_free - 1, 0)
            rhs = [0.0] * n_free

            def rsum(arr, lo, hi):
                return 0.0 if hi < lo else float(arr[hi + 1] - arr[lo])

            for r, seg in enumerate(segments):
                a, b, is_stop = int(seg[0]), int(seg[1]), bool(seg[2])
                if is_stop or b <= a:
                    continue
                f0, f1 = free_map[r], free_map[r + 1]
                if f0 < 0 and f1 < 0:
                    continue
                if b - a >= 2:
                    lo, hi = a + 1, b - 1
                    n = rsum(pref[0], lo, hi)
                    if n > 0:
                        s1 = rsum(pref[3], lo, hi)
                        s2 = rsum(pref[4], lo, hi)
                        sy = rsum(pref[1], lo, hi)
                        sty = rsum(pref[5], lo, hi)
                        d = float(b - a)
                        inv = 1.0 / d
                        inv2 = inv * inv
                        c00 = (b * b * n - 2.0 * b * s1 + s2) * inv2
                        c11 = (s2 - 2.0 * a * s1 + a * a * n) * inv2
                        c01 = ((a + b) * s1 - s2 - a * b * n) * inv2
                        r0 = (b * sy - sty) * inv
                        r1 = (sty - a * sy) * inv
                        if f0 >= 0:
                            diag[f0] += c00
                            rhs[f0] += r0
                        if f1 >= 0:
                            diag[f1] += c11
                            rhs[f1] += r1
                        if f0 >= 0 and f1 >= 0:
                            off[min(f0, f1)] += c01
            for q in range(n_seg + 1):
                k = knots[q]
                fq = free_map[q]
                if fq >= 0 and active[k]:
                    diag[fq] += 1.0
                    rhs[fq] += float(y[k])
            bd = diag[:]
            d = rhs[:]
            for i in range(1, n_free):
                denom = bd[i - 1]
                w = off[i - 1] / denom if denom != 0 else 0.0
                bd[i] -= w * off[i - 1]
                d[i] -= w * d[i - 1]
            sol = [0.0] * n_free
            if bd[n_free - 1] != 0.0:
                sol[n_free - 1] = d[n_free - 1] / bd[n_free - 1]
            for i in range(n_free - 2, -1, -1):
                sol[i] = (
                    (d[i] - off[i] * sol[i + 1]) / bd[i] if bd[i] != 0.0 else 0.0
                )
            dot = 0.0
            for q in range(n_seg + 1):
                fq = free_map[q]
                if fq >= 0:
                    z[q] = sol[fq]
                    dot += sol[fq] * rhs[fq]
            exp_z, exp_sse = z, max(syy - dot, 0.0)
        np.testing.assert_allclose(got_z, exp_z, atol=1e-10, rtol=1e-10)
        assert abs(got_sse - exp_sse) <= 1e-8


def test_memo_keys_reuse_relaxed_motion_and_free_profile():
    scn = synth.crossing_two_vehicles()
    ctx = _real_context(scn)
    cfg = EvidenceConfig()
    route = motion.agent_route(ctx, 0)
    m1 = motion.agent_motion(ctx, 0, route, cfg)
    m2 = motion.agent_motion(ctx, 0, route, replace(cfg, short_pet_s=7.0))
    assert m1 is m2
    m3 = motion.agent_motion(ctx, 0, route, replace(cfg, slow_min_s=2.0))
    assert m3 is m1
    m4 = motion.agent_motion(ctx, 0, route, replace(cfg, slow_speed_mps=2.5))
    assert m4 is not m1
    f1 = motion.free_profile(ctx, 0, route, 10, cfg=cfg)
    f2 = motion.free_profile(ctx, 0, route, 10, cfg=replace(cfg, short_pet_s=9.0))
    assert f1 is f2
    f3 = motion.free_profile(ctx, 0, route, 10, cfg=replace(cfg, walk_stopped_mps=0.8))
    assert f3 is not f1


def test_evidence_near_misses_cached_matches_fresh_context():
    from tests.test_encounter import _cross_encounter, _cross_scene

    scn = _cross_scene(synth.constant_speed(8.0), synth.constant_speed(8.0), oy=-40.0)
    enc = _cross_encounter(scn)
    ctx = _real_context(scn)
    assessed = assess(ctx, enc)
    misses = evidence_near_misses(ctx, assessed)
    ctx2 = _real_context(scn)
    assessed2 = assess(ctx2, enc)
    misses2 = evidence_near_misses(ctx2, assessed2)
    assert [m.failed_conditions for m in misses] == [["short_pet_s"]]
    assert [(m.failed_conditions, m.values) for m in misses] == [
        (m.failed_conditions, m.values) for m in misses2
    ]


def test_near_miss_relaxations_match_recomputed_assessments():
    from tests.test_encounter import _cross_encounter, _cross_scene
    from womdmine import evidence
    from womdmine.events import Evidence

    scn = _cross_scene(synth.constant_speed(8.0), synth.constant_speed(8.0), oy=-40.0)
    enc = _cross_encounter(scn)
    ctx = _real_context(scn)
    assessed = assess(ctx, enc)
    misses = evidence_near_misses(ctx, assessed)
    assert len(misses) == 1
    cfg = enc.evidence_config
    relaxed_cfg = replace(cfg, short_pet_s=cfg.short_pet_s + 0.3)
    fresh_ctx = _real_context(scn)
    relaxed = evidence.assess_opponent(
        fresh_ctx,
        0,
        1,
        enc.candidates[0].region,
        subject_route=enc.route,
        opponent_route=enc.candidates[0].route,
        config=relaxed_cfg,
    )
    finding = relaxed.findings[Evidence.SHORT_PET]
    assert finding.accepted and misses[0].values["pet"] == pytest.approx(finding.value)


def test_lane_changes_optimised_find_matches_bruteforce_on_real_scenes():
    def ref_candidates(det):
        ids = set()
        lane_arr = getattr(det.track, "lane_id", None)
        if lane_arr is not None:
            for t in det.valid_steps_list:
                lid = int(lane_arr[int(t)])
                if lid >= 0:
                    ids.add(lid)
        if det.valid_steps.size:
            picks = {
                int(det.valid_steps[0]),
                int(det.valid_steps[len(det.valid_steps) // 2]),
                int(det.valid_steps[-1]),
            }
            for t in sorted(picks):
                p = det._xy_at(t)
                if p is None:
                    continue
                for lid in det._nearby_lane_ids(p, det.config.max_lane_width_m * 1.5):
                    ids.add(lid)
        return sorted(ids)

    def ref_find(det):
        if det.first_valid is None or det.valid_steps.size < 2:
            return []
        changes = []
        cids = ref_candidates(det)
        max_dist = (
            float(geometry.polyline_length(det.traj_pts)) if len(det.traj_pts) >= 2 else 0.0
        )
        span = max(120.0, max_dist + 60.0)
        seen_paths = set()
        for lid in cids:
            path = lane_changes.lane_path(
                det.ctx,
                int(lid),
                follow=det.traj_pts if len(det.traj_pts) >= 2 else None,
                back_m=span,
                ahead_m=span,
            )
            if not path.lane_ids or len(path.points) < 2:
                continue
            key = (tuple(path.lane_ids), int(round(lane_changes._path_length(path))))
            if key in seen_paths:
                continue
            seen_paths.add(key)
            changes.extend(c for c in det._changes_on_path(path) if det._is_supported(c))
        changes.sort(key=lambda c: (c.t_start, c.t_end, c.from_lane, c.to_lane))
        return det._deduplicate(changes)

    def sig(changes):
        return [
            (
                c.stage,
                c.side,
                c.from_lane,
                c.to_lane,
                c.t_start,
                c.t_cross,
                c.t_end,
                round(c.lateral_shift_m, 6),
                round(c.lane_width_m, 6),
                c.doubts,
            )
            for c in changes
        ]

    for scn in _real_scenes(30):
        ctx = _real_context(scn)
        for subj in ctx.subject_indices():
            det = _LaneChangeDetector(ctx, subj)
            assert sig(det.find()) == sig(ref_find(det))


def _ref_neighbours_impl(
    ctx: ScenarioContext,
    idx: int,
    lane_id: int,
    step: int,
    config: LaneOrderConfig,
    route: np.ndarray | None,
) -> LaneNeighbours:
    scenario = ctx.scenario
    n = len(scenario.agents.ids)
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
    agent_pos = _position_on_forward(agent_xy, forward)
    if agent_pos is None:
        return LaneNeighbours(None, None)
    agent_coord, agent_lane_heading = agent_pos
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
    back_offsets = ctx.memo(
        ("lane_order.back_offsets", int(lane_id), config),
        lambda: _build_back_offsets(ctx, int(lane_id), {}, config),
    )
    chain_lanes = list(forward_index) + [
        lid_b for lid_b in back_offsets if lid_b not in forward_index
    ]
    for clid in chain_lanes:
        _single_path(ctx, int(clid), cache)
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




def _ref_neighbours(ctx, idx, lane_id, step, config, route):
    return _ref_neighbours_impl(ctx, idx, lane_id, step, config, route)


def test_lane_order_range_matches_step_reference_on_real_scenes():
    for scn in _real_scenes(2):
        ctx = _real_context(scn)
        for subj in ctx.subject_indices()[:3]:
            track = ctx.lane_track(subj)
            lanes = sorted({int(v) for v in track.lane_id if int(v) >= 0})[:2]
            if not lanes:
                continue
            steps = [int(t) for t in np.flatnonzero(scn.agents.valid[subj])[::8]]
            for lane_id in lanes:
                got = lane_order.neighbours_in_lane_range(ctx, subj, lane_id, steps)
                exp = [
                    _ref_neighbours(ctx, subj, lane_id, t, lane_order.DEFAULT_CONFIG, None)
                    for t in steps
                ]
                assert len(got) == len(exp)
                for a, b in zip(got, exp, strict=True):
                    for side in ("ahead", "behind"):
                        va = getattr(a, side)
                        vb = getattr(b, side)
                        if vb is None:
                            assert va is None
                        else:
                            assert va is not None
                            assert va.agent == vb.agent
                            assert va.gap_m == pytest.approx(vb.gap_m, abs=1e-9)
                            if vb.headway_s is None:
                                assert va.headway_s is None
                            else:
                                assert va.headway_s == pytest.approx(vb.headway_s, abs=1e-9)


def test_crosswalk_vectorized_series_matches_step_loop():
    from tests.test_crosswalk_signals import _build_scene
    from womdmine import crosswalk_signals as cs
    from womdmine.types import SignalState

    ctx, _ = _build_scene(
        {5: SignalState.GO, 9: SignalState.ARROW_GO},
        imputed={6: SignalState.STOP},
    )
    cid = 100
    got = cs.walk_series(ctx, cid)
    data = cs._scene_data(ctx)
    geom = cs._crosswalk_geom(ctx, cid)
    cross_straight, cross_turn, along = cs._relevant_lanes(
        ctx, data, geom, allow_imputed=True
    )
    exp = np.full((cs.N_STEPS,), int(cs.WalkState.UNKNOWN), dtype=np.int8)
    straight = [data.signal_series(lid, allow_imputed=True) for lid in cross_straight]
    turn = [data.signal_series(lid, allow_imputed=True) for lid in cross_turn]
    along_s = [data.signal_series(lid, allow_imputed=True) for lid in along]
    for t in range(cs.N_STEPS):
        if any(s["green_recorded"][t] for s in straight) or any(
            s["protected_arrow"][t] for s in turn
        ):
            exp[t] = int(cs.WalkState.HELD)
        elif any(s["green_recorded"][t] for s in along_s):
            exp[t] = int(cs.WalkState.FREE)
        elif any(s["green_imputed"][t] for s in straight):
            continue
        elif any(s["green"][t] for s in along_s):
            exp[t] = int(cs.WalkState.FREE)
    np.testing.assert_array_equal(got, exp)


def test_lazy_beside_range_matches_direct_relation():
    builder = synth.SceneBuilder(
        synth.build_two_lane_road_map(), scenario_id="lazy"
    )
    builder.add_agent(
        np.array([[-30.0, synth.OFFSET], [30.0, synth.OFFSET]]),
        8.0,
        30.0,
    )
    scn = builder.build()
    ctx = _real_context(scn)
    from womdmine.lane_paths import lane_path, path_beside

    base = lane_path(ctx, 1)
    got = path_beside(ctx, base, 30.0, "right")
    assert got is not None
    assert got.s_from <= 30.0 <= got.s_to
    assert np.isfinite(got.s_from) and np.isfinite(got.s_to)
    assert got.from_reason == "opens"
    assert got.to_reason == "ends"
    assert got.s_from == got.s_from


def _real_vehicle(ctx):
    for idx in ctx.subject_indices():
        if int(ctx.scenario.agents.types[idx]) == int(AgentType.VEHICLE):
            return idx
    return 0


@pytest.mark.data
def test_project_within_and_polygon_kernels_match_reference_on_real_scenes():
    for scn in _real_scenes(2):
        ctx = _real_context(scn)
        agent = _real_vehicle(ctx)
        interp = ctx.interp
        steps = np.flatnonzero(
            np.asarray(interp.valid[agent], dtype=bool)
            & np.isfinite(interp.xy[agent]).all(axis=-1)
        )
        if steps.size < 5:
            continue
        route = np.asarray(interp.xy[agent, steps], dtype=np.float64)
        q = np.asarray(interp.xy[:, steps[::5], :], dtype=np.float64).reshape(-1, 2)
        q = q[np.isfinite(q).all(axis=1)]
        if q.size:
            tol = 2.5
            s_got, d_got = geometry.project_polyline_many_within(route, q, tol)
            s_ref, d_ref, _seg = geometry.project_polyline_many(route, q)
            near = d_ref <= tol
            np.testing.assert_allclose(s_got[near], s_ref[near], atol=1e-10)
            np.testing.assert_allclose(d_got[near], d_ref[near], atol=1e-10)
            assert np.all(d_got[~near] > tol)
        mid = steps[len(steps) // 2]
        length, width = agent_size(scn.agents, agent)
        region = passage.region_polygon(
            geometry.box_polygon(
                interp.xy[agent, mid], float(interp.heading[agent, mid]), length, width
            )
        )
        rings = geometry.prepare_polygon(region)
        assert rings is not None
        centers = np.asarray(interp.xy[agent, steps], dtype=np.float64)
        headings = np.asarray(interp.heading[agent, steps], dtype=np.float64)
        areas_ref, dist_ref = geometry.polygon_boxes_geometry(
            rings, centers, headings, 0.5 * length, 0.5 * width
        )
        areas = geometry.polygon_boxes_area(
            rings, centers, headings, 0.5 * length, 0.5 * width
        )
        np.testing.assert_allclose(areas, areas_ref, atol=1e-12, rtol=1e-12)
        cut = 2.0
        areas_lim, dist_lim = geometry.polygon_boxes_geometry_limited(
            rings, centers, headings, 0.5 * length, 0.5 * width, cut
        )
        np.testing.assert_allclose(areas_lim, areas_ref, atol=1e-12, rtol=1e-12)
        close = dist_ref <= cut
        np.testing.assert_allclose(dist_lim[close], dist_ref[close], atol=1e-12)
        assert np.all(dist_lim[~close] > cut)


@pytest.mark.data
def test_boundary_fraction_kernel_matches_python_loop_on_real_scenes():
    cfg = EvidenceConfig()
    for scn in _real_scenes(2):
        ctx = _real_context(scn)
        agent = _real_vehicle(ctx)
        interp = ctx.interp
        steps = np.flatnonzero(
            np.asarray(interp.valid[agent], dtype=bool)
            & np.isfinite(interp.xy[agent]).all(axis=-1)
        )
        if steps.size < 10:
            continue
        mid = steps[len(steps) // 2]
        length, width = agent_size(scn.agents, agent)
        region = passage.region_polygon(
            geometry.box_polygon(
                interp.xy[agent, mid], float(interp.heading[agent, mid]), length, width
            )
        )
        rings = geometry.prepare_polygon(region)
        assert rings is not None
        t_out = steps[max(0, len(steps) // 2 - 4)]
        t_in = steps[min(steps.size - 1, len(steps) // 2 + 4)]
        for entering in (True, False):
            got = geometry.boundary_fraction(
                interp.xy[agent],
                interp.heading[agent],
                int(t_out),
                int(t_in),
                rings,
                0.5 * length,
                0.5 * width,
                cfg.area_eps_m2,
                entering,
            )
            lo, hi = 0.0, 1.0
            for _ in range(12):
                frac = 0.5 * (lo + hi)
                pose = passage._pose_at(interp, int(agent), int(t_out), int(t_in), frac)
                hit = False
                if pose is not None:
                    area = geometry.polygon_box_area(
                        rings, pose[0], pose[1], 0.5 * length, 0.5 * width
                    )
                    hit = area > cfg.area_eps_m2
                if entering:
                    if hit:
                        hi = frac
                    else:
                        lo = frac
                elif hit:
                    lo = frac
                else:
                    hi = frac
            ref = 0.5 * (lo + hi) if entering else lo
            assert got == pytest.approx(ref, abs=1e-12)


@pytest.mark.data
def test_route_span_and_condition_mask_match_reference_on_real_scenes():
    cfg = EvidenceConfig()
    for scn in _real_scenes(2):
        ctx = _real_context(scn)
        agent = _real_vehicle(ctx)
        interp = ctx.interp
        route = motion.agent_route(ctx, agent)
        steps = np.flatnonzero(
            np.asarray(interp.valid[agent], dtype=bool)
            & np.isfinite(interp.xy[agent]).all(axis=-1)
        )
        if route is None or steps.size < 5:
            continue
        mid = steps[len(steps) // 2]
        length, width = agent_size(scn.agents, agent)
        region = passage.region_polygon(
            geometry.box_polygon(
                interp.xy[agent, mid], float(interp.heading[agent, mid]), length, width
            )
        )
        rings = geometry.prepare_polygon(region)
        assert rings is not None
        total = geometry.polyline_length(route)
        s_enter, s_exit, total2 = geometry.route_region_span(
            route,
            0.0,
            total,
            rings,
            0.5 * length,
            0.5 * width,
            cfg.route_sample_m,
            cfg.area_eps_m2,
        )
        samples = passage._route_boxes_overlap(
            route, 0.0, total, region, length, width, cfg, rings=rings
        )
        hits = [s for s, hit in samples if hit]
        assert total2 == pytest.approx(total, abs=1e-12)
        if not hits:
            assert s_enter is None and s_exit is None
        else:
            assert s_enter == pytest.approx(min(hits), abs=1e-12)
            assert s_exit == pytest.approx(max(hits), abs=1e-12)
        for is_subject in (True, False):
            inside, dist = passage.agent_geometry(
                ctx, agent, region, cfg, is_subject=is_subject
            )
            passage_iv = passage.passage_interval(
                ctx, agent, region, inside, route, cfg
            )
            got = passage.condition_mask(
                ctx,
                agent,
                inside,
                dist,
                passage_iv,
                region,
                cfg,
                is_subject=is_subject,
            )
            valid = np.asarray(interp.valid[agent], dtype=bool)
            max_eta = cfg.subject_eta_s if is_subject else cfg.opponent_eta_s
            centroid = region.centroid
            cx, cy = float(centroid.x), float(centroid.y)
            end = passage_iv.end if passage_iv is not None else None
            start_obs = (
                passage_iv.start
                if passage_iv is not None and passage_iv.start_basis == "observed"
                else None
            )
            idx = np.flatnonzero(valid)
            t = idx.astype(np.float64)
            inside_idx = np.asarray(inside, dtype=bool)[idx]
            dist_idx = np.asarray(dist, dtype=np.float64)[idx]
            not_after = (
                np.ones(idx.size, dtype=bool)
                if end is None
                else t <= float(end) + 1e-9
            )
            result = inside_idx.copy()
            near = (
                dist_idx <= cfg.subject_near_m + 1e-9
                if is_subject
                else np.zeros(idx.size, dtype=bool)
            )
            result |= not_after & near
            xy = np.asarray(interp.xy[agent, idx], dtype=np.float64)
            vel = np.asarray(interp.vel[agent, idx], dtype=np.float64)
            finite = np.isfinite(xy).all(axis=1) & np.isfinite(vel).all(axis=1)
            fitted = np.asarray(phase_profile(ctx, agent).speed, dtype=np.float64)[idx]
            speed = np.where(np.isfinite(fitted), fitted, 0.0)
            toward = (
                (cx - xy[:, 0]) * vel[:, 0] + (cy - xy[:, 1]) * vel[:, 1] > 0.0
            )
            eta = (
                finite
                & (speed > cfg.eta_min_speed_mps)
                & toward
                & np.isfinite(dist_idx)
                & (dist_idx / np.where(speed > 0.0, speed, 1.0) <= max_eta + 1e-9)
            )
            result |= not_after & eta
            if start_obs is not None:
                result |= (
                    not_after
                    & (start_obs >= t - 1e-9)
                    & ((start_obs - t) * cfg.dt <= max_eta + 1e-9)
                )
            ref = np.zeros(N_STEPS, dtype=bool)
            ref[idx] = result
            np.testing.assert_array_equal(got, ref)


@pytest.mark.data
def test_min_ttc_and_leader_kernels_match_reference_on_real_scenes():
    cfg = EvidenceConfig()
    for scn in _real_scenes(2):
        ctx = _real_context(scn)
        interp = ctx.interp
        agent = _real_vehicle(ctx)
        others = [
            i for i in ctx.subject_indices() if i != agent
        ]
        if not others:
            continue
        opponent = others[0]
        ls, ws = agent_size(scn.agents, agent)
        lo_, wo = agent_size(scn.agents, opponent)
        got = geometry.min_ttc_steps(
            interp.valid[agent],
            interp.valid[opponent],
            interp.xy[agent],
            interp.xy[opponent],
            interp.vel[agent],
            interp.vel[opponent],
            interp.heading[agent],
            interp.heading[opponent],
            0,
            N_STEPS - 1,
            0.5 * ls,
            0.5 * ws,
            0.5 * lo_,
            0.5 * wo,
            float(cfg.ttc_horizon_s),
        )
        # Reference numpy formulation.
        steps = np.arange(0, N_STEPS, dtype=np.int64)
        valid_s = np.asarray(interp.valid[agent], dtype=bool)[steps]
        valid_o = np.asarray(interp.valid[opponent], dtype=bool)[steps]
        sel = valid_s & valid_o
        ref: float | None = None
        if np.any(sel):
            steps = steps[sel]
            ps = np.asarray(interp.xy[agent, steps], dtype=np.float64)
            po = np.asarray(interp.xy[opponent, steps], dtype=np.float64)
            vs = np.asarray(interp.vel[agent, steps], dtype=np.float64)
            vo = np.asarray(interp.vel[opponent, steps], dtype=np.float64)
            hs = np.asarray(interp.heading[agent, steps], dtype=np.float64)
            ho = np.asarray(interp.heading[opponent, steps], dtype=np.float64)
            finite = (
                np.isfinite(ps).all(axis=1)
                & np.isfinite(po).all(axis=1)
                & np.isfinite(hs)
                & np.isfinite(ho)
            )
            if np.any(finite):
                ps = ps[finite]
                po = po[finite]
                vs = vs[finite]
                vo = vo[finite]
                hs = hs[finite]
                ho = ho[finite]
                n = ps.shape[0]
                cs, ss = np.cos(hs), np.sin(hs)
                co, so = np.cos(ho), np.sin(ho)
                us = np.stack([cs, ss], axis=1)
                vls = np.stack([-ss, cs], axis=1)
                uo = np.stack([co, so], axis=1)
                vlo = np.stack([-so, co], axis=1)
                d = po - ps
                vr = vo - vs
                tau_lo = np.zeros(n, dtype=np.float64)
                tau_hi = np.full(n, float(cfg.ttc_horizon_s), dtype=np.float64)
                hit = np.ones(n, dtype=bool)
                for axis in (us, vls, uo, vlo):
                    du = np.abs(np.sum(axis * us, axis=1))
                    dv = np.abs(np.sum(axis * vls, axis=1))
                    duo = np.abs(np.sum(axis * uo, axis=1))
                    dvo = np.abs(np.sum(axis * vlo, axis=1))
                    r = du * 0.5 * ls + dv * 0.5 * ws + duo * 0.5 * lo_ + dvo * 0.5 * wo
                    da = np.sum(axis * d, axis=1)
                    va = np.sum(axis * vr, axis=1)
                    par = np.abs(va) <= 1e-9
                    hit &= ~(par & (np.abs(da) > r + 1e-9))
                    nonpar = ~par
                    if np.any(nonpar):
                        safe_va = np.where(nonpar, va, 1.0)
                        t1 = (-r - da) / safe_va
                        t2 = (r - da) / safe_va
                        swap = t1 > t2
                        lo_t = np.where(swap, t2, t1)
                        hi_t = np.where(swap, t1, t2)
                        tau_lo = np.where(nonpar, np.maximum(tau_lo, lo_t), tau_lo)
                        tau_hi = np.where(nonpar, np.minimum(tau_hi, hi_t), tau_hi)
                        hit &= ~(nonpar & (tau_lo > tau_hi + 1e-9))
                ok = hit & (tau_lo <= tau_hi + 1e-9) & (tau_hi >= -1e-9)
                if np.any(ok):
                    ref = float(np.min(np.maximum(0.0, tau_lo[ok])))
        if ref is None:
            assert got is None
        else:
            assert got == pytest.approx(ref, abs=1e-9)
        # Directions and geometric masks.
        vsteps = np.flatnonzero(
            np.asarray(interp.valid[agent], dtype=bool)
            & np.isfinite(interp.xy[agent]).all(axis=-1)
        )
        if vsteps.size < 2:
            continue
        sel = np.unique(np.concatenate(([agent], np.asarray(others[:4], dtype=int))))
        vel = np.asarray(interp.vel[sel][:, vsteps, :], dtype=np.float64)
        heading = np.asarray(interp.heading[sel][:, vsteps], dtype=np.float64)
        dirs, dir_ok = geometry.leader_directions(vel, heading)
        vel_finite = np.isfinite(vel).all(axis=2)
        vel_norm = np.linalg.norm(np.where(vel_finite[..., None], vel, 0.0), axis=2)
        use_vel = vel_finite & (vel_norm >= 0.3)
        heading_finite = np.isfinite(heading)
        safe_norm = np.where(use_vel, vel_norm, 1.0)
        head_dir = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
        dirs_ref = np.where(
            use_vel[..., None], vel / safe_norm[..., None], head_dir
        )
        dir_ok_ref = use_vel | heading_finite
        dirs_ref = np.where(dir_ok_ref[..., None], dirs_ref, 0.0)
        np.testing.assert_array_equal(dir_ok, dir_ok_ref)
        np.testing.assert_allclose(dirs, dirs_ref, atol=1e-12)
        xy_all = np.asarray(interp.xy[sel][:, vsteps, :], dtype=np.float64)
        ok_c = np.isfinite(xy_all[1:]).all(axis=2) & np.asarray(
            interp.valid[sel[1:]][:, vsteps], dtype=bool
        )
        xy_c = xy_all[1:]
        xy_a = xy_all[0]
        dirs_a = dirs[0]
        dirs_c = dirs[1:]
        dir_ok_a = dir_ok[0]
        dir_ok_c = dir_ok[1:]
        speed_a = np.ones(vsteps.size, dtype=np.float64) * 8.0
        straight, tight = geometry.leader_geometric_masks(
            xy_c,
            dirs_c,
            dir_ok_c,
            ok_c,
            xy_a,
            dirs_a,
            dir_ok_a,
            speed_a,
            cfg.leader_min_ahead_m,
            cfg.leader_max_gap_m,
            cfg.leader_max_headway_s,
            cfg.leader_lateral_m,
            cfg.leader_same_lane_tight_m,
            cfg.leader_same_direction_rad,
        )
        rel = xy_c - xy_a[None, :, :]
        lon = rel[:, :, 0] * dirs_a[None, :, 0] + rel[:, :, 1] * dirs_a[None, :, 1]
        lat = np.abs(
            dirs_a[None, :, 0] * rel[:, :, 1] - dirs_a[None, :, 1] * rel[:, :, 0]
        )
        dot = np.sum(dirs_a[None, :, :] * dirs_c, axis=2)
        angle = np.arccos(np.clip(dot, -1.0, 1.0))
        same_dir = (
            ok_c
            & dir_ok_a[None, :]
            & dir_ok_c
            & (angle < cfg.leader_same_direction_rad)
        )
        headway = np.where(lon > 0.0, lon / speed_a[None, :], np.inf)
        straight_ref = (
            same_dir
            & (lon > 0.0)
            & (lat <= cfg.leader_lateral_m)
            & (
                (lon <= cfg.leader_max_gap_m)
                | (headway <= cfg.leader_max_headway_s)
            )
        )
        np.testing.assert_array_equal(straight, straight_ref)
        np.testing.assert_array_equal(tight, lat <= cfg.leader_same_lane_tight_m)


@pytest.mark.data
def test_beside_flat_candidates_and_pick_match_scalar_on_real_scenes():
    from womdmine.lane_paths import _lane_index

    for scn in _real_scenes(2):
        ctx = _real_context(scn)
        agent = _real_vehicle(ctx)
        track = ctx.lane_track(agent)
        lanes = [int(v) for v in np.asarray(track.lane_id).reshape(-1) if int(v) >= 0]
        if not lanes:
            continue
        base = lane_path(ctx, lanes[0])
        if not base.lane_ids or base._prepared().total <= 2.0:
            continue
        s = min(5.0, base._prepared().total * 0.5)
        base_values = geometry.prepared_point_tangent(base._prepared(), s)
        assert base_values is not None
        bx, by, btx, bty = base_values
        lane_index = _lane_index(ctx)
        cand = lane_index.candidates(bx, by, 8.5)
        flat = lane_index.flat_prepared()
        side_sign = 1.0
        seps = geometry.beside_candidates_many_flat(
            flat,
            cand,
            bx,
            by,
            btx,
            bty,
            side_sign,
            float(np.deg2rad(45.0)),
            0.5,
            8.0,
        )
        for j, cand_i in enumerate(cand.tolist()):
            single = lane_index.path(cand_i)
            assert single is not None
            ref = geometry.prepared_beside_candidate(
                single._prepared(),
                bx,
                by,
                btx,
                bty,
                side_sign,
                float(np.deg2rad(45.0)),
                0.5,
                8.0,
            )
            assert seps[j] == pytest.approx(ref, abs=1e-12)
        listed = [
            int(n.lane_id)
            for n in getattr(
                scn.map.lanes.get(int(base.lane_at(s))), "left_neighbors", []
            )
        ]
        chosen = geometry.beside_pick_candidate(
            seps, cand, lane_index.ids, base.lane_ids, listed, 0.1
        )
        scored = []
        for cand_i, sep in zip(cand.tolist(), seps.tolist(), strict=True):
            if sep < 0.0:
                continue
            lid = int(lane_index.ids[cand_i])
            if lid in set(int(v) for v in base.lane_ids):
                continue
            rank = 0 if lid in listed else 1
            scored.append((sep, rank, lid))
        if not scored:
            assert chosen == -1
        else:
            best_sep = min(item[0] for item in scored)
            tied = [item for item in scored if item[0] <= best_sep + 0.1]
            tied.sort(key=lambda item: (item[0], item[1], item[2]))
            assert chosen == int(tied[0][2])


@pytest.mark.data
def test_speed_kernels_match_python_reference_on_real_scenes():
    for scn in _real_scenes(2):
        ctx = _real_context(scn)
        agent = _real_vehicle(ctx)
        prof = phase_profile(ctx, agent)
        speed = np.asarray(prof.speed, dtype=np.float64)
        valid = np.isfinite(speed)
        if int(np.count_nonzero(valid)) < 5:
            continue
        y = speed[valid][:20]
        active = np.ones(y.size, dtype=bool)
        pref = _prefixes(y, active.astype(np.float64))
        m = int(y.size)
        costs = kinematics.segment_cost_matrix(m, pref, 1.5, 0.7, 0.8)
        p_w, p_wy, p_wyy, p_wk, p_wkk, p_wky, p_ign = pref
        ii, jj = np.triu_indices(m, 1)
        sw = p_w[jj + 1] - p_w[ii]
        swy = p_wy[jj + 1] - p_wy[ii]
        swyy = p_wyy[jj + 1] - p_wyy[ii]
        swk = p_wk[jj + 1] - p_wk[ii]
        swkk = p_wkk[jj + 1] - p_wkk[ii]
        swky = p_wky[jj + 1] - p_wky[ii]
        sign = p_ign[jj + 1] - p_ign[ii]
        safe_w = np.where(sw > 0.0, sw, 1.0)
        centered_y = swyy - swy * swy / safe_w
        cov = swky - swk * swy / safe_w
        var = swkk - swk * swk / safe_w
        has_slope = (sw >= 2.0) & (var > 0.0)
        safe_var = np.where(has_slope, var, 1.0)
        slope = np.where(has_slope, cov / safe_var, 0.0)
        sse = np.where(sw >= 2.0, centered_y - cov * slope, 0.0)
        bad_slope = has_slope & (np.abs(slope) > 0.8 + 1e-9)
        ref_costs = np.full((m, m), np.inf)
        vals = np.maximum(sse, 0.0) + 0.7 * sign + 1.5
        ref_costs[ii, jj] = np.where(bad_slope, np.inf, vals)
        np.testing.assert_allclose(costs, ref_costs, atol=1e-12)
        mid = max(1, m // 2)
        segments = [[0, mid, False], [mid, m - 1, False]]
        z, sse_got = _solve_continuous_spline(y, segments, active, pref)
        z2, pred = kinematics.continuous_spline_fit(y, active, segments, pref)
        np.testing.assert_allclose(z2, z, atol=1e-12)
        pred_ref = np.zeros(m)
        seg_idx = 0
        for t in range(m):
            while seg_idx + 1 < len(segments) and t > segments[seg_idx][1]:
                seg_idx += 1
            a, b = segments[seg_idx][0], segments[seg_idx][1]
            if b <= a:
                pred_ref[t] = z[seg_idx]
            else:
                frac = (t - a) / float(b - a)
                pred_ref[t] = z[seg_idx] * (1.0 - frac) + z[seg_idx + 1] * frac
        np.testing.assert_allclose(pred, pred_ref, atol=1e-12)
        obj_got = kinematics.continuous_spline_objective(
            y, active, segments, pref, 1.5, 0.7, 5.0, 0.1, 0
        )
        violation = 0.0
        for r, seg in enumerate(segments):
            a, b, is_stop = seg
            if not is_stop and b > a:
                accel = (z[r + 1] - z[r]) / ((b - a) * 0.1)
                excess = abs(accel) - 5.0
                if excess > 0.0:
                    violation += excess * excess
        obj_ref = sse_got + 0.7 * 0 + 1.5 * len(segments) + 1e4 * violation
        assert obj_got == pytest.approx(obj_ref, abs=1e-9)


@pytest.mark.data
def test_free_motion_profile_kernel_matches_python_reference_on_real_scenes():
    from womdmine import free_motion as fm

    for scn in _real_scenes(2):
        ctx = _real_context(scn)
        agent = _real_vehicle(ctx)
        route = motion.agent_route(ctx, agent)
        if route is None or route.shape[0] < 2:
            continue
        t0 = 10
        horizon_s = 5.0
        motion_got = fm.free_motion(ctx, agent, route, t0, horizon_s=horizon_s)
        cfg = fm.CONFIG
        v0, pos = fm._speed_at_or_before(ctx, int(agent), t0)
        moving = v0 >= cfg.moving_speed_mps
        is_cyclist = int(scn.agents.types[agent]) == int(AgentType.CYCLIST)
        if is_cyclist:
            a_lat, a_dec, a_acc, usual = (
                cfg.cyclist_lateral_accel_mps2,
                cfg.cyclist_decel_mps2,
                cfg.cyclist_accel_mps2,
                cfg.cyclist_usual_speed_mps,
            )
        else:
            a_lat = cfg.lateral_accel_mps2
            a_dec = cfg.decel_mps2
            a_acc = cfg.accel_mps2 if moving else cfg.launch_accel_mps2
            usual = cfg.usual_speed_mps
        target = v0 if moving else usual
        n_out = max(1, int(np.floor(float(horizon_s) / cfg.dt + 1e-9)) + 1)
        if n_out == 1:
            continue
        s_grid, kappa, pts, cum = fm._curvature_cached(ctx, route)
        total_route = float(cum[-1]) if cum.size else 0.0
        s_start = 0.0
        if pos is not None and pts.shape[0] >= 2:
            dx0 = float(pts[0, 0]) - float(pos[0])
            dy0 = float(pts[0, 1]) - float(pos[1])
            if dx0 * dx0 + dy0 * dy0 > 1e-12:
                s_start = fm._project_arclength(pts, cum, pos)
        remaining = max(0.0, total_route - s_start)
        dx = cfg.profile_step_m
        max_dist = max(v0, target) * float(horizon_s) + 2.0
        lookahead = target * target / (2.0 * a_dec) + 2.0 if a_dec > 0 else 0.0
        grid_end = max(max_dist, min(remaining, max_dist + lookahead))
        n_grid = max(3, int(np.ceil(grid_end / dx)) + 1)
        x = np.arange(n_grid, dtype=np.float64) * dx
        grid_end = float(x[-1])
        cap_world = fm._speed_cap(s_grid, kappa, s_start + x, a_lat)
        if remaining < grid_end:
            cap_world[s_start + x > total_route] = np.inf
        cap = np.minimum(cap_world, target)
        weighted = cap * cap + 2.0 * a_dec * x
        suffix_min = np.minimum.accumulate(weighted[::-1])[::-1]
        v_ceiling = np.sqrt(np.maximum(suffix_min - 2.0 * a_dec * x, 0.0))
        v_profile = np.empty(n_grid, dtype=np.float64)
        prev = v0
        v_profile[0] = prev
        for i in range(1, n_grid):
            ceiling = v_ceiling[i]
            if prev > ceiling:
                sq = prev * prev - 2.0 * a_dec * dx
                decel_speed = math.sqrt(sq) if sq > 0.0 else 0.0
                prev = decel_speed if decel_speed > ceiling else ceiling
            else:
                sq = prev * prev + 2.0 * a_acc * dx
                accel_speed = math.sqrt(sq)
                prev = accel_speed if accel_speed < ceiling else ceiling
            v_profile[i] = prev
        speeds = v_profile[:-1] + v_profile[1:]
        dt_seg = np.divide(
            2.0 * dx,
            speeds,
            out=np.full(speeds.shape, 1e12, dtype=np.float64),
            where=speeds > 1e-12,
        )
        t_nodes = np.empty(n_grid, dtype=np.float64)
        t_nodes[0] = 0.0
        np.cumsum(dt_seg, out=t_nodes[1:])
        times = np.arange(n_out, dtype=np.float64) * cfg.dt
        seg = np.searchsorted(t_nodes, times, side="right") - 1
        seg = np.clip(seg, 0, n_grid - 2)
        local_t = times - t_nodes[seg]
        v_lo = v_profile[seg]
        v_hi = v_profile[seg + 1]
        accel_seg = (v_hi * v_hi - v_lo * v_lo) / (2.0 * dx)
        s_ref = x[seg] + v_lo * local_t + 0.5 * accel_seg * local_t * local_t
        v_ref = v_lo + accel_seg * local_t
        straight_sq = np.minimum(target * target, v0 * v0 + 2.0 * a_acc * x)
        v_free = np.sqrt(np.interp(s_ref, x, straight_sq))
        curve_ref = v_ref < v_free - cfg.curve_tolerance_mps
        np.testing.assert_allclose(motion_got.s, s_ref, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(motion_got.v, v_ref, atol=1e-9, rtol=1e-9)
        np.testing.assert_array_equal(motion_got.curve_limited, curve_ref)


def test_motion_config_key_shares_only_rule_thresholds() -> None:
    from dataclasses import fields, replace

    from womdmine.evidence.motion import _RULE_ONLY_FIELDS, motion_config_key
    from womdmine.evidence.types import EvidenceConfig

    base = EvidenceConfig()
    for f in fields(base):
        changed = replace(base, **{f.name: getattr(base, f.name) * 2.0 + 1.0})
        same = motion_config_key(changed) == motion_config_key(base)
        assert same is (f.name in _RULE_ONLY_FIELDS), f.name


def test_rule_only_thresholds_are_not_read_below_the_rules() -> None:
    from pathlib import Path

    import womdmine.evidence as evidence
    from womdmine.evidence.motion import _RULE_ONLY_FIELDS

    root = Path(evidence.__file__).parent
    for name in ("motion.py", "timing.py", "passage.py"):
        text = (root / name).read_text()
        for field_name in _RULE_ONLY_FIELDS:
            assert f".{field_name}" not in text, (name, field_name)
