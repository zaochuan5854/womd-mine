"""Synthetic tests for motion along a route with nobody else in the way."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from womomine import free_motion as fm
from womomine.context import ScenarioContext
from womomine.types import Agents, AgentType


def _ctx(
    speed: float = 8.0,
    *,
    position: tuple[float, float] = (0.0, 0.0),
    agent_type: AgentType = AgentType.VEHICLE,
):
    n = 91
    valid = np.zeros((1, n), dtype=bool)
    valid[0, 0] = True
    xy = np.full((1, n, 2), np.nan)
    vel = np.full((1, n, 2), np.nan)
    heading = np.full((1, n), np.nan)
    xy[0, 0] = position
    vel[0, 0] = (speed, 0.0)
    heading[0, 0] = 0.0
    agents = Agents(
        ids=np.array([7], dtype=np.int64),
        types=np.array([int(agent_type)], dtype=np.int8),
        valid=valid,
        xy=xy,
        heading=heading,
        vel=vel,
        size=np.array([[4.5, 1.9]]),
    )
    return ScenarioContext(SimpleNamespace(agents=agents), load_signals=False)


def _arc(radius: float = 8.0, lead: float = 30.0, trail: float = 30.0, n: int = 180) -> np.ndarray:
    total = lead + 0.5 * np.pi * radius + trail
    pts = []
    for s in np.linspace(0.0, total, n):
        if s <= lead:
            pts.append((s, 0.0))
        elif s <= lead + 0.5 * np.pi * radius:
            th = (s - lead) / radius
            pts.append((lead + radius * np.sin(th), radius * (1.0 - np.cos(th))))
        else:
            th = 0.5 * np.pi
            extra = s - lead - 0.5 * np.pi * radius
            pts.append(
                (
                    lead + radius + extra * np.cos(th),
                    radius + extra * np.sin(th),
                )
            )
    return np.asarray(pts, dtype=np.float64)


def test_straight_constant_speed():
    route = np.column_stack((np.linspace(0.0, 100.0, 101), np.zeros(101)))
    motion = fm.free_motion(_ctx(8.0), 0, route, 0)
    assert len(motion.s) == 81
    assert motion.s[0] == pytest.approx(0.0)
    assert motion.s == pytest.approx(0.8 * np.arange(81))
    assert motion.v == pytest.approx(8.0)
    assert not motion.curve_limited.any()
    assert np.isinf(fm.curve_speed(route, np.array([0.0, 20.0, 50.0]))).all()


def test_straight_launch_from_stop():
    route = np.column_stack((np.linspace(0.0, 120.0, 121), np.zeros(121)))
    motion = fm.free_motion(_ctx(0.0), 0, route, 0)
    accel, usual = fm.CONFIG.launch_accel_mps2, fm.CONFIG.usual_speed_mps
    t = np.arange(51) * 0.1  # still below the usual speed
    assert motion.v[:51] == pytest.approx(accel * t, abs=0.02)
    assert motion.s[:51] == pytest.approx(0.5 * accel * t * t, abs=0.02)
    assert motion.v[-1] == pytest.approx(usual)
    assert not motion.curve_limited.any()


def test_creeping_vehicle_sets_off_instead_of_creeping_on():
    route = np.column_stack((np.linspace(0.0, 120.0, 121), np.zeros(121)))
    motion = fm.free_motion(_ctx(1.0), 0, route, 0)
    assert motion.v[0] == pytest.approx(1.0)
    assert motion.v[-1] == pytest.approx(fm.CONFIG.usual_speed_mps)


def test_right_turn_slows_before_bend_and_speeds_up_after():
    route = _arc(radius=8.0, lead=15.0, trail=55.0)
    motion = fm.free_motion(_ctx(8.0), 0, route, 0, horizon_s=12.0)
    assert motion.v[0] == pytest.approx(8.0)
    assert motion.v.min() < 0.75 * 8.0
    assert motion.curve_limited.any()
    # Slowdown begins before the vehicle reaches the bend (arc starts at 15 m).
    first_true = int(np.flatnonzero(motion.curve_limited)[0])
    assert motion.s[first_true] < 15.0
    # No jump: each step changes speed by at most the configured accel/decel.
    dv = np.abs(np.diff(motion.v))
    assert dv.max() <= fm.CONFIG.decel_mps2 * 0.1 + 0.05
    # It speeds up again after the minimum speed.
    imin = int(np.argmin(motion.v))
    assert motion.v[-1] > motion.v[imin] + 0.5
    # Cap for a radius-8 arc with the usual lateral acceleration.
    cap = float(fm.curve_speed(route, np.array([22.0]))[0])
    assert cap == pytest.approx(np.sqrt(fm.CONFIG.lateral_accel_mps2 * 8.0), rel=0.12)
    assert float(motion.v.min()) == pytest.approx(cap, rel=0.12)


def test_large_curve_does_not_slow():
    route = _arc(radius=150.0, lead=30.0, trail=30.0, n=160)
    motion = fm.free_motion(_ctx(8.0), 0, route, 0)
    assert motion.v == pytest.approx(8.0)
    assert not motion.curve_limited.any()
    cap = fm.curve_speed(route, np.array([30.0 + 50.0]))
    assert cap[0] > 12.0


def test_start_mid_curve_slows_gently_not_jump():
    route = _arc(radius=10.0, lead=10.0, trail=30.0, n=160)
    # Start at the middle of the arc with a speed above the bend's usual cap.
    start = np.array([10.0 + 10.0 * np.sin(np.pi / 4), 10.0 * (1.0 - np.cos(np.pi / 4))])
    idx = int(np.argmin(np.linalg.norm(route - start, axis=1)))
    shifted = route[idx:]
    motion = fm.free_motion(_ctx(8.0, position=tuple(start)), 0, shifted, 0)
    assert motion.v[0] == pytest.approx(8.0)
    assert motion.v[1] == pytest.approx(8.0 - fm.CONFIG.decel_mps2 * 0.1, abs=0.08)
    assert motion.v[1] < motion.v[0]
    assert not motion.curve_limited[0]
    assert motion.curve_limited[1]


def test_short_route_continues_straight():
    route = np.array([[0.0, 0.0], [2.0, 0.0]])
    motion = fm.free_motion(_ctx(8.0), 0, route, 0)
    assert np.isfinite(motion.s).all() and np.isfinite(motion.v).all()
    assert motion.v == pytest.approx(8.0)
    assert motion.s[-1] == pytest.approx(64.0)
    assert not motion.curve_limited.any()
    # A route with only one point behaves the same way.
    single = fm.free_motion(_ctx(8.0), 0, np.array([[0.0, 0.0]]), 0)
    assert single.s[-1] == pytest.approx(64.0)


def test_irregular_point_spacing_gives_similar_cap():
    base = _arc(radius=8.0, lead=30.0, trail=30.0, n=400)
    seg = np.linalg.norm(np.diff(base, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    rng = np.random.default_rng(4)
    s = np.r_[0.0, np.cumsum(rng.uniform(0.2, 3.0, 90))]
    s = s[s < cum[-1]]
    pts = np.column_stack((np.interp(s, cum, base[:, 0]), np.interp(s, cum, base[:, 1])))
    s_mid = np.array([34.0, 38.0, 42.0])
    irregular = fm.curve_speed(pts, s_mid)
    regular = fm.curve_speed(base, s_mid)
    assert np.allclose(irregular, regular, rtol=0.12)
    m = fm.free_motion(_ctx(8.0), 0, pts, 0)
    assert m.v.min() == pytest.approx(np.min(regular), rel=0.12)


def test_stopped_jitter_does_not_look_like_a_bend():
    rng = np.random.default_rng(3)
    t = np.arange(0.0, 5.0, 0.1)
    jitter = np.column_stack(
        (
            0.12 * np.sin(2.0 * np.pi * 1.1 * t) + 0.02 * rng.normal(size=t.size),
            0.12 * np.cos(2.0 * np.pi * 1.4 * t) + 0.02 * rng.normal(size=t.size),
        )
    )
    jitter -= jitter[0]
    line = np.column_stack((np.linspace(0.1, 80.0, 81), np.zeros(81)))
    route = np.vstack([jitter, line])
    # Jitter alone must not lower the bend cap.
    caps = fm.curve_speed(route, np.linspace(0.0, 10.0, 21))
    assert np.all(caps > 30.0)
    motion = fm.free_motion(_ctx(0.0), 0, route, 0)
    assert motion.v[-1] == pytest.approx(fm.CONFIG.usual_speed_mps, abs=0.05)
    assert not motion.curve_limited.any()


def test_small_lane_seam_kink_does_not_slow_usual_speed():
    angle = np.deg2rad(5.0)
    xs = np.arange(61, dtype=np.float64)
    first = np.column_stack((xs, np.zeros_like(xs)))
    dx = xs[1:]
    second = np.column_stack((60.0 + dx * np.cos(angle), dx * np.sin(angle)))
    route = np.vstack([first, second])
    caps = fm.curve_speed(route, np.linspace(10.0, 80.0, 15))
    assert np.all(caps > 10.0)
    motion = fm.free_motion(_ctx(9.0), 0, route, 0)
    assert motion.v.min() > 8.95
    assert not motion.curve_limited.any()


def test_nan_and_duplicate_route_points_are_tolerated():
    route = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [np.nan, 0.0],
            [10.0, 0.0],
            [20.0, 0.0],
        ]
    )
    caps = fm.curve_speed(route, np.array([0.0, 5.0, 15.0]))
    assert np.isinf(caps).all()
    motion = fm.free_motion(_ctx(5.0), 0, route, 0)
    assert motion.v == pytest.approx(5.0)


def test_cyclist_uses_separate_parameters():
    route = _arc(radius=8.0, lead=8.0, trail=40.0, n=160)
    cyc = fm.free_motion(_ctx(4.0, agent_type=AgentType.CYCLIST), 0, route, 0, horizon_s=12.0)
    veh = fm.free_motion(_ctx(4.0), 0, route, 0, horizon_s=12.0)
    assert cyc.v.min() < veh.v.min()
    expected = np.sqrt(fm.CONFIG.cyclist_lateral_accel_mps2 * 8.0)
    assert cyc.v.min() == pytest.approx(expected, rel=0.15)


def test_future_observed_speed_is_not_used():
    ctx = _ctx(8.0)
    # Put a different speed after t0; free_motion must still start from 8 m/s.
    ctx.scenario.agents.valid[0, 1:] = True
    ctx.scenario.agents.vel[0, 1:] = (2.0, 0.0)
    ctx.scenario.agents.xy[0, 1:] = (0.8 * np.arange(1, 91))[:, None] * np.array([1.0, 0.0])
    route = np.column_stack((np.linspace(0.0, 100.0, 101), np.zeros(101)))
    motion = fm.free_motion(ctx, 0, route, 0)
    assert motion.v == pytest.approx(8.0)
