import numpy as np
import pytest

from womdmine import kinematics, synth
from womdmine.types import Agents, AgentType


def make_agents(n=1):
    return Agents(
        ids=np.arange(n, dtype=np.int64) + 100,
        types=np.full(n, int(AgentType.VEHICLE), dtype=np.int8),
        valid=np.zeros((n, 91), dtype=bool),
        xy=np.full((n, 91, 2), np.nan, dtype=np.float32),
        heading=np.full((n, 91), np.nan, dtype=np.float32),
        vel=np.full((n, 91, 2), np.nan, dtype=np.float32),
        size=np.tile(np.array([[4.5, 1.9]], dtype=np.float32), (n, 1)),
    )


def angular_diff(a, b):
    return np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b)))))


def test_interpolate_fills_short_gaps_only_and_never_extrapolates():
    ag = make_agents(1)
    # Observed steps: 10, 16 (5 missing), 30, 37 (6 missing), 50, 60 (9 missing)
    obs = [10, 16, 30, 37, 50, 60]
    for t in obs:
        ag.valid[0, t] = True
        ag.xy[0, t] = [float(t), 2.0 * t]
        ag.vel[0, t] = [1.0, 0.5]
        ag.heading[0, t] = 0.2
    # Put garbage in invalid entries to verify they are ignored / become NaN.
    ag.xy[0, 0] = [999.0, 999.0]
    ag.heading[0, 0] = 123.0

    res = kinematics.interpolate_agents(ag)
    assert res.observed.shape == (1, 91)
    assert res.valid.shape == (1, 91)
    assert res.interpolated.shape == (1, 91)
    np.testing.assert_array_equal(res.observed, ag.valid)
    # Gap 10..16 has 5 missing steps (0.5s) -> filled.
    assert res.interpolated[0, 11:16].all()
    assert res.valid[0, 11:16].all()
    # Marker only marks interpolated entries, not observed ones.
    assert not res.interpolated[0, obs].any()
    # Linear interpolation in xy and vel.
    np.testing.assert_allclose(res.xy[0, 13], [13.0, 26.0], atol=1e-4)
    np.testing.assert_allclose(res.vel[0, 13], [1.0, 0.5], atol=1e-6)
    # Gap 30..37 has 6 missing steps (0.6s) -> not filled.
    assert not res.valid[0, 31:37].any()
    assert np.isnan(res.xy[0, 31:37]).all()
    assert np.isnan(res.vel[0, 31:37]).all()
    # Gap 50..60 has 9 missing steps -> not filled.
    assert not res.valid[0, 51:60].any()
    # No extrapolation before first observation (0..9) or after last (61..90).
    assert not res.valid[0, :10].any()
    assert np.isnan(res.xy[0, :10]).all()
    assert not res.valid[0, 61:].any()
    assert np.isnan(res.xy[0, 61:]).all()
    # Invalid entries never leak garbage.
    assert np.isnan(res.xy[0, 0]).all()
    assert np.isnan(res.heading[0, 0])


def test_interpolate_respects_custom_gap_limit():
    ag = make_agents(1)
    # Observed at 5 and 9: 3 missing steps. Observed at 20 and 24: 3 missing.
    # Observed at 30 and 35: 4 missing.
    for t in [5, 9, 20, 24, 30, 35]:
        ag.valid[0, t] = True
        ag.xy[0, t] = [0.0, float(t)]
        ag.heading[0, t] = 0.0
        ag.vel[0, t] = [0.0, 1.0]
    res = kinematics.interpolate_agents(ag, max_gap_s=0.3)
    # 3 missing steps = 0.3 s -> filled.
    assert res.interpolated[0, 6:9].all()
    assert res.interpolated[0, 21:24].all()
    # 4 missing steps = 0.4 s -> not filled.
    assert not res.interpolated[0, 31:35].any()
    assert not res.valid[0, 31:35].any()


def test_interpolate_heading_as_angle_across_wraparound():
    ag = make_agents(1)
    for t, h in [(10, 3.1), (16, -3.1)]:
        ag.valid[0, t] = True
        ag.xy[0, t] = [0.0, 0.0]
        ag.vel[0, t] = [0.0, 0.0]
        ag.heading[0, t] = h
    res = kinematics.interpolate_agents(ag)
    # Midpoint goes through ~pi, not through 0.
    assert angular_diff(res.heading[0, 13], np.pi) < 2e-3
    assert angular_diff(res.heading[0, 13], 0.0) > 3.0
    # Monotonic along the short arc; check one interpolated point.
    expected_11 = 3.1 + (1 / 6) * (((-3.1 - 3.1 + np.pi) % (2 * np.pi)) - np.pi)
    assert angular_diff(res.heading[0, 11], expected_11) < 1e-3

    ag2 = make_agents(1)
    for t, h in [(10, -0.1), (16, 0.1)]:
        ag2.valid[0, t] = True
        ag2.xy[0, t] = [0.0, 0.0]
        ag2.heading[0, t] = h
        ag2.vel[0, t] = [0.0, 0.0]
    res2 = kinematics.interpolate_agents(ag2)
    np.testing.assert_allclose(res2.heading[0, 13], 0.0, atol=1e-4)


def test_interpolate_gap_at_edges_and_isolated_valid():
    ag = make_agents(2)
    ag.valid[1, 40] = True
    ag.xy[1, 40] = [1.0, 2.0]
    ag.heading[1, 40] = 0.0
    ag.vel[1, 40] = [0.0, 0.0]
    res = kinematics.interpolate_agents(ag)
    assert res.valid[0].sum() == 0
    assert res.valid[1].sum() == 1
    assert not res.interpolated.any()


def test_interpolate_accepts_scenario():
    scn = synth.crossing_two_vehicles()
    res = kinematics.interpolate(scn)
    assert res.valid.all()
    assert not res.interpolated.any()


def test_speed_magnitude_and_invalid():
    vel = np.array([[[3.0, 4.0], [0.0, 0.0], [np.nan, 1.0]]], dtype=np.float32)
    sp = kinematics.speed(vel)
    np.testing.assert_allclose(sp[0, :2], [5.0, 0.0], atol=1e-6)
    assert np.isnan(sp[0, 2])
    valid = np.array([[True, False, True]])
    sp2 = kinematics.speed(vel, valid)
    assert sp2[0, 0] == pytest.approx(5.0)
    assert np.isnan(sp2[0, 1])
    assert np.isnan(sp2[0, 2])


def test_longitudinal_acceleration_signs_window_and_edges():
    t = np.arange(91) * 0.1
    n = 2
    vel = np.zeros((n, 91, 2), dtype=np.float32)
    # Agent 0 brakes at -2 m/s^2 from 8 m/s to stop at t=4, then stays stopped.
    vel[0, :, 0] = np.clip(8.0 - 2.0 * t, 0.0, None)
    # Agent 1 accelerates at +2 up to 8 m/s then cruises.
    vel[1, :, 0] = np.clip(2.0 * t, 0.0, 8.0)
    valid = np.ones((n, 91), dtype=bool)
    acc = kinematics.longitudinal_acceleration(vel, valid)
    assert acc.shape == (n, 91)
    # Braking is negative, accelerating positive.
    assert acc[0, 10] == pytest.approx(-2.0, abs=1e-4)  # t=1.0
    assert acc[1, 10] == pytest.approx(+2.0, abs=1e-4)
    assert acc[0, 30] == pytest.approx(-2.0, abs=1e-4)  # t=3.0
    assert acc[1, 30] == pytest.approx(+2.0, abs=1e-4)
    # Stopped after t=4 -> 0 acceleration in the middle.
    assert acc[0, 55] == pytest.approx(0.0, abs=1e-4)
    assert acc[1, 55] == pytest.approx(0.0, abs=1e-4)
    # Edges without a full 0.5 s window are NaN (no edge extrapolation).
    assert np.isnan(acc[0, 0])
    assert np.isnan(acc[0, 2])
    assert np.isnan(acc[0, 88])
    assert np.isnan(acc[0, 90])
    assert acc[0, 3] == pytest.approx(-2.0, abs=1e-4)
    assert acc[0, 87] == pytest.approx(0.0, abs=1e-4)

    # Single-agent (T,2) input returns (T,).
    acc1 = kinematics.longitudinal_acceleration(vel[0])
    assert acc1.shape == (91,)
    assert acc1[10] == pytest.approx(-2.0, abs=1e-4)

    # Invalid speed samples propagate NaN into windows that touch them.
    valid2 = valid.copy()
    valid2[0, 50] = False
    acc2 = kinematics.longitudinal_acceleration(vel, valid2)
    assert np.isnan(acc2[0, 48])
    assert np.isnan(acc2[0, 47])
    assert not np.isnan(acc2[0, 45])


def test_longitudinal_acceleration_accepts_agents_and_interpolation_result():
    scn = synth.left_turn_waits_for_oncoming()
    res = kinematics.interpolate(scn)
    acc = kinematics.longitudinal_acceleration(res)
    # Subject agent 0: stop_then_go(6, 2, 1.2, 2, 6); braking until t=3.0.
    assert acc[0, 10] == pytest.approx(-2.0, abs=0.05)
    # Waiting between t=3.0 and t=4.2: zero longitudinal acceleration.
    assert acc[0, 35] == pytest.approx(0.0, abs=0.05)
    # Accelerating after release t=4.2 at +2 m/s^2.
    assert acc[0, 55] == pytest.approx(+2.0, abs=0.05)
    acc2 = kinematics.longitudinal_acceleration(scn.agents)
    np.testing.assert_allclose(acc2, acc, equal_nan=True, atol=1e-5)


def test_longitudinal_acceleration_custom_window():
    t = np.arange(91) * 0.1
    vel = np.zeros((1, 91, 2), dtype=np.float32)
    vel[0, :, 0] = 2.0 * t
    acc = kinematics.longitudinal_acceleration(vel, window_s=0.4)
    assert acc[0, 10] == pytest.approx(2.0, abs=1e-4)
    # 0.4s window has half window 2 steps; edges from t=0.2 valid.
    assert np.isnan(acc[0, 1])
    assert acc[0, 2] == pytest.approx(2.0, abs=1e-4)
    with pytest.raises(ValueError):
        kinematics.longitudinal_acceleration(vel, window_s=0.0)


def test_oriented_box_vertices_orientation_and_broadcast():
    v0 = kinematics.oriented_box_vertices(np.array([0.0, 0.0]), 0.0, 4.0, 2.0)
    np.testing.assert_allclose(
        v0,
        [[2.0, 1.0], [-2.0, 1.0], [-2.0, -1.0], [2.0, -1.0]],
        atol=1e-6,
    )
    # Counter-clockwise positive area.
    area = 0.5 * np.sum(v0[:, 0] * np.roll(v0[:, 1], -1) - v0[:, 1] * np.roll(v0[:, 0], -1))
    assert area == pytest.approx(8.0)
    np.testing.assert_allclose(v0.mean(axis=0), [0.0, 0.0], atol=1e-6)

    v90 = kinematics.oriented_box_vertices(np.array([1.0, 2.0]), np.pi / 2, 4.0, 2.0)
    np.testing.assert_allclose(
        v90,
        [[0.0, 4.0], [0.0, 0.0], [2.0, 0.0], [2.0, 4.0]],
        atol=1e-6,
    )
    # Width is along left vector: heading 0 left is +y.
    np.testing.assert_allclose(v0[0] - v0[3], [0.0, 2.0], atol=1e-6)

    xy = np.zeros((2, 3, 2))
    heading = np.zeros((2, 3))
    out = kinematics.oriented_box_vertices(xy, heading, 4.0, 2.0)
    assert out.shape == (2, 3,4, 2)


def test_along_track_speed_projects_on_direction_and_ignores_stop_jitter():
    t = np.arange(91) * 0.1
    xy = np.zeros((91, 2), dtype=np.float64)
    xy[:, 0] = 5.0 * t
    xy[:, 1] = 0.02 * np.sin(np.arange(91))  # lateral jitter
    v = kinematics.along_track_speed(xy)
    assert v.shape == (91,)
    np.testing.assert_allclose(v[5:-5], 5.0, atol=0.05)

    rng = np.random.default_rng(3)
    stopped = rng.normal(0.0, 0.01, size=(91, 2))
    vs = kinematics.along_track_speed(stopped)
    assert np.all(np.isfinite(vs))
    assert float(np.max(np.abs(vs))) == 0.0

    xy_nan = xy.copy()
    xy_nan[20] = np.nan
    v2 = kinematics.along_track_speed(xy_nan)
    assert np.isnan(v2[20])
    assert np.all(np.isfinite(v2[:20]))
    assert np.all(np.isfinite(v2[21:]))
