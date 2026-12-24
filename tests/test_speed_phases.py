"""Unit tests for speed_phases on synthetic position trajectories."""

from __future__ import annotations

import numpy as np
import pytest

from womomine.context import ScenarioContext
from womomine.speed_phases import PhaseKind, SpeedPhaseConfig, speed_phases
from womomine.types import Agents, AgentType, MapData, Scenario, Signals

N_STEPS = 91
DT = 0.1
T = np.arange(N_STEPS) * DT


def _profile(points: list[tuple[float, float, float]]) -> np.ndarray:
    """Piecewise linear speed from (t0, v0, slope_per_s) knots."""
    out = np.zeros(N_STEPS, dtype=np.float64)
    for idx, (t0, v0, slope) in enumerate(points):
        t1 = points[idx + 1][0] if idx + 1 < len(points) else 1e9
        mask = (t0 <= T) & (t1 > T)
        out[mask] = v0 + slope * (T[mask] - t0)
    return np.maximum(out, 0.0)


def _positions(speed: np.ndarray) -> np.ndarray:
    distance = np.concatenate(
        ([0.0], np.cumsum((speed[:-1] + speed[1:]) * 0.5 * DT))
    )
    xy = np.zeros((N_STEPS, 2), dtype=np.float64)
    xy[:, 0] = distance
    return xy


def _context(
    speed: np.ndarray,
    *,
    agent_type: AgentType = AgentType.VEHICLE,
    valid: np.ndarray | None = None,
    xy: np.ndarray | None = None,
) -> ScenarioContext:
    if xy is None:
        xy = _positions(np.asarray(speed, dtype=np.float64))
    xy_arr = np.asarray(xy, dtype=np.float32).copy()
    if valid is None:
        valid = np.ones((1, N_STEPS), dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool).reshape(1, N_STEPS)
    agents = Agents(
        ids=np.array([0]),
        types=np.array([int(agent_type)], dtype=np.int8),
        valid=valid,
        xy=xy_arr[None, :, :],
        heading=np.zeros((1, N_STEPS), dtype=np.float32),
        vel=np.zeros((1, N_STEPS, 2), dtype=np.float32),
        size=np.array([[4.5, 2.0]], dtype=np.float32),
    )
    scenario = Scenario(
        scenario_id="synthetic",
        split="training",
        shard=0,
        index=0,
        origin=np.zeros(3),
        current_time_index=0,
        sdc_index=0,
        ttp_indices=[0],
        objects_of_interest=[0],
        agents=agents,
        map=MapData({}, [], {}, {}, [], []),
        signals=Signals(
            np.zeros(0, dtype=np.int64),
            np.zeros((0, N_STEPS), dtype=np.int8),
            np.zeros((0, 2), dtype=np.float32),
        ),
    )
    return ScenarioContext(scenario)


def _kinds(phases) -> list[PhaseKind]:
    return [p.kind for p in phases]


def test_constant_speed_is_one_steady_phase() -> None:
    phases = speed_phases(_context(_profile([(0.0, 10.0, 0.0)])), 0)
    assert len(phases) == 1
    p = phases[0]
    assert p.kind == PhaseKind.STEADY
    assert (p.t_start, p.t_end) == (0, 90)
    assert p.v_start == pytest.approx(10.0, abs=1e-2)
    assert p.v_end == pytest.approx(10.0, abs=1e-2)
    assert p.accel == pytest.approx(0.0, abs=1e-2)
    assert p.ignored_samples == 0
    assert p.start_observed is False
    assert p.end_observed is False


def test_deceleration_then_constant() -> None:
    speed = _profile([(0.0, 12.0, 0.0), (2.0, 12.0, -3.0), (4.0, 6.0, 0.0)])
    phases = speed_phases(_context(speed), 0)
    assert _kinds(phases) == [PhaseKind.STEADY, PhaseKind.SLOWING, PhaseKind.STEADY]
    steady, slow, after = phases
    assert slow.t_start == pytest.approx(20, abs=1)
    assert slow.t_end == pytest.approx(40, abs=1)
    assert slow.v_start == pytest.approx(12.0, abs=0.2)
    assert slow.v_end == pytest.approx(6.0, abs=0.2)
    assert slow.accel == pytest.approx(-3.0, abs=0.2)
    assert slow.rms_error < 0.1
    assert slow.start_observed and slow.end_observed
    assert after.v_end == pytest.approx(6.0, abs=0.2)


def test_deceleration_stop_and_set_off() -> None:
    speed = _profile(
        [
            (0.0, 10.0, 0.0),
            (1.0, 10.0, -4.0),
            (3.5, 0.0, 0.0),
            (5.5, 0.0, 2.5),
            (8.5, 7.5, 0.0),
        ]
    )
    phases = speed_phases(_context(speed), 0)
    assert _kinds(phases) == [
        PhaseKind.STEADY,
        PhaseKind.SLOWING,
        PhaseKind.STOPPED,
        PhaseKind.SPEEDING_UP,
        PhaseKind.STEADY,
    ]
    slow = phases[1]
    stopped = phases[2]
    up = phases[3]
    assert slow.t_start == pytest.approx(10, abs=1)
    assert stopped.t_start == pytest.approx(35, abs=1)
    assert stopped.t_end == pytest.approx(55, abs=1)
    assert stopped.v_start == 0.0 and stopped.v_end == 0.0 and stopped.accel == 0.0
    assert up.t_start == pytest.approx(55, abs=1)
    assert up.v_start == 0.0
    assert up.accel == pytest.approx(2.5, abs=0.2)
    assert phases[-1].v_end == pytest.approx(7.5, abs=0.2)


def test_stopped_plateau_with_position_jitter_is_fitted_as_zero() -> None:
    rng = np.random.default_rng(7)
    speed = _profile(
        [
            (0.0, 8.0, 0.0),
            (1.0, 8.0, -4.0),
            (3.0, 0.0, 0.0),
            (6.0, 0.0, 3.0),
            (8.0, 6.0, 0.0),
        ]
    )
    xy = _positions(speed)
    stopped = (T >= 3.0) & (T < 6.0)
    jitter = rng.normal(0.0, 0.015, size=xy.shape)
    xy = np.where(stopped[:, None], xy + jitter, xy)
    phases = speed_phases(_context(speed, xy=xy), 0)
    stops = [p for p in phases if p.kind == PhaseKind.STOPPED]
    assert len(stops) == 1
    p = stops[0]
    assert p.v_start == 0.0 and p.v_end == 0.0 and p.accel == 0.0
    assert p.t_start == pytest.approx(30, abs=2)
    assert p.t_end == pytest.approx(60, abs=2)
    assert p.start_observed and p.end_observed


def test_two_consecutive_decelerations_stay_separate() -> None:
    speed = _profile(
        [(0.0, 12.0, 0.0), (1.0, 12.0, -2.0), (3.0, 8.0, -4.0), (4.0, 4.0, 0.0)]
    )
    phases = speed_phases(_context(speed), 0)
    slowing = [p for p in phases if p.kind == PhaseKind.SLOWING]
    assert len(slowing) == 2
    assert slowing[0].t_start == pytest.approx(10, abs=1)
    assert slowing[1].t_start == pytest.approx(30, abs=1)
    assert slowing[0].accel == pytest.approx(-2.0, abs=0.2)
    assert slowing[1].accel == pytest.approx(-4.0, abs=0.2)


def test_slow_long_deceleration_is_found() -> None:
    speed = _profile([(0.0, 12.0, 0.0), (1.5, 12.0, -0.75), (9.1, 6.3, 0.0)])
    phases = speed_phases(_context(speed), 0)
    slowing = [p for p in phases if p.kind == PhaseKind.SLOWING]
    assert len(slowing) == 1
    p = slowing[0]
    assert p.t_start == pytest.approx(15, abs=2)
    assert p.accel == pytest.approx(-0.75, abs=0.1)


def test_short_gap_interpolated_and_long_gap_splits() -> None:
    speed = _profile([(0.0, 10.0, 0.0), (2.0, 10.0, -2.0), (4.0, 6.0, 0.0)])
    short_valid = np.ones((1, N_STEPS), dtype=bool)
    short_valid[0, 25:28] = False
    phases = speed_phases(_context(speed, valid=short_valid), 0)
    slowing = [p for p in phases if p.kind == PhaseKind.SLOWING]
    assert len(slowing) == 1
    assert slowing[0].t_start == pytest.approx(20, abs=1)

    long_valid = np.ones((1, N_STEPS), dtype=bool)
    long_valid[0, 30:40] = False
    phases = speed_phases(_context(speed, valid=long_valid), 0)
    before = [p for p in phases if p.t_end < 30]
    after = [p for p in phases if p.t_start >= 40]
    assert before and before[-1].end_observed is False
    assert after and after[0].start_observed is False
    assert all(p.t_end < 30 or p.t_start >= 40 for p in phases)


def test_observation_starts_during_deceleration() -> None:
    speed = _profile([(0.0, 12.0, -2.0), (6.0, 0.0, 0.0)])
    phases = speed_phases(_context(speed), 0)
    assert phases[0].kind == PhaseKind.SLOWING
    assert phases[0].start_observed is False
    assert phases[0].t_start == 0
    assert phases[-1].end_observed is False


def test_no_observation_returns_empty() -> None:
    valid = np.zeros((1, N_STEPS), dtype=bool)
    phases = speed_phases(_context(np.zeros(N_STEPS), valid=valid), 0)
    assert phases == ()


def test_position_jump_is_ignored_and_does_not_create_phases() -> None:
    speed = _profile([(0.0, 10.0, 0.0)])
    xy = _positions(speed)
    xy[40, 0] += 2.5
    phases = speed_phases(_context(speed, xy=xy), 0)
    assert _kinds(phases) == [PhaseKind.STEADY]
    assert phases[0].ignored_samples > 0
    assert phases[0].v_start == pytest.approx(10.0, abs=0.1)
    assert phases[0].v_end == pytest.approx(10.0, abs=0.1)


def test_jump_inside_deceleration_does_not_break_the_segment() -> None:
    speed = _profile([(0.0, 12.0, 0.0), (1.0, 12.0, -2.0), (5.0, 4.0, 0.0)])
    xy = _positions(speed)
    xy[25, 0] -= 3.0
    xy[26, 0] -= 3.0
    phases = speed_phases(_context(speed, xy=xy), 0)
    slowing = [p for p in phases if p.kind == PhaseKind.SLOWING]
    assert len(slowing) == 1
    assert slowing[0].t_start == pytest.approx(10, abs=2)
    assert slowing[0].ignored_samples > 0
    assert sum(p.ignored_samples for p in phases) > 0
    assert sum(p.ignored_samples for p in phases) == phases[0].ignored_samples + sum(
        p.ignored_samples for p in phases[1:]
    )


def test_emergency_brake_8_mps2_for_half_second_is_kept() -> None:
    speed = _profile([(0.0, 12.0, 0.0), (4.0, 12.0, -8.0), (4.5, 8.0, 0.0)])
    phases = speed_phases(_context(speed), 0)
    slowing = [p for p in phases if p.kind == PhaseKind.SLOWING]
    assert len(slowing) == 1
    p = slowing[0]
    assert p.t_start == pytest.approx(40, abs=2)
    assert p.accel == pytest.approx(-8.0, abs=1.5)
    assert p.ignored_samples == 0
    assert p.v_end == pytest.approx(8.0, abs=0.5)


def test_per_track_noise_changes_sensitivity() -> None:
    speed = _profile([(0.0, 10.0, 0.0), (2.0, 10.0, -0.5), (4.0, 9.0, 0.0)])
    rng = np.random.default_rng(11)
    clean_xy = _positions(speed)
    clean = speed_phases(_context(speed, xy=clean_xy), 0)
    assert any(p.kind == PhaseKind.SLOWING for p in clean)
    noisy_xy = clean_xy.copy()
    noisy_xy += rng.normal(0.0, 0.03, size=noisy_xy.shape)
    noisy = speed_phases(_context(speed, xy=noisy_xy), 0)
    assert all(p.kind != PhaseKind.SPEEDING_UP for p in noisy)


def test_config_noise_bounds_are_ordered() -> None:
    cfg = SpeedPhaseConfig()
    assert 0 < cfg.noise_lower_vehicle_mps < cfg.noise_upper_vehicle_mps
    assert 0 < cfg.noise_lower_pedestrian_mps < cfg.noise_upper_pedestrian_mps
    assert 0 < cfg.noise_lower_cyclist_mps < cfg.noise_upper_cyclist_mps
    assert cfg.max_accel_vehicle_mps2 >= 8.0
