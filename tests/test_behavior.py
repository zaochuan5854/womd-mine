from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from womdmine import behavior, conflict, synth


@dataclass
class CandidatePathLite:
    points: np.ndarray
    lane_ids: list[int]
    source: str = "lane"


def _left_route_local(scn, s_from: float) -> np.ndarray:
    route = synth.Path(synth.route(0, "left"))
    ss = np.linspace(s_from, route.length, 40)
    xy, _ = route.sample(ss)
    return xy - np.asarray(scn.origin[:2], dtype=np.float64)


def test_slow_and_decel_intervals_hand_calculation():
    scn = synth.left_turn_waits_for_oncoming()
    slow = behavior.slow_intervals(scn, 0)
    assert len(slow) == 1
    start, end, min_speed = slow[0]
    assert start == pytest.approx(21, abs=2)
    assert end == pytest.approx(51, abs=2)
    assert min_speed == pytest.approx(0.0, abs=1e-3)
    # Duration is at least 1 s.
    assert (end - start) * 0.1 >= 1.0

    decel = behavior.decel_intervals(scn, 0)
    assert len(decel) == 1
    d_start, d_end, min_accel = decel[0]
    assert d_start <= 4 and d_end >= 26
    assert min_accel == pytest.approx(-2.0, abs=0.05)
    # No decel or slow interval for the constant-speed opponent.
    assert behavior.slow_intervals(scn, 1) == []
    assert behavior.decel_intervals(scn, 1) == []


def test_slow_interval_shorter_than_one_second_excluded():
    b = synth.SceneBuilder(synth.build_cross_intersection_map())
    # Slow (<2 m/s) only from ~0.17 s to ~0.8 s, less than 1 s.
    b.add_agent(
        synth.route(0, "straight"),
        synth.stop_then_go(3.0, 6.0, 0.1, 10.0, 6.0),
        0.0,
    )
    scn = b.build()
    assert behavior.slow_intervals(scn, 0) == []
    assert behavior.decel_intervals(scn, 0)  # braking 6 m/s^2 is still reported


def test_free_flow_arrival_moving_constant_and_accelerating():
    scn = synth.left_turn_waits_for_oncoming()
    path = synth.route(0, "left")
    # Moving at 6 m/s: 16 m takes 2.667 s = 26.67 steps.
    arrival = behavior.free_flow_arrival(scn, 0, 0.0, path, 16.0, None)
    assert arrival == pytest.approx(16.0 / 6.0 * 10.0, abs=1e-6)

    # Already-braking conflict time: baseline moves to just before braking at
    # t=0 (6 m/s); distance is 9 m already observed + 7.2 m remaining = 16.2 m.
    arrival_braking = behavior.free_flow_arrival(scn, 0, 30.0, path, 7.2, None)
    assert arrival_braking == pytest.approx(16.2 / 6.0 * 10.0, abs=1.0)

    # Stopped throughout: accelerate at 1.5 m/s^2 to 8 m/s.
    b = synth.SceneBuilder(synth.build_cross_intersection_map())
    b.add_agent(np.array([[-30.0, 0.0], [30.0, 0.0]]), synth.constant_speed(0.0), 0.0)
    stopped = b.build()
    straight = np.array([[-30.0, 0.0], [0.0, 0.0], [30.0, 0.0]])
    # 20 m < v^2/(2a) = 21.33 m: pure acceleration, t = sqrt(2*20/1.5).
    t1 = behavior.free_flow_arrival(stopped, 0, 0.0, straight, 20.0, 8.0)
    assert t1 == pytest.approx(np.sqrt(2.0 * 20.0 / 1.5) * 10.0, abs=1e-6)
    # 30 m: accelerate 8/1.5 s over 21.33 m then cruise at 8 m/s.
    expected_t = 8.0 / 1.5 + (30.0 - 8.0 * 8.0 / (2.0 * 1.5)) / 8.0
    t2 = behavior.free_flow_arrival(stopped, 0, 0.0, straight, 30.0, 8.0)
    assert t2 == pytest.approx(expected_t * 10.0, abs=1e-6)
    # Default speed limit is 13.4 m/s when None.
    expected_default = 13.4 / 1.5 + (100.0 - 13.4**2 / (2.0 * 1.5)) / 13.4
    t3 = behavior.free_flow_arrival(stopped, 0, 0.0, straight, 100.0, None)
    assert t3 == pytest.approx(expected_default * 10.0, abs=1e-5)


def test_free_flow_curvature_cap_on_turn():
    b = synth.SceneBuilder(synth.build_cross_intersection_map())
    b.add_agent(synth.route(0, "left"), synth.constant_speed(0.0), 0.0)
    scn = b.build()
    path = synth.route(0, "left")
    distance = 30.0
    cap = np.sqrt(2.5 * synth.LEFT_RADIUS)  # sqrt(a_lat * R), R=6.75 m
    d_acc = cap * cap / (2.0 * 1.5)
    expected_t = cap / 1.5 + (distance - d_acc) / cap
    arrival = behavior.free_flow_arrival(scn, 0, 0.0, path, distance, 13.4)
    assert arrival == pytest.approx(expected_t * 10.0, abs=0.3)
    # Curvature cap makes it slower than the same distance on a straight path.
    straight = np.array([[-30.0, 0.0], [30.0, 0.0]])
    straight_arrival = behavior.free_flow_arrival(scn, 0, 0.0, straight, distance, 13.4)
    assert arrival > straight_arrival


def test_yield_evidence_strong_weak_none():
    scn = synth.left_turn_waits_for_oncoming()
    c = conflict.find_conflicts(scn, 0)[0]
    assert behavior.yield_evidence(scn, c) == "strong"

    wait_scn = synth.waits_until_end()

    def provider(agent: int, t: int):
        if agent == 0:
            return [CandidatePathLite(_left_route_local(wait_scn, 25.0), [], "lane")]
        return []

    c_wait = conflict.find_conflicts(wait_scn, 0, paths=provider)[0]
    assert behavior.yield_evidence(wait_scn, c_wait, paths=provider) == "strong"

    # Vehicles that never slow down: no yielding evidence.
    for name in ("crossing_two_vehicles", "following_same_lane", "turn_with_crosswalk_pedestrian"):
        s = synth.PREBUILT[name]()
        for cc in conflict.find_conflicts(s, 0):
            assert behavior.yield_evidence(s, cc) == "none"

    # A subject that slows for a long time but would still arrive much more
    # than 3 s after the opponent even without yielding -> weak.
    b = synth.SceneBuilder(synth.build_cross_intersection_map())
    route = synth.route(0, "left")
    b.add_agent(route, synth.stop_and_wait(2.05, 2.0), 16.0)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0)
    weak_scn = b.build()
    stop_s = 16.0 + 2.05 * 2.05 / (2.0 * 2.0)

    def weak_provider(agent: int, t: int):
        if agent == 0:
            return [CandidatePathLite(_left_route_local(weak_scn, stop_s), [], "lane")]
        return []

    weak_conflicts = conflict.find_conflicts(weak_scn, 0, paths=weak_provider)
    assert len(weak_conflicts) == 1
    c_weak = weak_conflicts[0]
    assert c_weak.first == "opponent"
    assert behavior.slow_intervals(weak_scn, 0)
    assert behavior.yield_evidence(weak_scn, c_weak, paths=weak_provider) == "weak"


def test_required_decel_hand_examples_both_cases():
    # Case 1: still moving at the arrival time. a = 2*(v*t - d)/t^2 = 2.5,
    # final speed 10 - 2.5*2 = 5 m/s > 0.
    assert behavior.required_decel(10.0, 15.0, 2.0) == pytest.approx(2.5)
    # Case 2: must stop before the horizon (d < v*t/2 = 10 m).
    # a = v^2/(2d) = 6.25; stop time v/a = 1.6 s < 2 s, stop distance 8 m.
    assert behavior.required_decel(10.0, 8.0, 2.0) == pytest.approx(6.25)
    assert 10.0 / 6.25 < 2.0
    # Boundary d = v*t/2: both formulas agree (a = v/t = 5).
    assert behavior.required_decel(10.0, 10.0, 2.0) == pytest.approx(5.0)
    # No deceleration needed or already stopped.
    assert behavior.required_decel(5.0, 10.0, 2.0) == 0.0
    assert behavior.required_decel(0.0, 5.0, 2.0) == 0.0
    assert behavior.required_decel(5.0, 5.0, 0.0) == 0.0
    assert behavior.required_decel(5.0, 0.0, 2.0) == float("inf")


def test_explained_by_leader_handles_stopping_leader_only():
    r = synth.route(0, "straight")
    b = synth.SceneBuilder(synth.build_cross_intersection_map())
    b.add_agent(r, synth.stop_and_wait(8.0, 2.0), 0.0)
    b.add_agent(r, synth.stop_and_wait(8.0, 2.0), 12.0)
    scn = b.build()
    slow_subject = behavior.slow_intervals(scn, 0)
    assert slow_subject
    assert behavior.explained_by_leader(scn, 0, slow_subject[0]) is True
    assert behavior.explained_by_leader(scn, 1, slow_subject[0]) is False

    # A leader moving at constant speed does not explain the subject's braking.
    b2 = synth.SceneBuilder(synth.build_cross_intersection_map())
    b2.add_agent(r, synth.stop_and_wait(8.0, 2.0), 0.0)
    b2.add_agent(r, synth.constant_speed(8.0), 12.0)
    scn2 = b2.build()
    assert behavior.explained_by_leader(scn2, 0, slow_subject[0]) is False

    # No vehicle in the same lane/direction.
    b3 = synth.SceneBuilder(synth.build_cross_intersection_map())
    b3.add_agent(r, synth.stop_and_wait(8.0, 2.0), 0.0)
    b3.add_agent(synth.route(2, "straight"), synth.stop_and_wait(8.0, 2.0), 0.0)
    scn3 = b3.build()
    assert behavior.explained_by_leader(scn3, 0, slow_subject[0]) is False
