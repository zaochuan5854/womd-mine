"""Synthetic checks for the road-access maneuver facts (C3 support)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from womdmine import geometry, synth
from womdmine.context import ScenarioContext
from womdmine.events import IntentSource
from womdmine.maneuvers import road_access
from womdmine.maneuvers.road_access import RoadAccessDirection, RoadAccessKind


def _bezier(p0, p1, p2, p3, n=25):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (
        (1.0 - t) ** 3 * np.asarray(p0, dtype=np.float64)
        + 3.0 * (1.0 - t) ** 2 * t * np.asarray(p1, dtype=np.float64)
        + 3.0 * (1.0 - t) * t**2 * np.asarray(p2, dtype=np.float64)
        + t**3 * np.asarray(p3, dtype=np.float64)
    )


def _ctx(scenario):
    return ScenarioContext(scenario, load_signals=False)


def _driveway_map():
    m = synth.build_two_lane_road_map()
    m.driveways[1] = np.array(
        [[-3.0, -12.0], [18.0, -12.0], [18.0, -3.5], [-3.0, -3.5]],
        dtype=np.float32,
    )
    return m


def test_driveway_exit_fact():
    m = _driveway_map()
    seg1 = np.column_stack([np.linspace(-25.0, -2.0, 20), np.full(20, -1.75)])
    curve = _bezier([-2.0, -1.75], [2.0, -1.75], [3.0, -3.0], [3.0, -10.0], 25)
    pts = synth._dedupe_points(np.vstack([seg1, curve[1:]]))
    path = synth.Path(pts)
    b = synth.SceneBuilder(m, scenario_id="ra_exit")
    b.add_agent(path, synth.stop_and_wait(6.0, 2.0, wait_s=1000.0), 24.0)
    scn = b.build()
    accesses = road_access.find_road_accesses(_ctx(scn), 0)
    assert len(accesses) == 1
    r = accesses[0]
    assert r.direction is RoadAccessDirection.EXIT
    assert r.kind is RoadAccessKind.DRIVEWAY
    assert r.lane_id == 2
    assert r.t_start <= r.t_cross <= r.t_end
    assert r.intent_source is IntentSource.OBSERVED
    assert r.route.shape[0] >= 2


def test_driveway_entry_fact():
    m = _driveway_map()
    seg1 = np.array([[10.0, -9.0], [10.0, -4.7]])
    curve = _bezier([10.0, -4.7], [10.0, -2.0], [11.0, -1.75], [16.0, -1.75], 25)
    seg3 = np.array([[16.0, -1.75], [30.0, -1.75]])
    pts = synth._dedupe_points(np.vstack([seg1, curve, seg3]))
    b = synth.SceneBuilder(m, scenario_id="ra_enter")
    b.add_agent(synth.Path(pts), synth.constant_speed(4.0), 0.0)
    scn = b.build()
    accesses = road_access.find_road_accesses(_ctx(scn), 0)
    assert len(accesses) == 1
    r = accesses[0]
    assert r.direction is RoadAccessDirection.ENTER
    assert r.kind is RoadAccessKind.DRIVEWAY
    assert r.lane_id == 2
    assert r.t_cross is not None
    assert r.intent_source is IntentSource.OBSERVED


def test_curb_entry_and_parking_facts():
    m = synth.build_shoulder_road_map()
    # Start from rest on the shoulder, merge into the right lane.
    pts1 = np.array([[-15.0, -4.5], [-5.0, -4.5]])
    curve = _bezier([-5.0, -4.5], [-1.0, -4.5], [0.0, -1.75], [5.0, -1.75], 25)
    pts3 = np.array([[5.0, -1.75], [30.0, -1.75]])
    enter_pts = synth._dedupe_points(np.vstack([pts1, curve, pts3]))
    b = synth.SceneBuilder(m, scenario_id="ra_curb_enter")
    b.add_agent(synth.Path(enter_pts), synth.accelerate_from_rest(2.0, 6.0, delay=1.0), 0.0)
    accesses = road_access.find_road_accesses(_ctx(b.build()), 0)
    assert len(accesses) == 1
    assert accesses[0].direction is RoadAccessDirection.ENTER
    assert accesses[0].kind is RoadAccessKind.CURB
    assert accesses[0].lane_id == 2

    # Leave the lane and park on the shoulder.
    seg1 = np.array([[-30.0, -1.75], [-2.0, -1.75]])
    curve2 = _bezier([-2.0, -1.75], [1.0, -1.75], [2.0, -3.0], [2.0, -4.5], 25)
    seg3 = np.array([[2.0, -4.5], [30.0, -4.5]])
    park_pts = synth._dedupe_points(np.vstack([seg1, curve2, seg3]))
    plan = synth.SpeedPlan(
        6.0,
        [synth.Phase(4.2, 0.0), synth.Phase(3.0, -2.0), synth.Phase(100.0, 0.0)],
    )
    b = synth.SceneBuilder(m, scenario_id="ra_curb_park")
    b.add_agent(synth.Path(park_pts), plan, 0.0)
    accesses = road_access.find_road_accesses(_ctx(b.build()), 0)
    assert len(accesses) == 1
    assert accesses[0].direction is RoadAccessDirection.EXIT
    assert accesses[0].kind is RoadAccessKind.CURB
    assert accesses[0].lane_id == 2
    assert accesses[0].t_cross is not None


def test_waiting_to_enter_until_end_is_inferred():
    m = _driveway_map()
    b = synth.SceneBuilder(m, scenario_id="ra_wait_enter")
    # Drive toward the road from inside the driveway, then stop short of it.
    b.add_agent(
        synth.Path([[2.0, -10.5], [2.0, 2.0]]),
        synth.SpeedPlan(
            2.0,
            [synth.Phase(1.6, 0.0), synth.Phase(2.0, -1.0), synth.Phase(100.0, 0.0)],
        ),
        0.0,
    )
    accesses = road_access.find_road_accesses(_ctx(b.build()), 0)
    assert len(accesses) == 1
    r = accesses[0]
    assert r.direction is RoadAccessDirection.ENTER
    assert r.kind is RoadAccessKind.DRIVEWAY
    assert r.t_cross is None
    assert r.intent_source is IntentSource.INFERRED
    assert "waiting_at_end" in r.doubts
    # The assumed continuation goes out onto the road, not back into the lot.
    assert r.route[-1, 1] > 0.0


def test_waiting_to_turn_left_into_driveway_is_inferred():
    m = synth.build_two_way_road_map()
    m.driveways[1] = np.array(
        [[-3.0, 3.5], [13.0, 3.5], [13.0, 12.0], [-3.0, 12.0]], dtype=np.float32
    )
    seg1 = np.array([[-25.0, -1.75], [-8.0, -1.75]])
    curve = _bezier([-8.0, -1.75], [-4.0, -1.75], [-2.0, -0.8], [-1.0, 0.3], 20)
    pts = synth._dedupe_points(np.vstack([seg1, curve]))
    path = synth.Path(pts)
    length = geometry.polyline_length(path.points)
    b = synth.SceneBuilder(m, scenario_id="ra_wait_exit")
    b.add_agent(path, synth.stop_and_wait(6.0, 2.0, wait_s=1000.0), length - 9.0)
    accesses = road_access.find_road_accesses(_ctx(b.build()), 0)
    assert len(accesses) == 1
    r = accesses[0]
    assert r.direction is RoadAccessDirection.EXIT
    assert r.kind is RoadAccessKind.DRIVEWAY
    assert r.t_cross is None
    assert r.intent_source is IntentSource.INFERRED
    assert "waiting_at_end" in r.doubts


def test_passing_beside_driveway_is_not_access():
    m = _driveway_map()
    b = synth.SceneBuilder(m, scenario_id="ra_passing")
    b.add_agent(
        np.array([[-25.0, -1.75], [25.0, -1.75]]),
        synth.constant_speed(8.0),
        0.0,
    )
    assert road_access.find_road_accesses(_ctx(b.build()), 0) == []


def test_lane_assignment_gap_is_not_access():
    m = _driveway_map()
    b = synth.SceneBuilder(m, scenario_id="ra_lane_gap")
    b.add_agent(
        np.array([[-25.0, -1.75], [25.0, -1.75]]),
        synth.constant_speed(8.0),
        0.0,
    )
    scn = b.build()

    class _GapTrack:
        lane_id = np.full(91, -1, dtype=np.int64)
        s = np.full(91, np.nan, dtype=np.float32)
        d = np.full(91, np.nan, dtype=np.float32)
        heading_error = np.full(91, np.nan, dtype=np.float32)
        sequence = [(-1, 0, 90)]

    def match(_scenario, _agent):
        return _GapTrack()

    ctx = ScenarioContext(scn, load_signals=False, match_lanes_fn=match)
    assert road_access.find_road_accesses(ctx, 0) == []


def test_missing_connector_pass_is_not_access():
    # Two collinear lane pieces separated by an unmapped intersection gap.
    from womdmine.types import Lane, LaneType, MapData

    def lane(lid, x0, x1):
        return Lane(
            id=lid,
            type=LaneType.SURFACE_STREET,
            speed_limit_mps=11.0,
            interpolating=False,
            centerline=np.array([[x0, 0.0], [x1, 0.0]], dtype=np.float32),
            entry_lanes=[],
            exit_lanes=[],
            left_neighbors=[],
            right_neighbors=[],
        )

    m = MapData(
        lanes={1: lane(1, -30.0, -4.0), 2: lane(2, 4.0, 30.0)},
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[
            np.array([[-30.0, 3.5], [30.0, 3.5]], dtype=np.float32),
            np.array([[-30.0, -3.5], [30.0, -3.5]], dtype=np.float32),
        ],
        road_lines=[],
    )
    b = synth.SceneBuilder(m, scenario_id="ra_missing_connector")
    b.add_agent(
        np.array([[-30.0, 0.0], [30.0, 0.0]]),
        synth.constant_speed(7.0),
        0.0,
    )
    assert road_access.find_road_accesses(_ctx(b.build()), 0) == []


def test_right_turn_beside_the_mapped_connector_is_not_access(monkeypatch):
    # First seen in an unmapped right-turn lane that cuts the corner.  The
    # synthetic junction is too small for ``find_turns`` to name both lanes at
    # this distance, so its answer is given here.
    path = np.vstack(
        [
            _bezier([-12.0, -7.0], [-9.0, -7.0], [-1.75, -8.5], [-1.75, -15.0]),
            [[-1.75, -30.0]],
        ]
    )
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="ra_wide_right")
    b.add_agent(path, synth.constant_speed(3.0), 0.0)
    scenario = b.build()

    def accesses_with(exit_lane, t_turn_start=5):
        turn = SimpleNamespace(
            approach_lane=1, exit_lane=exit_lane, doubts=(), t_turn_start=t_turn_start
        )
        monkeypatch.setattr(road_access, "find_turns", lambda ctx, agent: [turn])
        return road_access.find_road_accesses(_ctx(scenario), 0)

    assert accesses_with(exit_lane=20) == []
    assert len(accesses_with(exit_lane=None)) == 1
    # A turn made after reaching the road says nothing about where it came from.
    assert len(accesses_with(exit_lane=20, t_turn_start=80)) == 1
