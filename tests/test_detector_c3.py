"""Synthetic scenes for the C3 road-access interaction detector."""

from __future__ import annotations

import numpy as np

from womomine import synth
from womomine.context import ScenarioContext
from womomine.detectors import available_detectors, c3, get_detector
from womomine.events import ConflictLocation, EventType, Evidence, Outcome
from womomine.maneuvers import road_access
from womomine.maneuvers.road_access import RoadAccessDirection, RoadAccessKind
from womomine.types import AgentType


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


def _run(scenario):
    ctx = _ctx(scenario)
    return c3.detect(ctx), c3.near_misses(ctx)


def _driveway_map():
    m = synth.build_two_lane_road_map()
    m.driveways[1] = np.array(
        [[5.0, -12.0], [18.0, -12.0], [18.0, -3.5], [5.0, -3.5]],
        dtype=np.float32,
    )
    return m


def test_c3_is_registered():
    assert "c3" in available_detectors()
    spec = get_detector("c3")
    assert spec.name == "c3"


def test_driveway_car_waits_for_road_car():
    m = synth.build_two_lane_road_map()
    m.driveways[1] = np.array(
        [[5.0, -12.0], [18.0, -12.0], [18.0, -3.5], [5.0, -3.5]],
        dtype=np.float32,
    )
    seg1 = np.array([[10.0, -9.5], [10.0, -4.7]])
    curve = _bezier([10.0, -4.7], [10.0, -2.0], [11.0, -1.75], [16.0, -1.75], 30)
    seg3 = np.array([[16.0, -1.75], [30.0, -1.75]])
    a_path = synth.Path(synth._dedupe_points(np.vstack([seg1, curve, seg3])))
    b_path = np.array([[-30.0, -1.75], [30.0, -1.75]])
    b = synth.SceneBuilder(m, scenario_id="c3_wait_road")
    b.add_agent(a_path, synth.stop_then_go(4.0, 2.0, 4.0, 2.0, 5.0), 0.0)
    b.add_agent(b_path, synth.constant_speed(8.0), 0.0)
    scn = b.build(sdc_index=0, ttp_indices=[0, 1])
    ctx = _ctx(scn)
    accesses = road_access.find_all_road_accesses(ctx)
    assert accesses[0][0].direction is RoadAccessDirection.ENTER
    assert accesses[0][0].kind is RoadAccessKind.DRIVEWAY
    events, _near = _run(scn)
    assert len(events) == 2
    by_subject = {e.subject_id: e for e in events}
    waiting = by_subject[100]
    assert waiting.type is EventType.C3
    assert waiting.outcome is Outcome.YIELDED
    assert waiting.signal_control.value == "uncontrolled"
    assert waiting.opponents[0].id == 101
    assert waiting.opponents[0].location is ConflictLocation.DRIVEWAY
    assert Evidence.SUBJECT_STOPPED in waiting.opponents[0].evidence
    assert by_subject[101].outcome is Outcome.WENT_FIRST


def test_road_car_brakes_for_driveway_entry():
    m = synth.build_two_lane_road_map()
    m.driveways[1] = np.array(
        [[-3.0, -12.0], [13.0, -12.0], [13.0, -3.5], [-3.0, -3.5]],
        dtype=np.float32,
    )
    curve = _bezier([0.0, -8.0], [0.0, -3.0], [1.0, -1.75], [6.0, -1.75], 30)
    straight = np.array([[6.0, -1.75], [30.0, -1.75]])
    entrance = synth.Path(synth._dedupe_points(np.vstack([curve, straight])))
    road_plan = synth.SpeedPlan(
        8.0,
        [synth.Phase(2.0, 0.0), synth.Phase(1.0, -3.0), synth.Phase(2.0, 1.0)],
    )
    b = synth.SceneBuilder(m, scenario_id="c3_brake_entry")
    b.add_agent(
        np.array([[-30.0, -1.75], [30.0, -1.75]]), road_plan, 0.0
    )
    b.add_agent(entrance, synth.accelerate_from_rest(2.0, 6.0), 0.0)
    scn = b.build(sdc_index=0, ttp_indices=[0, 1])
    ctx = _ctx(scn)
    accesses = road_access.find_all_road_accesses(ctx)
    assert accesses[1][0].direction is RoadAccessDirection.ENTER
    events, _near = _run(scn)
    assert len(events) == 2
    by_subject = {e.subject_id: e for e in events}
    road = by_subject[100]
    assert road.outcome is Outcome.YIELDED
    assert road.opponents[0].id == 101
    assert road.opponents[0].location is ConflictLocation.DRIVEWAY
    assert Evidence.SUBJECT_DECEL in road.opponents[0].evidence
    assert by_subject[101].outcome is Outcome.WENT_FIRST


def test_oncoming_car_waited_for_then_left_into_driveway():
    m = synth.build_two_way_road_map()
    m.driveways[1] = np.array(
        [[-2.0, 3.5], [10.0, 3.5], [10.0, 12.0], [-2.0, 12.0]], dtype=np.float32
    )
    seg1 = np.array([[-8.0, -1.75], [-2.0, -1.75]])
    curve = _bezier([-2.0, -1.75], [2.0, -1.75], [0.0, 3.0], [1.0, 8.0], 30)
    seg3 = np.array([[1.0, 8.0], [1.0, 12.0]])
    a_path = synth.Path(synth._dedupe_points(np.vstack([seg1, curve, seg3])))
    b_path = np.array([[18.0, 1.75], [-30.0, 1.75]])
    b = synth.SceneBuilder(m, scenario_id="c3_left_driveway")
    b.add_agent(a_path, synth.stop_then_go(4.0, 2.0, 2.5, 2.0, 5.0), 0.0)
    b.add_agent(b_path, synth.constant_speed(8.0), 0.0)
    scn = b.build(sdc_index=0, ttp_indices=[0, 1])
    ctx = _ctx(scn)
    accesses = road_access.find_all_road_accesses(ctx)
    assert accesses[0][0].direction is RoadAccessDirection.EXIT
    assert accesses[0][0].kind is RoadAccessKind.DRIVEWAY
    events, _near = _run(scn)
    by_subject = {e.subject_id: e for e in events}
    assert 100 in by_subject
    turn = by_subject[100]
    assert turn.outcome is Outcome.YIELDED
    assert turn.opponents[0].id == 101
    assert turn.opponents[0].location is ConflictLocation.DRIVEWAY
    assert Evidence.SUBJECT_STOPPED in turn.opponents[0].evidence
    if 101 in by_subject:
        assert by_subject[101].outcome is Outcome.WENT_FIRST


def test_curb_start_follower_decelerates():
    m = synth.build_shoulder_road_map()
    seg1 = np.array([[-8.0, -4.5], [0.0, -4.5]])
    curve = _bezier([0.0, -4.5], [2.0, -4.5], [3.0, -1.75], [6.0, -1.75], 20)
    seg3 = np.array([[6.0, -1.75], [30.0, -1.75]])
    a_path = synth.Path(synth._dedupe_points(np.vstack([seg1, curve, seg3])))
    b_path = np.array([[-30.0, -1.75], [30.0, -1.75]])
    b_plan = synth.SpeedPlan(
        8.0,
        [synth.Phase(2.0, 0.0), synth.Phase(2.0, -2.5), synth.Phase(2.0, 0.0)],
    )
    b = synth.SceneBuilder(m, scenario_id="c3_curb_start")
    b.add_agent(a_path, synth.accelerate_from_rest(2.0, 6.0, delay=0.5), 0.0)
    b.add_agent(b_path, b_plan, 0.0)
    scn = b.build(sdc_index=1, ttp_indices=[0, 1])
    ctx = _ctx(scn)
    accesses = road_access.find_all_road_accesses(ctx)
    assert accesses[0][0].direction is RoadAccessDirection.ENTER
    assert accesses[0][0].kind is RoadAccessKind.CURB
    events, _near = _run(scn)
    assert len(events) == 2
    by_subject = {e.subject_id: e for e in events}
    follower = by_subject[101]
    assert follower.outcome is Outcome.YIELDED
    assert follower.opponents[0].id == 100
    assert follower.opponents[0].location is ConflictLocation.CURB
    assert Evidence.SUBJECT_DECEL in follower.opponents[0].evidence


def test_curb_parking_is_an_exit_without_oncoming_event():
    m = synth.build_shoulder_road_map()
    seg1 = np.array([[-30.0, -1.75], [-2.0, -1.75]])
    curve = _bezier([-2.0, -1.75], [1.0, -1.75], [2.0, -3.0], [2.0, -4.5], 25)
    seg3 = np.array([[2.0, -4.5], [30.0, -4.5]])
    pts = synth._dedupe_points(np.vstack([seg1, curve, seg3]))
    plan = synth.SpeedPlan(
        6.0,
        [synth.Phase(4.2, 0.0), synth.Phase(3.0, -2.0), synth.Phase(100.0, 0.0)],
    )
    b = synth.SceneBuilder(m, scenario_id="c3_curb_park")
    b.add_agent(synth.Path(pts), plan, 0.0)
    scn = b.build(sdc_index=0, ttp_indices=[0])
    accesses = road_access.find_road_accesses(_ctx(scn), 0)
    assert len(accesses) == 1
    assert accesses[0].direction is RoadAccessDirection.EXIT
    assert accesses[0].kind is RoadAccessKind.CURB
    events, _near = _run(scn)
    assert events == []


def test_passing_beside_driveway_is_not_a_c3_event():
    m = _driveway_map()
    b = synth.SceneBuilder(m, scenario_id="c3_passing")
    b.add_agent(
        np.array([[-25.0, -1.75], [25.0, -1.75]]),
        synth.constant_speed(8.0),
        0.0,
    )
    b.add_agent(
        np.array([[-25.0, 1.75], [25.0, 1.75]]),
        synth.constant_speed(7.0),
        0.0,
    )
    scn = b.build(sdc_index=0, ttp_indices=[0, 1])
    assert road_access.find_all_road_accesses(_ctx(scn)) == {}
    events, _near = _run(scn)
    assert events == []


def test_lane_assignment_gap_is_not_a_c3_event():
    m = _driveway_map()
    b = synth.SceneBuilder(m, scenario_id="c3_lane_gap")
    b.add_agent(
        np.array([[-25.0, -1.75], [25.0, -1.75]]),
        synth.constant_speed(8.0),
        0.0,
    )
    scn = b.build(sdc_index=0, ttp_indices=[0])

    class _GapTrack:
        lane_id = np.full(91, -1, dtype=np.int64)
        s = np.full(91, np.nan, dtype=np.float32)
        d = np.full(91, np.nan, dtype=np.float32)
        heading_error = np.full(91, np.nan, dtype=np.float32)
        sequence = [(-1, 0, 90)]

    ctx = ScenarioContext(
        scn, load_signals=False, match_lanes_fn=lambda _s, _a: _GapTrack()
    )
    assert road_access.find_road_accesses(ctx, 0) == []
    assert c3.detect(ctx) == []


def test_waits_for_sidewalk_pedestrian_then_enters():
    m = _driveway_map()
    seg1 = np.array([[10.0, -8.75], [10.0, -6.5]])
    curve = _bezier([10.0, -6.5], [10.0, -2.0], [11.0, -1.75], [16.0, -1.75], 30)
    seg3 = np.array([[16.0, -1.75], [30.0, -1.75]])
    car_path = synth.Path(synth._dedupe_points(np.vstack([seg1, curve, seg3])))
    ped = np.array([[5.0, -3.9], [15.0, -3.9]])
    b = synth.SceneBuilder(m, scenario_id="c3_wait_ped")
    b.add_agent(car_path, synth.stop_then_go(3.0, 2.0, 4.0, 2.0, 5.0), 0.0)
    b.add_agent(
        ped,
        synth.constant_speed(1.0),
        0.0,
        agent_type=AgentType.PEDESTRIAN,
        length=0.6,
        width=0.6,
    )
    scn = b.build(sdc_index=0, ttp_indices=[0])
    events, _near = _run(scn)
    assert len(events) == 1
    event = events[0]
    assert event.subject_id == 100
    assert event.outcome is Outcome.YIELDED
    assert event.opponents[0].id == 101
    assert event.opponents[0].object_type is AgentType.PEDESTRIAN
    assert event.opponents[0].location is ConflictLocation.DRIVEWAY
    assert Evidence.SUBJECT_STOPPED in event.opponents[0].evidence


def test_waiting_until_end_is_unresolved_and_inferred():
    m = _driveway_map()
    b = synth.SceneBuilder(m, scenario_id="c3_wait_end")
    plan = synth.SpeedPlan(3.0, [synth.Phase(1.5, -2.0), synth.Phase(100.0, 0.0)])
    b.add_agent(synth.Path([[10.0, -7.75], [10.0, -5.5]]), plan, 0.0)
    b.add_agent(
        np.array([[-30.0, -1.75], [30.0, -1.75]]),
        synth.constant_speed(8.0),
        16.0,
    )
    scn = b.build(sdc_index=0, ttp_indices=[0, 1])
    ctx = _ctx(scn)
    accesses = road_access.find_all_road_accesses(ctx)
    assert accesses[0][0].direction is RoadAccessDirection.ENTER
    assert accesses[0][0].kind is RoadAccessKind.DRIVEWAY
    assert accesses[0][0].t_cross is None
    assert accesses[0][0].intent_source.value == "inferred"
    events, _near = _run(scn)
    assert len(events) == 1
    event = events[0]
    assert event.subject_id == 100
    assert event.outcome is Outcome.UNRESOLVED
    assert event.t_decision is None and event.t_conflict is None
    assert event.opponents[0].id == 101
    assert event.opponents[0].passed_before_subject is True
    assert event.opponents[0].location is ConflictLocation.DRIVEWAY
