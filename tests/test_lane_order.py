import numpy as np
import pytest

from womomine import synth
from womomine.context import ScenarioContext
from womomine.lane_order import neighbours_in_lane
from womomine.lanes import LaneTrack
from womomine.types import Lane, LaneNeighbor, LaneType, MapData


def _ctx(scn, **kwargs) -> ScenarioContext:
    return ScenarioContext(scn, load_signals=False, **kwargs)


def test_neighbours_measure_bumper_to_bumper_and_ignore_other_lanes():
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="order")
    # Subject in left lane 1 at raw x=0 (origin), length 4.5, speed 10.
    b.add_agent(
        np.array([[-30.0, synth.OFFSET], [30.0, synth.OFFSET]]),
        10.0,
        30.0,
        length=4.5,
    )
    # Ahead: center raw x=15, length 6, speed 10 -> gap = 15 - 3 - 2.25 = 9.75.
    b.add_agent(
        np.array([[-15.0, synth.OFFSET], [45.0, synth.OFFSET]]),
        10.0,
        30.0,
        length=6.0,
    )
    # Another vehicle farther ahead, blocked by the first one.
    b.add_agent(
        np.array([[-5.0, synth.OFFSET], [55.0, synth.OFFSET]]),
        10.0,
        30.0,
        length=4.5,
    )
    # Behind: center raw x=-12, length 4, speed 8 -> gap = -3 - (-10) = 7.75.
    b.add_agent(
        np.array([[-12.0, synth.OFFSET], [48.0, synth.OFFSET]]),
        8.0,
        0.0,
        length=4.0,
    )
    # Very close vehicle in the adjacent right lane 2; must never be returned.
    b.add_agent(
        np.array([[-30.0, -synth.OFFSET], [30.0, -synth.OFFSET]]),
        10.0,
        30.5,
        length=4.5,
    )
    scn = b.build()
    ctx = _ctx(scn)
    res = neighbours_in_lane(ctx, 0, 1, 0)
    assert res.ahead is not None and res.behind is not None
    assert res.ahead.agent == 1
    assert res.ahead.gap_m == pytest.approx(9.75, abs=0.05)
    assert res.ahead.headway_s == pytest.approx(0.975, abs=0.01)
    assert res.behind.agent == 3
    assert res.behind.gap_m == pytest.approx(7.75, abs=0.05)
    assert res.behind.headway_s == pytest.approx(7.75 / 8.0, abs=0.01)
    # Querying the right lane sees only the vehicle actually in that lane
    # (agent 4), never the lane-1 vehicles.
    other = neighbours_in_lane(ctx, 0, 2, 0)
    assert other.ahead is not None and other.ahead.agent == 4
    assert other.behind is None


def test_agent_not_in_lane_sees_who_would_be_ahead_and_behind():
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="not_in_lane")
    # Subject drives in right lane 2 at raw x=0.
    b.add_agent(np.array([[-30.0, -synth.OFFSET], [30.0, -synth.OFFSET]]), 10.0, 30.0)
    # Target lane 1: ahead at x=12, behind at x=-14.
    b.add_agent(np.array([[-18.0, synth.OFFSET], [42.0, synth.OFFSET]]), 9.0, 30.0)
    b.add_agent(np.array([[-44.0, synth.OFFSET], [16.0, synth.OFFSET]]), 7.0, 30.0)
    # Same lane as subject (original lane): must be ignored when querying lane 1.
    b.add_agent(np.array([[-22.0, -synth.OFFSET], [38.0, -synth.OFFSET]]), 9.0, 30.0)
    scn = b.build()
    ctx = _ctx(scn)
    res = neighbours_in_lane(ctx, 0, 1, 0)
    assert res.ahead is not None and res.ahead.agent == 1
    assert res.behind is not None and res.behind.agent == 2
    assert res.ahead.gap_m == pytest.approx(12.0 - 4.5, abs=0.05)
    assert res.behind.gap_m == pytest.approx(14.0 - 4.5, abs=0.05)
    # Original lane has only the same-lane vehicle ahead.
    own = neighbours_in_lane(ctx, 0, 2, 0)
    assert own.ahead is not None and own.ahead.agent == 3
    assert own.behind is None


def _segmented_map() -> MapData:
    def lane(lid, x0, x1, entry, exit_, y=synth.OFFSET, side="left"):
        pts = np.array([[x0, y], [x1, y]], dtype=np.float32)
        if side == "left":
            left = [LaneNeighbor(2, 0, 1, 0, 1)]
            right = []
        else:
            left = []
            right = [LaneNeighbor(1, 0, 1, 0, 1)]
        return Lane(lid, LaneType.SURFACE_STREET, 11.0, False, pts, entry, exit_, left, right)

    return MapData(
        lanes={
            10: lane(10, -30.0, -10.0, [], [20]),
            20: lane(20, -10.0, 10.0, [10], [30]),
            30: lane(30, 10.0, 30.0, [20], []),
            11: lane(11, -30.0, -10.0, [], [21], y=-synth.OFFSET, side="right"),
            21: lane(21, -10.0, 10.0, [11], [31], y=-synth.OFFSET, side="right"),
            31: lane(31, 10.0, 30.0, [21], [], y=-synth.OFFSET, side="right"),
        },
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )


def test_lane_is_continued_through_predecessor_and_successor():
    m = _segmented_map()
    b = synth.SceneBuilder(m, scenario_id="chain")
    # Subject on middle lane 20 at raw x=0 (center of lane), length 4.5.
    b.add_agent(np.array([[-10.0, synth.OFFSET], [10.0, synth.OFFSET]]), 8.0, 10.0)
    # Ahead on successor lane 30 at raw x=15, length 4.5.
    b.add_agent(np.array([[10.0, synth.OFFSET], [30.0, synth.OFFSET]]), 8.0, 5.0)
    # Behind on predecessor lane 10 at raw x=-15, length 4.5.
    b.add_agent(np.array([[-30.0, synth.OFFSET], [-10.0, synth.OFFSET]]), 8.0, 15.0)
    # Vehicle in adjacent lane chain; must not appear.
    b.add_agent(np.array([[-10.0, -synth.OFFSET], [10.0, -synth.OFFSET]]), 8.0, 10.0)
    scn = b.build()
    ctx = _ctx(scn)
    res = neighbours_in_lane(ctx, 0, 20, 0)
    assert res.ahead is not None and res.ahead.agent == 1
    assert res.ahead.gap_m == pytest.approx(15.0 - 4.5, abs=0.05)
    assert res.behind is not None and res.behind.agent == 2
    assert res.behind.gap_m == pytest.approx(15.0 - 4.5, abs=0.05)


def test_overlapping_gap_is_negative_and_standing_rear_has_no_headway():
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="overlap")
    b.add_agent(
        np.array([[-30.0, synth.OFFSET], [30.0, synth.OFFSET]]),
        10.0,
        30.0,
        length=4.0,
    )
    # Ahead vehicle overlaps the subject: center x=2, length 4 -> rear=0,
    # subject front=2 -> gap = -2.
    b.add_agent(
        np.array([[-28.0, synth.OFFSET], [32.0, synth.OFFSET]]),
        10.0,
        30.0,
        length=4.0,
    )
    # Behind standing vehicle (speed 0) -> headway None even if gap positive.
    b.add_agent(
        np.array([[-40.0, synth.OFFSET], [20.0, synth.OFFSET]]),
        0.0,
        30.0,
        length=4.0,
    )
    scn = b.build()
    ctx = _ctx(scn)
    res = neighbours_in_lane(ctx, 0, 1, 0)
    assert res.ahead is not None
    assert res.ahead.agent == 1
    assert res.ahead.gap_m == pytest.approx(-2.0, abs=0.05)
    assert res.ahead.headway_s == pytest.approx(-0.2, abs=0.01)
    assert res.behind is not None
    assert res.behind.agent == 2
    assert res.behind.gap_m == pytest.approx(10.0 - 4.0, abs=0.05)
    assert res.behind.headway_s is None

    # Standing subject also makes the ahead headway None.
    b2 = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="standing")
    b2.add_agent(np.array([[-30.0, synth.OFFSET], [30.0, synth.OFFSET]]), 0.0, 30.0)
    b2.add_agent(np.array([[-15.0, synth.OFFSET], [15.0, synth.OFFSET]]), 0.0, 30.0)
    scn2 = b2.build()
    ctx2 = _ctx(scn2)
    res2 = neighbours_in_lane(ctx2, 0, 1, 0)
    assert res2.ahead is not None and res2.ahead.headway_s is None


def test_straddling_vehicle_is_counted_only_in_its_assigned_lane():
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="straddle")
    # Subject in left lane 1, another vehicle in right lane 2 physically near
    # the boundary (its body edge overlaps lane 1's edge).
    b.add_agent(np.array([[-30.0, synth.OFFSET], [30.0, synth.OFFSET]]), 8.0, 30.0)
    b.add_agent(np.array([[-30.0, -synth.OFFSET], [30.0, -synth.OFFSET]]), 8.0, 35.0)
    scn = b.build()

    def make_track(assigned: int) -> LaneTrack:
        arr = np.full(91, assigned, dtype=np.int64)
        return LaneTrack(
            lane_id=arr,
            s=np.full(91, 30.0, dtype=np.float32),
            d=np.zeros(91, dtype=np.float32),
            heading_error=np.zeros(91, dtype=np.float32),
            sequence=[(assigned, 0, 90)],
        )

    # Vehicle 1 assigned to lane 2 -> excluded from lane 1 even though close.
    ctx = _ctx(
        scn,
        match_lanes_fn=lambda _s, idx: make_track(1 if idx == 0 else 2),
    )
    assert neighbours_in_lane(ctx, 0, 1, 0).ahead is None
    # Vehicle 1 assigned to lane 1 -> counted there, not in lane 2.
    ctx2 = _ctx(
        scn,
        match_lanes_fn=lambda _s, idx: make_track(1),
    )
    res = neighbours_in_lane(ctx2, 0, 1, 0)
    assert res.ahead is not None and res.ahead.agent == 1
    assert neighbours_in_lane(ctx2, 0, 2, 0).ahead is None


def test_non_vehicle_invalid_step_and_empty_lane():
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="types")
    b.add_agent(np.array([[-30.0, synth.OFFSET], [30.0, synth.OFFSET]]), 8.0, 30.0)
    b.add_agent(
        np.array([[-10.0, synth.OFFSET], [20.0, synth.OFFSET]]),
        8.0,
        30.0,
        agent_type=synth.AgentType.PEDESTRIAN,
        length=0.6,
        width=0.6,
    )
    scn = b.build()
    ctx = _ctx(scn)
    res = neighbours_in_lane(ctx, 0, 1, 0)
    assert res.ahead is None and res.behind is None
    assert neighbours_in_lane(ctx, 0, 999, 0).ahead is None
    assert neighbours_in_lane(ctx, 0, 1, 5).ahead is None  # agent 1 not yet valid at 5
    assert neighbours_in_lane(ctx, 5, 1, 0).ahead is None
    assert neighbours_in_lane(ctx, 0, 1, 100).ahead is None


def test_vehicle_on_other_fork_branch_does_not_hide_real_leader():
    # Parent lane 1 forks into curving lane 2 (route) and straight lane 3.
    def lane(lid, pts, entry=(), exit_=()):
        return Lane(
            lid,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            np.asarray(pts, dtype=np.float32),
            list(entry),
            list(exit_),
            [],
            [],
        )

    t = np.linspace(0.0, 1.0, 41)
    branch_route = np.stack([20.0 * t, 3.5 * synth._smoothstep(t)], axis=1)
    parent = np.array([[-20.0, 0.0], [0.0, 0.0]])
    branch_straight = np.array([[0.0, 0.0], [45.0, 0.0]])
    m = MapData(
        lanes={
            1: lane(1, parent, exit_=(2, 3)),
            2: lane(2, branch_route, entry=(1,)),
            3: lane(3, branch_straight, entry=(1,)),
        },
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )
    b = synth.SceneBuilder(m, scenario_id="fork_order")
    # Subject follows the curving branch 2; at t=10 (1 s) it is just past fork.
    b.add_agent(branch_route, 2.0, 0.0)
    # Real leader on branch 2, about 14 m along it.
    leader_xy = synth.Path(branch_route).sample(14.0)[0]
    b.add_agent(np.array([leader_xy, [40.0, 10.0]]), 2.0, 0.0)
    # Closer vehicle on the other branch 3; must not hide the branch-2 leader.
    b.add_agent(np.array([[6.0, 0.0], [50.0, 0.0]]), 2.0, 0.0)
    scn = b.build()
    ctx = _ctx(scn)
    res = neighbours_in_lane(ctx, 0, 1, 10, route=branch_route)
    assert res.ahead is not None
    assert res.ahead.agent == 1
    assert res.ahead.gap_m > 0.0
