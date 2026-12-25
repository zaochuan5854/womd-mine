import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from womdmine import kinematics, synth
from womdmine.types import AgentType, LaneType


def test_cross_map_right_hand_geometry_and_lane_graph():
    m = synth.build_cross_intersection_map()
    # 4 incoming, 4 straight, 4 left, 4 right, 4 outgoing = 20 lanes.
    assert len(m.lanes) == 20
    assert all(isinstance(lane.type, LaneType) for lane in m.lanes.values())
    assert all(lane.type == LaneType.SURFACE_STREET for lane in m.lanes.values())

    # Right-hand traffic: East-bound uses y<0, West-bound y>0, North x>0, South x<0.
    for d, expected_offset in [(0, -synth.OFFSET), (1, +synth.OFFSET), (2, +synth.OFFSET), (3, -synth.OFFSET)]:
        ids = synth.cross_lane_ids(d)
        for kind in ("incoming", "outgoing"):
            lane = m.lanes[ids[kind]]
            if d in (0, 2):
                assert np.allclose(lane.centerline[:, 1], expected_offset, atol=1e-5)
            else:
                assert np.allclose(lane.centerline[:, 0], expected_offset, atol=1e-5)
    # East-west and north-south separations are 2*OFFSET.
    assert np.allclose(
        m.lanes[synth.cross_lane_ids(0)["incoming"]].centerline[:, 1], -synth.OFFSET
    )
    assert np.allclose(
        m.lanes[synth.cross_lane_ids(2)["incoming"]].centerline[:, 1], +synth.OFFSET
    )
    assert np.allclose(
        m.lanes[synth.cross_lane_ids(1)["incoming"]].centerline[:, 0], +synth.OFFSET
    )
    assert np.allclose(
        m.lanes[synth.cross_lane_ids(3)["incoming"]].centerline[:, 0], -synth.OFFSET
    )

    # Heading conventions for lanes (right-handed xyz, CCW from +X).
    def lane_heading(pts):
        d = pts[-1] - pts[0]
        return float(np.arctan2(d[1], d[0]))

    assert lane_heading(m.lanes[synth.cross_lane_ids(0)["outgoing"]].centerline) == pytest.approx(0.0)
    assert lane_heading(m.lanes[synth.cross_lane_ids(1)["outgoing"]].centerline) == pytest.approx(
        np.pi / 2, abs=1e-5
    )
    assert abs(lane_heading(m.lanes[synth.cross_lane_ids(2)["outgoing"]].centerline)) == pytest.approx(
        np.pi, abs=1e-5
    )
    assert lane_heading(m.lanes[synth.cross_lane_ids(3)["outgoing"]].centerline) == pytest.approx(
        -np.pi / 2, abs=1e-5
    )

    # Lane graph connections reference existing lanes and are reciprocal.
    for lane in m.lanes.values():
        for eid in lane.entry_lanes:
            assert eid in m.lanes
            assert lane.id in m.lanes[eid].exit_lanes
        for xid in lane.exit_lanes:
            assert xid in m.lanes
            assert lane.id in m.lanes[xid].entry_lanes
    for d in range(4):
        ids = synth.cross_lane_ids(d)
        inc = m.lanes[ids["incoming"]]
        assert set(inc.exit_lanes) == {ids["straight"], ids["left"], ids["right"]}
        assert m.lanes[ids["straight"]].exit_lanes == [synth.cross_lane_ids(d)["outgoing"]]
        assert m.lanes[ids["left"]].exit_lanes == [synth.cross_lane_ids((d + 1) % 4)["outgoing"]]
        assert m.lanes[ids["right"]].exit_lanes == [synth.cross_lane_ids((d - 1) % 4)["outgoing"]]
        out = m.lanes[ids["outgoing"]]
        assert len(out.entry_lanes) == 3
    assert len(m.crosswalks) == 4
    assert len(m.stop_signs) == 4
    assert all(ss.lane_ids[0] in m.lanes for ss in m.stop_signs)
    assert len(m.road_edges) == 8


def test_route_geometry_for_all_turns():
    for d in range(4):
        for turn in ("straight", "left", "right"):
            pts = synth.route(d, turn)
            path = synth.Path(pts)
            assert path.length > 0
            # Start at incoming arm and end at the expected outgoing arm.
            f = synth.DIR_VECTORS[d]
            r_vec = synth.right_of(f)
            expected_start = -synth.ARM_LENGTH * f + synth.OFFSET * r_vec
            np.testing.assert_allclose(pts[0], expected_start, atol=1e-9)
            if turn == "straight":
                out_d = d
            elif turn == "left":
                out_d = (d + 1) % 4
            else:
                out_d = (d - 1) % 4
            f2 = synth.DIR_VECTORS[out_d]
            r2 = synth.right_of(f2)
            expected_end = synth.ARM_LENGTH * f2 + synth.OFFSET * r2
            np.testing.assert_allclose(pts[-1], expected_end, atol=1e-9)
            # Heading at start and end.
            xy0, h0 = path.sample(0.0)
            xy1, h1 = path.sample(path.length)
            np.testing.assert_allclose(xy0, expected_start, atol=1e-6)
            np.testing.assert_allclose(xy1, expected_end, atol=1e-6)
            assert kinematics.speed(np.array([[np.cos(h0), np.sin(h0)]]))[0] == pytest.approx(1.0)
            d0 = np.array([np.cos(h0), np.sin(h0)])
            np.testing.assert_allclose(d0, f, atol=1e-5)
            d1 = np.array([np.cos(h1), np.sin(h1)])
            np.testing.assert_allclose(d1, f2, atol=1e-5)


def test_all_prebuilt_scenes_valid_and_91_steps():
    for name, fn in synth.PREBUILT.items():
        scn = fn()
        assert scn.scenario_id == name
        assert scn.split == "synthetic"
        assert scn.shard == 0 and scn.index == 0
        assert scn.origin.shape == (3,)
        assert scn.current_time_index == 0
        assert scn.sdc_index == 0
        assert len(scn.ttp_indices) == len(scn.agents.ids)
        n = len(scn.agents.ids)
        assert n >= 2
        assert scn.agents.ids.shape == (n,)
        assert scn.agents.ids.dtype == np.int64
        assert scn.agents.types.shape == (n,)
        assert scn.agents.types.dtype == np.int8
        assert scn.agents.valid.shape == (n, 91)
        assert scn.agents.valid.dtype == bool
        assert scn.agents.xy.shape == (n, 91, 2)
        assert scn.agents.vel.shape == (n, 91, 2)
        assert scn.agents.heading.shape == (n, 91)
        assert scn.agents.size.shape == (n, 2)
        assert scn.agents.valid.all()
        assert np.isfinite(scn.agents.xy).all()
        assert np.isfinite(scn.agents.vel).all()
        assert np.isfinite(scn.agents.heading).all()
        assert len(np.unique(scn.agents.ids)) == n
        # SDC at current_time_index (0) is at local origin.
        np.testing.assert_allclose(scn.agents.xy[scn.sdc_index, 0], [0.0, 0.0], atol=1e-4)
        # Signals empty by default.
        assert scn.signals.lane_ids.shape == (0,)
        assert scn.signals.state.shape == (0, 91)
        assert scn.signals.stop_point.shape == (0, 2)
        # Kinematics helpers work on synthetic scenes.
        res = kinematics.interpolate(scn)
        assert res.valid.all()
        assert kinematics.longitudinal_acceleration(scn.agents).shape == (n, 91)


def test_crossing_two_vehicles_analytic_conflict_times():
    scn = synth.crossing_two_vehicles()
    cp = synth.crossing_conflict_point()
    t0, d0 = synth.passage_time(
        synth.route(0, "straight"), synth.constant_speed(8.0), 0.0, cp
    )
    t1, d1 = synth.passage_time(synth.route(1, "straight"), synth.constant_speed(9.0), 0.0, cp)
    assert t0 == pytest.approx((synth.ARM_LENGTH + synth.OFFSET) / 8.0, abs=1e-6)
    assert t1 == pytest.approx((synth.ARM_LENGTH - synth.OFFSET) / 9.0, abs=1e-6)
    assert d0 < 1e-6 and d1 < 1e-6
    # North-bound arrives first (3.139 s < 3.969 s).
    assert t1 < t0
    # Same conflict point in scenario coords lies on both observed trajectories.
    local_cp = synth.raw_to_local(scn, cp)
    for i in range(2):
        pts = scn.agents.xy[i]
        # min distance of sampled trajectory to conflict point should be small
        # (the vehicle crosses near it within one 0.1 s step, ~0.8 m at most).
        assert float(np.min(np.linalg.norm(pts - local_cp, axis=1))) < 1.0


def test_left_turn_waits_for_oncoming_analytic():
    scn = synth.left_turn_waits_for_oncoming()
    cp = synth.left_turn_conflict_point()
    # Exact analytic arclength to the conflict point on the arc.
    delta = np.arccos((synth.BOX - synth.OFFSET) / synth.LEFT_RADIUS)  # angle from start
    s_conf = (synth.ARM_LENGTH - synth.BOX) + synth.LEFT_RADIUS * delta
    assert s_conf == pytest.approx(32.203, abs=0.05)
    t_subj, dist = synth.passage_time(
        synth.route(0, "left"), synth.stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0), 16.0, cp
    )
    assert dist < 0.01
    # Stops at stop line distance 25 at t=3.0, waits 1.2 s, then accelerates.
    assert pytest.approx(9.0) == 25.0 - 16.0
    # From stop at s=25 to conflict s_conf: t=sqrt(2*(s_conf-25)/2).
    expected = 4.2 + np.sqrt(2.0 * (s_conf - 25.0) / 2.0)
    assert t_subj == pytest.approx(expected, abs=0.02)
    t_onc, dist_o = synth.passage_time(
        synth.route(2, "straight"), synth.constant_speed(8.0), 0.0, cp
    )
    assert dist_o < 1e-6
    assert t_onc == pytest.approx((synth.ARM_LENGTH - cp[0]) / 8.0, abs=1e-6)
    assert 3.0 < t_onc < 4.2 < t_subj  # oncoming passes while subject is waiting
    # Subject velocity is zero during the wait at steps 30..42, then moves.
    speed = np.linalg.norm(scn.agents.vel[0], axis=1)
    np.testing.assert_allclose(speed[30:43], 0.0, atol=1e-5)
    assert speed[45] > 0.0
    # Subject never moves past the stop line before release (distance 25 -> x=-5).
    raw_x0 = scn.agents.xy[0, :, 0] + scn.origin[0]
    assert raw_x0[30] == pytest.approx(-synth.BOX, abs=0.02)
    assert raw_x0[42] == pytest.approx(-synth.BOX, abs=0.02)


def test_left_turn_passes_first_and_waits_until_end():
    cp = synth.left_turn_conflict_point()
    s_conf = synth.project_point(synth.route(0, "left"), cp)[0]
    t_subj, dist = synth.passage_time(
        synth.route(0, "left"), synth.constant_speed(7.0), 14.0, cp
    )
    t_onc, _ = synth.passage_time(synth.route(2, "straight"), synth.constant_speed(7.0), 0.0, cp)
    assert dist < 0.01
    assert t_subj == pytest.approx((s_conf - 14.0) / 7.0, abs=0.01)
    assert t_subj < t_onc
    assert t_onc - t_subj > 1.0

    scn = synth.waits_until_end()
    speed = np.linalg.norm(scn.agents.vel[0], axis=1)
    # Stops at t=3 and stays stopped through the end of the scenario.
    assert speed[28] > 0.0
    np.testing.assert_allclose(speed[30:], 0.0, atol=1e-5)
    raw_x0 = scn.agents.xy[0, :, 0] + scn.origin[0]
    np.testing.assert_allclose(raw_x0[30:], -synth.BOX, atol=0.02)
    t_end_subj, _ = synth.passage_time(
        synth.route(0, "left"), synth.stop_and_wait(6.0, 2.0), 16.0, cp
    )
    assert t_end_subj is None


def test_following_same_lane_and_oncoming_passing():
    scn = synth.following_same_lane()
    # Both headings east and same y local (origin y is raw -OFFSET).
    np.testing.assert_allclose(scn.agents.heading, 0.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(scn.agents.vel, axis=-1), [[8.0] * 91, [7.0] * 91], atol=1e-4)
    # Initial gap 15 m, closing at 1 m/s to 6 m at t=9.
    gap0 = scn.agents.xy[1, 0, 0] - scn.agents.xy[0, 0, 0]
    gap_end = scn.agents.xy[1, 90, 0] - scn.agents.xy[0, 90, 0]
    assert gap0 == pytest.approx(15.0, abs=1e-4)
    assert gap_end == pytest.approx(6.0, abs=1e-3)
    np.testing.assert_allclose(scn.agents.xy[0, :, 1], 0.0, atol=1e-4)
    np.testing.assert_allclose(scn.agents.xy[1, :, 1], 0.0, atol=1e-4)

    scn2 = synth.oncoming_pass_no_conflict()
    r0 = synth.route(0, "straight")
    r2 = synth.route(2, "straight")
    # Parallel straight lanes separated by 2*OFFSET, no intersection.
    assert np.allclose(r0[:, 1], -synth.OFFSET)
    assert np.allclose(r2[:, 1], +synth.OFFSET)
    # Observed headings are opposite and lateral separation stays 3.5 m.
    np.testing.assert_allclose(scn2.agents.heading[0], 0.0, atol=1e-5)
    assert np.allclose(np.angle(np.exp(1j * (scn2.agents.heading[1] - np.pi))), 0.0, atol=1e-4)
    dy = scn2.agents.xy[1, :, 1] - scn2.agents.xy[0, :, 1]
    np.testing.assert_allclose(dy, 2 * synth.OFFSET, atol=1e-4)


def test_two_lane_merge_geometry_and_analytic_times():
    scn = synth.two_lane_merge()
    m = scn.map
    assert set(m.lanes) == {1, 2, 3}
    assert m.lanes[3].entry_lanes == [1, 2]
    assert m.lanes[1].exit_lanes == [3]
    assert m.lanes[2].exit_lanes == [3]
    # Both approach routes pass exactly through the merge point.
    mp = synth.merge_point()
    for side in (+1, -1):
        s, dist = synth.project_point(synth.merge_route(side), mp)
        assert dist < 1e-6
        assert s > synth.ARM_LENGTH - 0.1
    t0, d0 = synth.passage_time(synth.merge_route(+1), synth.constant_speed(8.0), 8.0, mp)
    t1, d1 = synth.passage_time(synth.merge_route(-1), synth.constant_speed(8.0), 0.0, mp)
    assert d0 < 1e-6 and d1 < 1e-6
    assert t0 is not None and t1 is not None
    assert t1 - t0 == pytest.approx(1.0, abs=1e-6)
    # At the merge point both agents are on the same downstream centreline.
    local_mp = synth.raw_to_local(scn, mp)
    # After merge (late steps), both local y coordinates coincide on lane C.
    assert abs(scn.agents.xy[0, 80, 1] - local_mp[1]) < 1e-3
    assert abs(scn.agents.xy[1, 80, 1] - local_mp[1]) < 1e-3


def test_lane_change_map_neighbors_and_trailing_vehicle():
    m = synth.build_two_lane_road_map()
    assert set(m.lanes) == {1, 2}
    left_lane = m.lanes[1]  # y=+OFFSET raw, East-bound left lane
    right_lane = m.lanes[2]  # y=-OFFSET raw, right lane
    assert np.allclose(left_lane.centerline[:, 1], +synth.OFFSET)
    assert np.allclose(right_lane.centerline[:, 1], -synth.OFFSET)
    nb_lr = left_lane.right_neighbors[0]
    assert nb_lr.lane_id == 2
    assert (nb_lr.self_start, nb_lr.self_end) == (0, 2)
    assert (nb_lr.nbr_start, nb_lr.nbr_end) == (0, 2)
    nb_rl = right_lane.left_neighbors[0]
    assert nb_rl.lane_id == 1
    assert (nb_rl.self_start, nb_rl.self_end) == (0, 2)
    assert (nb_rl.nbr_start, nb_rl.nbr_end) == (0, 2)
    # Neighbor index ranges cover the same longitudinal extent (lanes are parallel).
    np.testing.assert_allclose(
        left_lane.centerline[nb_lr.self_start, 0], right_lane.centerline[nb_lr.nbr_start, 0]
    )
    np.testing.assert_allclose(
        left_lane.centerline[nb_lr.self_end, 0], right_lane.centerline[nb_lr.nbr_end, 0]
    )

    scn = synth.lane_change_with_trailing_vehicle()
    # Subject starts in right lane local y=0 and ends in left lane local y=3.5.
    assert scn.agents.xy[0, 0, 1] == pytest.approx(0.0, abs=1e-4)
    assert scn.agents.xy[0, 0, 0] == pytest.approx(0.0, abs=1e-4)
    assert scn.agents.xy[0, 90, 1] == pytest.approx(3.5, abs=1e-3)
    # Trailing vehicle stays in left lane (local y=3.5), 10 m behind initially.
    np.testing.assert_allclose(scn.agents.xy[1, :, 1], 3.5, atol=1e-4)
    assert scn.agents.xy[1, 0, 0] == pytest.approx(-10.0, abs=1e-3)
    np.testing.assert_allclose(
        np.linalg.norm(scn.agents.vel, axis=-1), [[8.0] * 91, [9.0] * 91], atol=1e-4
    )
    cp = synth.lane_change_conflict_point()
    t_subj, d_subj = synth.passage_time(
        synth.lane_change_route(), synth.constant_speed(8.0), 15.0, cp
    )
    trailing_path = np.array([[-synth.ARM_LENGTH, +synth.OFFSET], [synth.ARM_LENGTH, +synth.OFFSET]])
    t_trail, d_trail = synth.passage_time(trailing_path, synth.constant_speed(9.0), 5.0, cp)
    assert d_subj < 1e-6 and d_trail < 1e-6
    assert t_trail is not None and t_subj is not None
    assert t_subj < t_trail  # subject finishes lane change before trailing reaches point
    assert t_trail - t_subj > 0.5


def test_turn_with_crosswalk_pedestrian_geometry_and_times():
    scn = synth.turn_with_crosswalk_pedestrian()
    assert scn.agents.types.tolist() == [int(AgentType.VEHICLE), int(AgentType.PEDESTRIAN)]
    cp = synth.turn_crosswalk_conflict_point()
    t_subj, d_subj = synth.passage_time(
        synth.route(0, "left"), synth.constant_speed(6.0), 8.0, cp
    )
    ped_path = np.array(
        [[-3.5, synth.CROSSWALK_MID], [3.5, synth.CROSSWALK_MID]], dtype=np.float64
    )
    t_ped, d_ped = synth.passage_time(ped_path, synth.constant_speed(1.2), 0.0, cp)
    assert d_subj < 0.01 and d_ped < 1e-6
    assert t_ped == pytest.approx(5.25 / 1.2, abs=1e-6)
    assert t_subj is not None and t_ped is not None
    assert t_subj > t_ped  # pedestrian crosses the conflict point first
    assert t_subj - t_ped == pytest.approx(0.55, abs=0.05)

    # Pedestrian path lies within the North crosswalk polygon (id 101).
    crosswalk_raw = synth.build_cross_intersection_map().crosswalks[101]
    # Dispatch polygon covers line segment; check all pedestrian sample points.
    poly = Polygon(crosswalk_raw)
    assert poly.covers(LineString(ped_path)) or poly.buffer(1e-3).covers(LineString(ped_path))
    # Raw local relation: pedestrian y in local coords = CROSSWALK_MID - origin_y.
    np.testing.assert_allclose(
        scn.agents.xy[1, :, 1],
        np.full(91, synth.CROSSWALK_MID - scn.origin[1]),
        atol=1e-4,
    )


def test_speed_plan_analytic_quantities_and_inverse():
    plan = synth.constant_speed(5.0)
    assert plan.speed(0.0) == 5.0
    assert plan.speed(12.3) == 5.0
    assert plan.distance(2.0) == pytest.approx(10.0)
    assert plan.time_at_distance(10.0) == pytest.approx(2.0)
    assert plan.time_at_distance(-1.0) is None

    plan2 = synth.stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0)
    # Stop distance 9 m at t=3, wait until t=4.2, then accelerate to 6 at t=7.2.
    assert plan2.speed(0.0) == pytest.approx(6.0)
    assert plan2.speed(3.0) == pytest.approx(0.0, abs=1e-9)
    assert plan2.speed(4.0) == pytest.approx(0.0, abs=1e-9)
    assert plan2.distance(3.0) == pytest.approx(9.0)
    assert plan2.distance(4.2) == pytest.approx(9.0)
    assert plan2.speed(4.2) == pytest.approx(0.0, abs=1e-9)
    assert plan2.speed(5.2) == pytest.approx(2.0, abs=1e-6)
    assert plan2.distance(7.2) == pytest.approx(9.0 + 9.0, abs=1e-5)
    assert plan2.speed(7.2) == pytest.approx(6.0)
    assert plan2.distance(8.2) == pytest.approx(18.0 + 6.0, abs=1e-5)
    for s in [0.5, 5.0, 9.0, 9.5, 15.0, 18.0, 30.0]:
        t = plan2.time_at_distance(s)
        assert t is not None
        assert plan2.distance(t) == pytest.approx(s, abs=1e-6)
    stop_forever = synth.stop_and_wait(4.0, 2.0)
    assert stop_forever.time_at_distance(5.0) is None
    assert stop_forever.time_at_distance(4.0) == pytest.approx(2.0)

    plan3 = synth.accelerate_from_rest(1.5, 6.0, delay=0.5)
    assert plan3.speed(0.5) == pytest.approx(0.0)
    assert plan3.speed(1.5) == pytest.approx(1.5, abs=1e-6)
    assert plan3.speed(10.0) == pytest.approx(6.0)
    with pytest.raises(ValueError):
        synth.SpeedPlan(1.0, [synth.Phase(1.0, -5.0)])


def test_path_sampling_extrapolation_and_projection():
    pts = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])
    path = synth.Path(pts)
    assert path.length == pytest.approx(7.0)
    xy, h = path.sample([-1.0, 1.5, 5.0, 8.0])
    np.testing.assert_allclose(xy[0], [-1.0, 0.0], atol=1e-9)
    assert h[0] == pytest.approx(0.0)
    np.testing.assert_allclose(xy[1], [1.5, 0.0], atol=1e-9)
    np.testing.assert_allclose(xy[2], [3.0, 2.0], atol=1e-9)
    assert h[2] == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(xy[3], [3.0, 5.0], atol=1e-9)
    s, dist = synth.project_point(path, [4.0, 1.0])
    assert s == pytest.approx(4.0)
    assert dist == pytest.approx(1.0)


def test_scene_builder_translates_origin_and_handles_invalid_mask():
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="custom", current_time_index=20)
    valid = np.ones(91, dtype=bool)
    valid[0] = False
    valid[10:15] = False
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(6.0), 10.0, track_id=500, valid=valid)
    b.add_agent(
        synth.route(1, "straight"),
        synth.constant_speed(5.0),
        0.0,
        agent_type=AgentType.PEDESTRIAN,
        length=0.6,
        width=0.6,
        track_id=501,
    )
    b.set_signal(1, np.full(91, 6, dtype=np.int8), stop_point=[1.0, -2.0])
    scn = b.build(sdc_index=1, ttp_indices=[0], objects_of_interest=[501])
    # SDC is agent 1 here; origin equals its raw position at current_time_index.
    expected_raw_sdc = np.array([synth.OFFSET, -synth.ARM_LENGTH + 5.0 * 2.0])
    np.testing.assert_allclose(scn.origin[:2], expected_raw_sdc, atol=1e-5)
    assert scn.origin[2] == 0.0
    np.testing.assert_allclose(scn.agents.xy[1, 20], [0.0, 0.0], atol=1e-4)
    assert not scn.agents.valid[0, 0]
    assert np.isnan(scn.agents.xy[0, 0]).all()
    assert np.isnan(scn.agents.xy[0, 12]).all()
    assert scn.agents.valid[0, 15:].all()
    assert scn.agents.types.tolist() == [int(AgentType.VEHICLE), int(AgentType.PEDESTRIAN)]
    assert scn.ttp_indices == [0]
    assert scn.objects_of_interest == [501]
    assert scn.signals.lane_ids.tolist() == [1]
    np.testing.assert_allclose(scn.signals.stop_point[0], np.array([1.0, -2.0]) - expected_raw_sdc, atol=1e-5)
    # Map translation matches origin subtraction on lane centerline.
    raw_map = synth.build_cross_intersection_map()
    for lid, lane in raw_map.lanes.items():
        np.testing.assert_allclose(
            scn.map.lanes[lid].centerline,
            lane.centerline - expected_raw_sdc.astype(np.float32),
            atol=1e-4,
        )
