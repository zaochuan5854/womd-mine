import numpy as np
import pytest

from womdmine import lanes, synth
from womdmine.types import (
    Lane,
    LaneType,
    MapData,
)


def _copy_map(m: MapData) -> MapData:
    lanes_dict = {}
    for lid, lane in m.lanes.items():
        lanes_dict[lid] = Lane(
            id=lane.id,
            type=lane.type,
            speed_limit_mps=lane.speed_limit_mps,
            interpolating=lane.interpolating,
            centerline=lane.centerline.copy(),
            entry_lanes=list(lane.entry_lanes),
            exit_lanes=list(lane.exit_lanes),
            left_neighbors=list(lane.left_neighbors),
            right_neighbors=list(lane.right_neighbors),
        )
    return MapData(
        lanes=lanes_dict,
        stop_signs=m.stop_signs,
        crosswalks={k: v.copy() for k, v in m.crosswalks.items()},
        driveways={k: v.copy() for k, v in m.driveways.items()},
        road_edges=[e.copy() for e in m.road_edges],
        road_lines=m.road_lines,
    )


def _split_dedicated_left_map(only_left_exit: bool) -> MapData:
    """Cross map with the East->North left connector split into two lanes.

    When ``only_left_exit`` is True, the East incoming lane and an upstream
    lane 30 m before it only lead to the split left-turn connector.
    """
    m = _copy_map(synth.build_cross_intersection_map())
    left = m.lanes[9]
    pts = left.centerline
    mid = len(pts) // 2
    p1 = pts[: mid + 1].copy()
    p2 = pts[mid:].copy()
    m.lanes[900] = Lane(
        id=900,
        type=LaneType.SURFACE_STREET,
        speed_limit_mps=left.speed_limit_mps,
        interpolating=False,
        centerline=p1,
        entry_lanes=[1],
        exit_lanes=[901],
    )
    m.lanes[901] = Lane(
        id=901,
        type=LaneType.SURFACE_STREET,
        speed_limit_mps=left.speed_limit_mps,
        interpolating=False,
        centerline=p2,
        entry_lanes=[900],
        exit_lanes=[18],
    )
    del m.lanes[9]
    if only_left_exit:
        m.lanes[1].exit_lanes = [900]
    else:
        m.lanes[1].exit_lanes = [5, 900, 13]
    m.lanes[18].entry_lanes = [6, 901, 15]
    # Upstream lane continuing into lane 1.
    y = float(m.lanes[1].centerline[0, 1])
    m.lanes[50] = Lane(
        id=50,
        type=LaneType.SURFACE_STREET,
        speed_limit_mps=11.176,
        interpolating=False,
        centerline=np.array([[-60.0, y], [-30.0, y]], dtype=np.float32),
        entry_lanes=[],
        exit_lanes=[1],
    )
    m.lanes[1].entry_lanes = [50]
    return m


def test_turn_types_intersections_and_project_roundtrip():
    scn = synth.crossing_two_vehicles()
    g = lanes.LaneGraph(scn.map)
    connector_ids = []
    for d in range(4):
        ids = synth.cross_lane_ids(d)
        assert g.turn_type(ids["incoming"]) is lanes.TurnType.STRAIGHT
        assert g.turn_type(ids["straight"]) is lanes.TurnType.STRAIGHT
        assert g.turn_type(ids["left"]) is lanes.TurnType.LEFT
        assert g.turn_type(ids["right"]) is lanes.TurnType.RIGHT
        assert not g.is_intersection_lane(ids["incoming"])
        assert not g.is_intersection_lane(ids["outgoing"])
        assert g.intersection_of(ids["incoming"]) is None
        assert g.is_intersection_lane(ids["straight"])
        assert g.is_intersection_lane(ids["left"])
        assert g.is_intersection_lane(ids["right"])
        gid = g.intersection_of(ids["left"])
        assert gid is not None
        assert g.intersection_of(ids["straight"]) == gid
        assert g.intersection_of(ids["right"]) == gid
        connector_ids.extend([ids["straight"], ids["left"], ids["right"]])
        assert g.approach_exits(ids["incoming"]) == {
            lanes.TurnType.STRAIGHT,
            lanes.TurnType.LEFT,
            lanes.TurnType.RIGHT,
        }
        assert not g.is_dedicated_left(ids["incoming"])
        assert g.is_dedicated_left(ids["left"])
    assert len({g.intersection_of(lid) for lid in connector_ids}) == 1
    assert g.merge_points() == []

    # project / point_at inverse and signed lateral offset (left positive).
    lane_id = synth.cross_lane_ids(0)["incoming"]
    point, heading = g.point_at(lane_id, 12.5)
    s, d = g.project(lane_id, point)
    assert s == pytest.approx(12.5, abs=1e-4)
    assert d == pytest.approx(0.0, abs=1e-5)
    left_point = point + 1.2 * np.array([-np.sin(heading), np.cos(heading)])
    s2, d2 = g.project(lane_id, left_point)
    assert s2 == pytest.approx(12.5, abs=1e-3)
    assert d2 == pytest.approx(1.2, abs=1e-3)
    right_point = point + 1.2 * np.array([np.sin(heading), -np.cos(heading)])
    _, d3 = g.project(lane_id, right_point)
    assert d3 == pytest.approx(-1.2, abs=1e-3)


def test_straight_left_right_lane_change_and_merge_assignments():
    scn = synth.crossing_two_vehicles()
    g = lanes.LaneGraph(scn.map)
    tr = lanes.match_lanes(scn, 0, graph=g)
    seq_ids = [x[0] for x in tr.sequence]
    ids0 = synth.cross_lane_ids(0)
    assert ids0["incoming"] in seq_ids
    assert ids0["straight"] in seq_ids
    assert ids0["left"] not in seq_ids
    assert ids0["right"] not in seq_ids
    assert seq_ids.index(ids0["straight"]) > seq_ids.index(ids0["incoming"])
    # s increases along each assigned lane and lateral offset is near zero.
    for lid in (ids0["incoming"], ids0["straight"]):
        mask = tr.lane_id == lid
        s_vals = tr.s[mask]
        assert np.all(np.diff(s_vals) >= -1e-4)
        assert np.nanmax(np.abs(tr.d[mask])) < 0.05

    scn = synth.left_turn_passes_first()
    g = lanes.LaneGraph(scn.map)
    tr = lanes.match_lanes(scn, 0, graph=g)
    ids0 = synth.cross_lane_ids(0)
    seq = [x[0] for x in tr.sequence]
    assert ids0["left"] in seq
    assert ids0["straight"] not in seq
    # Viterbi resolves overlapping entry connectors to the left turn.
    first_left = seq.index(ids0["left"])
    assert first_left > seq.index(ids0["incoming"])

    # Explicit right turn.
    scn = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="right_turn")
    scn.add_agent(synth.route(0, "right"), synth.constant_speed(6.0), 14.0)
    scn = scn.build()
    g = lanes.LaneGraph(scn.map)
    tr = lanes.match_lanes(scn, 0, graph=g)
    seq = [x[0] for x in tr.sequence]
    assert ids0["right"] in seq
    assert ids0["straight"] not in seq and ids0["left"] not in seq
    assert seq.index(ids0["right"]) > seq.index(ids0["incoming"])

    # Straight through the intersection with a trailing vehicle.
    scn = synth.crossing_two_vehicles()
    g = lanes.LaneGraph(scn.map)
    tr = lanes.match_lanes(scn, 1, graph=g)
    seq1 = [x[0] for x in tr.sequence]
    ids1 = synth.cross_lane_ids(1)
    assert ids1["straight"] in seq1 and ids1["left"] not in seq1

    # Lane change right -> left; trailing vehicle stays in the left lane.
    scn = synth.lane_change_with_trailing_vehicle()
    g = lanes.LaneGraph(scn.map)
    tr_subj = lanes.match_lanes(scn, 0, graph=g)
    tr_trail = lanes.match_lanes(scn, 1, graph=g)
    assert 2 in [x[0] for x in tr_subj.sequence]
    assert 1 in [x[0] for x in tr_subj.sequence]
    assert np.mean(tr_subj.lane_id == 2) > 0.15
    assert np.mean(tr_subj.lane_id == 1) > 0.25
    assert set(np.unique(tr_trail.lane_id[:60])) == {1}

    # Merge: both approaches get their own lane then the shared downstream lane.
    scn = synth.two_lane_merge()
    g = lanes.LaneGraph(scn.map)
    for agent, approach in ((0, 1), (1, 2)):
        tr = lanes.match_lanes(scn, agent, graph=g)
        seq = [x[0] for x in tr.sequence]
        assert approach in seq and 3 in seq
        assert seq.index(3) > seq.index(approach)


def test_off_lane_agents_stay_off_lane():
    m = synth.build_two_lane_road_map()
    b = synth.SceneBuilder(m, scenario_id="off_lane")
    b.add_agent(np.array([[-30.0, 15.0], [30.0, 15.0]]), synth.constant_speed(5.0), 0.0)
    scn = b.build()
    g = lanes.LaneGraph(scn.map)
    tr = lanes.match_lanes(scn, 0, graph=g)
    assert np.all(tr.lane_id == -1)
    assert np.all(np.isnan(tr.s))
    assert np.all(np.isnan(tr.d))
    assert np.all(np.isnan(tr.heading_error))
    assert tr.sequence == [(-1, 0, 90)]

    # Unknown/off-lane road beyond the map as well.
    scn2 = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="off_edge")
    scn2.add_agent(synth.route(0, "straight"), synth.constant_speed(15.0), 0.0)
    scn2 = scn2.build()
    g2 = lanes.LaneGraph(scn2.map)
    tr2 = lanes.match_lanes(scn2, 0, graph=g2)
    # Starts on a lane, eventually leaves the mapped road.
    assert tr2.lane_id[0] >= 0
    assert np.any(tr2.lane_id == -1)


def test_short_gaps_interpolate_and_long_gaps_are_off_lane():
    valid = np.ones(91, dtype=bool)
    valid[20:24] = False  # 4 missing steps = 0.4 s <= 0.5 s -> interpolate
    valid[50:58] = False  # 8 missing steps = 0.8 s > 0.5 s -> leave off-lane
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="gaps")
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(5.0), 2.0, valid=valid)
    scn = b.build()
    g = lanes.LaneGraph(scn.map)
    tr = lanes.match_lanes(scn, 0, graph=g)
    # Short gap is filled and assigned.
    assert np.all(tr.lane_id[20:24] >= 0)
    assert np.all(np.isfinite(tr.s[20:24]))
    assert np.all(np.isfinite(tr.d[20:24]))
    # Long gap remains off-lane and NaN.
    assert np.all(tr.lane_id[50:58] == -1)
    assert np.all(np.isnan(tr.s[50:58]))
    assert np.all(np.isnan(tr.d[50:58]))
    assert np.all(np.isnan(tr.heading_error[50:58]))
    # Invalid times adjacent to observed runs are still represented in sequence.
    assert any(lid == -1 and start <= 50 and end >= 57 for lid, start, end in tr.sequence)


def test_stopped_vehicle_does_not_flap_between_connectors():
    scn = synth.waits_until_end()
    g = lanes.LaneGraph(scn.map)
    tr = lanes.match_lanes(scn, 0, graph=g)
    stopped = np.flatnonzero(np.linalg.norm(scn.agents.vel[0], axis=1) < 1e-5)
    assert len(stopped) >= 10
    # Every stopped step is assigned to a single stable lane (or off-lane),
    # never alternating among the overlapping connector lanes.
    unique_stopped = np.unique(tr.lane_id[stopped])
    assert len(unique_stopped) == 1
    assert unique_stopped[0] != -1

    scn2 = synth.left_turn_waits_for_oncoming()
    g2 = lanes.LaneGraph(scn2.map)
    tr2 = lanes.match_lanes(scn2, 0, graph=g2)
    stopped2 = np.flatnonzero(np.linalg.norm(scn2.agents.vel[0], axis=1) < 1e-5)
    assert len(stopped2) >= 10
    assert len(np.unique(tr2.lane_id[stopped2])) == 1
    # It eventually makes the left turn, so the stopped assignment is left-connector.
    assert tr2.lane_id[stopped2[0]] == synth.cross_lane_ids(0)["left"]


def test_split_lane_dedicated_left_follows_connection():
    g = lanes.LaneGraph(_split_dedicated_left_map(only_left_exit=True))
    assert g.turn_type(900) is lanes.TurnType.LEFT
    assert g.turn_type(901) is lanes.TurnType.LEFT
    assert g.is_intersection_lane(900) and g.is_intersection_lane(901)
    assert g.intersection_of(900) == g.intersection_of(901)
    assert g.is_dedicated_left(1)
    assert g.is_dedicated_left(50)  # 30 m upstream, follows the single connection
    assert g.approach_exits(1) == {lanes.TurnType.LEFT}
    assert g.approach_exits(50) == {lanes.TurnType.LEFT}

    # Mixed approach stays non-dedicated even when one exit is a split left.
    g2 = lanes.LaneGraph(_split_dedicated_left_map(only_left_exit=False))
    assert g2.turn_type(900) is lanes.TurnType.LEFT
    assert g2.is_dedicated_left(1) is False
    assert g2.is_dedicated_left(50) is False
    assert g2.approach_exits(1) == {
        lanes.TurnType.STRAIGHT,
        lanes.TurnType.LEFT,
        lanes.TurnType.RIGHT,
    }


def test_merge_points_reject_duplicates_and_intersections():
    scn = synth.two_lane_merge()
    g = lanes.LaneGraph(scn.map)
    scan = synth.raw_to_local(scn, synth.merge_point())
    mps = g.merge_points()
    assert len(mps) == 1
    mp = mps[0]
    assert mp.lane_id == 3
    assert mp.approach_lane_ids == (1, 2)
    assert mp.xy == pytest.approx(scan, abs=1e-3)

    # Cross intersection merges are excluded.
    g_cross = lanes.LaneGraph(synth.build_cross_intersection_map())
    assert g_cross.merge_points() == []

    # Duplicate/overlapping predecessor lanes (< 2 m apart) are not a merge.
    m = synth.build_merge_map()
    lane1 = m.lanes[1]
    m.lanes[4] = Lane(
        id=4,
        type=LaneType.SURFACE_STREET,
        speed_limit_mps=lane1.speed_limit_mps,
        interpolating=False,
        centerline=lane1.centerline.copy(),
        entry_lanes=[],
        exit_lanes=[3],
    )
    lane1.exit_lanes = [3]
    m.lanes[3].entry_lanes = [1, 4]
    g_dup = lanes.LaneGraph(m)
    assert g_dup.merge_points() == []

    # Two parallel predecessors only 1 m apart (seam/duplicate-like) are rejected.
    m2 = synth.build_merge_map()
    a = m2.lanes[1].centerline.copy()
    a[:, 1] = 0.0
    bpt = a.copy()
    bpt[:, 1] = 1.0
    m2.lanes[1].centerline = a.astype(np.float32)
    m2.lanes[2].centerline = bpt.astype(np.float32)
    m2.lanes[3].entry_lanes = [1, 2]
    m2.lanes[1].exit_lanes = [3]
    m2.lanes[2].exit_lanes = [3]
    g_close = lanes.LaneGraph(m2)
    assert g_close.merge_points() == []


def test_future_paths_observed_lane_straight_and_truncation():
    # Fully observed remainder >= horizon -> one observed path.
    scn = synth.crossing_two_vehicles()
    g = lanes.LaneGraph(scn.map)
    tr = lanes.match_lanes(scn, 0, graph=g)
    paths = lanes.future_paths(scn, g, tr, 0, 0, horizon_m=60.0)
    assert len(paths) == 1
    assert paths[0].source == "observed"
    assert not paths[0].truncated
    assert paths[0].points.shape[1] == 2
    assert np.linalg.norm(np.diff(paths[0].points, axis=0), axis=1).sum() == pytest.approx(
        60.0, abs=1.0
    )
    np.testing.assert_allclose(paths[0].points[0], scn.agents.xy[0, 0], atol=1e-4)

    # Off-lane with short observed remainder -> straight extension with empty lanes.
    m = synth.build_two_lane_road_map()
    b = synth.SceneBuilder(m, scenario_id="off_lane_future")
    valid = np.ones(91, dtype=bool)
    valid[10:] = False
    b.add_agent(np.array([[-30.0, 15.0], [30.0, 15.0]]), synth.constant_speed(5.0), 0.0, valid=valid)
    scn_off = b.build()
    g_off = lanes.LaneGraph(scn_off.map)
    tr_off = lanes.match_lanes(scn_off, 0, graph=g_off)
    paths_off = lanes.future_paths(scn_off, g_off, tr_off, 0, 0, horizon_m=20.0)
    assert len(paths_off) == 1
    assert paths_off[0].source == "straight"
    assert paths_off[0].lane_ids == []
    assert np.sum(np.linalg.norm(np.diff(paths_off[0].points, axis=0), axis=1)) == pytest.approx(
        20.0, abs=1.0
    )

    # Stopped before the intersection on the approach lane: extension branches
    # along straight/left/right connectors and marks a capped branch list.
    b2 = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="stopped_approach")
    b2.add_agent(synth.route(0, "left"), synth.stop_and_wait(4.0, 2.0), 2.0)
    scn_stop = b2.build()
    g_stop = lanes.LaneGraph(scn_stop.map)
    tr_stop = lanes.match_lanes(scn_stop, 0, graph=g_stop)
    assert tr_stop.lane_id[90] == 1
    paths_stop = lanes.future_paths(scn_stop, g_stop, tr_stop, 0, 90, horizon_m=30.0)
    assert len(paths_stop) == 3
    assert all(p.source == "lane" for p in paths_stop)
    assert all(not p.truncated for p in paths_stop)
    # Branches differ in their tails (straight / left / right connectors).
    tails = [p.points[-1] for p in paths_stop]
    assert max(np.linalg.norm(tails[i] - tails[j]) for i in range(3) for j in range(i)) > 1.0
    assert all(len(p.lane_ids) >= 2 for p in paths_stop)
    for p in paths_stop:
        assert np.sum(np.linalg.norm(np.diff(p.points, axis=0), axis=1)) == pytest.approx(
            30.0, abs=1.0
        )

    g_cap = lanes.LaneGraph(
        scn_stop.map, lanes.LaneGraphConfig(future_max_paths=2)
    )
    paths_cap = lanes.future_paths(scn_stop, g_cap, tr_stop, 0, 90, horizon_m=30.0)
    assert len(paths_cap) == 2
    assert any(p.truncated for p in paths_cap)


@pytest.mark.data
def test_real_cached_training_smoke():
    from womdmine.io.cache import cache_path, load_scenario

    try:
        p = cache_path("training", 0)
    except ValueError:
        pytest.skip("WOMDMINE_DATA is not set")
    if not p.exists():
        pytest.skip("training cache shard 00000 not available")
    scn = load_scenario("training", 0, 0)
    g = lanes.LaneGraph(scn.map)
    assert g.merge_points() is not None
    assert isinstance(g.is_intersection_lane(next(iter(scn.map.lanes))), bool)
    n_agents = len(scn.agents.ids)
    total_assigned = 0
    for ai in range(min(n_agents, 6)):
        tr = lanes.match_lanes(scn, ai, graph=g)
        assert tr.lane_id.shape == (91,)
        assert tr.s.shape == (91,) and tr.d.shape == (91,)
        assert tr.heading_error.shape == (91,)
        assert np.all(np.isfinite(tr.s[tr.lane_id >= 0]))
        assert np.all(np.isnan(tr.s[tr.lane_id < 0]))
        assert sum(e - s + 1 for _, s, e in tr.sequence) == 91
        total_assigned += int((tr.lane_id >= 0).sum())
    assert total_assigned >= 0
