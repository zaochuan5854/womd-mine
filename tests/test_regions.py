from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from womdmine import evidence, regions, synth
from womdmine.context import ScenarioContext
from womdmine.types import AgentType


def _ctx(scn) -> ScenarioContext:
    return ScenarioContext(scn, load_signals=False)


def _route_length(points: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def test_agent_routes_extend_observed_path_along_lane():
    scn = synth.two_lane_merge()
    ctx = _ctx(scn)
    routes = regions.agent_routes(ctx, 0)
    assert len(routes) == 1
    route = routes[0]
    # The observed 9 s at 8 m/s is 72 m; the route continues beyond it.
    assert route.observed_length == pytest.approx(72.0, abs=0.5)
    assert _route_length(route.points) > route.observed_length + 1.0
    assert route.points.shape[1] == 2
    # Path starts at the observed start and continues along the map lane.
    assert np.allclose(route.points[0], scn.agents.xy[0, 0])
    if route.lane_ids:
        assert all(isinstance(v, int) and v >= 0 for v in route.lane_ids)


def test_agent_routes_branch_at_undecided_intersection():
    valid = np.zeros(91, dtype=bool)
    valid[:41] = True  # 4 s at 5 m/s: ends at the incoming lane, before exits
    b = synth.SceneBuilder(synth.build_cross_intersection_map())
    b.add_agent(
        synth.route(0, "straight"),
        synth.constant_speed(5.0),
        0.0,
        valid=valid,
    )
    scn = b.build()
    ctx = _ctx(scn)
    routes = regions.agent_routes(ctx, 0)
    assert len(routes) == 3  # straight, left and right connectors
    assert len({r.lane_ids for r in routes}) == 3
    for route in routes:
        assert route.observed_length == pytest.approx(20.0, abs=0.3)
        assert route.lane_ids and route.lane_ids[0] == 1  # incoming lane extended
        assert _route_length(route.points) > route.observed_length
        assert np.allclose(route.points[:41], scn.agents.xy[0, :41])


def test_agent_routes_empty_when_agent_does_not_move():
    b = synth.SceneBuilder(synth.build_cross_intersection_map())
    b.add_agent(np.array([[-10.0, 0.0], [10.0, 0.0]]), synth.SpeedPlan(0.0), 0.0)
    scn = b.build()
    assert regions.agent_routes(_ctx(scn), 0) == []


def test_agent_routes_pedestrian_and_off_lane_cyclist_extend_straight():
    scn = synth.turn_with_crosswalk_pedestrian()
    ctx = _ctx(scn)
    ped_routes = regions.agent_routes(ctx, 1)
    assert len(ped_routes) == 1
    ped = ped_routes[0]
    assert ped.lane_ids == ()
    assert _route_length(ped.points) > ped.observed_length + 1.0
    direction = ped.points[-1] - ped.points[-2]
    assert direction[0] > 0.0 and abs(direction[1]) < 1e-6

    # A cyclist off the lane map (y far from all lanes) also extends straight.
    b = synth.SceneBuilder(synth.build_two_lane_road_map())
    b.add_agent(
        np.array([[-20.0, 12.0], [20.0, 12.0]]),
        synth.constant_speed(5.0),
        0.0,
        agent_type=AgentType.CYCLIST,
        length=1.8,
        width=0.6,
    )
    scn_c = b.build()
    cyc_routes = regions.agent_routes(_ctx(scn_c), 0)
    assert len(cyc_routes) == 1
    cyc = cyc_routes[0]
    assert cyc.lane_ids == ()
    # Local origin is the cyclist's initial position (0, 0).
    assert abs(cyc.points[-1, 1] - cyc.points[0, 1]) < 1e-6
    assert cyc.points[-1, 0] > cyc.points[0, 0] + 60.0


def test_crossing_region_crossing_and_no_overlap():
    scn = synth.crossing_two_vehicles()
    ctx = _ctx(scn)
    s_route = regions.agent_routes(ctx, 0)[0].points
    o_route = regions.agent_routes(ctx, 1)[0].points
    region = regions.crossing_region(ctx, 0, s_route, 1, o_route)
    assert region is not None
    poly = Polygon(region)
    cp = synth.raw_to_local(scn, synth.crossing_conflict_point())
    assert poly.contains(Point(cp))
    assert poly.area > 0.1

    # Two parallel paths in separate lanes have no body-width overlap.
    parallel_s = np.array([[0.0, 0.0], [100.0, 0.0]])
    parallel_o = np.array([[0.0, 3.5], [100.0, 3.5]])
    assert regions.crossing_region(ctx, 0, parallel_s, 1, parallel_o) is None


def test_crossing_region_picks_the_place_subject_reaches_first():
    scn = synth.crossing_two_vehicles()
    ctx = _ctx(scn)
    subject = np.array([[0.0, 0.0], [100.0, 0.0]])
    # Opponent zigzags across the subject's path at x=20 and x=40.
    opponent = np.array(
        [
            [20.0, -10.0],
            [20.0, 10.0],
            [40.0, 10.0],
            [40.0, -10.0],
            [60.0, -10.0],
        ]
    )
    region = regions.crossing_region(ctx, 0, subject, 1, opponent)
    assert region is not None
    poly = Polygon(region)
    assert poly.centroid.x < 30.0
    assert poly.contains(Point(20.0, 0.0))

    # Reverse the opponent's order along the polyline: its vertices visit the
    # right crossing first, but the subject still reaches the left one first.
    opponent_reversed = opponent[::-1].copy()
    region2 = regions.crossing_region(ctx, 0, subject, 1, opponent_reversed)
    assert region2 is not None
    assert Polygon(region2).centroid.x < 30.0


def test_crossing_region_right_hook_cyclist_same_direction():
    scn = synth.crossing_two_vehicles()
    ctx = _ctx(scn)
    origin = scn.origin[:2]
    subject_route = synth.route(0, "right") - origin
    # Straight cyclist on the right of the eastbound lane at raw y=-3.0.
    cyclist_route = np.array([[-25.0, -3.0], [25.0, -3.0]]) - origin
    region = regions.crossing_region(ctx, 0, subject_route, 1, cyclist_route)
    assert region is not None
    poly = Polygon(region)
    assert poly.area > 0.05
    # Intersection lies on the cyclist's straight path right of the lane.
    assert poly.bounds[1] <= -3.0 + 1.5 - origin[1]
    assert poly.bounds[3] >= -3.0 - 1.5 - origin[1]


def test_joining_region_starts_before_merge_point_and_is_short():
    scn = synth.two_lane_merge()
    ctx = _ctx(scn)
    s_route = regions.agent_routes(ctx, 0)[0].points
    o_route = regions.agent_routes(ctx, 1)[0].points
    region = regions.joining_region(ctx, 0, s_route, 1, o_route)
    assert region is not None
    poly = Polygon(region)
    merge_local = synth.raw_to_local(scn, synth.merge_point())
    # The bodies can no longer be side by side well before the map's merge
    # point (raw x=10), so the region starts and stays upstream of it.
    assert poly.bounds[0] < merge_local[0] - 1.0
    assert poly.bounds[2] < merge_local[0]
    assert poly.bounds[2] - poly.bounds[0] < 2.5
    assert poly.area < 2.0


def test_joining_region_for_lane_change_and_following():
    scn = synth.lane_change_with_trailing_vehicle()
    ctx = _ctx(scn)
    s_route = regions.agent_routes(ctx, 0)[0].points
    o_route = regions.agent_routes(ctx, 1)[0].points
    region = regions.joining_region(ctx, 0, s_route, 1, o_route)
    assert region is not None
    poly = Polygon(region)
    target_cp = synth.raw_to_local(scn, synth.lane_change_conflict_point())
    assert poly.bounds[0] < target_cp[0] - 1.0
    assert poly.bounds[2] - poly.bounds[0] < 2.5

    # Ordinary following in the same lane from the start is not a join.
    follow = synth.following_same_lane()
    ctx_f = _ctx(follow)
    fs = regions.agent_routes(ctx_f, 0)[0].points
    fo = regions.agent_routes(ctx_f, 1)[0].points
    assert regions.joining_region(ctx_f, 0, fs, 1, fo) is None

    # Crossing/opposing paths are not joins either.
    cross = synth.crossing_two_vehicles()
    ctx_c = _ctx(cross)
    cs = regions.agent_routes(ctx_c, 0)[0].points
    co = regions.agent_routes(ctx_c, 1)[0].points
    assert regions.joining_region(ctx_c, 0, cs, 1, co) is None


def test_joining_region_following_with_noisy_start():
    scn = synth.following_same_lane()
    ctx = _ctx(scn)
    fs = regions.agent_routes(ctx, 0)[0].points
    fo = regions.agent_routes(ctx, 1)[0].points
    assert regions.joining_region(ctx, 0, fs, 1, fo) is None
    # A one-sample lateral jitter at the start makes the first segment point
    # almost north while the vehicle actually travels east the whole way.
    noisy = fs.copy()
    noisy[0] = noisy[1] + np.array([0.02, -0.15])
    assert regions.joining_region(ctx, 0, noisy, 1, fo) is None


def _lane_change_scenario(target_local_x: float):
    offset = synth.OFFSET
    b = synth.SceneBuilder(synth.build_two_lane_road_map())
    b.add_agent(synth.lane_change_route(), synth.constant_speed(8.0), 15.0)
    # The target-lane car starts 15 m after the map's -30 m path origin, so
    # its scenario-local x is its start offset minus 15 m.
    b.add_agent(
        np.array([[-30.0, +offset], [30.0, +offset]]),
        synth.constant_speed(8.0),
        target_local_x + 15.0,
    )
    return b.build()


def _joining_for(ctx, subject: int, opponent: int):
    s_routes = regions.agent_routes(ctx, subject)
    o_routes = regions.agent_routes(ctx, opponent)
    assert s_routes and o_routes
    for s_route in s_routes:
        for o_route in o_routes:
            region = regions.joining_region(ctx, subject, s_route.points, opponent, o_route.points)
            if region is not None:
                return region
    return None


def test_joining_region_lane_change_target_car_behind():
    scn = _lane_change_scenario(-10.0)
    ctx = _ctx(scn)
    region = _joining_for(ctx, 0, 1)
    assert region is not None
    poly = Polygon(region)
    # Subject changes lanes over local x=10..20; the overlap begins inside
    # that transition and stays in the target (left) lane side.
    assert 10.0 < poly.bounds[0] < poly.bounds[2] < 20.0
    assert poly.bounds[1] > 0.0
    assert poly.area < 2.0


def test_joining_region_lane_change_target_car_abeam():
    scn = _lane_change_scenario(0.0)
    ctx = _ctx(scn)
    region = _joining_for(ctx, 0, 1)
    assert region is not None
    poly = Polygon(region)
    assert 10.0 < poly.bounds[0] < poly.bounds[2] < 20.0
    assert poly.bounds[1] > 0.0
    assert poly.bounds[2] - poly.bounds[0] < 2.5


def test_joining_region_lane_change_target_car_ahead_before_move_point():
    scn = _lane_change_scenario(15.0)
    ctx = _ctx(scn)
    region = _joining_for(ctx, 0, 1)
    assert region is not None
    poly = Polygon(region)
    join_local = synth.raw_to_local(scn, synth.lane_change_conflict_point())
    assert 10.0 < poly.bounds[0] < poly.bounds[2] < join_local[0]
    assert poly.bounds[1] > 0.0


def test_joining_region_lane_change_target_car_ahead_after_move_point():
    scn = _lane_change_scenario(40.0)
    ctx = _ctx(scn)
    region = _joining_for(ctx, 0, 1)
    assert region is not None
    poly = Polygon(region)
    join_local = synth.raw_to_local(scn, synth.lane_change_conflict_point())
    # The front vehicle was already past the lane change; the area starts
    # where its body first was (its rear is 2.25 m behind its centre at x=40).
    assert poly.bounds[0] == pytest.approx(40.0 - 0.5 * 4.5, abs=0.5)
    assert poly.bounds[0] > join_local[0] + 10.0
    assert poly.bounds[2] - poly.bounds[0] < 2.5


def test_joining_region_opponent_cuts_in_from_behind():
    offset = synth.OFFSET
    b = synth.SceneBuilder(synth.build_two_lane_road_map())
    b.add_agent(
        np.array([[-30.0, +offset], [30.0, +offset]]),
        synth.constant_speed(8.0),
        20.0,
    )
    b.add_agent(synth.lane_change_route(), synth.constant_speed(8.0), 10.0)
    ctx = _ctx(b.build())
    region = _joining_for(ctx, 0, 1)
    assert region is not None
    poly = Polygon(region)
    # Opponent starts in the right lane behind and moves into the subject's
    # left lane over local x=5..15.
    assert 5.0 < poly.bounds[0] < poly.bounds[2] < 15.0
    assert abs(poly.centroid.y) < 1.0
    assert poly.area < 2.0


def test_joining_region_following_on_curve_is_none():
    left_turn = synth.route(0, "left")
    b = synth.SceneBuilder(synth.build_cross_intersection_map())
    b.add_agent(left_turn, synth.constant_speed(6.0), 18.0)
    # Leader starts on the curved connector; the follower is 8 m behind on the
    # same curved approach lane.
    b.add_agent(left_turn, synth.constant_speed(6.0), 26.0)
    ctx = _ctx(b.build())
    assert _joining_for(ctx, 0, 1) is None


def test_joining_region_merge_from_before_merge_point():
    b = synth.SceneBuilder(synth.build_merge_map())
    b.add_agent(synth.merge_route(+1), synth.constant_speed(8.0), 0.0)
    b.add_agent(synth.merge_route(-1), synth.constant_speed(8.0), 0.0)
    scn = b.build()
    ctx = _ctx(scn)
    region = _joining_for(ctx, 0, 1)
    assert region is not None
    poly = Polygon(region)
    merge_local = synth.raw_to_local(scn, synth.merge_point())
    assert poly.bounds[0] < poly.bounds[2] < merge_local[0]
    assert merge_local[0] - poly.bounds[2] < 10.0
    assert poly.area < 2.0


def test_joining_region_following_front_car_already_past_merge_point():
    b = synth.SceneBuilder(synth.build_merge_map())
    # Follower is still on one approach lane; the leading car is already on
    # the shared lane past the merge point. The shared lane's two upstream
    # entry lanes are ambiguous, and the follower is on one of them, so this is
    # following rather than a join.
    b.add_agent(synth.merge_route(+1), synth.constant_speed(8.0), 30.0)
    b.add_agent(
        np.array([[10.0, 0.0], [30.0, 0.0]]),
        synth.constant_speed(8.0),
        15.0,
    )
    ctx = _ctx(b.build())
    assert _joining_for(ctx, 0, 1) is None


def test_joining_region_shallow_crossing_that_parts_is_none():
    scn = synth.crossing_two_vehicles()
    ctx = _ctx(scn)
    subject_route = np.array([[-40.0, 5.3], [40.0, -5.3]])
    opponent_route = np.array([[-40.0, -5.3], [40.0, 5.3]])
    # Same general heading but about 15 degrees apart: the body-width paths
    # overlap near the crossing and then separate, so this is not a join.
    assert regions.joining_region(ctx, 0, subject_route, 1, opponent_route) is None
    assert regions.crossing_region(ctx, 0, subject_route, 1, opponent_route) is not None


def test_crosswalk_region_only_swept_part_and_grazing_is_none():
    scn = synth.turn_with_crosswalk_pedestrian()
    ctx = _ctx(scn)
    route = regions.agent_routes(ctx, 0)[0].points
    crossed = []
    for cid in sorted(scn.map.crosswalks):
        region = regions.crosswalk_region(ctx, cid, 0, route)
        if region is not None:
            crossed.append(cid)
            poly = Polygon(region)
            cw = Polygon(np.asarray(scn.map.crosswalks[cid], dtype=np.float64))
            assert poly.difference(cw).area < 1e-4
            assert poly.area < cw.area - 0.5
            assert poly.area > 0.05
        else:
            assert regions.crosswalk_region(ctx, cid, 0, route) is None
    # The turning route goes through the entry (west) and exit (north)
    # crosswalks, not all four.
    assert len(crossed) == 2

    # A path whose body only clips a tiny corner of a crosswalk gives None.
    # Subject starts raw (-30, -1.75), so local y is raw y + 1.75.  The
    # right-lane centerline is local y=0 and the body half-width is 0.95.
    base_map = synth.build_two_lane_road_map()
    cw_poly = np.array(
        [[20.0, -0.81], [22.0, -0.81], [22.0, 1.19], [20.0, 1.19]],
        dtype=np.float32,
    )
    map_data = replace(base_map, crosswalks={7: cw_poly})
    b = synth.SceneBuilder(map_data)
    b.add_agent(
        np.array([[-30.0, -synth.OFFSET], [30.0, -synth.OFFSET]]),
        synth.constant_speed(5.0),
        0.0,
    )
    scn_g = b.build()
    ctx_g = _ctx(scn_g)
    route_g = regions.agent_routes(ctx_g, 0)[0].points
    assert regions.crosswalk_region(ctx_g, 7, 0, route_g) is None

    # A crosswalk actually crossed by the body is returned.
    crossed_poly = np.array(
        [[20.0, -2.75], [22.0, -2.75], [22.0, -0.75], [20.0, -0.75]],
        dtype=np.float32,
    )
    map_data2 = replace(base_map, crosswalks={8: crossed_poly})
    b2 = synth.SceneBuilder(map_data2)
    b2.add_agent(
        np.array([[-30.0, -synth.OFFSET], [30.0, -synth.OFFSET]]),
        synth.constant_speed(5.0),
        0.0,
    )
    scn_c = b2.build()
    ctx_c = _ctx(scn_c)
    route_c = regions.agent_routes(ctx_c, 0)[0].points
    reg_c = regions.crosswalk_region(ctx_c, 8, 0, route_c)
    assert reg_c is not None
    cw_local = Polygon(np.asarray(scn_c.map.crosswalks[8], dtype=np.float64))
    assert Polygon(reg_c).intersection(cw_local).area == pytest.approx(
        Polygon(reg_c).area, abs=1e-4
    )


def test_regions_do_not_trigger_no_path_overlap():
    cross = synth.crossing_two_vehicles()
    ctx = _ctx(cross)
    sr = regions.agent_routes(ctx, 0)[0].points
    orr = regions.agent_routes(ctx, 1)[0].points
    reg = regions.crossing_region(ctx, 0, sr, 1, orr)
    assert reg is not None
    a = evidence.assess_opponent(ctx, 0, 1, reg, subject_route=sr, opponent_route=orr)
    assert a.eligibility_rejection is not evidence.RejectionReason.NO_PATH_OVERLAP

    merge = synth.two_lane_merge()
    ctx_m = _ctx(merge)
    sm = regions.agent_routes(ctx_m, 0)[0].points
    om = regions.agent_routes(ctx_m, 1)[0].points
    reg_m = regions.joining_region(ctx_m, 0, sm, 1, om)
    assert reg_m is not None
    am = evidence.assess_opponent(ctx_m, 0, 1, reg_m, subject_route=sm, opponent_route=om)
    assert am.eligibility_rejection is not evidence.RejectionReason.NO_PATH_OVERLAP

    lc = synth.lane_change_with_trailing_vehicle()
    ctx_l = _ctx(lc)
    sl = regions.agent_routes(ctx_l, 0)[0].points
    ol = regions.agent_routes(ctx_l, 1)[0].points
    reg_l = regions.joining_region(ctx_l, 0, sl, 1, ol)
    assert reg_l is not None
    al = evidence.assess_opponent(ctx_l, 0, 1, reg_l, subject_route=sl, opponent_route=ol)
    assert al.eligibility_rejection is not evidence.RejectionReason.NO_PATH_OVERLAP

    turn = synth.turn_with_crosswalk_pedestrian()
    ctx_t = _ctx(turn)
    st = regions.agent_routes(ctx_t, 0)[0].points
    ot = regions.agent_routes(ctx_t, 1)[0].points
    cw_reg = regions.crosswalk_region(ctx_t, 101, 0, st)
    assert cw_reg is not None
    at = evidence.assess_opponent(ctx_t, 0, 1, cw_reg, subject_route=st, opponent_route=ot)
    assert at.eligibility_rejection is not evidence.RejectionReason.NO_PATH_OVERLAP


def test_brief_shared_road_is_a_join_even_if_the_paths_part_again():
    # Both enter the same 15 m of road from opposite sides and then part, as in
    # a roundabout; a crossing at 12 degrees never lines up.
    ctx = _ctx(synth.crossing_two_vehicles())
    from_left = np.array([[-20.0, 12.0], [-8.0, 4.0], [0, 0], [15, 0], [25.0, 8.0], [35.0, 20.0]])
    from_right = np.array([[-20.0, -12.0], [-8.0, -4.0], [0, 0], [15, 0], [45.0, 0.0]])
    region = regions.joining_region(ctx, 0, from_left, 1, from_right)
    assert region is not None
    assert -8.0 < region[:, 0].mean() < 2.0
    slope = np.tan(np.deg2rad(12.0))
    straight = np.array([[-40.0, 0.0], [40.0, 0.0]])
    oblique = np.array([[-40.0, -40.0 * slope], [40.0, 40.0 * slope]])
    assert regions.joining_region(ctx, 0, straight, 1, oblique) is None


@pytest.mark.data
def test_crossing_region_precheck_agrees_with_polygon_on_real_routes():
    """The necessary-condition shortcut must not change any real route-pair answer."""
    from womdmine.io.cache import cache_path, load_scenario

    shards = (0, 20)
    try:
        cache_path("training", shards[0])
    except ValueError:
        pytest.skip("WOMDMINE_DATA is not set")
    for shard in shards:
        if not cache_path("training", shard).exists():
            pytest.skip(f"training cache shard {shard:05d} not available")
    tested = 0
    rejected = 0
    overlapping = 0
    cfg = regions.DEFAULT_CONFIG
    original = regions._routes_could_overlap
    original_pair_sweeps = regions._pair_sweeps

    def full_pair_sweeps(ctx, subject, pts_s, opponent, pts_o, config):
        sweep_s, _ = regions._sweep_for_route(ctx, subject, pts_s, config)
        sweep_o, _ = regions._sweep_for_route(ctx, opponent, pts_o, config)
        return sweep_s, sweep_o

    try:
        for shard in shards:
            for idx in range(12):
                scenario = load_scenario("training", shard, idx)
                ctx = _ctx(scenario)
                routes = []
                for agent in range(len(scenario.agents.ids)):
                    for route in regions.agent_routes(ctx, agent):
                        if route.points.shape[0] >= 2:
                            routes.append((agent, route.points))
                if len(routes) < 2:
                    continue
                rng = np.random.default_rng(10000 + shard * 100 + idx)
                for _ in range(14):
                    i, j = rng.choice(len(routes), size=2, replace=False)
                    subject, pts_s = routes[int(i)]
                    opponent, pts_o = routes[int(j)]
                    if subject == opponent:
                        continue
                    pts_s = np.asarray(pts_s, dtype=np.float64)
                    pts_o = np.asarray(pts_o, dtype=np.float64)
                    pre = original(ctx, subject, pts_s, opponent, pts_o)
                    regions._routes_could_overlap = lambda *args: True
                    regions._pair_sweeps = full_pair_sweeps
                    try:
                        polygon_answer = regions._crossing_region(
                            ctx, subject, pts_s, opponent, pts_o, cfg
                        )
                    finally:
                        regions._routes_could_overlap = original
                        regions._pair_sweeps = original_pair_sweeps
                    fast_answer = regions._crossing_region(
                        ctx, subject, pts_s, opponent, pts_o, cfg
                    )
                    tested += 1
                    if not pre:
                        rejected += 1
                        assert polygon_answer is None
                    if polygon_answer is not None:
                        overlapping += 1
                        assert pre
                    if fast_answer is None or polygon_answer is None:
                        assert fast_answer is polygon_answer
                    else:
                        fast_poly = Polygon(fast_answer)
                        ref_poly = Polygon(polygon_answer)
                        assert fast_poly.symmetric_difference(ref_poly).area <= 1e-6
                        assert abs(fast_poly.area - ref_poly.area) <= 1e-6
    finally:
        regions._routes_could_overlap = original
        regions._pair_sweeps = original_pair_sweeps
    assert tested >= 200
    assert rejected >= 20
    assert overlapping >= 20
