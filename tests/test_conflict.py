from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from womdmine import conflict, synth


@dataclass
class CandidatePathLite:
    points: np.ndarray
    lane_ids: list[int]
    source: str = "lane"


def _left_turn_path_from_stop_line(scn) -> np.ndarray:
    route = synth.Path(synth.route(0, "left"))
    ss = np.linspace(25.0, route.length, 40)
    xy, _ = route.sample(ss)
    return xy - np.asarray(scn.origin[:2], dtype=np.float64)


def test_crossing_two_vehicles_analytic_geometry():
    scn = synth.crossing_two_vehicles()
    res = conflict.find_conflicts(scn, 0)
    assert len(res) == 1
    c = res[0]
    assert c.subject == 0 and c.opponent == 1
    assert c.kind is conflict.ConflictKind.CROSSING
    assert c.realized is True
    assert c.first == "opponent"

    # Conflict region is the 1.9 m x 1.9 m square around the exact conflict point.
    poly = Polygon(c.region)
    cp_local = synth.raw_to_local(scn, synth.crossing_conflict_point())
    w = 1.9
    assert poly.area == pytest.approx(w * w, rel=1e-5)
    expected_square = Polygon(
        [
            cp_local + [w / 2, w / 2],
            cp_local + [-w / 2, w / 2],
            cp_local + [-w / 2, -w / 2],
            cp_local + [w / 2, -w / 2],
        ]
    )
    assert poly.symmetric_difference(expected_square).area < 1e-3
    assert poly.contains(Point(cp_local))

    # Analytic body enter/exit using box length 4.5 m and the square above.
    half_l = 2.25
    # Subject starts at raw x=-30, speed 8 m/s, moving +x through square x in [cp-0.95, cp+0.95].
    start_s = -30.0
    start_o = -30.0
    enter_s_t = (synth.crossing_conflict_point()[0] - w / 2 - half_l - start_s) / 8.0
    exit_s_t = (synth.crossing_conflict_point()[0] + w / 2 + half_l - start_s) / 8.0
    enter_o_t = (synth.crossing_conflict_point()[1] - w / 2 - half_l - start_o) / 9.0
    exit_o_t = (synth.crossing_conflict_point()[1] + w / 2 + half_l - start_o) / 9.0
    assert c.subject_enter == pytest.approx(enter_s_t * 10.0, abs=0.02)
    assert c.subject_exit == pytest.approx(exit_s_t * 10.0, abs=0.02)
    assert c.opponent_enter == pytest.approx(enter_o_t * 10.0, abs=0.02)
    assert c.opponent_exit == pytest.approx(exit_o_t * 10.0, abs=0.02)
    assert c.pet == pytest.approx((enter_s_t - exit_o_t), abs=0.01)
    assert c.pet is not None and c.pet > 0.0


@pytest.mark.parametrize(
    ("scene_name", "expected_first", "expected_pet_sign"),
    [
        ("left_turn_waits_for_oncoming", "opponent", 1),
        ("left_turn_passes_first", "subject", 1),
    ],
)
def test_left_turn_scenes_against_analytic_passage(scene_name, expected_first, expected_pet_sign):
    scn = synth.PREBUILT[scene_name]()
    res = conflict.find_conflicts(scn, 0)
    assert len(res) == 1
    c = res[0]
    assert c.kind is conflict.ConflictKind.CROSSING
    assert c.realized is True
    assert c.first == expected_first

    cp = synth.left_turn_conflict_point()
    if scene_name == "left_turn_waits_for_oncoming":
        subj_plan = synth.stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0)
        subj_s0 = 16.0
    else:
        subj_plan = synth.constant_speed(7.0)
        subj_s0 = 14.0
    t_subj, d_s = synth.passage_time(synth.route(0, "left"), subj_plan, subj_s0, cp)
    t_opp, d_o = synth.passage_time(
        synth.route(2, "straight"), synth.constant_speed(7.0 if scene_name == "left_turn_passes_first" else 8.0), 0.0, cp
    )
    assert d_s < 0.01 and d_o < 0.01
    assert t_subj is not None and t_opp is not None
    # Body enter/exit bracket the analytic center passage at the conflict point.
    assert c.subject_enter is not None and c.subject_exit is not None
    assert c.opponent_enter is not None and c.opponent_exit is not None
    assert c.subject_enter < t_subj * 10.0 < c.subject_exit
    assert c.opponent_enter < t_opp * 10.0 < c.opponent_exit
    # PET is exactly the gap between the first exit and the second enter.
    if expected_first == "opponent":
        assert c.opponent_exit < c.subject_enter
        assert c.pet == pytest.approx((c.subject_enter - c.opponent_exit) * 0.1, abs=1e-9)
    else:
        assert c.subject_exit < c.opponent_enter
        assert c.pet == pytest.approx((c.opponent_enter - c.subject_exit) * 0.1, abs=1e-9)
    assert expected_pet_sign * (c.pet if c.pet is not None else 0.0) > 0
    poly = Polygon(c.region)
    assert poly.contains(Point(synth.raw_to_local(scn, cp)))


def test_waits_until_end_realized_false_with_paths():
    scn = synth.waits_until_end()
    assert conflict.find_conflicts(scn, 0) == []
    path_pts = _left_turn_path_from_stop_line(scn)

    def provider(agent: int, t: int):
        if agent == 0:
            return [CandidatePathLite(points=path_pts, lane_ids=[], source="lane")]
        return []

    res = conflict.find_conflicts(scn, 0, paths=provider)
    assert len(res) == 1
    c = res[0]
    assert c.kind is conflict.ConflictKind.CROSSING
    assert c.realized is False
    assert c.first == "opponent"
    assert c.subject_enter is None and c.subject_exit is None
    assert c.opponent_enter is not None and c.opponent_exit is not None
    assert c.pet is None
    cp = synth.left_turn_conflict_point()
    t_opp, d = synth.passage_time(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0, cp)
    assert d < 1e-6 and t_opp is not None
    assert c.opponent_enter < t_opp * 10.0 < c.opponent_exit
    assert Polygon(c.region).contains(Point(synth.raw_to_local(scn, cp)))


def test_following_same_lane_kind_and_analytic_region():
    scn = synth.following_same_lane()
    res = conflict.find_conflicts(scn, 0)
    assert len(res) == 1
    c = res[0]
    assert c.kind is conflict.ConflictKind.FOLLOWING
    assert c.first == "opponent"
    assert c.subject_enter is not None and c.opponent_exit is not None
    # The region is restricted to a short slice at the first shared point
    # (leader's initial rear x=12.75 local), one config slice long.
    poly = Polygon(c.region)
    slice_len = conflict.DEFAULT_CONFIG.same_path_region_length_m
    minx, miny, maxx, maxy = poly.bounds
    assert maxx - minx == pytest.approx(slice_len, abs=0.02)
    assert maxy - miny == pytest.approx(1.9, rel=1e-3)
    assert minx == pytest.approx(12.75, abs=0.02)
    # PET is rear-clears-slice to next front-arrives; with a 1 s-ish gap it
    # is positive rather than the old -7 s over the whole lane.
    assert c.pet == pytest.approx((c.subject_enter - c.opponent_exit) * 0.1, abs=1e-9)
    assert c.pet is not None and c.pet > 0.0
    assert c.opponent_exit is not None and c.opponent_exit < 5.0


def test_oncoming_pass_no_conflict():
    scn = synth.oncoming_pass_no_conflict()
    assert conflict.find_conflicts(scn, 0) == []


def test_two_lane_merge_kind_first_and_pet():
    scn = synth.two_lane_merge()
    res = conflict.find_conflicts(scn, 0)
    assert len(res) == 1
    c = res[0]
    assert c.kind is conflict.ConflictKind.MERGING
    assert c.realized is True
    assert c.first == "subject"
    mp = synth.merge_point()
    t0, d0 = synth.passage_time(synth.merge_route(+1), synth.constant_speed(8.0), 8.0, mp)
    t1, d1 = synth.passage_time(synth.merge_route(-1), synth.constant_speed(8.0), 0.0, mp)
    assert d0 < 1e-6 and d1 < 1e-6 and t0 is not None and t1 is not None
    assert t0 < t1
    assert c.subject_enter is not None and c.subject_exit is not None
    assert c.opponent_enter is not None and c.opponent_exit is not None
    assert c.subject_enter < t0 * 10.0 < c.subject_exit
    assert c.opponent_enter < t1 * 10.0 < c.opponent_exit
    # Restricted region: PET is positive headway between leader rear and
    # follower front at the merge point (not the huge shared lane).
    assert c.pet == pytest.approx((c.opponent_enter - c.subject_exit) * 0.1, abs=1e-9)
    assert c.pet is not None and c.pet > 0.0
    assert Polygon(c.region).area < 5.0
    assert Polygon(c.region).contains(Point(synth.raw_to_local(scn, mp)))


def test_lane_change_with_trailing_vehicle_merging_and_conflict_point():
    scn = synth.lane_change_with_trailing_vehicle()
    res = conflict.find_conflicts(scn, 0)
    assert len(res) == 1
    c = res[0]
    assert c.kind is conflict.ConflictKind.MERGING
    assert c.first == "subject"
    cp = synth.lane_change_conflict_point()
    trailing_path = np.array([[-synth.ARM_LENGTH, +synth.OFFSET], [synth.ARM_LENGTH, +synth.OFFSET]])
    t_subj, d_subj = synth.passage_time(
        synth.lane_change_route(), synth.constant_speed(8.0), 15.0, cp
    )
    t_trail, d_trail = synth.passage_time(trailing_path, synth.constant_speed(9.0), 5.0, cp)
    assert d_subj < 1e-6 and d_trail < 1e-6
    assert t_subj is not None and t_trail is not None and t_subj < t_trail
    assert c.subject_enter is not None and c.subject_enter < t_subj * 10.0
    assert c.opponent_enter is not None and c.opponent_enter < t_trail * 10.0
    assert Polygon(c.region).contains(Point(synth.raw_to_local(scn, cp)))


def test_turn_with_crosswalk_pedestrian_crossing():
    scn = synth.turn_with_crosswalk_pedestrian()
    res = conflict.find_conflicts(scn, 0)
    assert len(res) == 1
    c = res[0]
    assert c.kind is conflict.ConflictKind.CROSSING
    assert c.first == "opponent"
    cp = synth.turn_crosswalk_conflict_point()
    t_subj, d_s = synth.passage_time(
        synth.route(0, "left"), synth.constant_speed(6.0), 8.0, cp
    )
    ped_path = np.array(
        [[-synth.OFFSET - synth.LANE_WIDTH / 2, synth.CROSSWALK_MID],
         [synth.OFFSET + synth.LANE_WIDTH / 2, synth.CROSSWALK_MID]]
    )
    t_ped, d_p = synth.passage_time(ped_path, synth.constant_speed(1.2), 0.0, cp)
    assert d_s < 0.01 and d_p < 1e-6
    assert t_ped is not None and t_subj is not None and t_ped < t_subj
    assert c.opponent_enter is not None and c.opponent_enter < t_ped * 10.0
    assert c.subject_enter is not None and c.subject_enter < t_subj * 10.0
    assert c.pet == pytest.approx((c.subject_enter - c.opponent_exit) * 0.1, abs=1e-9)
    assert c.pet is not None and c.pet < 0.0
    assert Polygon(c.region).contains(Point(synth.raw_to_local(scn, cp)))


def test_all_prebuilt_scenes_smoke():
    for fn in synth.PREBUILT.values():
        scn = fn()
        res = conflict.find_conflicts(scn, 0)
        for c in res:
            assert isinstance(c.kind, conflict.ConflictKind)
            assert isinstance(c.region, np.ndarray) and c.region.ndim == 2 and c.region.shape[1] == 2
            assert Polygon(c.region).area > 0
            if c.pet is not None and c.realized:
                assert np.isfinite(c.pet)


def test_boxes_just_before_touching_are_not_conflict_but_touching_into_is():
    # 0.05 m^2 minimum realized region area: grazing contacts below it are
    # dropped, while a clear overlap is kept.
    for separation, expect_conflict in ((1.9005, False), (1.8995, False), (1.82, True)):
        b = synth.SceneBuilder(synth.build_cross_intersection_map())
        b.add_agent(np.array([[-30.0, 0.0], [30.0, 0.0]]), synth.constant_speed(5.0), 0.0)
        b.add_agent(
            np.array([[30.0, separation], [-30.0, separation]]),
            synth.constant_speed(5.0),
            0.0,
        )
        scn = b.build()
        res = conflict.find_conflicts(scn, 0)
        if expect_conflict:
            assert len(res) == 1
            assert res[0].kind is conflict.ConflictKind.ONCOMING
        else:
            assert res == []


def test_passing_stopped_vehicle_beside_path_is_not_conflict():
    b = synth.SceneBuilder(synth.build_cross_intersection_map())
    b.add_agent(np.array([[-30.0, 0.0], [30.0, 0.0]]), synth.constant_speed(6.0), 0.0)
    b.add_agent(
        np.array([[-5.0, 3.5], [25.0, 3.5]]),
        synth.constant_speed(0.0),
        0.0,
    )
    scn = b.build()
    assert conflict.find_conflicts(scn, 0) == []


def test_short_gap_interpolated_and_long_gap_not_bridged():
    scn = synth.crossing_two_vehicles()
    baseline = conflict.find_conflicts(scn, 0)[0]

    valid_short = scn.agents.valid.copy()
    valid_short[0, 38:43] = False  # 0.5 s gap for the subject inside the conflict
    scn_short = replace(scn, agents=replace(scn.agents, valid=valid_short))
    short_res = conflict.find_conflicts(scn_short, 0)
    assert len(short_res) == 1
    c_short = short_res[0]
    assert c_short.kind is baseline.kind and c_short.first == baseline.first
    assert c_short.subject_enter == pytest.approx(baseline.subject_enter, abs=0.25)
    assert c_short.subject_exit == pytest.approx(baseline.subject_exit, abs=0.25)

    valid_long = scn.agents.valid.copy()
    valid_long[0, 35:46] = False  # 1.1 s gap: must not be bridged
    scn_long = replace(scn, agents=replace(scn.agents, valid=valid_long))
    assert conflict.find_conflicts(scn_long, 0) == []


def test_lane_tracks_and_graph_contract_and_confidence():
    from womdmine import lanes

    for scene_name, expected in (
        ("following_same_lane", conflict.ConflictKind.FOLLOWING),
        ("two_lane_merge", conflict.ConflictKind.MERGING),
        ("lane_change_with_trailing_vehicle", conflict.ConflictKind.MERGING),
    ):
        scn = synth.PREBUILT[scene_name]()
        graph = lanes.LaneGraph(scn.map)
        tracks: dict[int, object] = {}

        def provider(idx: int, scn=scn, graph=graph, tracks=tracks):
            if idx not in tracks:
                tracks[idx] = lanes.match_lanes(scn, idx, graph=graph)
            return tracks[idx]

        res = conflict.find_conflicts(
            scn, 0, lane_tracks=provider, graph=graph
        )
        assert len(res) == 1
        c = res[0]
        assert c.kind is expected
        assert c.kind_confident is True
        assert c.subject_path_lanes is None
        assert c.opponent_path_lanes is None
        assert c.path_ambiguous is False
    # Without lane information, the synthetic leader is already inside at t=0,
    # so there is no observed past; the flag records that uncertainty.
    scn = synth.following_same_lane()
    c = conflict.find_conflicts(scn, 0)[0]
    assert c.kind is conflict.ConflictKind.FOLLOWING
    assert c.kind_confident is False


def test_potential_conflict_records_candidate_lanes_and_ambiguity():
    scn = synth.waits_until_end()
    path_pts = _left_turn_path_from_stop_line(scn)

    def provider(agent: int, t: int):
        if agent == 0:
            return [
                CandidatePathLite(points=path_pts, lane_ids=[10, 11], source="lane"),
                CandidatePathLite(points=path_pts, lane_ids=[10, 12], source="lane"),
            ]
        return []

    res = conflict.find_conflicts(scn, 0, paths=provider)
    assert len(res) == 1
    c = res[0]
    assert c.realized is False
    assert c.path_ambiguous is True
    assert c.subject_path_lanes in ([10, 11], [10, 12])
    assert c.opponent_path_lanes is None
    assert isinstance(c.kind_confident, bool)


def test_implausible_candidate_path_is_ignored():
    # A candidate whose lane projection jumps laterally by several metres from
    # the last observed position is not treated as a continuation.
    scn = synth.waits_until_end()
    path_pts = _left_turn_path_from_stop_line(scn)
    last_valid = np.flatnonzero(scn.agents.valid[0])[-1]
    last_xy = np.asarray(scn.agents.xy[0, last_valid], dtype=np.float64)
    bad_pts = path_pts.copy()
    bad_pts -= bad_pts[0]
    bad_pts += last_xy + np.array([0.0, 6.0])

    def provider(agent: int, t: int):
        if agent == 0:
            return [CandidatePathLite(points=bad_pts, lane_ids=[10], source="lane")]
        return []

    assert conflict.find_conflicts(scn, 0, paths=provider) == []
