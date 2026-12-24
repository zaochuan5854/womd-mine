"""Synthetic checks for merge sites and vehicle merges (maneuvers.merges)."""

from __future__ import annotations

import numpy as np
import pytest

from womomine import synth
from womomine.context import ScenarioContext
from womomine.maneuvers import merges
from womomine.maneuvers.merges import MergeKind, MergeStage
from womomine.types import AgentType, Lane, LaneNeighbor, LaneType, MapData


def _lane(
    lid: int,
    points: np.ndarray | list[list[float]],
    *,
    entry: list[int] | None = None,
    exit: list[int] | None = None,
    left: list[LaneNeighbor] | None = None,
    right: list[LaneNeighbor] | None = None,
    lane_type: LaneType = LaneType.SURFACE_STREET,
) -> Lane:
    return Lane(
        id=lid,
        type=lane_type,
        speed_limit_mps=11.0,
        interpolating=False,
        centerline=np.asarray(points, dtype=np.float32),
        entry_lanes=list(entry or []),
        exit_lanes=list(exit or []),
        left_neighbors=list(left or []),
        right_neighbors=list(right or []),
    )


def _map(lanes: dict[int, Lane]) -> MapData:
    return MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )


def _smooth(a: tuple[float, float], b: tuple[float, float], n: int = 21) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)
    sy = t * t * (3.0 - 2.0 * t)
    return np.stack([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * sy], axis=1)


def _parallel_connected_map(*, upstream: bool = False) -> MapData:
    lanes = {
        1: _lane(1, [[-30, 1.75], [10, 1.75]], entry=[0] if upstream else [], exit=[3]),
        2: _lane(2, [[-30, -1.75], [10, -1.75]], exit=[3]),
        3: _lane(3, [[10, 0], [50, 0]], entry=[1, 2], exit=[4]),
        4: _lane(4, [[50, 0], [70, 0]], entry=[3]),
    }
    if upstream:
        lanes[0] = _lane(0, [[-60, 1.75], [-30, 1.75]], exit=[1])
    return _map(lanes)


def _lane_end_map() -> MapData:
    ending = np.array([[-30, 1.75], [-10, 1.75], [0, 1.75], [10, 1.75]], dtype=np.float64)
    continuing = np.array([[-30, -1.75], [30, -1.75]], dtype=np.float64)
    return _map(
        {
            1: _lane(
                1,
                ending,
                right=[LaneNeighbor(2, 0, 3, 0, 1)],
            ),
            2: _lane(
                2,
                continuing,
                left=[LaneNeighbor(1, 0, 3, 0, 1)],
            ),
        }
    )


def _lane_end_route(start_x: float = 0.0) -> np.ndarray:
    parts = [np.array([[-30.0, 1.75], [start_x, 1.75]])]
    if start_x < 10.0:
        parts.append(_smooth((start_x, 1.75), (10.0, -1.75)))
    parts.append(np.array([[30.0, -1.75]]))
    return np.vstack(parts)


def _ctx(scenario):
    return ScenarioContext(scenario, load_signals=False)


def test_sites_include_connected_and_lane_end_and_exclude_short_split_return():
    scn = synth.two_lane_merge()
    sites = merges.find_merge_sites(_ctx(scn))
    assert len(sites) == 1
    assert sites[0].kind is MergeKind.CONNECTED
    assert sites[0].downstream_lane == 3
    assert sites[0].approach_lanes == (1, 2)

    builder = synth.SceneBuilder(_lane_end_map(), scenario_id="lane_end")
    builder.add_agent(np.array([[-5.0, -1.75], [30.0, -1.75]]), synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    sites = merges.find_merge_sites(_ctx(scn))
    assert len(sites) == 1
    assert sites[0].kind is MergeKind.LANE_END
    assert sites[0].downstream_lane == 2
    assert sites[0].approach_lanes == (1,)

    # A lane briefly split into two short branches and rejoined is a map
    # artefact, not a merge.
    split_map = _map(
        {
            0: _lane(0, [[-30, 0], [0, 0]], exit=[1, 2]),
            1: _lane(1, [[0, 1.75], [10, 1.75]], entry=[0], exit=[3]),
            2: _lane(2, [[0, -1.75], [10, -1.75]], entry=[0], exit=[3]),
            3: _lane(3, [[10, 0], [30, 0]], entry=[1, 2], exit=[4]),
            4: _lane(4, [[30, 0], [50, 0]], entry=[3]),
        }
    )
    builder = synth.SceneBuilder(split_map, scenario_id="split_return")
    builder.add_agent([[-20, 0], [40, 0]], synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    ctx = _ctx(scn)
    assert ctx.lane_graph.merge_points()  # the raw graph still offers it
    assert merges.find_merge_sites(ctx) == []


def test_intersection_and_turn_connector_merges_are_excluded():
    scn = synth.crossing_two_vehicles()
    ctx = _ctx(scn)
    assert merges.find_merge_sites(ctx) == []

    # Straight approaches whose downstream lane starts outside a junction, but
    # one approach is fed by a curved (turn) lane.
    curved_upstream = np.array(
        [[-50.0, -20.0], [-35.0, -20.0], [-24.0, -15.0], [-20.0, -8.0], [-20.0, 0.0]]
    )
    turn_map = _map(
        {
            1: _lane(1, curved_upstream, exit=[2]),
            2: _lane(2, [[-20, 0], [10, 0]], entry=[1], exit=[4]),
            3: _lane(3, [[-20, 3.5], [10, 3.5]], exit=[4]),
            4: _lane(4, [[10, 1.75], [30, 1.75]], entry=[2, 3], exit=[5]),
            5: _lane(5, [[30, 1.75], [50, 1.75]], entry=[4]),
        }
    )
    builder = synth.SceneBuilder(turn_map, scenario_id="upstream_turn")
    builder.add_agent([[0.0, 0.0], [40.0, 0.0]], synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    ctx = _ctx(scn)
    assert ctx.lane_graph.merge_points()
    assert merges.find_merge_sites(ctx) == []


def test_both_merge_kinds_are_completed_and_extend_route():
    scn = synth.two_lane_merge()
    ctx = _ctx(scn)
    m0 = merges.find_merges(ctx, 0)
    m1 = merges.find_merges(ctx, 1)
    assert len(m0) == 1 and len(m1) == 1
    assert m0[0].approach_lane == 1
    assert m1[0].approach_lane == 2
    assert m0[0].site.kind is MergeKind.CONNECTED
    assert m0[0].stage is MergeStage.COMPLETED
    assert m0[0].t_merge is not None and m0[0].t_merge > m0[0].t_first
    assert not m0[0].entered_by_lane_change
    assert m0[0].doubts == ()
    assert m0[0].route.ndim == 2 and m0[0].route.shape[1] == 2
    assert len(m0[0].route) > 2

    builder = synth.SceneBuilder(_lane_end_map(), scenario_id="lane_end_late")
    builder.add_agent(_lane_end_route(0.0), synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    ctx = _ctx(scn)
    m = merges.find_merges(ctx, 0)
    assert len(m) == 1
    assert m[0].site.kind is MergeKind.LANE_END
    assert m[0].approach_lane == 1
    assert m[0].stage is MergeStage.COMPLETED
    assert m[0].t_merge is not None
    assert not m[0].entered_by_lane_change
    assert m[0].doubts == ()


def test_vehicle_without_observed_approach_is_not_returned():
    # Starts already on the continuing lane and passes the merge point.
    builder = synth.SceneBuilder(_lane_end_map(), scenario_id="no_approach")
    builder.add_agent(np.array([[-5.0, -1.75], [30.0, -1.75]]), synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    assert merges.find_merges(_ctx(scn), 0) == []

    # Same for a shared-successor merge: starts on the downstream lane.
    builder = synth.SceneBuilder(_parallel_connected_map(), scenario_id="downstream_only")
    builder.add_agent(np.array([[12.0, 0.0], [60.0, 0.0]]), synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    assert merges.find_merges(_ctx(scn), 0) == []


def test_upstream_vehicle_follows_connections_to_its_approach_lane():
    route = np.vstack(
        [
            np.array([[-50.0, 1.75], [-30.0, 1.75]]),
            _smooth((-30.0, 1.75), (10.0, 1.75), 5),
            _smooth((10.0, 1.75), (15.0, 0.0), 11),
            np.array([[70.0, 0.0]]),
        ]
    )
    builder = synth.SceneBuilder(_parallel_connected_map(upstream=True), scenario_id="up")
    builder.add_agent(route, synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    ctx = _ctx(scn)
    m = merges.find_merges(ctx, 0)
    assert len(m) == 1
    assert m[0].approach_lane == 1
    assert m[0].t_first > 0  # first observed on the approach, not on lane 0
    assert m[0].stage is MergeStage.COMPLETED
    assert not m[0].entered_by_lane_change
    assert m[0].doubts == ()


def test_recent_lane_change_into_other_approach_uses_last_approach_lane():
    route = np.vstack(
        [
            np.array([[-25.0, 1.75], [-5.0, 1.75]]),
            _smooth((-5.0, 1.75), (5.0, -1.75)),
            np.array([[5.0, -1.75], [10.0, -1.75]]),
            _smooth((10.0, -1.75), (15.0, 0.0), 11),
            np.array([[70.0, 0.0]]),
        ]
    )
    builder = synth.SceneBuilder(_parallel_connected_map(), scenario_id="changed_approach")
    builder.add_agent(route, synth.constant_speed(8.0), 5.0)
    scn = builder.build()
    ctx = _ctx(scn)
    m = merges.find_merges(ctx, 0)
    assert len(m) == 1
    assert m[0].approach_lane == 2
    assert m[0].t_first > 0
    assert m[0].entered_by_lane_change
    assert m[0].stage is MergeStage.COMPLETED
    assert m[0].doubts == ()


def test_observation_ending_on_approach_and_stopped_vehicle_are_in_progress():
    valid = np.ones(91, dtype=bool)
    valid[20:] = False
    builder = synth.SceneBuilder(synth.build_merge_map(), scenario_id="cut")
    builder.add_agent(synth.merge_route(+1), synth.constant_speed(8.0), 8.0, valid=valid)
    scn = builder.build()
    ctx = _ctx(scn)
    m = merges.find_merges(ctx, 0)
    assert len(m) == 1
    assert m[0].stage is MergeStage.IN_PROGRESS
    assert m[0].t_merge is None
    assert m[0].approach_lane == 1
    # Route extends along the downstream lane to its end (raw x=ARM_LENGTH).
    down_end = ctx.lane_graph.point_at(
        m[0].site.downstream_lane,
        ctx.lane_graph._get_geom(m[0].site.downstream_lane).total_len,
    )[0]
    assert np.linalg.norm(m[0].route[-1] - down_end) < 1e-3

    builder = synth.SceneBuilder(synth.build_merge_map(), scenario_id="stopped")
    builder.add_agent(synth.merge_route(-1), synth.stop_and_wait(6.0, 2.0), 0.0)
    scn = builder.build()
    ctx = _ctx(scn)
    m = merges.find_merges(ctx, 0)
    assert len(m) == 1
    assert m[0].stage is MergeStage.IN_PROGRESS
    assert m[0].t_merge is None
    assert m[0].approach_lane == 2
    assert m[0].doubts == ()


def test_voluntary_early_lane_change_into_adjacent_continuing_lane_is_excluded():
    route = np.vstack(
        [
            np.array([[-30.0, 1.75], [-15.0, 1.75]]),
            _smooth((-15.0, 1.75), (-5.0, -1.75)),
            np.array([[30.0, -1.75]]),
        ]
    )
    builder = synth.SceneBuilder(_lane_end_map(), scenario_id="early_change")
    builder.add_agent(route, synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    assert merges.find_merges(_ctx(scn), 0) == []


def test_narrowly_early_lane_end_entry_is_returned_with_doubt():
    route = np.vstack(
        [
            np.array([[-30.0, 1.75], [-8.0, 1.75]]),
            _smooth((-8.0, 1.75), (2.0, -1.75)),
            np.array([[30.0, -1.75]]),
        ]
    )
    builder = synth.SceneBuilder(_lane_end_map(), scenario_id="slightly_early")
    builder.add_agent(route, synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    m = merges.find_merges(_ctx(scn), 0)
    assert len(m) == 1
    assert m[0].stage is MergeStage.COMPLETED
    assert "entered_downstream_early" in m[0].doubts
    # differential check: a clearly late merge has no doubts
    builder = synth.SceneBuilder(_lane_end_map(), scenario_id="late")
    builder.add_agent(_lane_end_route(0.0), synth.constant_speed(8.0), 0.0)
    scn = builder.build()
    assert merges.find_merges(_ctx(scn), 0)[0].doubts == ()


def test_non_vehicle_and_out_of_range():
    builder = synth.SceneBuilder(synth.build_merge_map(), scenario_id="ped")
    builder.add_agent(
        synth.merge_route(+1),
        synth.constant_speed(2.0),
        0.0,
        agent_type=AgentType.PEDESTRIAN,
    )
    scn = builder.build()
    ctx = _ctx(scn)
    assert merges.find_merges(ctx, 0) == []
    with pytest.raises(IndexError):
        merges.find_merges(ctx, 99)


def test_crossing_vehicle_perpendicular_to_approach_is_not_a_merge():
    # Drives across the merge map perpendicular to the merge lanes near the site.
    builder = synth.SceneBuilder(synth.build_merge_map(), scenario_id="crossing")
    builder.add_agent(
        np.array([[-20.0, 8.0], [30.0, 8.0]]),
        synth.constant_speed(8.0),
        0.0,
    )
    scn = builder.build()
    assert merges.find_merges(_ctx(scn), 0) == []


def _long_lane_end_map() -> MapData:
    ending = np.array([[-200, 1.75], [10, 1.75]], dtype=np.float64)
    continuing = np.array([[-200, -1.75], [30, -1.75]], dtype=np.float64)
    return _map(
        {
            1: _lane(1, ending, right=[LaneNeighbor(2, 0, 1, 0, 1)]),
            2: _lane(2, continuing, left=[LaneNeighbor(1, 0, 1, 0, 1)]),
        }
    )


def test_observation_ending_far_before_merge_is_dropped_or_doubtful():
    route = _lane_end_route(0.0)
    # Very far upstream at the end of observation: clearly outside the merge.
    far_route = np.vstack([[[-150.0, 1.75]], route])
    valid = np.ones(91, dtype=bool)
    valid[20:] = False
    builder = synth.SceneBuilder(_long_lane_end_map(), scenario_id="very_far")
    builder.add_agent(far_route, synth.constant_speed(8.0), 0.0, valid=valid)
    scn = builder.build()
    assert merges.find_merges(_ctx(scn), 0) == []

    # ~55 m upstream at the end of observation: borderline, kept with a doubt.
    near_route = np.vstack([[[-60.0, 1.75]], route])
    builder = synth.SceneBuilder(_long_lane_end_map(), scenario_id="somewhat_far")
    builder.add_agent(near_route, synth.constant_speed(8.0), 0.0, valid=valid)
    scn = builder.build()
    m = merges.find_merges(_ctx(scn), 0)
    assert len(m) == 1
    assert m[0].stage is MergeStage.IN_PROGRESS
    assert "ended_far_before_merge" in m[0].doubts
