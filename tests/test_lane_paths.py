import numpy as np
import pytest

from womdmine import synth
from womdmine.context import ScenarioContext
from womdmine.lane_paths import lane_path, path_beside
from womdmine.types import Lane, LaneType, MapData


def _lane(
    lid: int,
    points,
    *,
    entry=(),
    exit_=(),
    left=(),
    right=(),
) -> Lane:
    return Lane(
        lid,
        LaneType.SURFACE_STREET,
        11.0,
        False,
        np.asarray(points, dtype=np.float32),
        list(entry),
        list(exit_),
        list(left),
        list(right),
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


def _ctx(m: MapData, path=None) -> ScenarioContext:
    # Start the SDC at (0, 0) so the scenario-local frame equals map coords.
    b = synth.SceneBuilder(m, scenario_id="lane_paths")
    if path is None:
        path = np.array([[0.0, 0.0], [1.0, 0.0]])
    b.add_agent(path, 0.0, 0.0)
    return ScenarioContext(b.build(), load_signals=False)


def test_connected_lane_pieces_join_into_one_continuous_path():
    lanes = {
        10: _lane(10, [[-30.0, 0.0], [-10.0, 0.0]], exit_=[20]),
        20: _lane(20, [[-10.0, 0.0], [10.0, 0.0]], entry=[10], exit_=[30]),
        30: _lane(30, [[10.0, 0.0], [30.0, 0.0]], entry=[20]),
    }
    ctx = _ctx(_map(lanes))
    path = lane_path(ctx, 20)
    assert path.lane_ids == (10, 20, 30)
    assert path.lane_start_s == pytest.approx((0.0, 20.0, 40.0), abs=1e-4)
    # A point on the middle piece projects continuously; its offset is lateral.
    s, d = path.locate(np.array([0.0, 0.0]))
    assert s == pytest.approx(30.0, abs=1e-4)
    assert d == pytest.approx(0.0, abs=1e-4)
    s, d = path.locate(np.array([-10.0, 1.2]))
    assert s == pytest.approx(20.0, abs=1e-4)
    assert d == pytest.approx(1.2, abs=1e-4)
    assert path.lane_at(5.0) == 10
    assert path.lane_at(20.0) == 20
    assert path.lane_at(45.0) == 30


def test_locate_is_nan_beyond_either_path_end():
    lanes = {
        1: _lane(1, [[-10.0, 0.0], [10.0, 0.0]]),
    }
    ctx = _ctx(_map(lanes))
    path = lane_path(ctx, 1)
    for pt in ([-11.0, 0.0], [11.0, 0.0], [-10.5, 2.0], [10.5, -2.0]):
        s, d = path.locate(np.asarray(pt))
        assert np.isnan(s) and np.isnan(d)
    # Beside the path (not beyond either end) the lateral offset is finite.
    s, d = path.locate(np.array([0.0, 2.5]))
    assert s == pytest.approx(10.0, abs=1e-4)
    assert d == pytest.approx(2.5, abs=1e-4)


def test_fork_branch_follows_the_trajectory_branch():
    lanes = {
        1: _lane(1, [[-20.0, 0.0], [0.0, 0.0]], exit_=[2, 3]),
        2: _lane(2, [[0.0, 0.0], [20.0, 0.0]], entry=[1]),
        3: _lane(3, [[0.0, 0.0], [5.0, 0.5], [10.0, 2.0], [20.0, 3.5]], entry=[1]),
    }
    ctx = _ctx(_map(lanes))
    straight_follow = np.array([[-15.0, 0.0], [0.0, 0.0], [15.0, 0.0]])
    left_follow = np.array([[-15.0, 0.0], [1.0, 0.1], [10.0, 2.0], [15.0, 2.8]])
    assert lane_path(ctx, 1, follow=straight_follow).lane_ids == (1, 2)
    assert lane_path(ctx, 1, follow=left_follow).lane_ids == (1, 3)
    # Without a follow the straighter branch is taken.
    assert lane_path(ctx, 1).lane_ids == (1, 2)


def test_beside_range_opens_and_ends_at_plain_road_ends():
    ctx = _ctx(synth.build_two_lane_road_map())
    base = lane_path(ctx, 1)
    beside = path_beside(ctx, base, 30.0, "right")
    assert beside is not None
    assert beside.path.lane_ids == (2,)
    assert beside.separation_m == pytest.approx(synth.LANE_WIDTH, abs=0.05)
    assert beside.s_from == pytest.approx(0.0, abs=1e-4)
    assert beside.s_to == pytest.approx(60.0, abs=0.1)
    assert beside.from_reason == "opens"
    assert beside.to_reason == "ends"
    assert path_beside(ctx, base, 30.0, "left") is None


def test_beside_range_starts_at_fork_and_ends_at_join():
    # Fork: parent 1 splits into straight 2 and branching-left 3.
    fork_map = _map(
        {
            1: _lane(1, [[-20.0, 0.0], [0.0, 0.0]], exit_=[2, 3]),
            2: _lane(2, [[0.0, 0.0], [20.0, 0.0]], entry=[1]),
            3: _lane(3, [[0.0, 0.0], [5.0, 0.5], [10.0, 2.0], [20.0, 3.5]], entry=[1]),
        }
    )
    ctx = _ctx(fork_map)
    follow = np.array([[-15.0, 0.0], [0.0, 0.0], [15.0, 0.0]])
    base = lane_path(ctx, 1, follow=follow)
    assert base.lane_ids == (1, 2)
    beside = path_beside(ctx, base, 30.0, "left", follow=follow)
    assert beside is not None
    assert 3 in beside.path.lane_ids
    assert beside.s_from == pytest.approx(20.0, abs=0.05)
    assert beside.s_from <= 30.0 < beside.s_to
    assert beside.from_reason == "fork"
    assert beside.to_reason == "ends"

    # Join: two approach lanes meet into one lane 3.
    merge_ctx = _ctx(synth.build_merge_map())
    base_merge = lane_path(merge_ctx, 2)
    assert base_merge.lane_ids == (2, 3)
    beside_merge = path_beside(merge_ctx, base_merge, 10.0, "left")
    assert beside_merge is not None
    assert beside_merge.path.lane_ids == (1, 3)
    assert beside_merge.to_reason == "join"
    assert beside_merge.s_to == pytest.approx(base_merge.lane_start_s[1], abs=0.05)


def test_beside_range_is_horizon_when_path_is_cut_while_still_separate():
    # Five lanes in a row, 20 m each.  The path takes whole lanes until the
    # requested 10 m is covered, so lanes 1 and 5 stay outside.
    lanes: dict[int, Lane] = {}
    n = 5
    for i in range(1, n + 1):
        x0 = -50.0 + 20.0 * (i - 1)
        x1 = x0 + 20.0
        for offset, y in ((0, 0.0), (10, 3.5)):
            lanes[offset + i] = _lane(
                offset + i,
                [[x0, y], [x1, y]],
                entry=[] if i == 1 else [offset + i - 1],
                exit_=[] if i == n else [offset + i + 1],
            )
    ctx = _ctx(_map(lanes))
    base = lane_path(ctx, 3, back_m=10.0, ahead_m=10.0)
    assert base.lane_ids == (2, 3, 4)
    beside = path_beside(ctx, base, 30.0, "left")
    assert beside is not None
    assert beside.s_from == pytest.approx(0.0, abs=1e-4)
    assert beside.s_to == pytest.approx(60.0, abs=1e-4)
    assert beside.from_reason == "horizon"
    assert beside.to_reason == "horizon"


def test_opposite_direction_lane_is_not_returned_as_beside():
    lanes = {
        1: _lane(1, [[-20.0, 0.0], [20.0, 0.0]]),
        2: _lane(2, [[20.0, 3.5], [-20.0, 3.5]]),  # westbound, left of lane 1
    }
    ctx = _ctx(_map(lanes))
    base = lane_path(ctx, 1)
    assert path_beside(ctx, base, 10.0, "left") is None
