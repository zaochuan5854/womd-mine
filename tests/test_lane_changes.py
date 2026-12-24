import numpy as np
import pytest

from womomine import synth
from womomine.context import ScenarioContext
from womomine.lanes import LaneGraph, LaneTrack
from womomine.maneuvers.lane_changes import (
    DOUBT_NAMES,
    LaneChange,
    LaneChangeStage,
    find_lane_changes,
)
from womomine.types import Lane, LaneNeighbor, LaneType, MapData


def _bump_path(peak: float, *, center: float = 0.0, half_width: float = 8.0) -> np.ndarray:
    """Right-lane path with a smooth lateral bump (peak shifted toward left)."""
    xs = np.linspace(-30.0, 30.0, 241)
    ys = -synth.OFFSET + np.where(
        np.abs(xs - center) < half_width,
        peak * 0.5 * (1.0 + np.cos(np.pi * (xs - center) / half_width)),
        0.0,
    )
    return np.stack([xs, ys], axis=1)


def _ctx(scn, **kwargs) -> ScenarioContext:
    return ScenarioContext(scn, load_signals=False, **kwargs)


def _changes(scn, agent: int = 0) -> list[LaneChange]:
    return find_lane_changes(_ctx(scn), agent)


def test_completed_lane_change_and_route_extension():
    scn = synth.lane_change_with_trailing_vehicle()
    changes = _changes(scn, 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.agent == 0
    assert ch.stage is LaneChangeStage.COMPLETED
    assert ch.side == "left"
    assert (ch.from_lane, ch.to_lane) == (2, 1)
    assert ch.t_start < ch.t_cross < ch.t_end
    assert ch.lateral_shift_m >= 0.60 * ch.lane_width_m
    assert ch.lane_width_m == pytest.approx(synth.LANE_WIDTH, abs=0.2)
    assert ch.left_censored is False
    assert ch.doubts == ()
    assert ch.route.ndim == 2 and ch.route.shape[1] == 2
    # Starts with the observed path and continues along the target lane.
    assert np.min(np.linalg.norm(ch.route - ch.route[0], axis=1)) < 1e-6
    assert len(ch.route) > ch.t_end - ch.t_start + 2
    target = scn.map.lanes[1].centerline
    ext = ch.route[len(ch.route) // 2 :]
    assert np.all(ext[:, 1] > target[:, 1].min() - 0.1)
    # Agent 1 does not change lanes.
    assert _changes(scn, 1) == []


def test_same_function_finds_opponents_lane_change():
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="opponent_change")
    b.add_agent(np.array([[-30.0, -synth.OFFSET], [30.0, -synth.OFFSET]]), 8.0, 0.0)
    b.add_agent(synth.lane_change_route(), 8.0, 15.0)
    scn = b.build()
    assert _changes(scn, 0) == []
    changes = _changes(scn, 1)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.COMPLETED
    assert changes[0].from_lane == 2 and changes[0].to_lane == 1


def test_aborted_partial_attempt_returns():
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="aborted")
    b.add_agent(_bump_path(1.4), 8.0, 0.0)
    changes = _changes(b.build())
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.ABORTED
    assert ch.side == "left"
    assert ch.from_lane == 2 and ch.to_lane == 1
    assert ch.t_cross is None
    assert ch.t_start < ch.t_end
    assert ch.lateral_shift_m == pytest.approx(1.4, abs=0.15)
    assert ch.doubts == ()


def test_aborted_crossing_boundary_returns():
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="aborted_cross")
    b.add_agent(_bump_path(2.2), 8.0, 0.0)
    changes = _changes(b.build())
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.ABORTED
    assert ch.side == "left"
    assert ch.t_cross is not None
    assert ch.t_start <= ch.t_cross <= ch.t_end
    assert ch.lateral_shift_m >= 1.8


def test_in_progress_when_observation_ends_mid_change():
    # Ends after crossing the boundary but before settling in the target lane.
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="in_progress")
    valid = np.ones(91, dtype=bool)
    valid[23:] = False
    b.add_agent(synth.lane_change_route(), 8.0, 15.0, valid=valid)
    changes = _changes(b.build())
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.IN_PROGRESS
    assert ch.t_cross is not None
    assert ch.t_end == 22
    assert ch.side == "left"


def test_in_progress_before_boundary_crossing():
    b = synth.SceneBuilder(
        synth.build_two_lane_road_map(), scenario_id="in_progress_pre", current_time_index=19
    )
    valid = np.ones(91, dtype=bool)
    valid[20:] = False
    b.add_agent(synth.lane_change_route(), 8.0, 15.0, valid=valid)
    changes = _changes(b.build())
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.IN_PROGRESS
    assert ch.t_cross is None
    assert ch.t_end == 19
    assert ch.lateral_shift_m > 1.0
    assert ch.doubts  # short observed run / shift in the doubt band


def test_left_censored_when_observation_starts_during_change():
    b = synth.SceneBuilder(
        synth.build_two_lane_road_map(), scenario_id="left_censored", current_time_index=20
    )
    valid = np.ones(91, dtype=bool)
    valid[:17] = False
    b.add_agent(synth.lane_change_route(), 8.0, 15.0, valid=valid)
    changes = _changes(b.build())
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.COMPLETED
    assert ch.left_censored is True
    assert ch.t_start == 17
    assert ch.t_cross == 20


def test_intersection_turn_connector_is_not_a_lane_change():
    for fn in (synth.left_turn_waits_for_oncoming, synth.left_turn_passes_first):
        scn = fn()
        ctx = _ctx(scn)
        assert find_lane_changes(ctx, 0) == []
        assert find_lane_changes(ctx, 1) == []


def test_merge_is_not_a_lane_change():
    scn = synth.two_lane_merge()
    ctx = _ctx(scn)
    assert find_lane_changes(ctx, 0) == []
    assert find_lane_changes(ctx, 1) == []


def test_lane_assignment_jitter_is_not_a_lane_change():
    scn = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="jitter")
    scn.add_agent(np.array([[-30.0, -synth.OFFSET], [30.0, -synth.OFFSET]]), 8.0, 0.0)
    scn = scn.build()
    lane_ids = np.empty(91, dtype=np.int64)
    for start in range(0, 91, 3):
        lane_ids[start : start + 3] = 2 if (start // 3) % 2 == 0 else 1
    seq: list[tuple[int, int, int]] = []
    cur = int(lane_ids[0])
    start = 0
    for i in range(1, 91):
        if int(lane_ids[i]) != cur:
            seq.append((cur, start, i - 1))
            cur = int(lane_ids[i])
            start = i
    seq.append((cur, start, 90))
    fake = LaneTrack(
        lane_id=lane_ids,
        s=np.full(91, 30.0, dtype=np.float32),
        d=np.zeros(91, dtype=np.float32),
        heading_error=np.zeros(91, dtype=np.float32),
        sequence=seq,
    )
    ctx = _ctx(scn, match_lanes_fn=lambda _s, _i: fake)
    assert find_lane_changes(ctx, 0) == []


def _curved_two_lane_map() -> MapData:
    center = np.array([0.0, -100.0])
    angles = np.linspace(-0.28, 0.28, 61)
    lanes: dict[int, Lane] = {}
    for lid, radius, side in ((1, 98.0, "left"), (2, 101.5, "right")):
        pts = center[None, :] + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        if side == "left":
            neighbors = [LaneNeighbor(2, 0, len(pts) - 1, 0, len(pts) - 1)]
            left, right = [], neighbors
        else:
            neighbors = [LaneNeighbor(1, 0, len(pts) - 1, 0, len(pts) - 1)]
            left, right = neighbors, []
        lanes[lid] = Lane(
            id=lid,
            type=LaneType.SURFACE_STREET,
            speed_limit_mps=11.0,
            interpolating=False,
            centerline=pts.astype(np.float32),
            entry_lanes=[],
            exit_lanes=[],
            left_neighbors=left,
            right_neighbors=right,
        )
    return MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )


def test_curve_is_not_a_lane_change():
    m = _curved_two_lane_map()
    # Follow the right lane centerline of the curved road.
    path = np.asarray(m.lanes[2].centerline, dtype=np.float64)
    b = synth.SceneBuilder(m, scenario_id="curve")
    b.add_agent(path, 8.0, 0.0)
    scn = b.build()
    assert _changes(scn, 0) == []


def _two_lane_map_with_driveway(polygon: np.ndarray) -> MapData:
    m = synth.build_two_lane_road_map()
    m.driveways = {1: np.asarray(polygon, dtype=np.float32)}
    return m


def test_driveway_access_is_reported_as_doubt_not_dropped():
    # A reason for the movement is recorded in doubts, never used to drop it.
    clear_poly = np.array([[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])
    b = synth.SceneBuilder(_two_lane_map_with_driveway(clear_poly), scenario_id="driveway_clear")
    b.add_agent(synth.lane_change_route(), 8.0, 15.0)
    changes = _changes(b.build())
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.COMPLETED
    assert "driveway" in changes[0].doubts

    # Ambiguous: the path passes within 3 m of a driveway but not on it.
    doubtful_poly = np.array([[-2.0, -3.8], [2.0, -3.8], [2.0, -2.5], [-2.0, -2.5]])
    b = synth.SceneBuilder(_two_lane_map_with_driveway(doubtful_poly), scenario_id="driveway_doubt")
    b.add_agent(synth.lane_change_route(), 8.0, 15.0)
    changes = _changes(b.build())
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.COMPLETED
    assert "driveway" in ch.doubts


def test_obstacle_avoidance_and_return_is_reported_as_doubt():
    # Partial swerve around a stopped car: reported with obstacle_avoidance.
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="obstacle_partial")
    b.add_agent(_bump_path(1.3, center=5.0, half_width=6.0), 6.0, 0.0)
    b.add_agent(np.array([[6.0, -synth.OFFSET], [8.0, -synth.OFFSET]]), 0.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.ABORTED
    assert "obstacle_avoidance" in changes[0].doubts

    # Full-width swerve that returns: ambiguous, kept with an obstacle doubt.
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="obstacle_full")
    b.add_agent(_bump_path(2.6, center=5.0, half_width=6.0), 6.0, 0.0)
    b.add_agent(np.array([[6.0, -synth.OFFSET], [8.0, -synth.OFFSET]]), 0.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.ABORTED
    assert ch.side == "left"
    assert "obstacle_avoidance" in ch.doubts


def _new_lane_map(*, dedicated: bool = False) -> MapData:
    src = np.array([[-30.0, 0.0], [30.0, 0.0]], dtype=np.float32)
    new = np.array([[0.0, 3.5], [30.0, 3.5]], dtype=np.float32)
    outer = np.array([[-30.0, 7.0], [30.0, 7.0]], dtype=np.float32)
    lanes: dict[int, Lane] = {
        1: Lane(
            1,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            src,
            [],
            [],
            [LaneNeighbor(5, 0, 2, 0, 1), LaneNeighbor(2, 0, 2, 0, 2)],
            [LaneNeighbor(3, 0, 2, 0, 2)],
        ),
        2: Lane(
            2,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            new,
            [],
            [3] if dedicated else [],
            [],
            [LaneNeighbor(1, 0, 2, 0, 2)],
        ),
        5: Lane(5, LaneType.SURFACE_STREET, 11.0, False, outer, [], []),
    }
    if dedicated:
        # A left-turn connector from the new lane, making lane 2 a turn-only lane.
        connector = np.array(
            [[30.0, 3.5], [33.0, 3.5], [35.0, 5.5], [36.0, 9.0], [36.0, 20.0]],
            dtype=np.float32,
        )
        lanes[3] = Lane(3, LaneType.SURFACE_STREET, 11.0, False, connector, [2], [])
    return MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )


def _new_lane_path() -> np.ndarray:
    xs = np.linspace(-30.0, 30.0, 241)
    ys = np.where(
        xs < 2.0,
        0.0,
        np.where(xs > 12.0, 3.5, 3.5 * synth._smoothstep((xs - 2.0) / 10.0)),
    )
    return np.stack([xs, ys], axis=1)


def test_newly_opened_lane_targets_the_adjacent_new_lane_not_the_one_beyond():
    b = synth.SceneBuilder(_new_lane_map(), scenario_id="new_lane")
    b.add_agent(_new_lane_path(), 6.0, 0.0)
    scn = b.build()
    changes = _changes(scn, 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.COMPLETED
    assert ch.side == "left"
    assert ch.from_lane == 1
    assert ch.to_lane == 2  # not the outer lane 5
    assert ch.doubts == ()


def test_dedicated_turn_lane_change_is_included():
    m = _new_lane_map(dedicated=True)
    graph = LaneGraph(m)
    assert graph.approach_exits(2) <= {graph.turn_type(3)}
    assert not graph.is_intersection_lane(2)
    b = synth.SceneBuilder(m, scenario_id="dedicated")
    b.add_agent(_new_lane_path(), 6.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.COMPLETED
    assert changes[0].from_lane == 1 and changes[0].to_lane == 2


def test_slight_misses_are_returned_with_doubts():
    # 0.82 m partial detour: below the 0.25-lane-width (0.875 m) clear aborted
    # threshold but above its 90% doubt threshold.
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="small_shift")
    b.add_agent(_bump_path(0.82, half_width=8.0), 8.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.ABORTED
    assert "small_lateral_shift" in ch.doubts

    # Fast partial detour: duration just under 1.0 s (>= 0.75 s doubt bound).
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="short")
    b.add_agent(_bump_path(1.2, half_width=5.5), 8.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.ABORTED
    assert "short_duration" in changes[0].doubts

    # Shift settled outside the clear settle band but inside the doubt band.
    xs = np.linspace(-30.0, 30.0, 241)
    ys = -synth.OFFSET + np.where(
        xs < 0.0,
        0.0,
        2.65 * synth._smoothstep(np.clip(xs / 10.0, 0.0, 1.0)),
    )
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="not_settled")
    b.add_agent(np.stack([xs, ys], axis=1), 8.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.COMPLETED
    assert "not_settled" in changes[0].doubts

    # All produced doubt names are part of the documented list.
    assert set(changes[0].doubts) <= set(DOUBT_NAMES)


def test_unknown_agent_and_non_vehicle_return_nothing():
    scn = synth.crossing_two_vehicles()
    ctx = _ctx(scn)
    assert find_lane_changes(ctx, -1) == []
    assert find_lane_changes(ctx, 10) == []
    # Replace agent 0 with a pedestrian type; no lane change is returned.
    scn.agents.types[0] = 2
    assert find_lane_changes(ctx, 0) == []


def test_left_censored_offset_returning_to_centre_is_not_an_aborted_attempt():
    # Starts already displaced inside the lane and only centres; no observed
    # departure toward the neighbouring lane.
    xs = np.linspace(-30.0, 30.0, 241)
    ys = -synth.OFFSET + 1.2 * np.exp(-(((xs + 30.0) / 4.0) ** 2))
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="offset_return")
    b.add_agent(np.stack([xs, ys], axis=1), 8.0, 0.0)
    assert _changes(b.build(), 0) == []


def test_tiny_late_drift_is_not_an_in_progress_lane_change():
    xs = np.linspace(-30.0, 30.0, 241)
    ys = -synth.OFFSET + 0.7 * np.clip((xs - 18.0) / 6.0, 0.0, 1.0)
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="late_drift")
    b.add_agent(np.stack([xs, ys], axis=1), 8.0, 0.0)
    assert _changes(b.build(), 0) == []


def test_lane_change_before_unconnected_lane_end_is_returned():
    # Source lane ends after the change, but its end does not join a shared
    # downstream lane (like a turn pocket / driveway bay), so the adjacent-lane
    # move is still a lane change.
    src = np.array([[-30.0, 0.0], [12.0, 0.0]], dtype=np.float32)
    target = np.array([[-30.0, 3.5], [30.0, 3.5]], dtype=np.float32)
    lanes = {
        1: Lane(
            1,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            src,
            [],
            [],
            [LaneNeighbor(2, 0, 1, 0, 1)],
            [],
        ),
        2: Lane(
            2,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            target,
            [],
            [],
            [],
            [LaneNeighbor(1, 0, 1, 0, 1)],
        ),
    }
    m = MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )
    xs = np.linspace(-30.0, 10.0, 161)
    ys = np.where(
        xs < -4.0,
        0.0,
        np.where(xs > 6.0, 3.5, 3.5 * synth._smoothstep((xs + 4.0) / 10.0)),
    )
    b = synth.SceneBuilder(m, scenario_id="ending_lane_change")
    # Move into the adjacent lane and finish before source lane ends at x=12.
    b.add_agent(np.stack([xs, ys], axis=1), 5.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.COMPLETED
    assert changes[0].from_lane == 1 and changes[0].to_lane == 2
    assert "near_merge_or_lane_end" not in changes[0].doubts


# ---------------------------------------------------------------------------
# Continuous lane paths: motion relative to the road, not a lane piece


def test_centreline_bend_along_continuous_path_is_not_a_lane_change():
    # Two lane paths whose centrelines bend smoothly; the vehicle follows the
    # source centreline through the bend.  Measuring against one straight
    # piece would make the bend look like a lateral movement.
    xs = np.linspace(-30.0, 30.0, 121)
    ys = np.where(
        xs < -12.0,
        0.0,
        np.where(xs > 12.0, 3.0, 3.0 * synth._smoothstep((xs + 12.0) / 24.0)),
    )
    src = np.stack([xs, ys], axis=1)
    tgt = np.stack([xs, ys + 3.5], axis=1)
    m = MapData(
        lanes={
            1: Lane(
                1, LaneType.SURFACE_STREET, 11.0, False, src.astype(np.float32), [], [], [], []
            ),
            2: Lane(
                2, LaneType.SURFACE_STREET, 11.0, False, tgt.astype(np.float32), [], [], [], []
            ),
        },
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )
    b = synth.SceneBuilder(m, scenario_id="bend")
    b.add_agent(src, 6.0, 0.0)
    assert _changes(b.build(), 0) == []


def test_widening_neighbour_lane_is_not_a_lane_change():
    xs = np.linspace(-30.0, 30.0, 61)
    source = np.stack([xs, np.zeros_like(xs)], axis=1)
    target = np.stack([xs, np.linspace(3.5, 7.5, len(xs))], axis=1)
    m = MapData(
        lanes={
            1: Lane(
                1, LaneType.SURFACE_STREET, 11.0, False, source.astype(np.float32), [], [], [], []
            ),
            2: Lane(
                2, LaneType.SURFACE_STREET, 11.0, False, target.astype(np.float32), [], [], [], []
            ),
        },
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )
    b = synth.SceneBuilder(m, scenario_id="widen")
    b.add_agent(source, 6.0, 0.0)
    assert _changes(b.build(), 0) == []


def test_lane_change_across_short_lane_piece_breaks():
    src1 = np.array([[-30.0, -synth.OFFSET], [0.0, -synth.OFFSET]], dtype=np.float32)
    src2 = np.array([[0.0, -synth.OFFSET], [30.0, -synth.OFFSET]], dtype=np.float32)
    tgt1 = np.array([[-30.0, synth.OFFSET], [0.0, synth.OFFSET]], dtype=np.float32)
    tgt2 = np.array([[0.0, synth.OFFSET], [30.0, synth.OFFSET]], dtype=np.float32)
    lanes = {
        1: Lane(
            1,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            src1,
            [],
            [2],
            [LaneNeighbor(11, 0, 1, 0, 1)],
            [],
        ),
        2: Lane(
            2,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            src2,
            [1],
            [],
            [LaneNeighbor(12, 0, 1, 0, 1)],
            [],
        ),
        11: Lane(
            11,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            tgt1,
            [],
            [12],
            [],
            [LaneNeighbor(1, 0, 1, 0, 1)],
        ),
        12: Lane(
            12,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            tgt2,
            [11],
            [],
            [],
            [LaneNeighbor(2, 0, 1, 0, 1)],
        ),
    }
    m = MapData(
        lanes=lanes, stop_signs=[], crosswalks={}, driveways={}, road_edges=[], road_lines=[]
    )
    b = synth.SceneBuilder(m, scenario_id="short_pieces")
    b.add_agent(synth.lane_change_route(), 8.0, 15.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.COMPLETED
    assert ch.side == "left"
    assert ch.from_lane in (1, 2)
    assert ch.to_lane in (11, 12)
    assert ch.from_lane != ch.to_lane


def test_lane_change_on_curved_road_uses_relative_heading():
    center = np.array([0.0, 0.0])
    angles = np.linspace(-1.2, 1.2, 121)
    lanes: dict[int, Lane] = {}
    for lid, radius in ((1, 30.0), (2, 33.5)):
        pts = center[None, :] + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        lanes[lid] = Lane(
            lid,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            pts.astype(np.float32),
            [],
            [],
            [],
            [],
        )
    m = MapData(
        lanes=lanes, stop_signs=[], crosswalks={}, driveways={}, road_edges=[], road_lines=[]
    )
    # Spiral from the outer lane to the inner lane over the middle of the arc.
    a = np.linspace(-0.8, 0.8, 161)
    shift = np.where(
        a < -0.25,
        0.0,
        np.where(a > 0.25, 1.0, synth._smoothstep((a + 0.25) / 0.5)),
    )
    radius = 33.5 - 3.5 * shift
    route = radius[:, None] * np.stack([np.cos(a), np.sin(a)], axis=1)
    b = synth.SceneBuilder(m, scenario_id="curve_change")
    b.add_agent(route, 5.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.COMPLETED
    assert ch.side == "left"
    assert ch.from_lane == 2 and ch.to_lane == 1
    assert "heading_change" not in ch.doubts


def test_lane_change_just_before_a_merge_is_still_a_lane_change():
    # Two approach lanes converge into one downstream lane at x=14.  The
    # vehicle changes A->B crossing around x=9.5, leaving <5 m of A before the
    # merge: a mode that used the upcoming merge to drop it would lose this.
    xs_ab = np.linspace(-30.0, 12.0, 43)
    tail_x = np.linspace(12.0, 14.0, 6)[1:]
    a_tail = 1.75 * synth._smoothstep((tail_x - 12.0) / 2.0)
    a_pts = np.concatenate(
        [
            np.stack([xs_ab, np.zeros_like(xs_ab)], axis=1),
            np.stack([tail_x, a_tail], axis=1),
        ],
        axis=0,
    )
    b_pts = np.concatenate(
        [
            np.stack([xs_ab, np.full_like(xs_ab, 3.5)], axis=1),
            np.stack([tail_x, 3.5 - a_tail], axis=1),
        ],
        axis=0,
    )
    c_xs = np.linspace(14.0, 35.0, 22)
    c_pts = np.stack([c_xs, np.full_like(c_xs, 1.75)], axis=1)
    lanes = {
        1: Lane(1, LaneType.SURFACE_STREET, 11.0, False, a_pts.astype(np.float32), [], [3], [], []),
        2: Lane(2, LaneType.SURFACE_STREET, 11.0, False, b_pts.astype(np.float32), [], [3], [], []),
        3: Lane(
            3, LaneType.SURFACE_STREET, 11.0, False, c_pts.astype(np.float32), [1, 2], [], [], []
        ),
    }
    m = MapData(
        lanes=lanes, stop_signs=[], crosswalks={}, driveways={}, road_edges=[], road_lines=[]
    )
    # Vehicle route: start on A at x=-15, change to B over x=7..12, then B/C.
    pre_x = np.linspace(-15.0, 7.0, 23)
    pre = np.stack([pre_x, np.zeros_like(pre_x)], axis=1)
    trans_x = np.linspace(7.0, 12.0, 21)
    trans = np.stack([trans_x, 3.5 * synth._smoothstep((trans_x - 7.0) / 5.0)], axis=1)
    post = np.concatenate(
        [
            np.stack([tail_x, 3.5 - a_tail], axis=1),
            c_pts,
        ],
        axis=0,
    )
    route = np.concatenate([pre, trans[1:], post], axis=0)
    b = synth.SceneBuilder(m, scenario_id="pre_merge")
    b.add_agent(route, 6.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.COMPLETED
    assert ch.from_lane == 1 and ch.to_lane == 2
    assert ch.t_cross is not None


def test_fork_branch_is_not_a_lane_change():
    parent = np.array([[-20.0, 0.0], [0.0, 0.0]])
    straight = np.array([[0.0, 0.0], [20.0, 0.0]])
    branch = np.array([[0.0, 0.0], [5.0, 0.5], [10.0, 2.0], [20.0, 3.5]])
    lanes = {
        1: Lane(
            1, LaneType.SURFACE_STREET, 11.0, False, parent.astype(np.float32), [], [2, 3], [], []
        ),
        2: Lane(
            2, LaneType.SURFACE_STREET, 11.0, False, straight.astype(np.float32), [1], [], [], []
        ),
        3: Lane(
            3, LaneType.SURFACE_STREET, 11.0, False, branch.astype(np.float32), [1], [], [], []
        ),
    }
    m = MapData(
        lanes=lanes, stop_signs=[], crosswalks={}, driveways={}, road_edges=[], road_lines=[]
    )
    route = np.concatenate([parent, branch[1:]], axis=0)
    b = synth.SceneBuilder(m, scenario_id="fork_no_change")
    b.add_agent(route, 4.0, 0.0)
    assert _changes(b.build(), 0) == []


def _cross_map_with_parallel_outgoing(out_lane_id: int, parallel_id: int, parallel_pts) -> MapData:
    base = synth.build_cross_intersection_map()
    lanes = {
        int(k): Lane(
            int(k),
            v.type,
            v.speed_limit_mps,
            v.interpolating,
            v.centerline.copy(),
            list(v.entry_lanes),
            list(v.exit_lanes),
            list(v.left_neighbors),
            list(v.right_neighbors),
        )
        for k, v in base.lanes.items()
    }
    lanes[parallel_id] = Lane(
        parallel_id,
        LaneType.SURFACE_STREET,
        11.0,
        False,
        np.asarray(parallel_pts, dtype=np.float32),
        [],
        [],
        [],
        [],
    )
    _ = out_lane_id
    return MapData(
        lanes=lanes,
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )


def _modified_route(
    route: np.ndarray,
    exit_xy: np.ndarray,
    side_vec: np.ndarray,
    start_m: float,
    end_m: float,
    shift_m: float,
) -> np.ndarray:
    p = synth.Path(route)
    total = float(p.cumulative[-1])
    # Locate the outgoing start point along the route.
    s_exit, _ = synth.project_point(p, exit_xy)
    ss = np.linspace(0.0, min(total, p.cumulative[-1]), 321)
    xy, _ = p.sample(ss)
    off = np.zeros(len(ss))
    for i, s in enumerate(ss):
        u = (s - (s_exit + start_m)) / max(1e-6, end_m - start_m)
        if u <= 0.0:
            off[i] = 0.0
        elif u >= 1.0:
            off[i] = shift_m
        else:
            off[i] = shift_m * float(synth._smoothstep(u))
    out = xy + off[:, None] * side_vec[None, :]
    return out


def test_lane_change_right_after_turn_has_after_turn_doubt():
    # Eastbound right turn into the southbound outgoing lane 20 (x=-1.75).
    # A parallel southbound lane lies to its right (x=-5.25).
    route = synth.route(0, "right")
    parallel = np.array([[-5.25, -5.0], [-5.25, -30.0]])
    m = _cross_map_with_parallel_outgoing(20, 90, parallel)
    modified = _modified_route(
        route,
        np.array([-1.75, -5.0]),
        np.array([-1.0, 0.0]),
        1.0,
        7.0,
        3.5,
    )
    b = synth.SceneBuilder(m, scenario_id="after_turn")
    b.add_agent(modified, 6.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.side == "right"
    assert ch.to_lane == 90
    assert "after_turn" in ch.doubts


def test_lane_change_after_straight_through_intersection_has_no_after_turn():
    # Eastbound straight through the intersection to outgoing lane 17
    # (y=-1.75); a parallel eastbound lane is to its right (y=-5.25).
    route = synth.route(0, "straight")
    parallel = np.array([[5.0, -5.25], [30.0, -5.25]])
    m = _cross_map_with_parallel_outgoing(17, 91, parallel)
    modified = _modified_route(
        route,
        np.array([5.0, -1.75]),
        np.array([0.0, -1.0]),
        1.0,
        7.0,
        3.5,
    )
    b = synth.SceneBuilder(m, scenario_id="after_straight")
    b.add_agent(modified, 6.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.side == "right"
    assert ch.to_lane == 91
    assert "after_turn" not in ch.doubts


def test_aborted_requires_body_side_to_clearly_cross_boundary():
    # 0.82 m centre shift: body side (half width ~0.95) just crosses the
    # 1.75 m boundary, less than the 0.30 m clear clearance.
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="side_cross_light")
    b.add_agent(_bump_path(0.82, center=0.0, half_width=8.0), 8.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    assert changes[0].stage is LaneChangeStage.ABORTED
    assert "small_lateral_shift" in changes[0].doubts

    # A small in-lane wobble whose body side never reaches the boundary is
    # not an aborted lane change.
    b2 = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="in_lane_wobble")
    b2.add_agent(_bump_path(0.60, center=0.0, half_width=8.0), 8.0, 0.0)
    assert _changes(b2.build(), 0) == []


# ---------------------------------------------------------------------------
# Scenes required for the heading-swing method (algorithm_design 11.1)


def _three_lane_map() -> MapData:
    xs = np.array([-30.0, 0.0, 30.0])
    ys = {1: 3.5, 2: 0.0, 3: -3.5}
    lanes: dict[int, Lane] = {}
    for lid, y in ys.items():
        left = [LaneNeighbor(2 if lid == 3 else 1, 0, 2, 0, 2)] if lid > 1 else []
        right = [LaneNeighbor(3 if lid == 1 else 2, 0, 2, 0, 2)] if lid < 3 else []
        lanes[lid] = Lane(
            lid,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            np.stack([xs, np.full_like(xs, y)], axis=1).astype(np.float32),
            [],
            [],
            left,
            right,
        )
    return MapData(
        lanes=lanes, stop_signs=[], crosswalks={}, driveways={}, road_edges=[], road_lines=[]
    )


def _two_changes_same_side_route() -> np.ndarray:
    px = np.linspace(-27.0, -12.0, 31)
    pre = np.stack([px, np.full_like(px, -3.5)], axis=1)
    t1x = np.linspace(-12.0, -2.0, 41)
    t1 = np.stack([t1x, -3.5 + 3.5 * synth._smoothstep((t1x + 12.0) / 10.0)], axis=1)
    midx = np.linspace(-2.0, 8.0, 31)[1:]
    mid = np.stack([midx, np.zeros_like(midx)], axis=1)
    t2x = np.linspace(8.0, 18.0, 41)[1:]
    t2 = np.stack([t2x, 3.5 * synth._smoothstep((t2x - 8.0) / 10.0)], axis=1)
    postx = np.linspace(18.0, 28.0, 21)[1:]
    post = np.stack([postx, np.full_like(postx, 3.5)], axis=1)
    return np.concatenate([pre, t1[1:], mid, t2, post], axis=0)


def test_two_lane_changes_to_the_same_side_return_two_events():
    b = synth.SceneBuilder(_three_lane_map(), scenario_id="two_left_changes")
    b.add_agent(_two_changes_same_side_route(), 8.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 2
    assert all(ch.stage is LaneChangeStage.COMPLETED for ch in changes)
    assert all(ch.side == "left" for ch in changes)
    assert (changes[0].from_lane, changes[0].to_lane) == (3, 2)
    assert (changes[1].from_lane, changes[1].to_lane) == (2, 1)
    assert changes[0].t_end <= changes[1].t_start


def test_turn_directly_into_farther_lane_is_not_a_change():
    # Eastbound right turn that sweeps directly into the outer southbound lane
    # (x=-5.25) rather than the inner entry lane (x=-1.75).  Relative to the
    # entry lane path the angle only decays after the turn; no new swing grows.
    m = _cross_map_with_parallel_outgoing(
        20, 90, np.array([[-5.25, -5.0], [-5.25, -30.0]])
    )
    pts: list[tuple[float, float]] = []
    pts.extend((float(x), -synth.OFFSET) for x in np.linspace(-25.0, -8.5, 33))
    cx, cy, radius = -8.5, -5.0, 3.25
    for angle in np.linspace(np.pi / 2.0, 0.0, 25)[1:]:
        pts.append((cx + radius * float(np.cos(angle)), cy + radius * float(np.sin(angle))))
    pts.extend((-5.25, float(y)) for y in np.linspace(-5.0, -25.0, 41)[1:])
    b = synth.SceneBuilder(m, scenario_id="direct_far_turn")
    b.add_agent(np.array(pts), 6.0, 0.0)
    assert _changes(b.build(), 0) == []


def test_lane_change_after_turn_once_parallel_is_found():
    route = synth.route(0, "right")
    parallel = np.array([[-5.25, -5.0], [-5.25, -30.0]])
    m = _cross_map_with_parallel_outgoing(20, 90, parallel)
    # Drift right after driving straight and settled in the entry lane.
    modified = _modified_route(
        route, np.array([-1.75, -5.0]), np.array([-1.0, 0.0]), 12.0, 18.0, 3.5
    )
    b = synth.SceneBuilder(m, scenario_id="after_turn_settled")
    b.add_agent(modified, 6.0, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.COMPLETED
    assert ch.side == "right"
    assert ch.to_lane == 90
    assert "after_turn" not in ch.doubts


def test_straight_through_fork_with_curving_branch_is_not_a_change():
    parent = np.array([[-20.0, 0.0], [0.0, 0.0]])
    straight = np.array([[0.0, 0.0], [20.0, 0.0]])
    branch = np.array([[0.0, 0.0], [5.0, 0.5], [10.0, 2.0], [20.0, 3.5]])
    lanes = {
        1: Lane(
            1, LaneType.SURFACE_STREET, 11.0, False, parent.astype(np.float32), [], [2, 3], [], []
        ),
        2: Lane(
            2, LaneType.SURFACE_STREET, 11.0, False, straight.astype(np.float32), [1], [], [], []
        ),
        3: Lane(
            3, LaneType.SURFACE_STREET, 11.0, False, branch.astype(np.float32), [1], [], [], []
        ),
    }
    m = MapData(
        lanes=lanes, stop_signs=[], crosswalks={}, driveways={}, road_edges=[], road_lines=[]
    )
    route = np.concatenate([parent, straight[1:]], axis=0)
    b = synth.SceneBuilder(m, scenario_id="fork_straight")
    b.add_agent(route, 5.0, 0.0)
    assert _changes(b.build(), 0) == []


def test_low_speed_wobble_is_not_a_lane_change():
    xs = np.linspace(-30.0, 30.0, 241)
    ys = -synth.OFFSET + 0.6 * np.sin(np.linspace(0.0, 6.0 * np.pi, len(xs)))
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="slow_wobble")
    b.add_agent(np.stack([xs, ys], axis=1), 0.8, 0.0)
    assert _changes(b.build(), 0) == []


def test_low_speed_lane_change_is_kept_from_lateral_position():
    # Below the heading speed floor the relative heading is unavailable, but
    # the body moves from one lane centre to the adjacent one and settles.
    xs = np.linspace(-6.0, 0.0, 13)
    pre = np.stack([xs, np.full_like(xs, -synth.OFFSET)], axis=1)
    tx = np.linspace(0.0, 4.0, 31)
    trans = np.stack(
        [tx, -synth.OFFSET + synth.LANE_WIDTH * synth._smoothstep(tx / 4.0)], axis=1
    )
    post = np.array([[10.0, synth.OFFSET], [20.0, synth.OFFSET]])
    route = np.concatenate([pre, trans[1:], post], axis=0)
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="slow_change")
    b.add_agent(route, 1.2, 0.0)
    changes = _changes(b.build(), 0)
    assert len(changes) == 1
    ch = changes[0]
    assert ch.side == "left"
    assert (ch.from_lane, ch.to_lane) == (2, 1)
    assert "weak_heading_swing" in ch.doubts
