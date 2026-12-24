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


def test_driveway_access_is_rejected_or_kept_as_doubt():
    # Clear case: the lane-change path runs through the driveway polygon.
    clear_poly = np.array([[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])
    b = synth.SceneBuilder(_two_lane_map_with_driveway(clear_poly), scenario_id="driveway_clear")
    b.add_agent(synth.lane_change_route(), 8.0, 15.0)
    assert _changes(b.build()) == []

    # Ambiguous: the path passes within 3 m of a driveway but not on it.
    doubtful_poly = np.array([[-2.0, -3.8], [2.0, -3.8], [2.0, -2.5], [-2.0, -2.5]])
    b = synth.SceneBuilder(_two_lane_map_with_driveway(doubtful_poly), scenario_id="driveway_doubt")
    b.add_agent(synth.lane_change_route(), 8.0, 15.0)
    changes = _changes(b.build())
    assert len(changes) == 1
    ch = changes[0]
    assert ch.stage is LaneChangeStage.COMPLETED
    assert "driveway" in ch.doubts


def test_obstacle_avoidance_and_return_is_rejected_or_doubtful():
    # Partial swerve around a stopped car: clearly avoidance, not a lane change.
    b = synth.SceneBuilder(synth.build_two_lane_road_map(), scenario_id="obstacle_partial")
    b.add_agent(_bump_path(1.3, center=5.0, half_width=6.0), 6.0, 0.0)
    b.add_agent(np.array([[6.0, -synth.OFFSET], [8.0, -synth.OFFSET]]), 0.0, 0.0)
    assert _changes(b.build(), 0) == []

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
