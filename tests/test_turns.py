"""Behavior of shared turn recognition on synthetic scenes."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from womdmine import synth
from womdmine.context import ScenarioContext
from womdmine.events import IntentSource
from womdmine.maneuvers.turns import (
    TurnDirection,
    TurnStage,
    find_turns,
)
from womdmine.types import Lane, LaneType, MapData


def _ctx(scn) -> ScenarioContext:
    return ScenarioContext(scn, load_signals=False)


def _map_with_left_turn_only() -> MapData:
    m = synth.build_cross_intersection_map()
    m.lanes[1].exit_lanes = [9]
    return m


def _arc_map(angle_deg: float, radius: float = 10.0) -> tuple[MapData, np.ndarray]:
    """Approach lane + a left arc connector whose heading changes angle_deg."""
    start = np.array([-5.0, -1.75])
    center = start + np.array([0.0, radius])
    sweep = np.deg2rad(angle_deg)
    angs = np.linspace(-np.pi / 2.0, -np.pi / 2.0 + sweep, 32)
    arc = center[None, :] + radius * np.stack([np.cos(angs), np.sin(angs)], axis=1)
    arc[0] = start
    end = arc[-1]
    heading = sweep
    exit_pts = np.stack(
        [
            end + np.array([np.cos(heading), np.sin(heading)]) * d
            for d in np.linspace(0.0, 30.0, 16)
        ],
        axis=0,
    )
    incoming = np.array([[-30.0, -1.75], [-5.0, -1.75]])
    straight = np.array([[-5.0, -1.75], [5.0, -1.75]])
    # A dummy branch makes the junction a seeded intersection group.
    dummy = np.array([[-5.0, -1.75], [5.0, -9.0]])
    lanes = {
        1: Lane(
            1, LaneType.SURFACE_STREET, 11.0, False, incoming.astype(np.float32), [], [2, 4, 9]
        ),
        2: Lane(2, LaneType.SURFACE_STREET, 11.0, False, arc.astype(np.float32), [1], [3]),
        3: Lane(3, LaneType.SURFACE_STREET, 11.0, False, exit_pts.astype(np.float32), [2], []),
        4: Lane(4, LaneType.SURFACE_STREET, 11.0, False, straight.astype(np.float32), [1], []),
        9: Lane(9, LaneType.SURFACE_STREET, 11.0, False, dummy.astype(np.float32), [1], []),
    }
    map_data = MapData(lanes, [], {}, {}, [], [])
    route = np.concatenate([incoming, arc, exit_pts], axis=0)
    keep = [0]
    for i in range(1, len(route)):
        if np.linalg.norm(route[i] - route[keep[-1]]) > 1e-6:
            keep.append(i)
    return map_data, route[keep]


def test_left_and_right_completed_turns_for_subject_and_opponent():
    scn = synth.left_turn_passes_first()
    ctx = _ctx(scn)
    turn = find_turns(ctx, 0)
    assert len(turn) == 1
    t = turn[0]
    assert t.agent == 0
    assert t.direction is TurnDirection.LEFT
    assert t.stage is TurnStage.COMPLETED
    assert t.intent_source is IntentSource.OBSERVED
    assert t.approach_lane == 1
    assert t.connector_lanes == (9,)
    assert t.exit_lane == 18
    assert t.doubts == ()
    assert t.stop_line_xy is not None
    assert t.t_first == 0
    assert t.t_enter is not None and t.t_turn_start is not None and t.t_exit is not None
    assert t.t_first <= t.t_enter <= t.t_turn_start <= t.t_exit
    assert t.route.ndim == 2 and t.route.shape[1] == 2
    assert np.all(np.isfinite(t.route))
    assert t.observed_length > 0.0
    route_length = float(np.sum(np.linalg.norm(np.diff(t.route, axis=0), axis=1)))
    assert route_length >= t.observed_length - 1e-3

    # The same function works for the oncoming vehicle (straight => no turn).
    assert find_turns(ctx, 1) == []

    # Right turn: same function, mirrored direction and connector.
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="right")
    b.add_agent(synth.route(0, "right"), synth.constant_speed(6.0), 14.0)
    scn_r = b.build()
    tr_r = find_turns(_ctx(scn_r), 0)
    assert len(tr_r) == 1
    assert tr_r[0].direction is TurnDirection.RIGHT
    assert tr_r[0].stage is TurnStage.COMPLETED
    assert tr_r[0].connector_lanes == (13,)
    assert tr_r[0].exit_lane == 20
    assert tr_r[0].doubts == ()


def test_in_progress_turn_ends_mid_connector():
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="ip")
    valid = np.ones(91, dtype=bool)
    valid[30:] = False
    b.add_agent(synth.route(0, "left"), synth.constant_speed(7.0), 14.0, valid=valid)
    scn = b.build()
    ts = find_turns(_ctx(scn), 0)
    assert len(ts) == 1
    t = ts[0]
    assert t.direction is TurnDirection.LEFT
    assert t.stage is TurnStage.IN_PROGRESS
    assert t.t_exit is None
    assert t.doubts == ()
    # Extension still runs along the rest of the connector and 15 m past it.
    assert np.linalg.norm(t.route[-1] - t.route[0]) > 25.0


def test_waiting_dedicated_left_lane_has_no_doubt_and_extends_route():
    b = synth.SceneBuilder(_map_with_left_turn_only(), scenario_id="dedicated")
    b.add_agent(synth.route(0, "left"), synth.stop_and_wait(6.0, 2.0), 16.0)
    scn = b.build()
    ts = find_turns(_ctx(scn), 0)
    assert len(ts) == 1
    t = ts[0]
    assert t.direction is TurnDirection.LEFT
    assert t.stage is TurnStage.WAITING
    assert t.intent_source is IntentSource.DEDICATED_LANE
    assert t.doubts == ()
    assert t.connector_lanes == (9,)
    assert t.t_turn_start is None and t.t_exit is None
    assert t.observed_length == pytest.approx(9.0, abs=0.5)
    # Route continues through the connector and ends ~15 m beyond its exit.
    connector_end = scn.map.lanes[9].centerline[-1].astype(np.float64)
    assert np.linalg.norm(t.route[-1] - connector_end) == pytest.approx(15.0, abs=1.0)


def test_waiting_mixed_lane_returns_each_possible_turn_with_intent_unknown():
    scn = synth.waits_until_end()
    ts = find_turns(_ctx(scn), 0)
    assert {t.direction for t in ts} == {TurnDirection.LEFT, TurnDirection.RIGHT}
    for t in ts:
        assert t.stage is TurnStage.WAITING
        assert t.doubts == ("intent_unknown",)
        assert t.intent_source is IntentSource.INFERRED
        assert t.approach_lane == 1
        assert t.route.shape[0] >= 2
    # Straight-through traffic is not returned as a turn.
    assert find_turns(_ctx(synth.crossing_two_vehicles()), 0) == []
    assert find_turns(_ctx(synth.crossing_two_vehicles()), 1) == []


def test_curve_lane_change_and_uturn_are_not_turns():
    # Curved road without an intersection connector.
    pts = []
    center = np.array([0.0, 20.0])
    for ang in np.linspace(-np.pi / 2.0, 0.0, 32):
        pts.append(center + 20.0 * np.array([np.cos(ang), np.sin(ang)]))
    lane = Lane(
        1,
        LaneType.SURFACE_STREET,
        11.0,
        False,
        np.asarray(pts, dtype=np.float32),
        [],
        [],
    )
    map_curve = MapData({1: lane}, [], {}, {}, [], [])
    b = synth.SceneBuilder(map_curve, scenario_id="curve")
    b.add_agent(np.asarray(pts), synth.constant_speed(5.0), 0.0)
    assert find_turns(_ctx(b.build()), 0) == []

    # Lane change on a two-lane road.
    scn_lc = synth.lane_change_with_trailing_vehicle()
    assert find_turns(_ctx(scn_lc), 0) == []

    # U-turn arc (about 180 degrees) at a junction.
    map_u, route_u = _arc_map(180.0)
    b_u = synth.SceneBuilder(map_u, scenario_id="uturn")
    b_u.add_agent(route_u, synth.constant_speed(5.0), 10.0)
    assert find_turns(_ctx(b_u.build()), 0) == []


def test_driveway_exit_is_not_a_turn():
    m = synth.build_cross_intersection_map()
    # Driveway covering the middle of the left-turn connector.
    m.driveways[1] = np.array(
        [[-1.5, -0.5], [2.5, -0.5], [2.5, 3.5], [-1.5, 3.5]], dtype=np.float32
    )
    b = synth.SceneBuilder(m, scenario_id="driveway")
    b.add_agent(synth.route(0, "left"), synth.constant_speed(7.0), 14.0)
    assert find_turns(_ctx(b.build()), 0) == []


def test_waiting_mixed_lane_matches_exit_topology():
    # Lane 1 with straight+left exits only: one possible turn (left).
    m = synth.build_cross_intersection_map()
    m.lanes[1].exit_lanes = [5, 9]
    b = synth.SceneBuilder(m, scenario_id="mixed_left")
    b.add_agent(synth.route(0, "left"), synth.stop_and_wait(6.0, 2.0), 16.0)
    ts = find_turns(_ctx(b.build()), 0)
    assert len(ts) == 1
    assert ts[0].direction is TurnDirection.LEFT
    assert ts[0].stage is TurnStage.WAITING
    assert ts[0].doubts == ("intent_unknown",)


def test_observation_starting_mid_connector_recovers_or_leaves_fields_none():
    # Start observation at step 20, already in the left connector (~3 m in).
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(), scenario_id="mid", current_time_index=20
    )
    valid = np.ones(91, dtype=bool)
    valid[:20] = False
    b.add_agent(synth.route(0, "left"), synth.constant_speed(7.0), 14.0, valid=valid)
    scn = b.build()
    ts = find_turns(_ctx(scn), 0)
    assert len(ts) == 1
    t = ts[0]
    assert t.approach_lane == 1
    assert t.stop_line_xy is not None
    assert t.t_first == 20
    assert t.t_enter is None  # crossing happened before observation
    assert t.t_turn_start is None
    assert t.stage is TurnStage.COMPLETED
    assert t.exit_lane == 18

    # Same observation but the connector has no entry_lanes: unknown fields stay None.
    m = synth.build_cross_intersection_map()
    m.lanes[9].entry_lanes = []
    b2 = synth.SceneBuilder(m, scenario_id="mid2", current_time_index=20)
    b2.add_agent(synth.route(0, "left"), synth.constant_speed(7.0), 14.0, valid=valid)
    ts2 = find_turns(_ctx(b2.build()), 0)
    assert len(ts2) == 1
    t2 = ts2[0]
    assert t2.direction is TurnDirection.LEFT
    assert t2.approach_lane is None
    assert t2.stop_line_xy is None
    assert t2.t_enter is None


def test_aborted_turn_is_reported_as_aborted():
    # East approach, turns ~40 degrees into the left connector, then steers
    # back to the original direction and continues straight.
    radius = synth.LEFT_RADIUS
    start = np.array([-5.0, -1.75])
    center = np.array([-5.0, 5.0])
    angs = np.linspace(-np.pi / 2.0, -np.pi / 2.0 + np.deg2rad(40.0), 20)
    arc = center[None, :] + radius * np.stack([np.cos(angs), np.sin(angs)], axis=1)
    arc[0] = start
    p0 = arc[-1]
    h = np.deg2rad(40.0)
    r2 = 5.0
    c2 = p0 + r2 * np.array([np.sin(h), -np.cos(h)])
    phi0 = np.arctan2(p0[1] - c2[1], p0[0] - c2[0])
    phis = phi0 - np.linspace(0.0, np.deg2rad(40.0), 15)[1:]
    arc2 = c2[None, :] + r2 * np.stack([np.cos(phis), np.sin(phis)], axis=1)
    p1 = arc2[-1]
    exit_pts = np.stack([p1 + np.array([1.0, 0.0]) * d for d in np.linspace(1.0, 55.0, 28)], axis=0)
    path = np.concatenate([np.array([[-40.0, -1.75]]), arc, arc2, exit_pts], axis=0)
    keep = [0]
    for i in range(1, len(path)):
        if np.linalg.norm(path[i] - path[keep[-1]]) > 1e-6:
            keep.append(i)
    path = path[keep]
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="abort")
    b.add_agent(path, synth.constant_speed(6.0), 10.0)
    ts = find_turns(_ctx(b.build()), 0)
    assert any(t.stage is TurnStage.ABORTED for t in ts)
    aborted = next(t for t in ts if t.stage is TurnStage.ABORTED)
    assert aborted.direction is TurnDirection.LEFT
    assert aborted.doubts == ()


def test_near_angle_turn_is_returned_with_doubt():
    map_small, route_small = _arc_map(35.0)
    b = synth.SceneBuilder(map_small, scenario_id="small")
    b.add_agent(route_small, synth.constant_speed(6.0), 10.0)
    ts = find_turns(_ctx(b.build()), 0)
    assert len(ts) == 1
    assert ts[0].direction is TurnDirection.LEFT
    assert ts[0].stage is TurnStage.COMPLETED
    assert "turn_angle_small" in ts[0].doubts


def test_connector_missing_turn_is_returned_with_doubt():
    scn = synth.left_turn_passes_first()
    ctx = ScenarioContext(scn, load_signals=False)
    original = ctx.lane_track(0)
    # Simulate the lane matcher missing the left connector.
    lane_id = np.where(original.lane_id == 9, -1, original.lane_id)
    track = dataclasses.replace(
        original,
        lane_id=lane_id,
        sequence=[(-1 if lid == 9 else lid, a, b) for lid, a, b in original.sequence],
    )
    ctx._lane_tracks[0] = track
    ts = find_turns(ctx, 0)
    assert len(ts) == 1
    assert ts[0].direction is TurnDirection.LEFT
    assert ts[0].connector_lanes == (9,)
    assert "connector_missing" in ts[0].doubts


def test_find_turns_memo_separates_configs():
    from dataclasses import replace

    from womdmine.maneuvers.turns import DEFAULT_CONFIG, find_turns

    map_small, route_small = _arc_map(35.0)
    b = synth.SceneBuilder(map_small, scenario_id="cfg")
    b.add_agent(route_small, synth.constant_speed(6.0), 10.0)
    ctx = _ctx(b.build())
    default_turns = find_turns(ctx, 0)
    assert len(default_turns) == 1 and default_turns[0].doubts == ("turn_angle_small",)
    stricter = replace(DEFAULT_CONFIG, min_turn_deg=60.0, near_turn_margin_deg=15.0)
    assert find_turns(ctx, 0, stricter) == []
    # Same config again hits the memo and still gives the same answer.
    assert find_turns(ctx, 0) == default_turns


def test_route_after_the_turn_does_not_lead_around_the_block() -> None:
    map_data, path = _arc_map(90.0)
    end, start = map_data.lanes[3].centerline[-1], map_data.lanes[1].centerline[0]
    # The road after the exit lane, where the vehicle ends up, leads back to the
    # approach lane around the block.
    loop = np.array(
        [end, [end[0], 60.0], [-60.0, 60.0], [-60.0, start[1]], start], dtype=np.float32
    )
    map_data.lanes[3].exit_lanes = [5]
    map_data.lanes[5] = Lane(5, LaneType.SURFACE_STREET, 11.0, False, loop, [3], [1])
    map_data.lanes[1].entry_lanes = [5]
    b = synth.SceneBuilder(map_data, scenario_id="block")
    b.add_agent(path, synth.constant_speed(9.0), 2.0)
    (turn,) = find_turns(_ctx(b.build()), 0)
    assert turn.stage is TurnStage.COMPLETED
    route_length = float(np.sum(np.linalg.norm(np.diff(turn.route, axis=0), axis=1)))
    assert route_length - turn.observed_length <= 20.0
