"""Synthetic checks for the B2 merge detector (detectors.b2)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from womdmine import geometry, synth
from womdmine.context import ScenarioContext
from womdmine.detectors import b2
from womdmine.events import EventType, Evidence, Outcome
from womdmine.maneuvers import merges
from womdmine.types import Lane, LaneNeighbor, LaneType, MapData


def _ctx(scenario) -> ScenarioContext:
    return ScenarioContext(scenario, load_signals=False)


def _merge_scenario(agents, *, scenario_id: str = "merge", ttp_indices=(0,)):
    builder = synth.SceneBuilder(synth.build_merge_map(), scenario_id=scenario_id)
    for side, plan, s0, valid in agents:
        builder.add_agent(
            synth.merge_route(side),
            plan,
            s0,
            valid=valid,
        )
    return builder.build(sdc_index=0, ttp_indices=list(ttp_indices))


def _run(agents):
    scenario = _merge_scenario(agents)
    ctx = _ctx(scenario)
    return b2.detect(ctx), b2.near_misses(ctx)


def _lane(
    lid: int,
    points,
    *,
    entry: list[int] | None = None,
    exit: list[int] | None = None,
    left: list[LaneNeighbor] | None = None,
    right: list[LaneNeighbor] | None = None,
) -> Lane:
    return Lane(
        id=lid,
        type=LaneType.SURFACE_STREET,
        speed_limit_mps=11.0,
        interpolating=False,
        centerline=np.asarray(points, dtype=np.float32),
        entry_lanes=list(entry or []),
        exit_lanes=list(exit or []),
        left_neighbors=list(left or []),
        right_neighbors=list(right or []),
    )


def _smooth(a: tuple[float, float], b: tuple[float, float], n: int = 21) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)
    sy = t * t * (3.0 - 2.0 * t)
    return np.stack([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * sy], axis=1)


def test_subject_yields_to_opponent_and_enters_behind():
    events, near = _run(
        [
            (1, synth.stop_then_go(6.0, 2.0, 1.0, 2.0, 6.0), 20.0, None),
            (-1, synth.constant_speed(8.0), 0.0, None),
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B2
    assert event.subject_id == 100
    assert event.outcome is Outcome.YIELDED
    assert len(event.opponents) == 1
    opp = event.opponents[0]
    assert opp.id == 101
    assert opp.passed_before_subject is True
    assert Evidence.SUBJECT_STOPPED in opp.evidence or Evidence.SUBJECT_DECEL in opp.evidence
    assert near == []


def test_subject_enters_before_opponent():
    events, _ = _run(
        [
            (1, synth.constant_speed(8.0), 8.0, None),
            (-1, synth.constant_speed(8.0), 0.0, None),
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B2
    assert event.outcome is Outcome.WENT_FIRST
    assert len(event.opponents) == 1
    assert event.opponents[0].passed_before_subject is False
    assert Evidence.SHORT_PET in event.opponents[0].evidence


def test_observation_ending_before_merge_still_uses_projection():
    valid = np.zeros(91, dtype=bool)
    valid[:46] = True  # observation ends while the subject is still on the approach
    scenario = _merge_scenario(
        [
            (1, synth.stop_then_go(8.0, 2.0, 3.0, 2.0, 8.0), 0.0, valid),
            (-1, synth.constant_speed(8.0), 0.0, None),
        ]
    )
    ctx = _ctx(scenario)
    subject_merges = merges.find_merges(ctx, 0)
    assert len(subject_merges) == 1
    assert subject_merges[0].stage.value == "in_progress"

    events = b2.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B2
    assert event.outcome is Outcome.UNRESOLVED
    assert len(event.opponents) == 1
    assert event.opponents[0].passed_before_subject is True
    assert (
        Evidence.SUBJECT_STOPPED in event.opponents[0].evidence
        or Evidence.SUBJECT_DECEL in event.opponents[0].evidence
    )


def test_zipper_merge_has_both_neighbours_as_opponents():
    events, _ = _run(
        [
            (1, synth.constant_speed(6.0), 20.0, None),
            (-1, synth.constant_speed(6.0), 30.0, None),  # immediately ahead after merging
            (-1, synth.constant_speed(6.0), 10.0, None),  # immediately behind after merging
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B2
    assert {o.id for o in event.opponents} == {101, 102}
    assert event.outcome is Outcome.YIELDED
    before = {o.id: o.passed_before_subject for o in event.opponents}
    assert before == {101: True, 102: False}


def test_opponent_with_vehicle_in_between_is_not_an_opponent():
    # The far vehicle (102) would have a short PET with the subject too, but
    # 101 lies between it and the subject in the post-merge lane order.
    events, _ = _run(
        [
            (1, synth.constant_speed(12.0), 10.0, None),
            (-1, synth.constant_speed(12.0), 20.0, None),
            (-1, synth.constant_speed(12.0), 30.0, None),
        ]
    )
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B2
    assert [o.id for o in event.opponents] == [101]


def test_same_approach_leader_explains_slowing():
    without_leader, _ = _run(
        [
            (1, synth.stop_then_go(8.0, 2.0, 1.5, 2.0, 8.0), 0.0, None),
            (-1, synth.constant_speed(6.0), 0.0, None),
        ]
    )
    assert len(without_leader) == 1
    assert without_leader[0].type is EventType.B2

    with_leader, _ = _run(
        [
            (1, synth.stop_then_go(8.0, 2.0, 1.5, 2.0, 8.0), 0.0, None),
            (-1, synth.constant_speed(6.0), 0.0, None),
            (1, synth.constant_speed(2.0), 22.0, None),
        ]
    )
    assert with_leader == []


def test_distant_opponent_without_evidence_is_not_an_event():
    events, near = _run(
        [
            (1, synth.constant_speed(8.0), 35.0, None),
            (-1, synth.constant_speed(8.0), 0.0, None),
        ]
    )
    assert events == []
    assert near == []


def test_evidence_near_miss_when_pet_just_over_two_seconds():
    # Long downstream lane so both vehicles are still on it when the second
    # one merges; the merge point itself is the same as synth.build_merge_map.
    from womdmine.types import Lane, LaneType, MapData

    def _lane(lid, points, *, entry=None, exit=None):
        return Lane(
            id=lid,
            type=LaneType.SURFACE_STREET,
            speed_limit_mps=11.176,
            interpolating=False,
            centerline=np.asarray(points, dtype=np.float32),
            entry_lanes=list(entry or []),
            exit_lanes=list(exit or []),
            left_neighbors=[],
            right_neighbors=[],
        )

    long_map = MapData(
        lanes={
            1: _lane(1, synth.merge_lane_points(+1), exit=[3]),
            2: _lane(2, synth.merge_lane_points(-1), exit=[3]),
            3: _lane(3, [[10.0, 0.0], [200.0, 0.0]], entry=[1, 2]),
        },
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )

    def long_route(side: int) -> np.ndarray:
        approach = synth.merge_lane_points(side)
        return np.vstack([approach, np.array([[200.0, 0.0]])])

    builder = synth.SceneBuilder(long_map, scenario_id="merge_near_miss")
    builder.add_agent(long_route(+1), synth.constant_speed(8.0), 0.0)
    builder.add_agent(long_route(-1), synth.constant_speed(8.0), 22.0)
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    events = b2.detect(ctx)
    near = b2.near_misses(ctx)
    assert events == []
    assert len(near) == 1
    miss = near[0]
    assert miss.opponent_id == 101
    assert miss.failed_conditions == ["short_pet_s"]
    assert 2.0 <= miss.values["pet"] < 2.3


def test_doubtful_merge_is_a_condition_near_miss_not_an_event():
    long_map = MapData(
        lanes={
            1: _lane(1, [[-200.0, 1.75], [10.0, 1.75]], exit=[3]),
            2: _lane(2, [[-200.0, -1.75], [10.0, -1.75]], exit=[3]),
            3: _lane(3, [[10.0, 0.0], [50.0, 0.0]], entry=[1, 2]),
        },
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )
    valid = np.zeros(91, dtype=bool)
    valid[:21] = True  # stops 59 m before the merge: ended_far_before_merge
    builder = synth.SceneBuilder(long_map, scenario_id="doubtful")
    builder.add_agent(
        np.array([[-65.0, 1.75], [10.0, 1.75], [50.0, 0.0]]),
        synth.constant_speed(8.0),
        0.0,
        valid=valid,
    )
    builder.add_agent(
        np.array([[-65.0, -1.75], [10.0, -1.75], [50.0, 0.0]]),
        synth.constant_speed(8.0),
        0.0,
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    assert b2.detect(ctx) == []
    near = b2.near_misses(ctx)
    assert len(near) == 1
    assert near[0].type is EventType.B2
    assert near[0].failed_conditions == ["ended_far_before_merge"]
    assert near[0].opponent_id is None


def _parallel_merge_map() -> MapData:
    return MapData(
        lanes={
            1: _lane(1, [[-30.0, 1.75], [10.0, 1.75]], exit=[3]),
            2: _lane(2, [[-30.0, -1.75], [10.0, -1.75]], exit=[3]),
            3: _lane(3, [[10.0, 0.0], [50.0, 0.0]], entry=[1, 2], exit=[4]),
            4: _lane(4, [[50.0, 0.0], [70.0, 0.0]], entry=[3]),
        },
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )


def test_merge_entered_by_lane_change_is_not_excluded():
    subject_route = np.vstack(
        [
            np.array([[-25.0, 1.75], [-5.0, 1.75]]),
            _smooth((-5.0, 1.75), (5.0, -1.75)),
            np.array([[5.0, -1.75], [10.0, -1.75]]),
            _smooth((10.0, -1.75), (15.0, 0.0), 11),
            np.array([[70.0, 0.0]]),
        ]
    )
    opponent_route = np.vstack(
        [
            np.array([[-25.0, 1.75], [10.0, 1.75]]),
            _smooth((10.0, 1.75), (15.0, 0.0), 11),
            np.array([[70.0, 0.0]]),
        ]
    )
    builder = synth.SceneBuilder(_parallel_merge_map(), scenario_id="lane_change_merge")
    builder.add_agent(subject_route, synth.constant_speed(8.0), 5.0)
    builder.add_agent(opponent_route, synth.constant_speed(8.0), 0.0)
    scenario = builder.build(sdc_index=0, ttp_indices=[0])
    ctx = _ctx(scenario)
    subject_merges = merges.find_merges(ctx, 0)
    assert len(subject_merges) == 1
    assert subject_merges[0].entered_by_lane_change is True

    events = b2.detect(ctx)
    assert len(events) == 1
    event = events[0]
    assert event.type is EventType.B2
    assert event.outcome is Outcome.WENT_FIRST
    assert [o.id for o in event.opponents] == [101]


def _near_merge_scene(separation: float, speed: float = 2.0, s0_a: float = 34.0, s0_b: float = 34.0):
    half = 0.5 * float(separation)

    def lane(lid, points, entry=None, exit=None):
        return Lane(
            id=lid,
            type=LaneType.SURFACE_STREET,
            speed_limit_mps=11.0,
            interpolating=False,
            centerline=np.asarray(points, dtype=np.float32),
            entry_lanes=list(entry or []),
            exit_lanes=list(exit or []),
            left_neighbors=[],
            right_neighbors=[],
        )

    map_data = MapData(
        lanes={
            1: lane(1, [[-30.0, 1.75], [0.0, 1.75], [2.0, half], [10.0, half]], exit=[3]),
            2: lane(2, [[-30.0, -1.75], [0.0, -1.75], [2.0, -half], [10.0, -half]], exit=[3]),
            3: lane(3, [[10.0, 0.0], [80.0, 0.0]], entry=[1, 2]),
        },
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )

    def route(side: int) -> np.ndarray:
        y = half if side > 0 else -half
        return np.array(
            [[-30.0, side * 1.75], [0.0, side * 1.75], [2.0, y], [10.0, y], [80.0, 0.0]],
            dtype=np.float64,
        )

    builder = synth.SceneBuilder(map_data, scenario_id="near_merge_lateral")
    builder.add_agent(route(+1), synth.constant_speed(speed), s0_a)
    builder.add_agent(route(-1), synth.constant_speed(speed), s0_b)
    return builder.build(sdc_index=0, ttp_indices=[0])


def test_same_column_approach_lanes_are_not_b2_opponents():
    # With these map lanes the two observed pre-merge paths stay 0.6 or 0.9 m
    # apart: never 1 m apart.  Such a pair is one column, not a merge conflict.
    for separation in (0.6, 0.9):
        ctx = _ctx(_near_merge_scene(separation))
        base = b2._analyze(
            ctx,
            replace(b2.CONFIG, min_lateral_offset_m=0.0),
        )
        assert len(base.events) == 1
        assert b2.detect(ctx) == []

    # Exactly 1.0 m counts as separated: the boundary pair remains an event.
    boundary_ctx = _ctx(_near_merge_scene(1.0))
    events = b2.detect(boundary_ctx)
    assert len(events) == 1
    assert events[0].type is EventType.B2
    assert [o.id for o in events[0].opponents] == [101]


def test_lateral_offsets_ignore_projection_beyond_route_ends_and_keep_unmeasurable():
    route = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    points = np.array(
        [[5.0, 1.0], [5.0, -2.0], [-1.0, 0.0], [11.0, 0.0], [0.0, 2.0], [10.0, -2.0]],
        dtype=np.float64,
    )
    offsets = geometry.polyline_lateral_offsets(points, route)
    assert offsets[0] == pytest.approx(1.0)
    assert offsets[1] == pytest.approx(2.0)
    assert np.isnan(offsets[2]) and np.isnan(offsets[3])
    assert offsets[4] == pytest.approx(2.0)
    assert offsets[5] == pytest.approx(2.0)

    ctx = _ctx(_near_merge_scene(0.6))
    m0 = merges.find_merges(ctx, 0)[0]
    m1 = merges.find_merges(ctx, 1)[0]
    assert not b2._separate_approach_lanes(ctx, 0, m0, 1, m1, b2.CONFIG)
    # No route segment to project onto -> no measurable point -> keep opponent.
    no_route0 = replace(m0, route=m0.route[:1])
    no_route1 = replace(m1, route=m1.route[:1])
    assert b2._separate_approach_lanes(ctx, 0, no_route0, 1, no_route1, b2.CONFIG)
