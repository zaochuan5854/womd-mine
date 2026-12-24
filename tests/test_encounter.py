from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import Polygon

from womomine import evidence, synth
from womomine.context import ScenarioContext
from womomine.encounter import (
    Encounter,
    OpponentCandidate,
    assess,
    build_event,
    condition_near_miss,
    evidence_near_misses,
)
from womomine.events import (
    ConflictLocation,
    EventType,
    Evidence,
    IntentSource,
    Outcome,
    event_from_json,
    event_to_json,
    near_miss_from_json,
    near_miss_to_json,
)
from womomine.signals import (
    SignalClassification,
    SignalControl,
    SignalSource,
    SignalState,
)

REGION = np.array([[8.5, -1.5], [11.5, -1.5], [11.5, 1.5], [8.5, 1.5]], dtype=np.float64)


def _ctx(scn) -> ScenarioContext:
    return ScenarioContext(scn, load_signals=False)


def _local_region(scn, raw_point, half: float = 2.5) -> np.ndarray:
    c = synth.raw_to_local(scn, raw_point)
    return np.array(
        [
            [c[0] - half, c[1] - half],
            [c[0] + half, c[1] - half],
            [c[0] + half, c[1] + half],
            [c[0] - half, c[1] + half],
        ],
        dtype=np.float64,
    )


def _local_route(scn, direction: int, turn: str = "straight") -> np.ndarray:
    return np.asarray(synth.route(direction, turn), dtype=np.float64) - scn.origin[:2]


def _left_turn_scene(*, wait_s: float = 1.2, opp_s0: float = 0.0, extra_agent: bool = False):
    b = synth.SceneBuilder(synth.build_cross_intersection_map(with_stop_signs=False))
    b.add_agent(synth.route(0, "left"), synth.stop_then_go(6.0, 2.0, wait_s, 2.0, 6.0), 16.0)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), opp_s0)
    if extra_agent:
        b.add_agent(
            np.array([[24.0, -24.0], [25.0, -24.0]]),
            synth.constant_speed(0.0),
            0.0,
        )
    return b.build()


def _left_encounter(
    scn,
    *,
    candidates: tuple[OpponentCandidate, ...] | None = None,
    bystanders: tuple[OpponentCandidate, ...] = (),
    config: evidence.EvidenceConfig = evidence.DEFAULT_CONFIG,
) -> Encounter:
    region = _local_region(scn, synth.left_turn_conflict_point())
    if candidates is None:
        candidates = (OpponentCandidate(1, region, _local_route(scn, 2, "straight")),)
    return Encounter(
        type=EventType.A1,
        subject=0,
        route=_local_route(scn, 0, "left"),
        candidates=candidates,
        bystanders=bystanders,
        intent_source=IntentSource.OBSERVED,
        evidence_config=config,
    )


def _cross_scene(subject_plan, opponent_plan, *, oy: float = -42.0, subject_valid=None):
    b = synth.SceneBuilder(synth.build_cross_intersection_map(with_stop_signs=False))
    b.add_agent(
        np.array([[0.0, 0.0], [55.0, 0.0]]),
        subject_plan,
        0.0,
        valid=subject_valid,
    )
    b.add_agent(np.array([[10.0, oy], [10.0, 60.0]]), opponent_plan, 0.0)
    return b.build()


def _cross_encounter(scn, *, opponent_route=None) -> Encounter:
    if opponent_route is None:
        opponent_route = np.array([[10.0, -60.0], [10.0, 60.0]], dtype=np.float64)
    return Encounter(
        type=EventType.A1,
        subject=0,
        route=np.array([[0.0, 0.0], [55.0, 0.0]], dtype=np.float64),
        candidates=(OpponentCandidate(1, REGION, opponent_route),),
        intent_source=IntentSource.OBSERVED,
    )


def test_assess_passes_other_candidates_and_builds_event_fields():
    b = synth.SceneBuilder(synth.build_cross_intersection_map(with_stop_signs=False))
    b.add_agent(
        np.array([[0.0, 0.0], [55.0, 0.0]]), synth.stop_then_go(4.0, 2.0, 0.05, 2.0, 4.0), 0.0
    )
    b.add_agent(np.array([[10.0, -46.0], [10.0, 60.0]]), synth.constant_speed(8.0), 0.0)
    b.add_agent(np.array([[10.0, -14.0], [10.0, 60.0]]), synth.constant_speed(8.0), 0.0)
    scn = b.build()
    ctx = _ctx(scn)
    far = OpponentCandidate(1, REGION, None, location=ConflictLocation.ROADWAY)
    near = OpponentCandidate(2, REGION, None)
    route = np.array([[0.0, 0.0], [55.0, 0.0]], dtype=np.float64)

    alone = assess(
        ctx,
        Encounter(
            type=EventType.A1,
            subject=0,
            route=route,
            candidates=(far,),
            intent_source=IntentSource.OBSERVED,
        ),
    )
    assert Evidence.SUBJECT_STOPPED in alone.assessments[0].evidence

    both = assess(
        ctx,
        Encounter(
            type=EventType.A1,
            subject=0,
            route=route,
            candidates=(far, near),
            intent_source=IntentSource.OBSERVED,
        ),
    )
    far_a, near_a = both.assessments
    assert Evidence.SUBJECT_STOPPED not in far_a.evidence
    assert far_a.rejected[Evidence.SUBJECT_STOPPED] is evidence.RejectionReason.OTHER_OPPONENT
    assert near_a.has_evidence
    event = build_event(ctx, both)
    assert [o.id for o in event.opponents] == [101, 102]
    assert event.num_opponents == 2
    assert event.opponents[0].location is ConflictLocation.ROADWAY
    assert event.opponents[1].location is None
    assert event.type is EventType.A1
    assert event.intent_source is IntentSource.OBSERVED
    assert event.is_sdc is True and event.is_ttp is True


def test_event_identity_signal_censoring_region_and_d1():
    scn = _left_turn_scene(extra_agent=True)
    ctx = _ctx(scn)
    region_on = _local_region(scn, synth.left_turn_conflict_point())
    region_off = _local_region(scn, np.array([24.0, -24.0]), 1.5)
    oncoming = OpponentCandidate(
        1,
        region_on,
        _local_route(scn, 2, "straight"),
        location=ConflictLocation.EXIT_CROSSWALK,
    )
    irrelevant = OpponentCandidate(2, region_off, None, location=ConflictLocation.ROADWAY)
    encounter = _left_encounter(scn, candidates=(oncoming, irrelevant))
    assessed = assess(ctx, encounter)
    assert not assessed.assessments[1].has_evidence

    signal = SignalClassification(SignalControl.PERMISSIVE, SignalSource.RECORDED, SignalState.GO)
    event = build_event(ctx, assessed, signal)
    assert [o.id for o in event.opponents] == [101]
    assert event.num_opponents == 1
    assert event.opponents[0].location is ConflictLocation.EXIT_CROSSWALK
    assert event.is_sdc is True and event.is_ttp is True
    assert event.signal_state == int(SignalState.GO)
    assert event.signal_control is SignalControl.PERMISSIVE
    assert event.signal_source is SignalSource.RECORDED
    assert event.region is not None
    assert np.allclose(event.region, assessed.assessments[0].region)
    assert Polygon(event.region).equals(Polygon(region_on))
    # The conflict already holds at step 0, so its beginning was not observed.
    assert event.left_censored is True and event.right_censored is False
    assert event.d1_tag is False
    roundtrip = event_from_json(event_to_json(event))
    assert roundtrip == event

    unknown = SignalClassification(
        SignalControl.AMBIGUOUS, SignalSource.INFERRED, SignalState.UNKNOWN
    )
    event2 = build_event(ctx, assessed, unknown)
    assert event2.signal_state is None
    assert event2.signal_control is SignalControl.AMBIGUOUS
    assert event2.signal_source is SignalSource.INFERRED

    # Flags for a subject that is only a TTP vehicle.
    scn2 = copy.deepcopy(scn)
    scn2.sdc_index = 1
    scn2.ttp_indices = [0]
    ctx2 = _ctx(scn2)
    event3 = build_event(ctx2, assess(ctx2, _left_encounter(scn2)))
    assert event3.subject_id == 100
    assert event3.is_sdc is False and event3.is_ttp is True

    # Censoring marks a conflict whose start or region exit was not observed.
    scn_left = copy.deepcopy(scn)
    scn_left.agents.valid[1, :5] = False
    event_left = build_event(_ctx(scn_left), assess(_ctx(scn_left), _left_encounter(scn_left)))
    assert event_left.left_censored is True and event_left.right_censored is False
    # Both were visible before the opponent came within 6 s: the start was observed.
    scn_far = _cross_scene(synth.constant_speed(5.0), synth.constant_speed(8.0), oy=-56.0)
    assessed_far = assess(_ctx(scn_far), _left_encounter(scn_far))
    assert assessed_far.assessments[0].conflict_runs[0][0] > 0
    assert build_event(_ctx(scn_far), assessed_far).left_censored is False
    # Disappearing after the opponent has already cleared the region is not right-censored.
    scn_right = copy.deepcopy(scn)
    scn_right.agents.valid[1, 60:] = False
    event_right = build_event(_ctx(scn_right), assess(_ctx(scn_right), _left_encounter(scn_right)))
    assert event_right.right_censored is False
    # Disappearing before the opponent leaves the region is right-censored.
    scn_cut = copy.deepcopy(scn)
    scn_cut.agents.valid[1, 40:] = False
    event_cut = build_event(_ctx(scn_cut), assess(_ctx(scn_cut), _left_encounter(scn_cut)))
    assert event_cut.right_censored is True

    # D1 tag from PET < 1 s (other D1 conditions are covered by evidence tests).
    scn_d1 = _cross_scene(synth.constant_speed(5.0), synth.constant_speed(8.0), oy=-33.0)
    ctx_d1 = _ctx(scn_d1)
    event_d1 = build_event(ctx_d1, assess(ctx_d1, _cross_encounter(scn_d1)))
    assert event_d1.min_pet is not None and event_d1.min_pet < 1.0
    assert event_d1.d1_tag is True


def test_waiting_until_end_is_unresolved():
    base = synth.PREBUILT["waits_until_end"]()
    scn = replace(base, map=replace(base.map, stop_signs=[]))
    ctx = _ctx(scn)
    assessed = assess(ctx, _left_encounter(scn))
    assert assessed.has_evidence
    assert assessed.summary.outcome is Outcome.UNRESOLVED
    event = build_event(ctx, assessed)
    assert event.outcome is Outcome.UNRESOLVED
    assert event.t_decision is None
    assert event.t_conflict is None
    assert event.t_end == 90


def test_evidence_near_misses_conditions_and_exclusions():
    # PET just above 3 s: relaxing short_pet_s by 0.3 s makes it evidence.
    scn = _cross_scene(synth.constant_speed(8.0), synth.constant_speed(8.0), oy=-42.0)
    ctx = _ctx(scn)
    assessed = assess(ctx, _cross_encounter(scn))
    assert not assessed.assessments[0].evidence
    misses = evidence_near_misses(ctx, assessed)
    assert len(misses) == 1
    assert misses[0].failed_conditions == ["short_pet_s"]
    assert misses[0].opponent_id == 101
    assert misses[0].values["pet"] == pytest.approx(assessed.assessments[0].pet)

    # Far outside the relaxation width: not a near miss.
    scn_far = _cross_scene(synth.constant_speed(8.0), synth.constant_speed(8.0), oy=-46.0)
    ctx_far = _ctx(scn_far)
    assert evidence_near_misses(ctx_far, assess(ctx_far, _cross_encounter(scn_far))) == []

    # Braking just under the 1.5 m/s^2 threshold.
    plan = synth.SpeedPlan(10.0, [synth.Phase(1.0, -1.3)])
    scn_decel = _cross_scene(plan, synth.constant_speed(8.0), oy=-46.0)
    ctx_decel = _ctx(scn_decel)
    misses_decel = evidence_near_misses(ctx_decel, assess(ctx_decel, _cross_encounter(scn_decel)))
    assert [m.failed_conditions for m in misses_decel] == [["decel_mps2"]]
    assert misses_decel[0].values["decel_mps2"] == pytest.approx(1.3, abs=0.01)

    # Slow duration 0.8 s: relaxing slow_min_s to 0.8 s makes it evidence.
    valid = np.zeros(91, dtype=bool)
    valid[:9] = True
    scn_slow = _cross_scene(
        synth.constant_speed(1.5), synth.constant_speed(8.0), oy=-20.0, subject_valid=valid
    )
    ctx_slow = _ctx(scn_slow)
    misses_slow = evidence_near_misses(ctx_slow, assess(ctx_slow, _cross_encounter(scn_slow)))
    assert [m.failed_conditions for m in misses_slow] == [["slow_min_s"]]
    assert misses_slow[0].values["slow_duration_s"] == pytest.approx(0.8)

    # Needs two thresholds relaxed (speed 2.1 and duration 0.8 s): excluded.
    two_plan = synth.SpeedPlan(2.1, [synth.Phase(0.8, 0.0), synth.Phase(0.3, 20.0)])
    scn_two = _cross_scene(two_plan, synth.constant_speed(8.0), oy=-50.0)
    ctx_two = _ctx(scn_two)
    two_assessed = assess(ctx_two, _cross_encounter(scn_two))
    assert not two_assessed.assessments[0].evidence
    assert evidence_near_misses(ctx_two, two_assessed) == []

    # Paths that do not overlap are never near misses.
    scn_path = _cross_scene(synth.constant_speed(8.0), synth.constant_speed(8.0), oy=-42.0)
    ctx_path = _ctx(scn_path)
    mismatch_route = np.array([[0.0, 3.5], [55.0, 3.5]], dtype=np.float64)
    path_assessed = assess(ctx_path, _cross_encounter(scn_path, opponent_route=mismatch_route))
    assert (
        path_assessed.assessments[0].eligibility_rejection
        is evidence.RejectionReason.NO_PATH_OVERLAP
    )
    assert evidence_near_misses(ctx_path, path_assessed) == []

    # A red-signal explanation is not a threshold problem.
    b = synth.SceneBuilder(synth.build_cross_intersection_map(with_stop_signs=False))
    b.add_agent(synth.route(0, "left"), synth.stop_then_go(6.0, 2.0, 4.0, 2.0, 6.0), 16.0)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 0.0)
    b.set_signal(synth.cross_lane_ids(0)["incoming"], np.full(91, 4, dtype=np.int8))
    scn_red = b.build()
    ctx_red = _ctx(scn_red)
    red_assessed = assess(ctx_red, _left_encounter(scn_red))
    assert not red_assessed.assessments[0].evidence
    assert (
        red_assessed.assessments[0].rejected[Evidence.SUBJECT_STOPPED]
        is evidence.RejectionReason.RED_SIGNAL
    )
    assert evidence_near_misses(ctx_red, red_assessed) == []


def test_condition_near_miss_identity_and_roundtrip():
    scn = _cross_scene(synth.constant_speed(8.0), synth.constant_speed(8.0), oy=-42.0)
    ctx = _ctx(scn)
    encounter = _cross_encounter(scn)
    nm = condition_near_miss(ctx, encounter, 1, "yield_evidence", {"wait_s": 0.4, "flag": None})
    assert nm.type is EventType.A1
    assert nm.subject_id == 100 and nm.opponent_id == 101
    assert nm.failed_conditions == ["yield_evidence"]
    assert nm.values == {"wait_s": 0.4, "flag": None}
    assert near_miss_from_json(near_miss_to_json(nm)) == nm
    nm_none = condition_near_miss(ctx, encounter, None, "intent_unknown", {"dist_m": 12.5})
    assert nm_none.opponent_id is None


def _pedestrian_left_turn_scene(*, wait_s: float, opp_s0: float):
    b = synth.SceneBuilder(synth.build_cross_intersection_map(with_stop_signs=False))
    b.add_agent(synth.route(0, "left"), synth.stop_then_go(6.0, 2.0, wait_s, 2.0, 6.0), 16.0)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), opp_s0)
    b.add_agent(
        np.array([[7.0, -5.0], [7.0, 5.0]]),
        synth.constant_speed(0.8),
        0.0,
        agent_type=synth.AgentType.PEDESTRIAN,
        length=0.6,
        width=0.6,
    )
    return b.build()


def test_bystander_pedestrian_only_explains_stop_for_oncoming_car():
    scn = _pedestrian_left_turn_scene(wait_s=1.5, opp_s0=-50.0)
    ctx = _ctx(scn)
    oncoming = OpponentCandidate(
        1,
        _local_region(scn, synth.left_turn_conflict_point()),
        _local_route(scn, 2, "straight"),
    )
    pedestrian = OpponentCandidate(
        2,
        _local_region(scn, np.array([7.0, -1.75]), 1.5),
        np.asarray([[7.0, -5.0], [7.0, 5.0]], dtype=np.float64) - scn.origin[:2],
    )
    with_bystander = assess(
        ctx, _left_encounter(scn, candidates=(oncoming,), bystanders=(pedestrian,))
    )
    assert not with_bystander.assessments[0].evidence
    assert (
        with_bystander.assessments[0].rejected[Evidence.SUBJECT_STOPPED]
        is evidence.RejectionReason.OTHER_OPPONENT
    )
    assert not with_bystander.has_evidence
    assert build_event(ctx, with_bystander).opponents == []
    assert evidence_near_misses(ctx, with_bystander) == []

    # Without the pedestrian the same stop is evidence for the oncoming car.
    alone = assess(ctx, _left_encounter(scn, candidates=(oncoming,)))
    assert Evidence.SUBJECT_STOPPED in alone.assessments[0].evidence


def test_bystander_pedestrian_gone_evidence_for_oncoming_car_remains():
    scn = _pedestrian_left_turn_scene(wait_s=4.5, opp_s0=-40.0)
    ctx = _ctx(scn)
    oncoming = OpponentCandidate(
        1,
        _local_region(scn, synth.left_turn_conflict_point()),
        _local_route(scn, 2, "straight"),
    )
    pedestrian = OpponentCandidate(
        2,
        _local_region(scn, np.array([7.0, -1.75]), 1.5),
        np.asarray([[7.0, -5.0], [7.0, 5.0]], dtype=np.float64) - scn.origin[:2],
    )
    assessed = assess(ctx, _left_encounter(scn, candidates=(oncoming,), bystanders=(pedestrian,)))
    assessment = assessed.assessments[0]
    assert Evidence.SUBJECT_STOPPED in assessment.evidence
    assert (
        assessment.rejected.get(Evidence.SUBJECT_DECEL) is evidence.RejectionReason.OTHER_OPPONENT
    )
    event = build_event(ctx, assessed)
    assert [o.id for o in event.opponents] == [101]
    assert event.num_opponents == 1
    without_bystander = build_event(ctx, assess(ctx, _left_encounter(scn, candidates=(oncoming,))))
    assert event.rejected_gaps == without_bystander.rejected_gaps
    misses = evidence_near_misses(ctx, assessed)
    assert all(m.opponent_id != 102 for m in misses)
