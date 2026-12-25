from __future__ import annotations

from pathlib import Path

import pytest

from womdmine.events import (
    TYPE_PRIORITY,
    Event,
    EventType,
    IntentSource,
    NearMiss,
    Opponent,
    Outcome,
    YieldEvidence,
    deduplicate_events,
    event_from_dict,
    event_from_json,
    event_to_json,
    near_miss_from_json,
    near_miss_to_json,
    read_jsonl,
    write_jsonl,
)
from womdmine.signals import SignalControl, SignalSource
from womdmine.types import AgentType, SignalState

CHAPTER7_FIELDS = {
    "event_id",
    "interaction_id",
    "split",
    "shard",
    "scenario_id",
    "type",
    "also_matches",
    "subject_id",
    "is_sdc",
    "is_ttp",
    "opponents",
    "t_start",
    "t_decision",
    "t_conflict",
    "t_end",
    "outcome",
    "yield_evidence",
    "score",
    "min_pet",
    "min_ttc",
    "subject_max_decel",
    "required_decel",
    "wait_time",
    "rejected_gaps",
    "accepted_gap",
    "num_opponents",
    "occluded",
    "signal_state",
    "signal_control",
    "signal_source",
    "intent_source",
    "d1_tag",
    "left_censored",
    "right_censored",
    "track_jump",
}


def make_event(**kwargs) -> Event:
    defaults = {
        "split": "training",
        "shard": 0,
        "scenario_id": "scn",
        "type": EventType.A1,
        "subject_id": 1,
        "opponents": [],
    }
    defaults.update(kwargs)
    return Event(**defaults)


def test_event_dict_has_all_chapter7_fields_and_nulls():
    ev = make_event()
    d = ev.to_dict()
    assert set(d) == CHAPTER7_FIELDS
    assert d["min_pet"] is None and d["required_decel"] is None
    assert d["signal_control"] is None and d["occluded"] is None
    assert d["event_id"].startswith("evt_")
    assert d["interaction_id"].startswith("int_")


def test_event_validation():
    with pytest.raises(ValueError):
        make_event(type="Z9")
    with pytest.raises(ValueError):
        make_event(outcome="maybe")
    with pytest.raises(ValueError):
        make_event(yield_evidence="certain")
    with pytest.raises(ValueError):
        make_event(signal_control="greenish")
    with pytest.raises(ValueError):
        make_event(signal_source="guess")
    with pytest.raises(ValueError):
        make_event(intent_source="guess")
    with pytest.raises(ValueError):
        make_event(t_start=10, t_end=5)
    with pytest.raises(ValueError):
        make_event(t_start=10, t_decision=5)
    with pytest.raises(ValueError):
        make_event(t_start=91)
    with pytest.raises(ValueError):
        make_event(min_pet=float("nan"))
    with pytest.raises(ValueError):
        make_event(min_pet=-0.1)
    with pytest.raises(ValueError):
        make_event(shard=-1)
    with pytest.raises(ValueError):
        make_event(is_sdc=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_event(also_matches=[EventType.A1])  # cannot repeat own type
    with pytest.raises(ValueError):
        make_event(opponents=[Opponent(2), Opponent(2)])
    with pytest.raises(ValueError):
        Opponent(2, object_type="spaceship")
    ev = make_event(
        type=EventType.D1,
        signal_state=SignalState.GO,
        signal_control="permissive",
        signal_source="imputed",
        intent_source="dedicated_lane",
        opponents=[Opponent(2, object_type="vehicle", pet=1.5, min_ttc=2.0)],
        occluded=False,
        also_matches=("A1",),
    )
    assert ev.d1_tag is True
    assert ev.signal_state == int(SignalState.GO)
    assert ev.signal_control == SignalControl.PERMISSIVE
    assert ev.signal_source == SignalSource.IMPUTED
    assert ev.intent_source == IntentSource.DEDICATED_LANE
    assert ev.opponents[0].object_type == AgentType.VEHICLE
    assert ev.also_matches == [EventType.A1]


def test_event_id_and_interaction_id_stability():
    e1 = make_event(t_start=0, t_end=10, outcome="yielded")
    e2 = make_event(t_start=0, t_end=10, outcome="yielded")
    assert e1.event_id == e2.event_id
    assert e1.event_id == Event.from_dict(e1.to_dict()).event_id
    e3 = make_event(t_start=0, t_end=10, outcome="went_first")
    assert e3.event_id != e1.event_id

    e_ab = make_event(subject_id=1, opponents=[Opponent(2)], region=(0.0, 10.0))
    e_ba = make_event(subject_id=2, opponents=[Opponent(1)], region=(0.0, 10.0))
    e_ac = make_event(subject_id=1, opponents=[Opponent(3)])
    assert e_ab.interaction_id == e_ba.interaction_id
    assert e_ab.interaction_id != e_ac.interaction_id
    # Region is transient and not part of the output id.
    e_noregion = make_event(subject_id=1, opponents=[Opponent(2)])
    assert e_noregion.event_id == e_ab.event_id


def test_event_jsonl_roundtrip(tmp_path: Path):
    ev = make_event(
        type=EventType.A1,
        also_matches=[EventType.B1],
        subject_id=7,
        is_sdc=True,
        is_ttp=True,
        opponents=[
            Opponent(
                9,
                object_type=AgentType.PEDESTRIAN,
                passed_before_subject=True,
                pet=1.2,
                min_ttc=2.3,
                max_decel=1.8,
            )
        ],
        t_start=10,
        t_decision=20,
        t_conflict=30,
        t_end=60,
        outcome=Outcome.YIELDED,
        yield_evidence=YieldEvidence.STRONG,
        min_pet=1.2,
        min_ttc=2.3,
        subject_max_decel=1.8,
        required_decel=0.5,
        wait_time=2.0,
        rejected_gaps=3,
        accepted_gap=1.2,
        num_opponents=1,
        occluded=False,
        signal_state=6,
        signal_control=SignalControl.PERMISSIVE,
        signal_source=SignalSource.RECORDED,
        intent_source=IntentSource.OBSERVED,
        d1_tag=True,
        left_censored=True,
        right_censored=False,
    )
    assert set(ev.to_dict()) == CHAPTER7_FIELDS
    line = event_to_json(ev)
    assert event_from_json(line) == ev
    assert event_from_dict(ev.to_dict()) == ev
    path = tmp_path / "events.jsonl"
    assert write_jsonl(path, [ev, make_event(subject_id=2)]) == 2
    loaded = read_jsonl(path)
    assert loaded[0] == ev and len(loaded) == 2
    with pytest.raises(ValueError):
        event_from_dict({**ev.to_dict(), "unknown_field": 1})


def test_near_miss_validation_and_roundtrip():
    nm = NearMiss(
        split="training",
        shard=1,
        scenario_id="s",
        subject_id=1,
        opponent_id=2,
        type=EventType.A1,
        failed_conditions=["pet<3", "yield_evidence"],
        values={"pet": 4.2, "decel": 0.3, "count": 2, "missing": None},
    )
    d = nm.to_dict()
    assert d["failed_conditions"] == ["pet<3", "yield_evidence"]
    assert NearMiss.from_dict(d) == nm
    assert near_miss_from_json(near_miss_to_json(nm)) == nm
    with pytest.raises(ValueError):
        NearMiss(type="bad")
    with pytest.raises(ValueError):
        NearMiss(failed_conditions=[""])
    with pytest.raises(ValueError):
        NearMiss(values={"x": float("inf")})
    with pytest.raises(ValueError):
        NearMiss(values={"x": True})


def test_dedup_merges_same_subject_type_region_opponents():
    e1 = make_event(
        subject_id=1,
        type=EventType.A1,
        opponents=[Opponent(2, pet=2.0, min_ttc=3.0)],
        t_start=10,
        t_end=30,
        min_pet=2.0,
        min_ttc=3.0,
        num_opponents=1,
        region=(0.0, 0.0, 5.0, 5.0),
    )
    e2 = make_event(
        subject_id=1,
        type=EventType.A1,
        opponents=[Opponent(3, pet=1.0, min_ttc=1.5)],
        t_start=15,
        t_end=40,
        min_pet=1.0,
        min_ttc=1.5,
        num_opponents=1,
        region=(0.0, 0.0, 5.0, 5.0),
    )
    e_other_region = make_event(
        subject_id=1,
        type=EventType.A1,
        opponents=[Opponent(4)],
        region=(20.0, 20.0),
    )
    e_other_subject = make_event(
        subject_id=5,
        type=EventType.A1,
        opponents=[Opponent(2)],
        region=(0.0, 0.0, 5.0, 5.0),
    )
    out = deduplicate_events([e1, e2, e_other_region, e_other_subject])
    assert len(out) == 3
    merged = [e for e in out if e.subject_id == 1 and [o.id for o in e.opponents] == [2, 3]]
    assert len(merged) == 1
    m = merged[0]
    assert m.type == EventType.A1
    assert m.num_opponents == 2
    assert m.t_start == 10 and m.t_end == 40
    assert m.min_pet == 1.0 and m.min_ttc == 1.5
    assert m.event_id == Event.from_dict({**m.to_dict(), "event_id": ""}).event_id


def test_dedup_priority_and_also_matches_per_opponent():
    events = [
        make_event(type=EventType.A3, opponents=[Opponent(2)], region="r"),
        make_event(type=EventType.A1, opponents=[Opponent(2), Opponent(3)], region="r"),
        make_event(type=EventType.C3, opponents=[Opponent(2)], region="r"),
        make_event(type=EventType.B1, opponents=[Opponent(3)], region="r"),
    ]
    out = deduplicate_events(events)
    by_type = {e.type: e for e in out}
    # Opponent 2: C3 beats A1 and A3; opponent 3: A1 beats B1.
    assert set(by_type) == {EventType.C3, EventType.A1}
    c3 = by_type[EventType.C3]
    assert [o.id for o in c3.opponents] == [2]
    assert c3.also_matches == [EventType.A1, EventType.A3]
    a1 = by_type[EventType.A1]
    assert [o.id for o in a1.opponents] == [3]
    assert a1.also_matches == [EventType.B1]
    assert TYPE_PRIORITY[0] == EventType.C3


def test_dedup_d1_is_tag_attached_to_main_event():
    a1 = make_event(type=EventType.A1, opponents=[Opponent(2)], region="r")
    d1 = make_event(type=EventType.D1, opponents=[Opponent(2)], region="r")
    out = deduplicate_events([a1, d1])
    assert len(out) == 1
    ev = out[0]
    assert ev.type == EventType.A1
    assert ev.d1_tag is True
    assert EventType.D1 not in ev.also_matches
    only_d1 = deduplicate_events([d1])
    assert len(only_d1) == 1 and only_d1[0].type == EventType.D1 and only_d1[0].d1_tag


def test_dedup_both_subjects_keeps_two_events_with_same_interaction_id():
    ab = make_event(subject_id=1, opponents=[Opponent(2)], type=EventType.A1)
    ba = make_event(subject_id=2, opponents=[Opponent(1)], type=EventType.A1)
    out = deduplicate_events([ab, ba])
    assert len(out) == 2
    assert {e.subject_id for e in out} == {1, 2}
    assert out[0].interaction_id == out[1].interaction_id
    assert out[0].event_id != out[1].event_id


def test_dedup_unchanged_event_and_no_opponents():
    ev = make_event(subject_id=1, opponents=[Opponent(2)])
    out = deduplicate_events([ev])
    assert out == [ev]
    assert out[0].event_id == ev.event_id
    no_opp = make_event(subject_id=1, type=EventType.C2, opponents=[])
    out2 = deduplicate_events([no_opp])
    assert len(out2) == 1 and out2[0].event_id == no_opp.event_id


def test_dedup_merges_prepopulated_also_matches():
    a1 = make_event(
        type=EventType.A1,
        opponents=[Opponent(2)],
        also_matches=[EventType.B1],
        region="r",
    )
    c3 = make_event(type=EventType.C3, opponents=[Opponent(2)], region="r")
    out = deduplicate_events([a1, c3])
    assert len(out) == 1
    assert out[0].type == EventType.C3
    assert out[0].also_matches == [EventType.A1, EventType.B1]


def _region_event(subject, opponent, region, type_="A1"):
    from womdmine.events import Event, Opponent

    return Event(
        split="training",
        scenario_id="s",
        type=type_,
        subject_id=subject,
        opponents=[Opponent(id=opponent, object_type="vehicle")],
        region=region,
    )


def _square(x, y, half=1.5):
    return [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half]]


def test_nearby_regions_merge_but_distant_ones_do_not():
    from womdmine.events import deduplicate_events

    near = [_region_event(1, 2, _square(0, 0)), _region_event(1, 3, _square(1.0, 0.5))]
    merged = deduplicate_events(near)
    assert len(merged) == 1
    assert [o.id for o in merged[0].opponents] == [2, 3]
    assert not isinstance(merged[0].region, str)
    far = [_region_event(1, 2, _square(0, 0)), _region_event(1, 3, _square(20, 0))]
    assert len(deduplicate_events(far)) == 2


def test_region_bridging_two_groups_merges_all():
    from womdmine.events import deduplicate_events

    events = [
        _region_event(1, 2, _square(0, 0)),
        _region_event(1, 3, _square(5, 0)),
        _region_event(1, 4, _square(2.5, 0)),
    ]
    merged = deduplicate_events(events)
    assert len(merged) == 1
    assert [o.id for o in merged[0].opponents] == [2, 3, 4]


def test_types_compete_for_overlapping_region_and_mutual_events_are_linked():
    from womdmine.events import deduplicate_events

    events = [
        _region_event(1, 2, _square(0, 0), "A5"),
        _region_event(1, 2, _square(0.4, 0), "A1"),
        _region_event(1, 7, _square(0.2, 0), "A1"),
        _region_event(2, 1, _square(0, 0), "A5"),
    ]
    out = deduplicate_events(events)
    assert [(e.subject_id, e.type) for e in out] == [(1, "A1"), (2, "A5")]
    assert "A5" in out[0].also_matches
    assert out[0].interaction_id == out[1].interaction_id


def test_opponent_evidence_and_location_round_trip_and_merge():
    a = Opponent(id=3, evidence=["short_pet", "subject_stopped", "short_pet"])
    assert a.to_dict()["evidence"] == ["subject_stopped", "short_pet"]
    assert Opponent.from_dict(a.to_dict()) == a
    with pytest.raises(ValueError):
        Opponent(id=3, evidence=["unknown"])

    base = dict(scenario_id="s", type="A3", subject_id=1, region=(0.0, 0.0))
    merged = deduplicate_events(
        [
            Event(opponents=[a], **base),
            Event(
                opponents=[Opponent(id=3, evidence=["opponent_decel"], location="exit_crosswalk")],
                **base,
            ),
        ]
    )
    assert len(merged) == 1
    opp = merged[0].opponents[0].to_dict()
    assert opp["evidence"] == ["subject_stopped", "opponent_decel", "short_pet"]
    assert opp["location"] == "exit_crosswalk"


def test_opponent_from_older_record_without_evidence():
    opp = Opponent.from_dict({"id": 5})
    assert opp.evidence == [] and opp.location is None


def test_score_json_rounding_old_rows_and_event_id_invariance():
    unscored = make_event(
        subject_id=1,
        opponents=[Opponent(2, object_type="vehicle", pet=1.0)],
        t_start=0,
        t_end=10,
    )
    scored = make_event(
        subject_id=1,
        opponents=[Opponent(2, object_type="vehicle", pet=1.0, score=0.123456)],
        t_start=0,
        t_end=10,
    )
    assert scored.event_id == unscored.event_id
    assert scored.score == 0.123456
    d = scored.to_dict()
    assert d["score"] == 0.1235
    assert d["opponents"][0]["score"] == 0.1235
    # Output rows (rounded) and older rows (no score) both load.
    loaded = Event.from_dict(d)
    assert loaded.score == 0.1235
    old = scored.to_dict()
    old.pop("score")
    old["opponents"][0].pop("score")
    old_loaded = Event.from_dict(old)
    assert old_loaded.score is None
    assert old_loaded.opponents[0].score is None
    # Event score is derived, read-only and cannot diverge from opponents.
    assert loaded.score == max(o.score for o in loaded.opponents)
    with pytest.raises(AttributeError):
        loaded.score = 0.0  # type: ignore[misc]
    nm = NearMiss(
        split="training",
        shard=0,
        scenario_id="s",
        subject_id=1,
        opponent_id=2,
        type=EventType.A1,
        score=0.987654,
    )
    assert nm.to_dict()["score"] == 0.9877
    assert NearMiss.from_dict(nm.to_dict()).score == 0.9877
    old_nm = nm.to_dict()
    old_nm.pop("score")
    assert NearMiss.from_dict(old_nm).score is None
    with pytest.raises(ValueError):
        Opponent(2, score=1.1)
    with pytest.raises(ValueError):
        Opponent(2, score=-0.1)
    with pytest.raises(ValueError):
        NearMiss(type=EventType.A1, score=1.5)


def test_dedup_opponent_score_takes_max():
    base = dict(scenario_id="s", type="A1", subject_id=1, region=(0.0, 0.0))
    low = Event(opponents=[Opponent(2, score=0.3)], **base)
    high = Event(opponents=[Opponent(2, score=0.8)], **base)
    merged = deduplicate_events([low, high])
    assert len(merged) == 1
    assert merged[0].opponents[0].score == 0.8
    assert merged[0].score == 0.8
    # Order of merging does not change the maximum.
    merged2 = deduplicate_events([high, low])
    assert merged2[0].opponents[0].score == 0.8


def test_events_equal_except_for_a_distant_region_are_reported_once():
    near = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]
    far = [[100.0, 0.0], [102.0, 0.0], [102.0, 2.0], [100.0, 2.0]]
    low, high = (
        make_event(
            region=region,
            opponents=[Opponent(id=2, object_type="vehicle", score=score)],
        )
        for region, score in ((near, 0.2), (far, 0.6))
    )
    assert low.event_id == high.event_id
    kept = deduplicate_events([low, high])
    assert [e.score for e in kept] == [0.6]
