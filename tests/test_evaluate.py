from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import beta as beta_dist

from womomine import synth, viz
from womomine.evaluate import (
    EvaluationPermissionError,
    beta_posterior_summary,
    check_answer_sheet,
    cohen_kappa,
    estimate_recall,
    finite_population_factor,
    get_likely_rule,
    key_path,
    main,
    pack,
    register_likely,
    register_population,
    sample,
    score,
    select_audit_items,
    wilson_interval,
)
from womomine.evaluate.pack import _select_opponents
from womomine.evaluate.population import (
    LIKELY_RULES,
    POPULATION_RULES,
    available_likely_types,
    available_population_types,
    get_population_rule,
    likely_a1,
    likely_a3,
    likely_b1,
    likely_b2,
    population_a1,
    population_a3,
    population_b1,
    population_b2,
)
from womomine.evaluate.sampling import _sample_stratum
from womomine.events import (
    Event,
    EventType,
    NearMiss,
    Opponent,
    Outcome,
    YieldEvidence,
    near_miss_to_json,
)
from womomine.io.cache import cache_path, write_cache
from womomine.lanes import LaneGraph
from womomine.signals import SignalControl


def _scene(
    index: int,
    scenario_id: str | None = None,
    *,
    split: str = "training",
    shard: int = 0,
    extra_left: bool = False,
    with_signal: bool = False,
):
    sid = scenario_id or f"scene_{index}"
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(),
        scenario_id=sid,
        split=split,
        shard=shard,
        index=index,
    )
    b.add_agent(
        synth.route(0, "left"),
        synth.stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0),
        16.0,
        track_id=10 + index * 10,
    )
    b.add_agent(
        synth.route(2, "straight"),
        synth.constant_speed(8.0),
        0.0,
        track_id=11 + index * 10,
    )
    if extra_left:
        b.add_agent(
            synth.route(0, "left"),
            synth.stop_then_go(6.0, 2.0, 1.2, 2.0, 6.0),
            14.0,
            track_id=12 + index * 10,
        )
    if with_signal:
        states = np.full(91, 6, dtype=np.int8)
        b.set_signal(1, states, stop_point=[-5.0, -synth.OFFSET])
    return b.build()


def _build_run(root: Path, split: str = "training", shard: int = 0) -> None:
    scenarios = [
        _scene(0, with_signal=True),
        _scene(1),
        _scene(2),
        _scene(3, extra_left=True),
    ]
    write_cache(scenarios, cache_path(split, shard, root))
    run_dir = root / "events" / "run1" / split
    run_dir.mkdir(parents=True, exist_ok=True)
    events = [
        Event(
            split=split,
            shard=shard,
            scenario_id="scene_0",
            type=EventType.A1,
            subject_id=10,
            opponents=[Opponent(id=11, object_type="vehicle")],
            t_start=1,
            t_end=50,
            outcome=Outcome.YIELDED,
            yield_evidence=YieldEvidence.STRONG,
            signal_control=SignalControl.PERMISSIVE,
        ),
        Event(
            split=split,
            shard=shard,
            scenario_id="scene_1",
            type=EventType.A1,
            subject_id=20,
            opponents=[Opponent(id=21, object_type="vehicle")],
            t_start=1,
            t_end=50,
            outcome=Outcome.UNRESOLVED,
            yield_evidence=YieldEvidence.WEAK,
            signal_control=SignalControl.AMBIGUOUS,
        ),
    ]
    (run_dir / f"{shard:05d}.jsonl").write_text(
        "".join(e.to_json() + "\n" for e in events), encoding="utf-8"
    )
    near = NearMiss(
        split=split,
        shard=shard,
        scenario_id="scene_2",
        subject_id=30,
        opponent_id=31,
        type=EventType.A1,
        failed_conditions=["no_opposing_conflict"],
        values={"pet": 3.5},
    )
    (run_dir / "near_misses.jsonl").write_text(
        near_miss_to_json(near) + "\n", encoding="utf-8"
    )
    (run_dir / "errors.jsonl").write_text("", encoding="utf-8")
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_name": "run1",
                "split": split,
                "shards": [shard],
                "detectors": ["fake"],
                "scene_count": len(scenarios),
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture(scope="module")
def packed_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("evalroot")
    _build_run(root)
    counts = {"det": 2, "det_ambiguous": 1, "near": 1, "rand_likely": 2, "rand_rest": 2}
    manifest = sample(
        name="ev1",
        run_name="run1",
        split="training",
        type_id="A1",
        seed=42,
        counts=counts,
        root=root,
    )
    key = pack(name="ev1", seed=42, root=root, max_opponents=2)
    return {"root": root, "name": "ev1", "manifest": manifest, "key": key, "counts": counts}


def test_population_rules_are_detector_independent_and_registered():
    scenarios = {
        "a1": synth.PREBUILT["left_turn_waits_for_oncoming"](),
        "a3": synth.PREBUILT["turn_with_crosswalk_pedestrian"](),
        "b1": synth.PREBUILT["lane_change_with_trailing_vehicle"](),
        "b2": synth.PREBUILT["two_lane_merge"](),
        "same": synth.PREBUILT["following_same_lane"](),
    }
    for name, scn in scenarios.items():
        graph = LaneGraph(scn.map)
        if name == "a1":
            assert population_a1(scn, 0, graph)
            assert not population_a1(scn, 1, graph)
        if name == "a3":
            assert population_a3(scn, 0, graph)
        if name == "b1":
            assert population_b1(scn, 0, graph)
        if name == "b2":
            assert population_b2(scn, 0, graph)
        if name == "same":
            assert not population_b1(scn, 0, graph)
            assert not population_b2(scn, 0, graph)
    # A1 also includes a slow subject waiting in a left-turn approach.
    wait = synth.PREBUILT["waits_until_end"]()
    assert population_a1(wait, 0, LaneGraph(wait.map))

    def custom(scenario, subject, graph):  # pragma: no cover - called by registry test
        return False

    try:
        register_population("Z9", custom)
        assert "Z9" in available_population_types()
        assert get_population_rule("Z9") is custom
    finally:
        POPULATION_RULES.pop("Z9", None)


def test_sample_strata_populations_truncation_and_determinism(packed_env):
    root = packed_env["root"]
    manifest = packed_env["manifest"]
    strata = manifest["strata"]
    assert strata["det"]["population"] == 1
    assert strata["det"]["sampled"] == 1
    assert strata["det"]["truncated"] is True
    assert strata["det"]["shortfall"] == 1
    assert strata["det"]["fraction"] == 1.0
    assert strata["det_ambiguous"]["population"] == 1
    assert strata["det_ambiguous"]["sampled"] == 1
    assert strata["near"]["population"] == 1
    assert strata["near"]["sampled"] == 1
    assert strata["rand_likely"]["population"] == 2
    assert strata["rand_likely"]["sampled"] == 2
    assert strata["rand_likely"]["scene_cap_relaxed"] is True
    assert strata["rand_likely"]["scenes_with_multiple_sampled"] == 1
    assert strata["rand_rest"]["population"] == 0
    assert strata["rand_rest"]["sampled"] == 0
    assert len(manifest["items"]) == 5

    path = root / "eval" / "ev1" / "key" / "sample.json"
    before = path.read_text(encoding="utf-8")
    sample(
        name="ev1",
        run_name="run1",
        split="training",
        type_id="A1",
        seed=42,
        counts=packed_env["counts"],
        root=root,
    )
    assert path.read_text(encoding="utf-8") == before


def test_sample_scene_cap_relaxed_only_when_needed():
    def cand(scene: str, subject: int):
        return {
            "split": "training",
            "shard": 0,
            "scenario_id": scene,
            "subject_id": subject,
            "type": "A1",
        }

    candidates = [cand("s1", 1), cand("s1", 2), cand("s1", 3), cand("s2", 4), cand("s2", 5)]
    selected, meta = _sample_stratum(candidates, 3, 7, "near")
    assert len(selected) == 3
    assert meta["population"] == 5
    assert meta["fraction"] == pytest.approx(0.6)
    assert meta["selection_mode"] == "scene_cap_relaxed"
    assert meta["scene_cap_relaxed"] is True
    assert meta["scenes_with_multiple_sampled"] >= 1
    assert meta["truncated"] is False

    many_scenes = [cand(f"s{i}", i) for i in range(5)]
    selected2, meta2 = _sample_stratum(many_scenes, 3, 7, "near")
    assert len(selected2) == 3
    assert meta2["scene_cap_relaxed"] is False
    assert meta2["unique_scenes_sampled"] == 3

    selected3, meta3 = _sample_stratum(candidates[:2], 5, 7, "near")
    assert len(selected3) == 2
    assert meta3["truncated"] is True
    assert meta3["shortfall"] == 3
    assert meta3["all_used"] is True


def test_pack_layout_key_outside_pack_and_blindness(packed_env):
    root = packed_env["root"]
    name = packed_env["name"]
    key = packed_env["key"]
    eval_dir = root / "eval" / name
    pack_root = eval_dir / "pack"
    key_file = key_path(name, root=root)
    assert key_file == eval_dir / "key" / "key.json"
    assert not str(key_file.resolve()).startswith(str(pack_root.resolve()))
    assert not list(pack_root.rglob("*key*"))

    item_ids = set(key["items"])
    assert set(key["raters"]["a"]["case_to_item_id"].values()) == item_ids
    assert set(key["raters"]["b"]["case_to_item_id"].values()) == item_ids
    if len(item_ids) > 1:
        assert key["raters"]["a"]["case_to_item_id"] != key["raters"]["b"]["case_to_item_id"]

    for rater in ("a", "b"):
        rdir = pack_root / f"rater_{rater}"
        pngs = sorted(p.name for p in rdir.glob("*.png"))
        txts = sorted(p.name for p in rdir.glob("*.txt"))
        assert len(pngs) == len(item_ids)
        expected_png = [f"{i:03d}.png" for i in range(1, len(item_ids) + 1)]
        expected_txt = [f"{i:03d}.txt" for i in range(1, len(item_ids) + 1)]
        assert pngs == expected_png
        assert txts == expected_txt
        assert (rdir / "index.html").exists()
        assert (rdir / "instructions.md").exists()
        rows = [json.loads(line) for line in (rdir / "answer_sheet.jsonl").read_text().splitlines()]
        assert len(rows) == len(item_ids)
        assert {row["case"] for row in rows} == {f"{i:03d}" for i in range(1, len(item_ids) + 1)}
        assert all(row["type"] == "A1" for row in rows)
        assert all(row["present"] is None and row["opponents"] == [] for row in rows)

    # Opponent display counts follow the same maximum rule for all strata here.
    for item in key["items"].values():
        assert 1 <= len(item["display_opponents"]) <= 2
        assert [o["number"] for o in item["display_opponents"]] == list(
            range(1, len(item["display_opponents"]) + 1)
        )
    det_items = [it for it in key["items"].values() if it["stratum"] == "det"]
    assert det_items
    for item in det_items:
        displayed = {o["track_id"] for o in item["display_opponents"]}
        assert set(item["event_opponent_ids"]) <= displayed

    # Blindness: no layer names, detector values, event_id, scenario_id or
    # original track IDs in any pack text (including PNG metadata chunks).
    event_ids = [eid for it in key["items"].values() for eid in it.get("event_ids", [])]
    scenario_ids = sorted({it["scenario_id"] for it in key["items"].values()})
    forbidden = [
        "det_ambiguous",
        "det",
        "near",
        "rand",
        "rand_likely",
        "rand_rest",
        "short_pet",
        "event_id",
        "ambig",
        "permissive",
        "protected",
        "uncontrolled",
        "signal_control",
        "yielded",
        "went_first",
        "aborted",
        "unresolved",
        "検出",
        "イベント",
    ]
    for text_file in sorted(pack_root.rglob("*")):
        if not text_file.is_file() or text_file.suffix == ".png":
            continue
        text = text_file.read_text(encoding="utf-8")
        low = text.lower()
        for token in forbidden:
            assert not re.search(
                rf"(?<![a-z0-9_]){re.escape(token)}(?![a-z0-9_])", low
            ), f"{token!r} leaked in {text_file}"
        for token in event_ids + scenario_ids:
            assert token not in text, f"{token!r} leaked in {text_file}"
    for png in sorted(pack_root.rglob("*.png")):
        data = png.read_bytes()
        pos = 8
        metadata_text: list[str] = []
        while pos + 8 <= len(data):
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            ctype = data[pos + 4 : pos + 8]
            chunk_data = data[pos + 8 : pos + 8 + length]
            if ctype in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"):
                metadata_text.append(chunk_data.decode("latin-1", errors="ignore"))
            pos += 12 + length
        joined = "\n".join(metadata_text)
        for token in forbidden:
            assert not re.search(
                rf"(?<![a-z0-9_]){re.escape(token)}(?![a-z0-9_])", joined.lower()
            ), f"{token!r} leaked in PNG metadata of {png}"
        for token in event_ids + scenario_ids:
            assert token not in joined, f"{token!r} leaked in PNG metadata of {png}"


def test_pack_opponent_selection_uniform_cap_and_forced_opponent():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(), scenario_id="many", split="training", shard=0, index=0
    )
    # Subject plus four neighbours with distinct track IDs.
    b.add_agent(synth.route(0, "left"), synth.constant_speed(7.0), 14.0, track_id=10)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(7.0), 0.0, track_id=11)
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(8.0), 10.0, track_id=12)
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(6.0), 0.0, track_id=13)
    b.add_agent(synth.route(1, "straight"), synth.constant_speed(6.0), 0.0, track_id=14)
    scn = b.build()

    free = _select_opponents(scn, 0, [], 2)
    assert len(free["display_opponents"]) == 2
    assert free["over_limit"] is False
    forced = _select_opponents(scn, 0, [14], 2)
    assert len(forced["display_opponents"]) == 2
    tracks = {o["track_id"] for o in forced["display_opponents"]}
    assert 14 in tracks
    assert forced["required_opponent_track_ids"] == [14]
    over = _select_opponents(scn, 0, [11, 12, 13, 14], 2)
    assert over["over_limit"] is True
    assert {o["track_id"] for o in over["display_opponents"]} == {11, 12, 13, 14}
    ignored = _select_opponents(scn, 0, [999], 2)
    assert ignored["ignored_opponent_track_ids"] == [999]
    assert len(ignored["display_opponents"]) == 2


def test_pack_uses_signal_view_and_lane_track(packed_env):
    rdir = packed_env["root"] / "eval" / "ev1" / "pack" / "rater_a"
    texts = [p.read_text(encoding="utf-8") for p in rdir.glob("*.txt")]
    joined = "\n".join(texts)
    assert "LaneTrack" in joined
    assert ("［記録］" in joined) or ("青の丸" in joined)
    # The original scenario IDs are masked in the pack text.
    assert "scene_0" not in joined and "scene_1" not in joined


def _valid_answers_for_key(key: dict):
    answers = {"a": {}, "b": {}}
    for rater in ("a", "b"):
        for case, item_id in key["raters"][rater]["case_to_item_id"].items():
            item = key["items"][item_id]
            stratum = item["stratum"]
            if stratum in ("det", "det_ambiguous"):
                row = {
                    "case": case,
                    "type": item["type"],
                    "present": "yes",
                    "opponents": [1],
                    "outcome": "yielded",
                    "evidence": "主体が相手を待って停止した。",
                    "reject_reason": None,
                }
            elif stratum == "near":
                row = {
                    "case": case,
                    "type": item["type"],
                    "present": "yes",
                    "opponents": [1],
                    "outcome": "yielded",
                    "evidence": "相手を先に通した。",
                    "reject_reason": None,
                }
            else:
                row = {
                    "case": case,
                    "type": item["type"],
                    "present": "no",
                    "opponents": [],
                    "outcome": None,
                    "evidence": "相手との競合がない。",
                    "reject_reason": "no_conflict",
                }
            answers[rater][case] = row
    return answers


def test_answer_checker_reports_missing_invalid_and_yes_without_opponent(
    packed_env, tmp_path, capsys
):
    root = packed_env["root"]
    name = packed_env["name"]
    key_file = key_path(name, root=root)
    key = json.loads(key_file.read_text(encoding="utf-8"))
    answers = _valid_answers_for_key(key)

    sheet_a = tmp_path / "a.jsonl"
    sheet_b = tmp_path / "b.jsonl"
    sheet_a.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in answers["a"].values()) + "\n",
        encoding="utf-8",
    )
    sheet_b.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in answers["b"].values()) + "\n",
        encoding="utf-8",
    )
    assert check_answer_sheet(sheet_a, key, "a") == []
    assert (
        main(
            [
                "score",
                "--name",
                name,
                "--seed",
                "1",
                "--root",
                str(root),
                "--rater-a",
                str(sheet_a),
                "--rater-b",
                str(sheet_b),
                "--check-only",
            ]
        )
        == 0
    )

    cases = sorted(answers["a"])
    # Missing line
    missing = tmp_path / "missing.jsonl"
    rows = [answers["a"][c] for c in cases[:-1]]
    missing.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    errors = check_answer_sheet(missing, key, "a")
    assert any("missing case" in e for e in errors)

    # Invalid present / yes without opponents / invalid outcome / missing reason
    bad_rows = [dict(answers["a"][c]) for c in cases]
    bad_rows[0]["present"] = "maybe"
    bad_rows[1]["present"] = "yes"
    bad_rows[1]["opponents"] = []
    bad_rows[2]["outcome"] = "not_a_real_outcome"
    bad_rows[3]["present"] = "no"
    bad_rows[3]["reject_reason"] = None
    bad = tmp_path / "bad.jsonl"
    bad.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bad_rows) + "\n")
    errors = check_answer_sheet(bad, key, "a")
    assert any("invalid present" in e for e in errors)
    assert any("opponents is empty" in e for e in errors)
    assert any("invalid outcome" in e for e in errors)
    assert any("reject_reason" in e for e in errors)
    assert (
        main(
            [
                "score",
                "--name",
                name,
                "--seed",
                "1",
                "--root",
                str(root),
                "--rater-a",
                str(bad),
                "--rater-b",
                str(sheet_b),
                "--check-only",
            ]
        )
        == 1
    )
    capsys.readouterr()


def _manual_scoring_env(tmp_path: Path):
    root = tmp_path / "root"
    name = "manual"
    eval_dir = root / "eval" / name
    (eval_dir / "key").mkdir(parents=True)
    items = {
        "d1": {
            "item_id": "d1",
            "type": "A1",
            "stratum": "det",
            "scenario_id": "s1",
            "shard": 0,
            "subject_id": 1,
            "display_opponents": [
                {"number": 1, "track_id": 100, "agent_index": 1},
                {"number": 2, "track_id": 200, "agent_index": 2},
            ],
            "event_ids": ["evt_d1"],
            "event_opponent_ids": [100],
            "event_evidence": [
                {"id": 100, "evidence": ["short_pet"], "locations": ["exit_crosswalk"]}
            ],
            "event_outcomes": ["yielded"],
            "signal_controls": ["permissive"],
            "signal_control": "permissive",
        },
        "d2": {
            "item_id": "d2",
            "type": "A1",
            "stratum": "det",
            "scenario_id": "s2",
            "shard": 0,
            "subject_id": 2,
            "display_opponents": [{"number": 1, "track_id": 300, "agent_index": 1}],
            "event_ids": ["evt_d2"],
            "event_opponent_ids": [300],
            "event_evidence": [
                {"id": 300, "evidence": ["subject_stopped"], "locations": ["roadway"]}
            ],
            "event_outcomes": ["went_first"],
            "signal_controls": ["permissive"],
            "signal_control": "permissive",
        },
        "a1": {
            "item_id": "a1",
            "type": "A1",
            "stratum": "det_ambiguous",
            "scenario_id": "s3",
            "shard": 0,
            "subject_id": 3,
            "display_opponents": [{"number": 1, "track_id": 400, "agent_index": 1}],
            "event_ids": ["evt_a1"],
            "event_opponent_ids": [400],
            "event_outcomes": ["unresolved"],
            "signal_controls": ["ambiguous"],
            "signal_control": "ambiguous",
        },
        "n1": {
            "item_id": "n1",
            "type": "A1",
            "stratum": "near",
            "scenario_id": "s4",
            "shard": 0,
            "subject_id": 4,
            "display_opponents": [{"number": 1, "track_id": 500, "agent_index": 1}],
            "event_ids": [],
            "event_opponent_ids": [],
            "near_miss_opponent_ids": [500],
            "near_miss_failed_conditions": ["pet"],
        },
        "n2": {
            "item_id": "n2",
            "type": "A1",
            "stratum": "near",
            "scenario_id": "s5",
            "shard": 0,
            "subject_id": 5,
            "display_opponents": [{"number": 1, "track_id": 600, "agent_index": 1}],
            "event_ids": [],
            "event_opponent_ids": [],
            "near_miss_opponent_ids": [600],
            "near_miss_failed_conditions": ["pet"],
        },
        "r1": {
            "item_id": "r1",
            "type": "A1",
            "stratum": "rand_likely",
            "scenario_id": "s6",
            "shard": 0,
            "subject_id": 6,
            "display_opponents": [{"number": 1, "track_id": 700, "agent_index": 1}],
            "event_ids": [],
            "event_opponent_ids": [],
        },
        "r2": {
            "item_id": "r2",
            "type": "A1",
            "stratum": "rand_rest",
            "scenario_id": "s7",
            "shard": 0,
            "subject_id": 7,
            "display_opponents": [{"number": 1, "track_id": 800, "agent_index": 1}],
            "event_ids": [],
            "event_opponent_ids": [],
        },
    }
    cases = [f"{i:03d}" for i in range(1, 8)]
    case_to_item = dict(zip(cases, items, strict=True))
    raters = {
        rater: {
            "case_to_item_id": dict(case_to_item),
            "item_to_case_id": {v: k for k, v in case_to_item.items()},
        }
        for rater in ("a", "b")
    }
    key = {
        "name": name,
        "run": "manual",
        "type": "A1",
        "split": "training",
        "shards": [0],
        "seed": 1,
        "max_opponents": 2,
        "strata": {
            "det": {"population": 10, "sampled": 2},
            "det_ambiguous": {"population": 5, "sampled": 1},
            "near": {"population": 10, "sampled": 2},
            "rand_likely": {"population": 10, "sampled": 1},
            "rand_rest": {"population": 10, "sampled": 1},
        },
        "raters": raters,
        "items": items,
    }
    (eval_dir / "key" / "key.json").write_text(json.dumps(key), encoding="utf-8")

    def answer(present, opponents=(), outcome=None, evidence="根拠", reject_reason=None):
        return {
            "case": "",
            "type": "A1",
            "present": present,
            "opponents": list(opponents),
            "outcome": outcome,
            "evidence": evidence,
            "reject_reason": reject_reason,
        }

    spec = {
        "d1": (
            answer("yes", [1], "yielded"),
            answer("yes", [1], "yielded"),
        ),
        "d2": (
            answer("no", reject_reason="no_conflict"),
            answer("no", reject_reason="no_conflict"),
        ),
        "a1": (
            answer("yes", [1], "unresolved"),
            answer("unsure", evidence="迷う"),
        ),
        "n1": (
            answer("yes", [1], "yielded"),
            answer("yes", [1], "yielded"),
        ),
        "n2": (
            answer("no", reject_reason="no_conflict"),
            answer("no", reject_reason="no_conflict"),
        ),
        "r1": (
            answer("no", reject_reason="no_conflict"),
            answer("yes", [1], "yielded"),
        ),
        "r2": (
            answer("no", reject_reason="no_conflict"),
            answer("no", reject_reason="no_conflict"),
        ),
    }
    sheets = {}
    for rater_idx, rater in enumerate(("a", "b")):
        rows = []
        for case, item_id in case_to_item.items():
            row = dict(spec[item_id][rater_idx])
            row["case"] = case
            rows.append(row)
        path = eval_dir / "pack" / f"rater_{rater}" / "answer_sheet.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        sheets[rater] = path
    return root, name, key, sheets, spec, items, case_to_item


def test_cohen_kappa_and_wilson_hand_calculation():
    k = cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0])
    assert k["observed_agreement"] == pytest.approx(0.75)
    assert k["expected_agreement"] == pytest.approx(0.5)
    assert k["kappa"] == pytest.approx(0.5)
    lo, hi = wilson_interval(1, 2)
    z = 1.959963984540054
    denom = 1 + z * z / 2
    center = (0.5 + z * z / 4) / denom
    half = z * math.sqrt(0.25 / 2 + z * z / 16) / denom
    assert lo == pytest.approx(center - half)
    assert hi == pytest.approx(center + half)
    lo0, hi0 = wilson_interval(0, 1)
    assert lo0 == 0.0
    assert hi0 == pytest.approx(z * z / (1 + z * z))


def test_score_hand_calculated_without_and_with_audit(tmp_path):
    root, name, key, sheets, spec, items, case_to_item = _manual_scoring_env(tmp_path)
    data = score(
        name=name,
        seed=42,
        root=root,
        audit_min=2,
        audit_fraction=0.15,
        n_bootstrap=300,
    )
    assert data["provisional"] is True
    assert data["audit"]["complete"] is False
    agree = data["agreement"]
    assert agree["present_3value"]["n"] == 7
    assert agree["present_3value"]["observed_agreement"] == pytest.approx(5 / 7)
    assert agree["present_3value"]["kappa"] == pytest.approx(0.5)
    assert agree["present_binary_excluding_unsure"]["n"] == 6
    assert agree["present_binary_excluding_unsure"]["observed_agreement"] == pytest.approx(5 / 6)
    assert agree["present_binary_excluding_unsure"]["kappa"] == pytest.approx(2 / 3)
    assert agree["opponents"]["n"] == 2
    assert agree["opponents"]["agreement_rate"] == 1.0
    assert agree["outcome"]["n"] == 2
    assert agree["outcome"]["agreement_rate"] == 1.0

    det_prec = data["precision"]["det"]
    assert det_prec["yes"] == 1 and det_prec["no"] == 1 and det_prec["unsure"] == 0
    assert det_prec["exclude_unsure"]["precision"] == pytest.approx(0.5)
    exp_lo, exp_hi = wilson_interval(1, 2)
    assert det_prec["exclude_unsure"]["wilson_95"] == pytest.approx([exp_lo, exp_hi])
    assert det_prec["unsure_as_error"]["precision"] == pytest.approx(0.5)

    amb_prec = data["precision"]["det_ambiguous"]
    assert amb_prec["unsure"] == 1 and amb_prec["yes"] == 0 and amb_prec["no"] == 0
    assert amb_prec["exclude_unsure"]["precision"] is None
    assert amb_prec["unsure_as_error"]["precision"] == 0.0
    assert amb_prec["unsure_as_error"]["wilson_95"] == pytest.approx(wilson_interval(0, 1))

    rec = data["recall"]
    assert rec["strata"]["det"]["positivity_rate"] == pytest.approx(0.5)
    assert rec["strata"]["det_ambiguous"]["positivity_rate"] == pytest.approx(0.0)
    assert rec["strata"]["near"]["positivity_rate"] == pytest.approx(0.5)
    assert rec["strata"]["rand_likely"]["positivity_rate"] == pytest.approx(0.0)
    assert rec["strata"]["rand_rest"]["positivity_rate"] == pytest.approx(0.0)
    assert rec["detected_positives_estimated"] == pytest.approx(5.0)
    assert rec["missed_positives_estimated"] == pytest.approx(5.0)
    assert rec["recall_estimated"] == pytest.approx(0.5)
    assert rec["recall_ci95"][0] < rec["recall_ci95"][1]
    assert rec["recall_ci95"][1] > rec["recall_ci95"][0]
    assert data["precision"]["by_evidence"]["short_pet_only"]["n"] == 1
    assert data["precision"]["by_evidence"]["other"]["n"] == 1
    assert data["precision"]["by_signal_control"]["permissive"]["n"] == 2
    assert data["precision"]["by_outcome"]["yielded"]["n"] == 1
    assert len(data["error_examples"]) == 1
    assert data["error_examples"][0]["item_id"] == "d2"
    assert data["error_examples"][0]["reject_reason"] == "no_conflict"
    assert len(data["miss_examples"]) == 1
    assert data["miss_examples"][0]["item_id"] == "n1"
    assert data["miss_examples"][0]["evidence"]

    audit = data["audit"]
    selected = audit["selected_for"]
    assert "a1" in selected and set(selected["a1"]) >= {"disagreement", "unsure"}
    assert "r1" in selected and "disagreement" in selected["r1"]
    assert audit["selection_meta"]["n_mandatory"] == 2
    assert audit["selection_meta"]["n_random_selected"] == 2
    assert len(selected) == 4
    audit_file = Path(audit["sheet_path"])
    assert audit_file.exists()
    assert len(audit_file.read_text().splitlines()) == 4
    md_path = root / "eval" / name / "score.md"
    md = md_path.read_text(encoding="utf-8")
    assert "人手の正解ではない" in md.splitlines()[2]
    assert "【暫定】" in md

    # Fill the audit sheet: flip the two disputed cases to yes.
    rows = [json.loads(line) for line in audit_file.read_text().splitlines()]
    for row in rows:
        audit_id = row["audit_id"]
        if audit_id == "a1":
            row.update(
                present="yes",
                opponents=[1],
                outcome="unresolved",
                evidence="監査で yes。",
                reject_reason=None,
            )
        elif audit_id == "r1":
            row.update(
                present="yes",
                opponents=[1],
                outcome="yielded",
                evidence="監査で見逃し。",
                reject_reason=None,
            )
        else:
            item_id = audit_id
            original = spec[item_id][0]
            row.update(
                present=original["present"],
                opponents=original["opponents"],
                outcome=original["outcome"],
                evidence="監査で一致。",
                reject_reason=original["reject_reason"],
            )
    audit_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    data2 = score(
        name=name,
        seed=42,
        root=root,
        audit_min=2,
        audit_fraction=0.15,
        n_bootstrap=300,
    )
    assert data2["provisional"] is False
    assert data2["audit"]["complete"] is True
    assert data2["precision"]["det_ambiguous"]["exclude_unsure"]["precision"] == 1.0
    # det positives: 10*0.5 + 5*1 = 10; missed: near 10*0.5 + rand_likely 10*1 = 15.
    assert data2["recall"]["detected_positives_estimated"] == pytest.approx(10.0)
    assert data2["recall"]["missed_positives_estimated"] == pytest.approx(15.0)
    assert data2["recall"]["recall_estimated"] == pytest.approx(10 / 25)
    assert {m["item_id"] for m in data2["miss_examples"]} == {"n1", "r1"}
    assert "【暫定】" not in (root / "eval" / name / "score.md").read_text(encoding="utf-8")


def test_audit_selection_includes_opponent_mismatch():
    item = {
        "item_id": "x1",
        "type": "A1",
        "stratum": "det",
        "display_opponents": [
            {"number": 1, "track_id": 100, "agent_index": 1},
            {"number": 2, "track_id": 200, "agent_index": 2},
        ],
        "event_opponent_ids": [100],
    }
    key = {
        "items": {"x1": item},
        "raters": {
            "a": {"case_to_item_id": {"001": "x1"}, "item_to_case_id": {"x1": "001"}},
            "b": {"case_to_item_id": {"001": "x1"}, "item_to_case_id": {"x1": "001"}},
        },
    }
    a = {
        "x1": {
            "present": "yes",
            "opponents": [2],
            "outcome": "yielded",
            "evidence": "e",
            "reject_reason": None,
        }
    }
    b = {
        "x1": {
            "present": "yes",
            "opponents": [1],
            "outcome": "yielded",
            "evidence": "e",
            "reject_reason": None,
        }
    }
    selected, meta = select_audit_items(key, a, b, seed=1, fraction=0.15, min_count=10)
    assert "x1" in selected
    assert "opponent_mismatch" in selected["x1"]
    assert meta["n_opponent_mismatch"] == 1


def test_recall_ci_nonzero_width_when_a_stratum_has_zero_positives(tmp_path):
    root, name, key, sheets, spec, items, case_to_item = _manual_scoring_env(tmp_path)
    # Make every near/rand answer no so the near/rand positivity rates are zero.
    present_a = {case: spec[item_id][0] for case, item_id in case_to_item.items()}
    final = {}
    for item_id in items:
        final[item_id] = {
            "present": "yes" if item_id in ("d1", "d2") else "no",
            "opponents": [],
            "outcome": None,
            "evidence": "",
            "reject_reason": None,
        }
    rec = estimate_recall(key, final, seed=7, n_bootstrap=200)
    assert rec["strata"]["near"]["positives"] == 0
    assert rec["strata"]["rand_likely"]["positives"] == 0
    assert rec["strata"]["rand_rest"]["positives"] == 0
    assert rec["recall_ci95"][0] < rec["recall_ci95"][1]
    assert rec["missed_positives_ci95"][1] > rec["missed_positives_ci95"][0]
    assert "広い母集団" in rec["outside_population_note"]
    core = rec["core"]
    assert core["recall_estimated"] == 1.0
    # Dropping a thinly sampled stratum can only narrow the lower side.
    assert core["recall_ci95"][0] >= rec["recall_ci95"][0]
    assert present_a  # keep helper output used


def test_validation_requires_explicit_permission(tmp_path):
    root = tmp_path / "root"
    with pytest.raises(EvaluationPermissionError):
        sample(
            name="v",
            run_name="run",
            split="validation",
            type_id="A1",
            seed=1,
            root=root,
        )
    assert (
        main(
            [
                "sample",
                "--name",
                "v",
                "--run",
                "run",
                "--split",
                "validation",
                "--type",
                "A1",
                "--seed",
                "1",
                "--root",
                str(root),
            ]
        )
        == 2
    )
    # Pack/score also refuse when the saved manifest/key says validation.
    manifest_path = root / "eval" / "v" / "key" / "sample.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps({"split": "validation", "type": "A1", "items": [{}]}), encoding="utf-8"
    )
    with pytest.raises(EvaluationPermissionError):
        pack(name="v", seed=1, root=root)
    key_file = key_path("v", root=root)
    key_file.write_text(json.dumps({"split": "validation", "items": {}, "raters": {}}))
    with pytest.raises(EvaluationPermissionError):
        score(name="v", seed=1, root=root)


def test_review_sheet_passes_lane_track_and_supports_sequential_names(tmp_path):
    scn = _scene(0, with_signal=True)
    track = SimpleNamespace(sequence=[(1, 0, 10), (9, 11, 40)])
    review_dir = tmp_path / "review"
    index = viz.review_sheet(
        [viz.ReviewCase(scn, 0, opponents=(1,), lane_track=track)],
        review_dir,
        id_mode="sequential",
        id_prefix="",
        shuffle=False,
        frame="fixed",
    )
    assert index == review_dir / "index.html"
    assert (review_dir / "001.png").exists()
    text = (review_dir / "001.txt").read_text(encoding="utf-8")
    assert "LaneTrack" in text


def test_likely_rules_are_detector_independent_and_registered():
    a1 = synth.PREBUILT["left_turn_waits_for_oncoming"]()
    a3 = synth.PREBUILT["turn_with_crosswalk_pedestrian"]()
    b1 = synth.PREBUILT["lane_change_with_trailing_vehicle"]()
    b2 = synth.PREBUILT["two_lane_merge"]()
    assert likely_a1(a1, 0, LaneGraph(a1.map)) is True
    assert likely_a3(a3, 0, LaneGraph(a3.map)) is True
    assert likely_b1(b1, 0, LaneGraph(b1.map)) is True
    assert likely_b2(b2, 0, LaneGraph(b2.map)) is True
    # Outside the broad population, a likely rule never fires.
    straight = synth.PREBUILT["oncoming_pass_no_conflict"]()
    assert likely_a1(straight, 0, LaneGraph(straight.map)) is False
    same = synth.PREBUILT["following_same_lane"]()
    assert likely_b1(same, 0, LaneGraph(same.map)) is False
    assert likely_b2(same, 0, LaneGraph(same.map)) is False

    def custom(scenario, subject, graph):  # pragma: no cover - registry test
        return True

    try:
        register_likely("Z8", custom)
        assert "Z8" in available_likely_types()
        assert get_likely_rule("Z8") is custom
    finally:
        LIKELY_RULES.pop("Z8", None)


def test_sample_splits_rand_into_likely_and_rest(tmp_path):
    root = tmp_path / "root"
    _build_run(root)

    def pop_rule(scenario, subject, graph):  # pragma: no cover - custom type
        return True

    def likely_rule(scenario, subject, graph):  # pragma: no cover - custom type
        return False

    try:
        register_population("Z8", pop_rule)
        register_likely("Z8", likely_rule)
        manifest = sample(
            name="split",
            run_name="run1",
            split="training",
            type_id="Z8",
            seed=5,
            counts={"det": 0, "det_ambiguous": 0, "near": 0, "rand_likely": 3, "rand_rest": 10},
            root=root,
        )
    finally:
        POPULATION_RULES.pop("Z8", None)
        LIKELY_RULES.pop("Z8", None)
    strata = manifest["strata"]
    assert strata["rand_likely"]["population"] == 0
    assert strata["rand_likely"]["sampled"] == 0
    assert strata["rand_rest"]["population"] > 0
    assert strata["rand_rest"]["sampled"] == strata["rand_rest"]["population"]
    assert {it["stratum"] for it in manifest["items"]} == {"rand_rest"}


def test_jeffreys_finite_population_and_full_census_hand_calculation():
    assert finite_population_factor(10, 10) == 0.0
    assert finite_population_factor(10, 2) == pytest.approx(math.sqrt(8 / 9))
    assert finite_population_factor(100, 10) == pytest.approx(math.sqrt(90 / 99))
    assert finite_population_factor(1, 0) == 0.0
    full = beta_posterior_summary(3, 5, 0.0)
    assert full["median"] == pytest.approx(0.6)
    assert full["ci95"] == pytest.approx([0.6, 0.6])
    # Symmetric Beta(4.5, 4.5): median is exactly 0.5; interval shrinks by f.
    N, n, y = 1000, 8, 4
    f = math.sqrt((N - n) / (N - 1))
    summary = beta_posterior_summary(y, n, f)
    assert summary["median"] == pytest.approx(0.5)
    lo_q, hi_q = beta_dist.ppf([0.025, 0.975], y + 0.5, n - y + 0.5)
    assert summary["ci95"][0] == pytest.approx(0.5 + f * (lo_q - 0.5))
    assert summary["ci95"][1] == pytest.approx(0.5 + f * (hi_q - 0.5))

    key = {
        "strata": {
            "det": {"population": 10, "sampled": 10},
            "det_ambiguous": {"population": 0, "sampled": 0},
            "near": {"population": 10, "sampled": 10},
            "rand_likely": {"population": 0, "sampled": 0},
            "rand_rest": {"population": 0, "sampled": 0},
        },
        "items": {},
    }
    final = {}
    for i in range(10):
        item_id = f"d{i}"
        key["items"][item_id] = {"stratum": "det", "type": "A1"}
        final[item_id] = {"present": "yes" if i < 5 else "no"}
    for i in range(10):
        item_id = f"n{i}"
        key["items"][item_id] = {"stratum": "near", "type": "A1"}
        final[item_id] = {"present": "yes" if i < 5 else "no"}
    rec = estimate_recall(key, final, seed=3, n_bootstrap=200)
    assert rec["detected_positives_estimated"] == pytest.approx(5.0)
    assert rec["missed_positives_estimated"] == pytest.approx(5.0)
    assert rec["recall_estimated"] == pytest.approx(0.5)
    assert rec["recall_posterior_median"] == pytest.approx(0.5)
    assert rec["recall_posterior_ci95"] == pytest.approx([0.5, 0.5])
    assert rec["recall_ci95"] == pytest.approx([0.5, 0.5])
    assert rec["strata"]["det"]["full_census"] is True
    assert rec["strata"]["det"]["posterior_rate_ci95"] == pytest.approx([0.5, 0.5])
    assert rec["zero_positive"]["upper_bound_shift"] == 0.0


def test_recall_zero_positive_upper_bound_contribution_and_sensitivity():
    strata = {
        "det": {"population": 100, "sampled": 20},
        "det_ambiguous": {"population": 0, "sampled": 0},
        "near": {"population": 50, "sampled": 5},
        "rand_likely": {"population": 100, "sampled": 10},
        "rand_rest": {"population": 200, "sampled": 10},
    }
    key = {"strata": strata, "items": {}}
    final: dict[str, dict] = {}
    counts = {"det": (20, 12), "near": (5, 0), "rand_likely": (10, 0), "rand_rest": (10, 1)}
    for stratum, (n, y) in counts.items():
        for i in range(n):
            item_id = f"{stratum}_{i}"
            key["items"][item_id] = {"stratum": stratum, "type": "A1"}
            final[item_id] = {"present": "yes" if i < y else "no"}
    rec1 = estimate_recall(key, final, seed=11, n_bootstrap=2000)
    rec2 = estimate_recall(key, final, seed=11, n_bootstrap=2000)
    assert rec1["recall_ci95"] == rec2["recall_ci95"]
    assert rec1["recall_ci95"][0] < rec1["recall_ci95"][1]
    assert rec1["zero_positive"]["strata"] == ["near", "rand_likely"]
    assert rec1["zero_positive"]["upper_bound_shift"] > 0
    near_contrib = rec1["strata"]["near"]["uncertainty_contribution"]
    assert near_contrib["upper_bound_shift"] > 0
    assert near_contrib["ci_width_without_stratum_uncertainty"] is not None
    sens = rec1["strata"]["near"]["sample_size_sensitivity"]
    assert sens["increase_applied"] == 10
    assert sens["projected_width"] is not None
    assert rec1["sample_size_sensitivity_increase"] == 10
    reductions = [
        rec1["strata"][stratum]["sample_size_sensitivity"]["width_reduction"]
        for stratum in ("det", "near", "rand_likely", "rand_rest")
    ]
    assert any(value is not None and value > 0 for value in reductions)


def test_precision_breakdowns_evidence_location_signal_outcome_and_unknown(tmp_path):
    root, name, key, sheets, spec, items, case_to_item = _manual_scoring_env(tmp_path)
    data = score(name=name, seed=42, root=root, audit_min=2, n_bootstrap=200)
    prec = data["precision"]
    assert prec["by_evidence"]["short_pet_only"]["n"] == 1
    assert prec["by_evidence"]["short_pet_only"]["yes"] == 1
    assert prec["by_evidence"]["other"]["n"] == 1
    assert prec["by_evidence"]["other"]["no"] == 1
    assert prec["by_evidence"]["unknown"]["n"] == 1
    assert prec["by_location"]["exit_crosswalk"]["n"] == 1
    assert prec["by_location"]["roadway"]["n"] == 1
    assert prec["by_location"]["unknown"]["n"] == 1
    assert prec["by_signal_control"]["permissive"]["n"] == 2
    assert prec["by_signal_control"]["ambiguous"]["n"] == 1
    assert prec["by_outcome"]["yielded"]["n"] == 1
    assert prec["by_outcome"]["went_first"]["n"] == 1
    assert prec["by_outcome"]["unresolved"]["n"] == 1
    # Every non-empty subgroup carries a Wilson interval.
    for field in ("evidence", "location", "signal_control", "outcome"):
        for group in prec["breakdowns"][field]["all_detected"].values():
            if group["n"] > 0:
                assert group["unsure_as_error"]["wilson_95"] is not None
    md = (root / "eval" / name / "score.md").read_text(encoding="utf-8")
    assert "short_pet_only" in md
    assert "古い出力" in md or "不明" in md


def test_detector_discrepancy_list_includes_opponent_and_outcome_mismatch(tmp_path):
    root, name, key, sheets, spec, items, case_to_item = _manual_scoring_env(tmp_path)
    key_file = root / "eval" / name / "key" / "key.json"
    key["items"]["d1"]["event_opponent_ids"] = [999]
    key["items"]["d1"]["event_outcomes"] = ["went_first"]
    key_file.write_text(json.dumps(key), encoding="utf-8")
    data = score(name=name, seed=42, root=root, audit_min=2, n_bootstrap=200)
    rows = {row["item_id"]: row for row in data["detector_discrepancies"]}
    assert "d1" in rows
    assert "opponent_mismatch" in rows["d1"]["mismatches"]
    assert "outcome_mismatch" in rows["d1"]["mismatches"]
    md = (root / "eval" / name / "score.md").read_text(encoding="utf-8")
    assert "判定と検出器の食い違い" in md
    assert "outcome_mismatch" in md


def test_select_audit_items_includes_outcome_mismatch():
    item = {
        "item_id": "x1",
        "type": "A1",
        "stratum": "det",
        "display_opponents": [{"number": 1, "track_id": 100, "agent_index": 1}],
        "event_opponent_ids": [100],
        "event_outcomes": ["yielded"],
    }
    key = {
        "items": {"x1": item},
        "raters": {
            "a": {"case_to_item_id": {"001": "x1"}, "item_to_case_id": {"x1": "001"}},
            "b": {"case_to_item_id": {"001": "x1"}, "item_to_case_id": {"x1": "001"}},
        },
    }
    a = {"x1": {"present": "yes", "opponents": [1], "outcome": "went_first",
                "evidence": "e", "reject_reason": None}}
    b = {"x1": {"present": "yes", "opponents": [1], "outcome": "went_first",
                "evidence": "e", "reject_reason": None}}
    selected, meta = select_audit_items(key, a, b, seed=1, fraction=0.15, min_count=10)
    assert "outcome_mismatch" in selected["x1"]
    assert meta["n_outcome_mismatch"] == 1


def test_audit_folder_figures_and_answers_hide_strata_and_detector(tmp_path):
    root, name, key, sheets, spec, items, case_to_item = _manual_scoring_env(tmp_path)
    pack_root = root / "eval" / name / "pack"
    for rater in ("a", "b"):
        for case in case_to_item:
            rdir = pack_root / f"rater_{rater}"
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / f"{case}.png").write_bytes(b"png")
            (rdir / f"{case}.txt").write_text(f"description {rater} {case}\n", encoding="utf-8")
    data = score(name=name, seed=42, root=root, audit_min=2, n_bootstrap=200)
    audit = data["audit"]
    figures = Path(audit["figures_dir"])
    assert figures.is_dir()
    answers = Path(audit["answers_path"])
    assert answers.exists()
    answer_text = answers.read_text(encoding="utf-8")
    assert "判定者Aの根拠" in answer_text
    assert "判定者Bの根拠" in answer_text
    assert "stratum" not in answer_text
    assert "rand_likely" not in answer_text and "det_ambiguous" not in answer_text
    sheet_rows = [
        json.loads(line)
        for line in Path(audit["sheet_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sheet_rows
    for row in sheet_rows:
        assert "stratum" not in row
        assert "event_opponent_ids" not in row
        case_a = row["rater_a_case"]
        assert (figures / f"{case_a}.png").exists()
        assert (figures / f"{case_a}.txt").exists()
        assert row["figure"] == f"figures/{case_a}.png"


def test_recall_ci_coverage_simulation_with_known_truth():
    spec = {
        "det": (600, 60, 0.90),
        "det_ambiguous": (300, 30, 0.80),
        "near": (400, 40, 0.20),
        "rand_likely": (500, 50, 0.30),
        "rand_rest": (800, 60, 0.05),
    }
    detected = (
        spec["det"][0] * spec["det"][2]
        + spec["det_ambiguous"][0] * spec["det_ambiguous"][2]
    )
    missed = sum(N * p for s, (N, _n, p) in spec.items() if s not in ("det", "det_ambiguous"))
    true_recall = detected / (detected + missed)
    rng = np.random.default_rng(2024)
    reps = 250
    covered = 0
    for rep in range(reps):
        strata = {}
        items = {}
        final = {}
        idx = 0
        for stratum, (N, n, p) in spec.items():
            K = int(round(N * p))
            y = int(rng.hypergeometric(K, N - K, n))
            strata[stratum] = {"population": N, "sampled": n}
            for j in range(n):
                idx += 1
                item_id = f"i{idx:04d}"
                items[item_id] = {"stratum": stratum, "type": "A1"}
                final[item_id] = {"present": "yes" if j < y else "no"}
        key = {"strata": strata, "items": items}
        rec = estimate_recall(key, final, seed=rep, n_bootstrap=800)
        lo, hi = rec["recall_ci95"]
        if lo <= true_recall <= hi:
            covered += 1
    coverage = covered / reps
    assert 0.89 <= coverage <= 0.995, coverage
