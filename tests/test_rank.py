from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from womomine import rank, synth
from womomine.io.cache import cache_path, write_cache


def _row(
    subject_id: int,
    score: float,
    *,
    type_: str = "A1",
    shard: int = 0,
    scenario_id: str = "scn",
    event_id: str | None = None,
    opponents: list[dict] | None = None,
    outcome: str = "yielded",
) -> dict:
    if opponents is None:
        opponents = [
            {
                "id": subject_id + 1000,
                "object_type": "vehicle",
                "passed_before_subject": True,
                "pet": 1.0,
                "min_ttc": 2.0,
                "max_decel": 1.0,
                "evidence": ["subject_decel"],
                "location": None,
                "score": score,
            }
        ]
    return {
        "event_id": event_id or f"evt_{subject_id}_{type_}_{scenario_id}",
        "interaction_id": "int_1",
        "split": "training",
        "shard": shard,
        "scenario_id": scenario_id,
        "type": type_,
        "also_matches": [],
        "subject_id": subject_id,
        "is_sdc": True,
        "is_ttp": False,
        "opponents": opponents,
        "t_start": 10,
        "t_decision": 12,
        "t_conflict": 15,
        "t_end": 30,
        "outcome": outcome,
        "yield_evidence": "strong",
        "score": score,
        "min_pet": 1.0,
        "min_ttc": 2.0,
        "subject_max_decel": 1.0,
        "required_decel": 0.5,
        "wait_time": 1.0,
        "rejected_gaps": 0,
        "accepted_gap": None,
        "num_opponents": len(opponents),
        "occluded": None,
        "signal_state": None,
        "signal_control": None,
        "signal_source": None,
        "intent_source": "observed",
        "d1_tag": False,
        "left_censored": False,
        "right_censored": False,
    }


def _write_run(root: Path, name: str, split: str, shard: int, rows: list[dict]) -> None:
    path = root / "events" / name / split / f"{shard:05d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_rank_events_order_and_deterministic_ties():
    rows = [
        _row(5, 0.5, event_id="evt_z"),
        _row(2, 0.8, event_id="evt_b"),
        _row(1, 0.8, event_id="evt_c", type_="A1"),
        _row(1, 0.8, event_id="evt_a", type_="A1"),
        _row(9, 0.8, shard=1, event_id="evt_0"),
        _row(7, 0.9, event_id="evt_top"),
    ]
    ranked = rank.rank_events(rows)
    assert [r["score"] for r in ranked] == [0.9, 0.8, 0.8, 0.8, 0.8, 0.5]
    assert [r["rank"] for r in ranked] == [1, 2, 3, 4, 5, 6]
    # Same score: shard, scenario_id, subject_id, type, event_id.
    tied = [r for r in ranked if r["score"] == 0.8]
    assert [(r["shard"], r["subject_id"], r["event_id"]) for r in tied] == [
        (0, 1, "evt_a"),
        (0, 1, "evt_c"),
        (0, 2, "evt_b"),
        (1, 9, "evt_0"),
    ]
    assert len(rank.rank_events(rows, top=2)) == 2


def test_filter_events_inclusive_and_type_shard():
    rows = [
        _row(1, 0.6, type_="A1", shard=0),
        _row(2, 0.59, type_="A1", shard=0),
        _row(3, 0.6, type_="C1", shard=0),
        _row(4, 0.6, type_="A1", shard=1),
    ]
    selected = rank.filter_events(
        rows, shards=[0], types=["a1"], min_score=0.6, max_score=0.6
    )
    assert [r["subject_id"] for r in selected] == [1]


def test_rank_scenes_uses_max_then_second_event_and_counts():
    rows = [
        _row(1, 0.9, scenario_id="s1"),
        _row(2, 0.1, scenario_id="s1", type_="A2"),
        _row(3, 0.9, scenario_id="s2"),
        _row(4, 0.8, scenario_id="s2", type_="A2"),
        _row(5, 0.85, scenario_id="s3"),
        _row(6, 0.9, scenario_id="s4"),
    ]
    scenes = rank.rank_scenes(rows)
    assert [s["scenario_id"] for s in scenes] == ["s2", "s1", "s4", "s3"]
    assert [s["event_count"] for s in scenes] == [2, 2, 1, 1]
    assert scenes[0]["score"] == pytest.approx(0.9)
    assert scenes[0]["scores"] == [0.9, 0.8]
    assert len(rank.rank_scenes(rows, top=1)) == 1


def test_summary_distribution_counts_and_quantiles():
    rows = [
        _row(1, 0.05, type_="A1"),
        _row(2, 0.15, type_="A1"),
        _row(3, 0.5, type_="A1"),
        _row(4, 0.95, type_="C1"),
        _row(5, 1.0, type_="C1"),
    ]
    summary = rank.score_summary(rows)
    assert summary["total"] == 5
    assert summary["by_type_count"] == {"A1": 3, "C1": 2}
    dist = summary["overall"]
    assert dist["quantiles"]["0%"] == pytest.approx(0.05)
    assert dist["quantiles"]["50%"] == pytest.approx(0.5)
    assert dist["quantiles"]["100%"] == pytest.approx(1.0)
    hist = dist["histogram"]
    assert hist["0.0-0.1"] == 1
    assert hist["0.1-0.2"] == 1
    assert hist["0.5-0.6"] == 1
    assert hist["0.9-1.0"] == 2
    assert sum(hist.values()) == 5
    text = rank.format_summary(summary)
    assert "A1: 3" in text and "quantiles:" in text and "0.9-1.0" in text


def test_csv_writing_event_and_scene(tmp_path: Path):
    rows = rank.rank_events(
        [_row(1, 0.75, opponents=[{"id": 9, "score": 0.75, "evidence": ["short_pet"]}])]
    )
    path = tmp_path / "rank.csv"
    rank.write_csv(path, rows)
    with path.open(encoding="utf-8") as fh:
        data = list(csv.DictReader(fh))
    assert list(data[0]) == list(rank.EVENT_COLUMNS)
    assert data[0]["rank"] == "1"
    assert data[0]["opponents"] == "9:0.7500"
    assert data[0]["evidence"] == "short_pet"

    scenes = rank.rank_scenes([_row(1, 0.75), _row(2, 0.5, type_="C1")])
    scene_path = tmp_path / "scenes.csv"
    rank.write_csv(scene_path, scenes, per_scene=True)
    with scene_path.open(encoding="utf-8") as fh:
        scene_data = list(csv.DictReader(fh))
    assert list(scene_data[0]) == list(rank.SCENE_COLUMNS)
    assert scene_data[0]["events"] == "2"
    assert scene_data[0]["scores"] == "0.7500,0.5000"


def test_cli_table_filters_summary_validation_and_old_run(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("WOMOMINE_DATA", str(tmp_path))
    _write_run(
        tmp_path,
        "r1",
        "training",
        0,
        [
            _row(1, 0.8, type_="A1"),
            _row(2, 0.4, type_="A1"),
            _row(3, 0.9, type_="C1", scenario_id="other"),
        ],
    )
    code = rank.main(
        ["--name", "r1", "--split", "training", "--type", "A1", "--min-score", "0.6", "--top", "1"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "rank" in out and "0.8000" in out and "A1" in out
    assert "0.4000" not in out and "C1" not in out

    csv_path = tmp_path / "out.csv"
    code = rank.main(
        ["--name", "r1", "--split", "training", "--summary", "--csv", str(csv_path)]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "events: 3" in out and "A1: 2" in out
    assert csv_path.exists()

    code = rank.main(
        ["--name", "r1", "--split", "validation", "--final-eval"]
    )
    assert code == 1  # no validation split in this run
    capsys.readouterr()
    code = rank.main(["--name", "r1", "--split", "validation"])
    assert code == 2
    assert "--final-eval" in capsys.readouterr().err

    old = _row(5, 0.5)
    old.pop("score")
    old["opponents"][0].pop("score")
    _write_run(tmp_path, "old", "training", 0, [old])
    code = rank.main(["--name", "old", "--split", "training"])
    assert code == 1
    assert "without score" in capsys.readouterr().err


def test_render_ranked_uses_viz_and_names_rank_and_score(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WOMOMINE_DATA", str(tmp_path))
    builder = synth.SceneBuilder(
        synth.build_two_lane_road_map(),
        scenario_id="s-render",
        split="training",
        shard=0,
        index=0,
    )
    builder.add_agent(
        [[-30, -1.75], [30, -1.75]], synth.constant_speed(8.0), 0.0, track_id=100
    )
    builder.add_agent(
        [[-30, 1.75], [30, 1.75]], synth.constant_speed(9.0), 0.0, track_id=200
    )
    scenario = builder.build(sdc_index=0, ttp_indices=[1])
    write_cache([scenario], cache_path("training", 0, tmp_path))
    row = _row(
        100,
        0.8123,
        scenario_id="s-render",
        opponents=[{"id": 200, "score": 0.8123, "evidence": ["short_pet"]}],
    )
    ranked = rank.rank_events([row])
    out_dir = tmp_path / "figures"
    paths = rank.render_ranked(ranked, out_dir, split="training")
    assert len(paths) == 1
    assert paths[0].exists()
    assert "rank_0001" in paths[0].name
    assert "0.8123" in paths[0].name


def test_near_misses_rank_on_the_same_scale_and_skip_unscored(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("WOMOMINE_DATA", str(tmp_path))
    base = tmp_path / "events" / "r1" / "training"
    base.mkdir(parents=True)
    common = {"split": "training", "shard": 3, "type": "A1", "values": {}}
    rows = [
        {**common, "scenario_id": "s1", "subject_id": 1, "opponent_id": 7,
         "failed_conditions": ["short_pet_s"], "score": 0.31},
        {**common, "scenario_id": "s2", "subject_id": 2, "opponent_id": 8,
         "failed_conditions": ["slow_min_s"], "score": 0.42},
        {**common, "scenario_id": "s3", "subject_id": 3, "opponent_id": None,
         "failed_conditions": ["turn_angle"], "score": None},
    ]
    (base / "near_misses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert rank.main(["--name", "r1", "--near-misses"]) == 0
    out = capsys.readouterr().out
    assert out.index("s2") < out.index("s1") and "s3" not in out
    assert "short_pet_s" in out and "near_miss" in out
