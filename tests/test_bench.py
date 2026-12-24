from __future__ import annotations

import json
from pathlib import Path

from womomine import bench


def _event(scenario: str, subject: int, **overrides):
    row = {
        "event_id": "evt_old",
        "interaction_id": "int_1",
        "split": "training",
        "shard": 20,
        "scenario_id": scenario,
        "type": "A1",
        "also_matches": [],
        "subject_id": subject,
        "is_sdc": False,
        "is_ttp": True,
        "opponents": [
            {
                "id": 7,
                "object_type": "vehicle",
                "passed_before_subject": True,
                "pet": 2.0,
                "min_ttc": None,
                "max_decel": -3.0,
                "evidence": ["short_pet"],
                "location": None,
            }
        ],
        "t_start": 10,
        "outcome": "yielded",
        "min_pet": 2.0,
    }
    row.update(overrides)
    return row


def _near(scenario: str, **overrides):
    row = {
        "split": "training",
        "shard": 20,
        "scenario_id": scenario,
        "subject_id": 3,
        "opponent_id": 4,
        "type": "A1",
        "failed_conditions": ["no_conflict"],
        "values": {"heading_change_deg": 12.5, "left_observed": 1},
    }
    row.update(overrides)
    return row


def _write_run(root: Path, name: str, events, near) -> None:
    d = root / "events" / name / "training"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "00020.jsonl").open("w", encoding="utf-8") as fh:
        for row in events:
            fh.write(json.dumps(row) + "\n")
    with (d / "near_misses.jsonl").open("w", encoding="utf-8") as fh:
        for row in near:
            fh.write(json.dumps(row) + "\n")


def test_compare_matches_within_tolerance_and_reports_mismatches(tmp_path):
    ev_a = [_event("s1", 0), _event("s2", 1, subject_id=1)]
    nm_a = [_near("s1"), _near("s2", opponent_id=None)]
    _write_run(tmp_path, "a", ev_a, nm_a)

    # Within 1e-6, even though derived event_id changed, counts as a match.
    ev_b = [_event("s1", 0, event_id="evt_new", min_pet=2.0000005), _event("s2", 1, subject_id=1)]
    ev_b[0]["opponents"][0]["pet"] = 2.0000005
    nm_b = [
        _near("s1", values={"heading_change_deg": 12.5000004, "left_observed": 1}),
        _near("s2", opponent_id=None),
    ]
    _write_run(tmp_path, "b", ev_b, nm_b)
    code, lines = bench.compare_runs("a", "b", root=tmp_path)
    assert code == 0
    assert any(line.startswith("MATCH    event") for line in lines)
    assert any(line.startswith("MATCH    near_miss") for line in lines)
    assert "mismatched=0" in lines[-2]

    # A float beyond the tolerance is a mismatch with a field description.
    ev_c = [
        json.loads(json.dumps(_event("s1", 0))),
        json.loads(json.dumps(_event("s2", 1, subject_id=1))),
    ]
    ev_c[0]["opponents"][0]["pet"] = 2.0 + 1e-4
    _write_run(tmp_path, "c", ev_c, nm_a)
    code, lines = bench.compare_runs("a", "c", root=tmp_path)
    assert code == 1
    mismatch = [line for line in lines if line.startswith("MISMATCH event")]
    assert len(mismatch) == 1
    assert "opponents[0].pet" in mismatch[0]

    # Missing and extra near misses are reported individually.
    nm_d = [_near("s1")]
    _write_run(tmp_path, "d", ev_a, nm_d)
    code, lines = bench.compare_runs("a", "d", root=tmp_path)
    assert code == 1
    assert sum(line.startswith("ONLY_A") for line in lines) == 1
    assert any("only_a=1" in line for line in lines if line.startswith("near_misses:"))
    assert not any(line.startswith("ONLY_B   near_miss") for line in lines)


def test_compare_rows_nested_values_and_summary_only(tmp_path):
    root = tmp_path
    ev = [_event("s1", 0)]
    nm = [_near("s1")]
    _write_run(root, "same1", ev, nm)
    _write_run(root, "same2", ev, nm)
    code, lines = bench.compare_runs("same1", "same2", root=root, summary_only=True)
    assert code == 0
    assert len(lines) == 2  # only the two summary lines


def test_warmup_and_layer_name_smoke():
    assert isinstance(bench.warmup_kernels(), float)
    assert bench._layer_name("/x/src/womomine/geometry.py") == "geometry"
    assert bench._layer_name("/x/src/womomine/detectors/a1.py") == "detector:a1"
    assert bench._layer_name("/x/site-packages/shapely/a.py") == "shapely"
