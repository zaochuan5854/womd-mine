from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from womomine import run as run_mod
from womomine import synth
from womomine.detectors import (
    available_detectors,
    get_detector,
    load_detectors,
    register_detector,
    run_detect,
    run_near_misses,
    unregister_detector,
)
from womomine.io.cache import cache_path, write_cache


def _make_scenarios_for_shard(split: str, shard: int, scenario_ids: list[str]):
    scenarios = []
    for i, sid in enumerate(scenario_ids):
        b = synth.SceneBuilder(
            synth.build_two_lane_road_map(),
            scenario_id=sid,
            split=split,
            shard=shard,
            index=i,
        )
        b.add_agent([[-30, -1.75], [30, -1.75]], synth.constant_speed(8.0), 0.0, track_id=100)
        b.add_agent([[-30, 1.75], [30, 1.75]], synth.constant_speed(9.0), 0.0, track_id=200)
        scenarios.append(
            b.build(sdc_index=0, ttp_indices=[1])
        )
    return scenarios


def _write_shard(root: Path, split: str, shard: int, scenario_ids: list[str]) -> None:
    path = cache_path(split, shard, root)
    write_cache(_make_scenarios_for_shard(split, shard, scenario_ids), path)


def test_registry_register_get_and_load():
    try:
        detector = types.SimpleNamespace(detect=lambda ctx: [])
        register_detector("unit_det", detector)
        spec = get_detector("unit_det")
        assert spec.name == "unit_det" and spec.detect is detector.detect
        assert spec.near_misses is None
        assert "unit_det" in available_detectors()
        assert run_detect(spec, object()) == []
        assert run_near_misses(spec, object()) == []
        with pytest.raises(ValueError):
            register_detector("unit_det", detector)
        register_detector("unit_det", detector, overwrite=True)
        with pytest.raises(TypeError):
            register_detector("bad_det", types.SimpleNamespace(detect=1))
        with pytest.raises(TypeError):
            register_detector("bad_det", types.SimpleNamespace())
    finally:
        unregister_detector("unit_det")
    with pytest.raises(ImportError):
        get_detector("does_not_exist_anywhere")
    with pytest.raises(ValueError):
        load_detectors([])


def test_registry_near_misses_and_dotted_module():
    spec = get_detector("tests.fake_detector")
    assert spec.near_misses is not None
    specs = load_detectors(["tests.fake_detector", "tests.fake_detector"])
    assert len(specs) == 1


@pytest.fixture()
def data_root(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WOMOMINE_DATA", str(tmp_path))
    return tmp_path


def test_run_writes_atomic_shards_config_and_summary(data_root: Path, capsys):
    _write_shard(data_root, "training", 0, ["s0", "s1"])
    _write_shard(data_root, "training", 1, ["s2"])
    code = run_mod.main(
        [
            "--split",
            "training",
            "--shards",
            "0,1",
            "--detectors",
            "tests.fake_detector",
            "--name",
            "run1",
            "--workers",
            "1",
        ]
    )
    assert code == 0
    out_dir = data_root / "events" / "run1" / "training"
    assert (out_dir / "00000.jsonl").exists()
    assert (out_dir / "00001.jsonl").exists()
    assert not list(out_dir.glob("*.tmp"))
    lines0 = [json.loads(line) for line in (out_dir / "00000.jsonl").read_text().splitlines()]
    lines1 = [json.loads(line) for line in (out_dir / "00001.jsonl").read_text().splitlines()]
    assert len(lines0) == 4 and len(lines1) == 2
    assert all("event_id" in row and "interaction_id" in row for row in lines0)
    near = [json.loads(line) for line in (out_dir / "near_misses.jsonl").read_text().splitlines()]
    assert len(near) == 3
    assert near[0]["failed_conditions"] == ["pet<3"]
    assert (out_dir / "errors.jsonl").read_text() == ""
    cfg = json.loads((out_dir / "run.json").read_text())
    assert cfg["shards"] == [0, 1]
    assert cfg["detectors"] == ["tests.fake_detector"]
    assert cfg["split"] == "training"
    assert "git_sha" in cfg and "git_dirty" in cfg
    assert isinstance(cfg["thresholds"], dict)
    assert "timestamp" in cfg and "finished_at" in cfg
    assert cfg["scene_count"] == 3 and cfg["event_count"] == 6 and cfg["error_count"] == 0
    assert cfg["near_miss_count"] == 3
    assert cfg["shard_stats"]["00000"]["scenes"] == 2
    output = capsys.readouterr().out
    assert "errors=0" in output

    summary = run_mod.summarize_run("run1", "training", root=data_root)
    assert summary["scene_count"] == 3
    assert summary["total_events"] == 6
    assert summary["total_per_1000_scenes"] == pytest.approx(2000.0)
    assert summary["by_type"]["A1"]["count"] == 6
    assert summary["by_type"]["A1"]["per_1000_scenes"] == pytest.approx(2000.0)
    assert summary["by_outcome"]["yielded"]["count"] == 3
    assert summary["by_outcome"]["went_first"]["count"] == 3
    assert summary["by_signal_control"]["permissive"]["count"] == 6
    assert summary["by_subject"]["sdc"]["count"] == 3
    assert summary["by_subject"]["ttp"]["count"] == 3
    assert summary["by_subject"]["sdc_only"]["count"] == 3
    assert summary["by_subject"]["ttp_only"]["count"] == 3

    capsys.readouterr()
    assert run_mod.main(["--name", "run1", "--split", "training", "--summary", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["total_events"] == 6
    assert run_mod.main(["--name", "run1", "--split", "training", "--summary"]) == 0
    text = capsys.readouterr().out
    assert "by type:" in text and "A1: 6" in text and "by subject" in text


def test_run_records_scene_errors_without_stopping(data_root: Path, capsys):
    _write_shard(data_root, "training", 0, ["ok", "boom", "boom_near"])
    code = run_mod.main(
        [
            "--split",
            "training",
            "--shards",
            "0",
            "--detectors",
            "tests.fake_detector",
            "--name",
            "run_err",
            "--workers",
            "1",
        ]
    )
    assert code != 0
    out_dir = data_root / "events" / "run_err" / "training"
    events = [json.loads(line) for line in (out_dir / "00000.jsonl").read_text().splitlines()]
    # ok has two subjects; boom has none; boom_near has two.
    assert len(events) == 4
    assert {e["scenario_id"] for e in events} == {"ok", "boom_near"}
    errors = [json.loads(line) for line in (out_dir / "errors.jsonl").read_text().splitlines()]
    assert len(errors) == 2
    by_sid = {e["scenario_id"]: e for e in errors}
    assert by_sid["boom"]["stage"] == "detect"
    assert "boom detect" in by_sid["boom"]["traceback"]
    assert by_sid["boom_near"]["stage"] == "near_misses"
    assert "boom near_misses" in by_sid["boom_near"]["traceback"]
    cfg = json.loads((out_dir / "run.json").read_text())
    assert cfg["error_count"] == 2 and cfg["scene_count"] == 3
    captured = capsys.readouterr()
    assert "errors=2" in captured.out
    assert "errors recorded" in captured.err


def test_run_validation_requires_final_eval(data_root: Path):
    _write_shard(data_root, "validation", 0, ["v0"])
    code = run_mod.main(
        [
            "--split",
            "validation",
            "--shards",
            "0",
            "--detectors",
            "tests.fake_detector",
            "--name",
            "val_bad",
            "--workers",
            "1",
        ]
    )
    assert code != 0
    assert not (data_root / "events" / "val_bad").exists()
    code2 = run_mod.main(
        [
            "--split",
            "validation",
            "--shards",
            "0",
            "--detectors",
            "tests.fake_detector",
            "--name",
            "val_ok",
            "--workers",
            "1",
            "--final-eval",
        ]
    )
    assert code2 == 0
    assert (data_root / "events" / "val_ok" / "validation" / "00000.jsonl").exists()


def test_run_parallel_workers(data_root: Path):
    _write_shard(data_root, "training", 0, ["p0", "p1", "p2", "p3"])
    code = run_mod.main(
        [
            "--split",
            "training",
            "--shards",
            "0",
            "--detectors",
            "tests.fake_detector",
            "--name",
            "run_par",
            "--workers",
            "2",
        ]
    )
    assert code == 0
    out = data_root / "events" / "run_par" / "training" / "00000.jsonl"
    events = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(events) == 8
    cfg = json.loads((out.parent / "run.json").read_text())
    assert cfg["scene_count"] == 4 and cfg["event_count"] == 8 and cfg["error_count"] == 0


def test_run_missing_detector_and_missing_shard_errors(data_root: Path):
    _write_shard(data_root, "training", 0, ["s0"])
    code = run_mod.main(
        [
            "--split",
            "training",
            "--shards",
            "0",
            "--detectors",
            "no_such_detector_xyz",
            "--name",
            "bad_det",
        ]
    )
    assert code != 0
    code2 = run_mod.main(
        [
            "--split",
            "training",
            "--shards",
            "9",
            "--detectors",
            "tests.fake_detector",
            "--name",
            "bad_shard",
        ]
    )
    assert code2 != 0
