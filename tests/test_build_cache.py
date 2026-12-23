import numpy as np
import pytest

from tests.helpers import make_proto_scenario, write_tfrecord
from womomine.io import build_cache as bc
from womomine.io.cache import cache_path, iter_cache, validate_cache


def make_raw_file(root, split: str, shard: int, scenario_ids: list[str]):
    directory = root / "raw" / split
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}.tfrecord-{shard:05d}-of-00010"
    records = [make_proto_scenario(sid, with_map=False).SerializeToString() for sid in scenario_ids]
    write_tfrecord(path, records)
    return path


def test_parse_shard_spec_comma_ranges_and_dedup():
    assert bc.parse_shard_spec("100,104") == [100, 104]
    assert bc.parse_shard_spec("3-5,1,3,2-3") == [3, 4, 5, 1, 2]
    assert bc.parse_shard_spec(" 7 ") == [7]
    assert bc.parse_shard_spec(None, [2, 4]) == [2, 4]
    assert bc.parse_shard_spec("all", [2, 4]) == [2, 4]
    assert bc.parse_shard_spec("", [2, 4]) == [2, 4]
    with pytest.raises(ValueError):
        bc.parse_shard_spec("5-3")
    with pytest.raises(ValueError):
        bc.parse_shard_spec("-1")
    with pytest.raises(ValueError):
        bc.parse_shard_spec("abc")
    with pytest.raises(ValueError):
        bc.parse_shard_spec("1--2")


def test_raw_file_map_local_overrides_nas_and_lists_available(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    data = tmp_path / "data"
    local_p1 = make_raw_file(data, "training", 1, ["local1"])
    local_p2 = make_raw_file(data, "training", 2, ["local2"])
    nas_p1 = nas / "training" / "training.tfrecord-00001-of-00010"
    nas_p1.parent.mkdir(parents=True, exist_ok=True)
    write_tfrecord(nas_p1, [make_proto_scenario("nas1", with_map=False).SerializeToString()])
    nas_p3 = nas / "training" / "training.tfrecord-00003-of-00010"
    write_tfrecord(nas_p3, [make_proto_scenario("nas3", with_map=False).SerializeToString()])
    # Unrelated file names are ignored.
    (nas / "training" / "README.txt").write_text("ignore")
    (nas / "training" / "training.tfrecord-bad-of-10").write_text("ignore")

    monkeypatch.setattr(bc, "NAS_RAW_ROOT", nas)
    mapping = bc.raw_file_map("training", data)
    assert set(mapping) == {1, 2, 3}
    assert mapping[1] == local_p1
    assert mapping[2] == local_p2
    assert mapping[3] == nas_p3
    assert bc.available_shards("training", data) == [1, 2, 3]


def test_build_shards_local_override_skip_force_and_rebuild(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    data = tmp_path / "data"
    local_p1 = make_raw_file(data, "training", 1, ["local-a", "local-b"])
    nas_p1 = nas / "training" / "training.tfrecord-00001-of-00010"
    nas_p1.parent.mkdir(parents=True, exist_ok=True)
    write_tfrecord(
        nas_p1, [make_proto_scenario("nas-wrong", with_map=False).SerializeToString()]
    )
    monkeypatch.setattr(bc, "NAS_RAW_ROOT", nas)

    results = bc.build_shards(
        "training", [1], nas_workers=1, decode_workers=1, min_free_bytes=0, root=data
    )
    assert len(results) == 1
    res = results[0]
    assert res.status == "built"
    assert res.scenes == 2
    assert res.size_bytes > 0
    target = cache_path("training", 1, data)
    assert target.exists()
    assert validate_cache(target)
    cache_scns = list(iter_cache(target))
    assert [s.scenario_id for s in cache_scns] == ["local-a", "local-b"]
    assert [s.index for s in cache_scns] == [0, 1]
    assert cache_scns[0].split == "training" and cache_scns[0].shard == 1
    assert local_p1.exists()

    # Healthy existing cache is skipped.
    results2 = bc.build_shards(
        "training", [1], nas_workers=1, decode_workers=1, min_free_bytes=0, root=data
    )
    assert results2[0].status == "skipped"
    assert results2[0].size_bytes == target.stat().st_size
    # force rebuilds.
    results3 = bc.build_shards(
        "training",
        [1],
        nas_workers=1,
        decode_workers=1,
        force=True,
        min_free_bytes=0,
        root=data,
    )
    assert results3[0].status == "built"
    # A corrupt existing cache is not treated as healthy: it is rebuilt.
    target.write_bytes(b"corrupt cache")
    results4 = bc.build_shards(
        "training", [1], nas_workers=1, decode_workers=1, min_free_bytes=0, root=data
    )
    assert results4[0].status == "built"
    assert validate_cache(target)


def test_build_shards_parallel_decode_process_pool(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    nas.mkdir()
    data = tmp_path / "data"
    make_raw_file(data, "training", 2, ["p0", "p1", "p2"])
    monkeypatch.setattr(bc, "NAS_RAW_ROOT", nas)
    results = bc.build_shards(
        "training", [2], nas_workers=1, decode_workers=2, min_free_bytes=0, root=data
    )
    assert results[0].status == "built"
    assert results[0].scenes == 3
    path = cache_path("training", 2, data)
    assert [s.scenario_id for s in iter_cache(path)] == ["p0", "p1", "p2"]


def test_build_shards_missing_and_insufficient_space(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    nas.mkdir()
    data = tmp_path / "data"
    make_raw_file(data, "training", 4, ["x"])
    monkeypatch.setattr(bc, "NAS_RAW_ROOT", nas)

    with pytest.raises(FileNotFoundError):
        bc.build_shards("training", [4, 99], decode_workers=1, min_free_bytes=0, root=data)
    target = cache_path("training", 4, data)
    assert not target.exists()

    # Insufficient free space aborts before writing anything.
    with pytest.raises(bc.InsufficientSpaceError):
        bc.build_shards(
            "training",
            [4],
            decode_workers=1,
            min_free_bytes=1 << 62,
            root=data,
        )
    assert not target.exists()

    # build_shard directly also refuses when free space is insufficient.
    raw = data / "raw" / "training" / "training.tfrecord-00004-of-00010"
    with pytest.raises(bc.InsufficientSpaceError):
        bc.build_shard(
            "training",
            4,
            raw,
            target,
            decode_workers=1,
            min_free_bytes=1 << 62,
            space_probe=data,
        )
    assert not target.exists()


def test_cli_list_shards_and_main_build(tmp_path, monkeypatch, capsys):
    nas = tmp_path / "nas"
    nas.mkdir()
    data = tmp_path / "data"
    make_raw_file(data, "training", 1, ["cli-a"])
    make_raw_file(data, "training", 2, ["cli-b", "cli-c"])
    monkeypatch.setattr(bc, "NAS_RAW_ROOT", nas)
    monkeypatch.setenv("WOMOMINE_DATA", str(data))

    rc = bc.main(["--split", "training", "--list-shards"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "1,2"

    rc = bc.main(
        [
            "--split",
            "training",
            "--shards",
            "1-2",
            "--nas-workers",
            "1",
            "--decode-workers",
            "1",
            "--min-free-gb",
            "0",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "built split=training shard=00001 scenes=1" in out
    assert "built split=training shard=00002 scenes=2" in out
    assert validate_cache(cache_path("training", 1, data))
    assert validate_cache(cache_path("training", 2, data))

    # Second invocation skips healthy caches.
    rc = bc.main(
        [
            "--split",
            "training",
            "--shards",
            "1,2",
            "--nas-workers",
            "1",
            "--decode-workers",
            "1",
            "--min-free-gb",
            "0",
        ]
    )
    assert rc == 0
    out2 = capsys.readouterr().out
    assert "skipped split=training shard=00001" in out2
    assert "skipped split=training shard=00002" in out2

    # Missing shard -> error return code and stderr message.
    rc = bc.main(
        [
            "--split",
            "training",
            "--shards",
            "99",
            "--decode-workers",
            "1",
            "--min-free-gb",
            "0",
        ]
    )
    assert rc == 1
    assert "available" in capsys.readouterr().err

    # --list-shards with no files prints an empty line and succeeds.
    empty = tmp_path / "empty_data"
    empty.mkdir()
    monkeypatch.setenv("WOMOMINE_DATA", str(empty))
    rc = bc.main(["--split", "training", "--list-shards"])
    assert rc == 0
    assert capsys.readouterr().out == "\n"


def test_build_shards_deduplicates_and_preserves_requested_order(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    nas.mkdir()
    data = tmp_path / "data"
    make_raw_file(data, "training", 1, ["a"])
    make_raw_file(data, "training", 2, ["b"])
    monkeypatch.setattr(bc, "NAS_RAW_ROOT", nas)
    results = bc.build_shards(
        "training",
        [2, 1],
        nas_workers=2,
        decode_workers=1,
        min_free_bytes=0,
        root=data,
    )
    assert [r.shard for r in results] == [2, 1]
    assert all(np.isfinite(r.size_bytes) for r in results)
