from __future__ import annotations

from pathlib import Path

import pytest

from womdmine import paths
from womdmine.io import build_cache as bc


def _write_env(tmp_path: Path, monkeypatch, text: str) -> Path:
    env_file = tmp_path / ".env"
    env_file.write_text(text, encoding="utf-8")
    monkeypatch.setattr(paths, "ENV_FILE", env_file)
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    return env_file


def _clear_settings(monkeypatch):
    monkeypatch.delenv("WOMDMINE_DATA", raising=False)
    monkeypatch.delenv("WOMDMINE_RAW", raising=False)


def test_environment_wins_over_dotenv(tmp_path, monkeypatch):
    _write_env(
        tmp_path,
        monkeypatch,
        "WOMDMINE_DATA=/from/envfile\nWOMDMINE_RAW=/raw_from/file\n",
    )
    env_data = tmp_path / "env_data"
    env_raw = tmp_path / "env_raw"
    monkeypatch.setenv("WOMDMINE_DATA", str(env_data))
    monkeypatch.setenv("WOMDMINE_RAW", str(env_raw))
    assert paths.data_root() == env_data
    assert paths.raw_root() == env_raw


def test_dotenv_used_when_variable_unset(tmp_path, monkeypatch):
    _clear_settings(monkeypatch)
    _write_env(
        tmp_path,
        monkeypatch,
        "WOMDMINE_DATA=/from/envfile\nWOMDMINE_RAW=/raw_from/file\n",
    )
    assert paths.data_root() == Path("/from/envfile")
    assert paths.raw_root() == Path("/raw_from/file")


def test_relative_path_and_tilde(tmp_path, monkeypatch):
    _clear_settings(monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("WOMDMINE_DATA", "work/data")
    monkeypatch.setenv("WOMDMINE_RAW", "~/raw")
    _write_env(tmp_path, monkeypatch, "")
    assert paths.data_root() == tmp_path / "work" / "data"
    assert paths.raw_root() == home / "raw"


def test_empty_value_counts_as_unset(tmp_path, monkeypatch):
    _write_env(
        tmp_path,
        monkeypatch,
        "WOMDMINE_DATA=/from/envfile\nWOMDMINE_RAW=/raw_from/file\n",
    )
    monkeypatch.setenv("WOMDMINE_DATA", "")
    monkeypatch.setenv("WOMDMINE_RAW", "   ")
    assert paths.data_root() == Path("/from/envfile")
    assert paths.raw_root() == Path("/raw_from/file")


def test_missing_data_setting_gives_clear_error(tmp_path, monkeypatch):
    _clear_settings(monkeypatch)
    _write_env(tmp_path, monkeypatch, "WOMDMINE_RAW=/raw_from/file\n")
    with pytest.raises(ValueError) as exc:
        paths.data_root()
    message = str(exc.value)
    assert "WOMDMINE_DATA" in message
    assert ".env.example" in message
    assert ".env" in message


def test_missing_raw_setting_gives_none_and_only_local_files(tmp_path, monkeypatch):
    _clear_settings(monkeypatch)
    _write_env(tmp_path, monkeypatch, "")
    assert paths.raw_root() is None

    data = tmp_path / "data"
    directory = data / "raw" / "training"
    directory.mkdir(parents=True)
    local = directory / "training.tfrecord-00001-of-00010"
    local.write_bytes(b"")
    # Put a decoy raw folder under the project root; it must not be used
    # unless WOMDMINE_RAW is set.
    decoy = tmp_path / "training" / "training.tfrecord-00002-of-00010"
    decoy.parent.mkdir(parents=True)
    decoy.write_bytes(b"")

    mapping = bc.raw_file_map("training", data)
    assert mapping == {1: local}


def test_raw_file_map_reads_external_root_from_environment(tmp_path, monkeypatch):
    _clear_settings(monkeypatch)
    data = tmp_path / "data"
    raw = tmp_path / "raw"
    local = data / "raw" / "training" / "training.tfrecord-00001-of-00010"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"")
    external = raw / "training" / "training.tfrecord-00001-of-00010"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"")
    other = raw / "training" / "training.tfrecord-00002-of-00010"
    other.write_bytes(b"")
    _write_env(tmp_path, monkeypatch, "")
    monkeypatch.setenv("WOMDMINE_RAW", str(raw))

    mapping = bc.raw_file_map("training", data)
    assert mapping == {1: local, 2: other}
    assert mapping[1] != external


def test_no_dotenv_and_no_environment_raises(tmp_path, monkeypatch):
    _clear_settings(monkeypatch)
    monkeypatch.setattr(paths, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="WOMDMINE_DATA"):
        paths.data_root()
    assert paths.raw_root() is None


def test_env_is_not_written_to_os_environ(tmp_path, monkeypatch):
    _clear_settings(monkeypatch)
    _write_env(tmp_path, monkeypatch, "WOMDMINE_DATA=/from/envfile\n")
    import os

    assert paths.data_root() == Path("/from/envfile")
    assert "WOMDMINE_DATA" not in os.environ

