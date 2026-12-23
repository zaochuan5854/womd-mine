"""Shared helpers for the blind evaluation tool."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from womomine.io.cache import data_root

VALID_SPLITS = ("training", "validation", "validation_interactive")


class EvaluationPermissionError(PermissionError):
    """Raised when validation is used without explicit final-evaluation permission."""


def validate_name(name: str) -> str:
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"invalid evaluation name {name!r}")
    return name


def eval_root(root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else data_root()
    return base / "eval"


def check_split_permission(split: str, final_eval: bool = False) -> None:
    if split not in VALID_SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {VALID_SPLITS}")
    if split == "validation" and not final_eval:
        raise EvaluationPermissionError(
            "refusing to process validation without --final-eval "
            "(tuning must use training only)"
        )


def derive_seed(seed: int, *parts: Any) -> int:
    """Deterministic 64-bit seed derived from a user seed and labels."""
    text = "|".join([str(int(seed)), *(str(p) for p in parts)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def rng_for(seed: int, *parts: Any) -> np.random.Generator:
    return np.random.default_rng(derive_seed(seed, *parts))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, data: Any) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic_write_text(path, text)


def jsonl_line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: JSON line must be an object")
            rows.append(value)
    return rows
