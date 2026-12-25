"""Locate the project's data folders.

Settings come from the real environment first, then from the project-root
``.env`` file (parsed with ``python-dotenv``). An empty value counts as unset.
Relative paths are resolved from the project root, and ``~`` is expanded.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

DATA_VAR = "WOMDMINE_DATA"
RAW_VAR = "WOMDMINE_RAW"


def _setting(name: str) -> str | None:
    value = os.environ.get(name, "")
    if not value.strip() and ENV_FILE.is_file():
        file_value = dotenv_values(ENV_FILE).get(name)
        if file_value is not None:
            value = file_value
    return value if value.strip() else None


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def data_root() -> Path:
    """Root directory for writable work data (``WOMDMINE_DATA``)."""
    value = _setting(DATA_VAR)
    if value is None:
        raise ValueError(
            f"{DATA_VAR} is not set; copy .env.example to .env and set {DATA_VAR}"
        )
    return _resolve(value)


def raw_root() -> Path | None:
    """Read-only WOMD TFRecord root (``WOMDMINE_RAW``), or ``None`` if unset."""
    value = _setting(RAW_VAR)
    return None if value is None else _resolve(value)
