"""The responsibilities in docs/architecture.md, checked as import directions."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "womdmine"

FACTS = {"maneuvers", "lane_order", "regions"}
JUDGEMENTS = {"evidence", "encounter", "right_of_way", "detectors"}

# Module (or package) -> womdmine modules it must not import.
FORBIDDEN: dict[str, set[str]] = {
    "geometry": FACTS | JUDGEMENTS | {"lanes", "signals", "context", "behavior", "events"},
    "kernels": FACTS
    | JUDGEMENTS
    | {"geometry", "kinematics", "lanes", "signals", "context", "behavior", "events", "types"},
    "crosswalk_signals": FACTS | JUDGEMENTS | {"behavior", "events"},
    "lane_paths": FACTS | JUDGEMENTS | {"behavior", "events", "heading_swings"},
    "route_extension": FACTS
    | JUDGEMENTS
    | {"lanes", "lane_paths", "signals", "context", "behavior", "events"},
    "heading_swings": FACTS | JUDGEMENTS | {"behavior", "events"},
    "speed_phases": FACTS | JUDGEMENTS | {"behavior", "events", "lane_paths"},
    "free_motion": FACTS | JUDGEMENTS | {"behavior", "events", "signals", "crosswalk_signals"},
    "maneuvers": JUDGEMENTS | {"behavior"},
    "lane_order": JUDGEMENTS | {"maneuvers", "behavior"},
    "regions": JUDGEMENTS | {"maneuvers", "behavior"},
    "vru_paths": JUDGEMENTS | {"maneuvers", "behavior"},
    "right_of_way": {"evidence", "encounter", "detectors", "regions"},
    "evidence": FACTS | {"right_of_way", "encounter", "detectors"},
    "encounter": FACTS | {"right_of_way", "detectors"},
    # Detectors choose who meets whom; motion and reactions are not theirs to judge.
    "detectors": {"behavior"},
}


def _files(module: str) -> list[Path]:
    package = SRC / module
    return sorted(package.rglob("*.py")) if package.is_dir() else [SRC / f"{module}.py"]


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        else:
            continue
        found |= {n.split(".")[1] for n in names if n.startswith("womdmine.")}
    return found


@pytest.mark.parametrize("module", sorted(FORBIDDEN))
def test_module_only_uses_lower_layers(module: str) -> None:
    for path in _files(module):
        assert not _imports(path) & FORBIDDEN[module], path


def test_compiled_loops_stay_behind_geometry() -> None:
    allowed = {"kernels", "geometry", "kinematics", "lanes", "conflict", "route_extension"}
    for path in SRC.rglob("*.py"):
        if path.relative_to(SRC).parts[0].removesuffix(".py") not in allowed:
            assert "kernels" not in _imports(path), path


def test_detectors_do_not_import_each_other() -> None:
    names = {p.stem for p in (SRC / "detectors").glob("*.py") if p.stem != "__init__"}
    for path in (SRC / "detectors").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                imported = set(parts[2:3]) | {alias.name for alias in node.names}
                if parts[:2] == ["womdmine", "detectors"]:
                    assert not imported & (names - {path.stem}), path
