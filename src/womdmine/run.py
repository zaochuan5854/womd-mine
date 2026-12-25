"""Parallel detector runner, atomic per-shard JSON Lines output, and summaries.

Usage:
    uv run python -m womdmine.run --split training --shards 0,20 \
        --detectors a1,a3 --name <run-name> --workers 12

    uv run python -m womdmine.run --name <run-name> --split training --summary

Output layout (docs/architecture.md):
    $WOMDMINE_DATA/events/<run-name>/<split>/<shard:05d>.jsonl
    $WOMDMINE_DATA/events/<run-name>/<split>/near_misses.jsonl
    $WOMDMINE_DATA/events/<run-name>/<split>/errors.jsonl
    $WOMDMINE_DATA/events/<run-name>/<split>/run.json

A scene failure is recorded in ``errors.jsonl`` with its ``scenario_id`` and
traceback, other scenes continue, and the exit code is non-zero if any error
was recorded. ``validation`` runs require ``--final-eval`` to prevent looking
at the final evaluation split during tuning.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from womdmine.context import ScenarioContext
from womdmine.detectors import (
    DetectorSpec,
    get_detector,
    load_detectors,
    run_detect,
    run_near_misses,
)
from womdmine.events import Event, NearMiss, deduplicate_events
from womdmine.io.build_cache import parse_shard_spec
from womdmine.io.cache import _open_layout, cache_path, load_scenario
from womdmine.paths import data_root
from womdmine.signals import ensure_signal_caches, load_imputed_signals

_CONFIG_MODULES = (
    "womdmine.signals",
    "womdmine.events",
    "womdmine.kinematics",
    "womdmine.lanes",
    "womdmine.conflict",
    "womdmine.behavior",
    "womdmine.context",
)


class ValidationPermissionError(PermissionError):
    """Raised when validation is used without ``--final-eval``."""


# ---------------------------------------------------------------------------
# Atomic output helpers


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _json_dumps_line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _write_jsonl_atomic(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    lines = [_json_dumps_line(dict(row)) for row in rows]
    text = "".join(line + "\n" for line in lines)
    _atomic_write_text(path, text)
    return len(lines)


def _atomic_write_json(path: Path, data: Any) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


# ---------------------------------------------------------------------------
# Run configuration (git SHA, thresholds, timestamp, shards)


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _jsonable(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return value
    # Enums and numpy scalars.
    if hasattr(value, "value") and not isinstance(value, type):
        try:
            return _jsonable(value.value)
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except Exception:
            pass
    return str(value)


def _collect_namespace_config(namespace: Mapping[str, Any], prefix: str, out: dict[str, Any]) -> None:
    for attr in sorted(namespace):
        if attr.startswith("__"):
            continue
        value = namespace[attr]
        lname = attr.lower()
        is_dataclass_value = dataclasses.is_dataclass(value) and not isinstance(value, type)
        is_config_mapping = isinstance(value, Mapping) and (
            "config" in lname or "thresh" in lname
        )
        if is_dataclass_value or is_config_mapping:
            out[f"{prefix}.{attr}"] = _jsonable(value)


def collect_thresholds(detector_specs: Iterable[DetectorSpec] = ()) -> dict[str, Any]:
    """Collect threshold/config dataclass instances from project modules."""
    import importlib

    collected: dict[str, Any] = {}
    module_names = list(_CONFIG_MODULES)
    for spec in detector_specs:
        module_names.append(spec.module)
    seen: set[str] = set()
    for mod_name in module_names:
        if mod_name in seen:
            continue
        seen.add(mod_name)
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        _collect_namespace_config(vars(mod), mod_name, collected)
    for spec in detector_specs:
        det = spec.detector
        if hasattr(det, "__dict__"):
            _collect_namespace_config(vars(det), f"detector.{spec.name}", collected)
    return collected


def _git_info() -> tuple[str | None, bool | None]:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha.returncode != 0:
            return None, None
        return sha.stdout.strip() or None, bool(dirty.stdout.strip()) if dirty.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None, None


# ---------------------------------------------------------------------------
# Scene processing (runs inside worker process or in-process)


def _process_scene_task(task: tuple[str, int, int, list[str], str | None]) -> dict[str, Any]:
    split, shard, index, detector_names, root_str = task
    root = Path(root_str) if root_str is not None else None
    errors: list[dict[str, Any]] = []
    base_error = {
        "scenario_id": None,
        "split": split,
        "shard": int(shard),
        "index": int(index),
    }
    try:
        scenario = load_scenario(split, shard, index, root=root)
    except Exception as exc:
        errors.append(
            {
                **base_error,
                "detector": None,
                "stage": "load",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        return {
            "index": int(index),
            "scenario_id": None,
            "events": [],
            "near_misses": [],
            "errors": errors,
        }
    base_error["scenario_id"] = scenario.scenario_id
    try:
        imputed = load_imputed_signals(split, shard, root=root, build_if_missing=False)
        ctx = ScenarioContext(scenario, imputed_signals=imputed, load_signals=False)
    except Exception as exc:
        errors.append(
            {
                **base_error,
                "detector": None,
                "stage": "context",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        return {
            "index": int(index),
            "scenario_id": scenario.scenario_id,
            "events": [],
            "near_misses": [],
            "errors": errors,
        }

    raw_events: list[Event] = []
    near_misses: list[NearMiss] = []
    for name in detector_names:
        try:
            spec = get_detector(name)
        except Exception as exc:
            errors.append(
                {
                    **base_error,
                    "detector": name,
                    "stage": "load_detector",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
            continue
        try:
            raw_events.extend(run_detect(spec, ctx))
        except Exception as exc:
            errors.append(
                {
                    **base_error,
                    "detector": name,
                    "stage": "detect",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
        try:
            near_misses.extend(run_near_misses(spec, ctx))
        except Exception as exc:
            errors.append(
                {
                    **base_error,
                    "detector": name,
                    "stage": "near_misses",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )

    try:
        events = deduplicate_events(raw_events)
    except Exception as exc:
        errors.append(
            {
                **base_error,
                "detector": None,
                "stage": "deduplicate",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        events = list(raw_events)

    events.sort(
        key=lambda e: (
            e.t_start if e.t_start is not None else 999,
            e.subject_id,
            str(e.type),
            e.event_id,
        )
    )
    near_misses.sort(
        key=lambda n: (
            str(n.type),
            n.subject_id,
            -1 if n.opponent_id is None else n.opponent_id,
            tuple(n.failed_conditions),
        )
    )
    return {
        "index": int(index),
        "scenario_id": scenario.scenario_id,
        "events": [e.to_dict() for e in events],
        "near_misses": [n.to_dict() for n in near_misses],
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Detection run


@dataclasses.dataclass
class RunResult:
    run_name: str
    split: str
    shards: list[int]
    scene_count: int
    event_count: int
    near_miss_count: int
    error_count: int
    output_dir: Path


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def run_detection(
    *,
    split: str,
    shards: list[int],
    detector_names: list[str],
    name: str,
    workers: int = 1,
    final_eval: bool = False,
    root: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> RunResult:
    """Run detectors on cached shards and write atomic per-shard JSON Lines."""
    if split == "validation" and not final_eval:
        raise ValidationPermissionError(
            "refusing to process validation without --final-eval "
            "(tuning must use training only)"
        )
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"invalid run name {name!r}")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if not shards:
        raise ValueError("no shards selected")
    if not detector_names:
        raise ValueError("no detectors selected")

    base = Path(root) if root is not None else data_root()
    specs = load_detectors(detector_names)
    det_names = [spec.name for spec in specs]

    # Make sure signal caches exist (one zip pass for all missing shards).
    ensure_signal_caches(
        split,
        shards,
        base,
        progress=lambda r: (
            progress(f"signals {split} shard {r.shard:05d} {r.status} scenes={r.scenes}")
            if progress is not None
            else None
        ),
    )

    out_dir = base / "events" / name / split
    out_dir.mkdir(parents=True, exist_ok=True)

    sha, dirty = _git_info()
    thresholds = collect_thresholds(specs)
    started_at = _utc_now()
    config: dict[str, Any] = {
        "run_name": name,
        "split": split,
        "shards": [int(s) for s in shards],
        "detectors": det_names,
        "workers": int(workers),
        "final_eval": bool(final_eval),
        "git_sha": sha,
        "git_dirty": dirty,
        "timestamp": started_at,
        "thresholds": thresholds,
    }
    _atomic_write_json(out_dir / "run.json", config)

    # Validate cache presence and count scenes before launching anything.
    shard_scene_counts: dict[int, int] = {}
    for shard in shards:
        path = cache_path(split, shard, base)
        if not path.exists():
            raise FileNotFoundError(
                f"scenario cache not found for {split} shard {shard}: {path}"
            )
        layout = _open_layout(path)
        shard_scene_counts[int(shard)] = int(layout.scene_count)

    all_errors: list[dict[str, Any]] = []
    all_near_rows: list[dict[str, Any]] = []
    total_scenes = 0
    total_events = 0
    total_near_misses = 0
    shard_stats: dict[str, dict[str, int]] = {}
    root_str = str(base) if root is not None else None
    t0 = time.perf_counter()

    pool: ProcessPoolExecutor | None = None
    if workers > 1:
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
    try:
        for shard in shards:
            scene_count = shard_scene_counts[int(shard)]
            tasks = [
                (split, int(shard), idx, det_names, root_str)
                for idx in range(scene_count)
            ]
            results: dict[int, dict[str, Any]] = {}
            worker_errors: list[dict[str, Any]] = []
            if pool is None or workers <= 1:
                for task in tasks:
                    res = _process_scene_task(task)
                    results[res["index"]] = res
            else:
                futures = {pool.submit(_process_scene_task, task): task[2] for task in tasks}
                for fut in as_completed(futures):
                    idx = futures[fut]
                    try:
                        res = fut.result()
                        results[res["index"]] = res
                    except Exception as exc:
                        worker_errors.append(
                            {
                                "scenario_id": None,
                                "split": split,
                                "shard": int(shard),
                                "index": int(idx),
                                "detector": None,
                                "stage": "worker",
                                "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc(),
                            }
                        )
                        results[idx] = {
                            "index": int(idx),
                            "scenario_id": None,
                            "events": [],
                            "near_misses": [],
                            "errors": [],
                        }
            ordered = [results[i] for i in range(scene_count)]
            event_rows: list[dict[str, Any]] = []
            near_rows: list[dict[str, Any]] = []
            shard_errors: list[dict[str, Any]] = list(worker_errors)
            for res in ordered:
                event_rows.extend(res["events"])
                near_rows.extend(res["near_misses"])
                shard_errors.extend(res["errors"])
            all_errors.extend(shard_errors)
            all_near_rows.extend(near_rows)
            _write_jsonl_atomic(out_dir / f"{int(shard):05d}.jsonl", event_rows)
            total_scenes += scene_count
            total_events += len(event_rows)
            total_near_misses += len(near_rows)
            shard_stats[f"{int(shard):05d}"] = {
                "scenes": scene_count,
                "events": len(event_rows),
                "near_misses": len(near_rows),
                "errors": len(shard_errors),
            }
            if progress is not None:
                progress(
                    f"shard={int(shard):05d} scenes={scene_count} "
                    f"events={len(event_rows)} near_misses={len(near_rows)} "
                    f"errors={len(shard_errors)}"
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    # Worker-crash errors plus scene errors (order: shard, index, detector, stage).
    all_errors.sort(
        key=lambda e: (
            int(e.get("shard", 0)),
            int(e.get("index", 0)),
            str(e.get("detector") or ""),
            str(e.get("stage") or ""),
        )
    )
    _write_jsonl_atomic(out_dir / "near_misses.jsonl", all_near_rows)
    _write_jsonl_atomic(out_dir / "errors.jsonl", all_errors)

    elapsed = time.perf_counter() - t0
    config.update(
        {
            "scene_count": total_scenes,
            "event_count": total_events,
            "near_miss_count": total_near_misses,
            "error_count": len(all_errors),
            "elapsed_seconds": elapsed,
            "finished_at": _utc_now(),
            "shard_stats": shard_stats,
        }
    )
    _atomic_write_json(out_dir / "run.json", config)
    return RunResult(
        run_name=name,
        split=split,
        shards=[int(s) for s in shards],
        scene_count=total_scenes,
        event_count=total_events,
        near_miss_count=total_near_misses,
        error_count=len(all_errors),
        output_dir=out_dir,
    )


# ---------------------------------------------------------------------------
# Aggregation / summary


def _field(event: Event | Mapping[str, Any], key: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(key)
    return getattr(event, key)


def _str_value(value: Any) -> str:
    if value is None:
        return "none"
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def _breakdown(counter: Mapping[str, int], scene_count: int) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(counter):
        count = int(counter[key])
        out[str(key)] = {
            "count": count,
            "per_1000_scenes": (count * 1000.0 / scene_count) if scene_count > 0 else None,
        }
    return out


def summarize_events(
    events: Iterable[Event | Mapping[str, Any]], scene_count: int
) -> dict[str, Any]:
    events_list = list(events)
    by_type: Counter[str] = Counter()
    by_outcome: Counter[str] = Counter()
    by_signal_control: Counter[str] = Counter()
    by_subject: Counter[str] = Counter()
    for ev in events_list:
        by_type[_str_value(_field(ev, "type"))] += 1
        by_outcome[_str_value(_field(ev, "outcome"))] += 1
        by_signal_control[_str_value(_field(ev, "signal_control"))] += 1
        is_sdc = bool(_field(ev, "is_sdc"))
        is_ttp = bool(_field(ev, "is_ttp"))
        if is_sdc:
            by_subject["sdc"] += 1
        if is_ttp:
            by_subject["ttp"] += 1
        if is_sdc and is_ttp:
            by_subject["both"] += 1
        elif is_sdc:
            by_subject["sdc_only"] += 1
        elif is_ttp:
            by_subject["ttp_only"] += 1
        else:
            by_subject["neither"] += 1
    total = len(events_list)
    return {
        "scene_count": int(scene_count),
        "total_events": total,
        "total_per_1000_scenes": (total * 1000.0 / scene_count) if scene_count > 0 else None,
        "by_type": _breakdown(by_type, scene_count),
        "by_outcome": _breakdown(by_outcome, scene_count),
        "by_signal_control": _breakdown(by_signal_control, scene_count),
        "by_subject": _breakdown(by_subject, scene_count),
    }


def summarize_run(
    name: str, split: str | None = None, *, root: str | Path | None = None
) -> dict[str, Any]:
    base = Path(root) if root is not None else data_root()
    run_dir = base / "events" / name
    if not run_dir.exists():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    if split is not None:
        split_dirs = [run_dir / split]
    else:
        split_dirs = sorted(p for p in run_dir.iterdir() if p.is_dir())
    events: list[dict[str, Any]] = []
    scene_count = 0
    for sdir in split_dirs:
        if not sdir.exists():
            continue
        run_cfg_path = sdir / "run.json"
        if run_cfg_path.exists():
            try:
                cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))
                scene_count += int(cfg.get("scene_count", 0))
            except (OSError, ValueError, TypeError):
                pass
        for path in sorted(sdir.glob("*.jsonl")):
            if path.name in ("errors.jsonl", "near_misses.jsonl"):
                continue
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        events.append(json.loads(line))
    return summarize_events(events, scene_count)


def format_summary(summary: Mapping[str, Any]) -> str:
    lines: list[str] = []
    scenes = summary["scene_count"]
    total = summary["total_events"]
    rate = summary["total_per_1000_scenes"]
    rate_text = f"{rate:.2f}" if rate is not None else "n/a"
    lines.append(f"scenes: {scenes}")
    lines.append(f"total events: {total} ({rate_text} per 1000 scenes)")
    sections = (
        ("by type", "by_type"),
        ("by outcome", "by_outcome"),
        ("by signal_control", "by_signal_control"),
        ("by subject (SDC/TTP)", "by_subject"),
    )
    for title, key in sections:
        lines.append(f"{title}:")
        entries = summary[key]
        if not entries:
            lines.append("  (none)")
            continue
        for name, values in entries.items():
            r = values["per_1000_scenes"]
            r_text = f"{r:.2f}" if r is not None else "n/a"
            lines.append(
                f"  {name}: {values['count']} ({r_text} per 1000 scenes)"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI


def _parse_csv_args(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for value in values:
        for part in str(value).split(","):
            tok = part.strip()
            if tok:
                out.append(tok)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run WOMD event detectors on cached shards")
    parser.add_argument(
        "--split",
        choices=["training", "validation", "validation_interactive"],
        default=None,
    )
    parser.add_argument(
        "--shards",
        nargs="+",
        default=None,
        help="comma-separated shard numbers/ranges, e.g. 0,20 or 0-4",
    )
    parser.add_argument(
        "--detectors",
        nargs="+",
        default=None,
        help="comma-separated detector names, e.g. a1,a3",
    )
    parser.add_argument("--name", required=True, help="run name")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes (1 runs in-process)",
    )
    parser.add_argument(
        "--final-eval",
        action="store_true",
        help="required to process the validation split",
    )
    parser.add_argument(
        "--summary",
        "--aggregate",
        "--summarize",
        dest="summary",
        action="store_true",
        help="print aggregate counts for an existing run instead of detecting",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print summary as JSON (with --summary)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.summary:
        if not args.name:
            print("error: --summary requires --name", file=sys.stderr)
            return 2
        try:
            summary = summarize_run(args.name, args.split)
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(format_summary(summary))
        return 0

    if args.split is None:
        parser.error("--split is required unless --summary is used")
    if not args.shards:
        parser.error("--shards is required")
    detector_tokens = _parse_csv_args(args.detectors)
    if not detector_tokens:
        parser.error("--detectors is required")
    shard_text = ",".join(args.shards)
    try:
        shards = parse_shard_spec(shard_text)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not shards:
        print("error: no shards selected", file=sys.stderr)
        return 2

    if args.split == "validation" and not args.final_eval:
        print(
            "error: refusing to process validation without --final-eval "
            "(tuning must use training only)",
            file=sys.stderr,
        )
        return 2

    try:
        result = run_detection(
            split=args.split,
            shards=shards,
            detector_names=detector_tokens,
            name=args.name,
            workers=args.workers,
            final_eval=args.final_eval,
            progress=lambda msg: print(msg, flush=True),
        )
    except (ValueError, FileNotFoundError, ValidationPermissionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"done: run={result.run_name} split={result.split} "
        f"scenes={result.scene_count} events={result.event_count} "
        f"near_misses={result.near_miss_count} errors={result.error_count}"
    )
    if result.error_count:
        print(
            f"errors recorded in {result.output_dir / 'errors.jsonl'} "
            f"({result.error_count})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
