"""Rank saved run events or scenes by plausibility score (design 11.9).

Usage:
    uv run python -m womdmine.rank --name <run> --split training \
        [--shards 0,20] [--type A1,C1] [--min-score 0.6] [--max-score 1.0] \
        [--top 50] [--per-scene] [--summary] [--csv PATH] [--render DIR] \
        [--near-misses]

The score is the event's maximum opponent score.  Ties are ordered by
``shard, scenario_id, subject_id, type, event_id`` so the listing is stable.
``--near-misses`` ranks the candidates that just failed one evidence threshold
instead of the events; the scores are on the same scale.
Runs produced before the score field existed are rejected with a clear error.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from womdmine.io.build_cache import parse_shard_spec
from womdmine.io.cache import cache_path, iter_cache
from womdmine.paths import data_root

EVENT_COLUMNS = (
    "rank",
    "score",
    "type",
    "shard",
    "scenario_id",
    "subject_id",
    "opponents",
    "evidence",
    "outcome",
    "track_jump",
)
SCENE_COLUMNS = (
    "rank",
    "score",
    "events",
    "scores",
    "types",
    "subjects",
    "shard",
    "scenario_id",
)


class MissingScoreError(ValueError):
    """Raised when a saved run predates the plausibility score."""


# ---------------------------------------------------------------------------
# Loading and filtering


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(float(value))
    )


def event_score(row: Mapping[str, Any]) -> float | None:
    """Event score, preferring the stored max and deriving it if needed."""
    value = row.get("score")
    if _is_number(value):
        return float(value)
    scores = [
        float(opp["score"])
        for opp in row.get("opponents", ()) or ()
        if isinstance(opp, Mapping) and _is_number(opp.get("score"))
    ]
    return max(scores) if scores else None


def load_run_events(
    name: str,
    split: str,
    *,
    shards: Sequence[int] | None = None,
    root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read event rows of one saved run split."""
    base = Path(root) if root is not None else data_root()
    split_dir = base / "events" / name / split
    if not split_dir.exists():
        raise FileNotFoundError(f"run split directory not found: {split_dir}")
    selected = None if shards is None else {int(s) for s in shards}
    rows: list[dict[str, Any]] = []
    for path in sorted(split_dir.glob("*.jsonl")):
        if path.name in ("errors.jsonl", "near_misses.jsonl"):
            continue
        if selected is not None:
            try:
                file_shard = int(path.stem)
            except ValueError:
                continue
            if file_shard not in selected:
                continue
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: event row must be an object")
                rows.append(row)
    return rows


def load_run_near_misses(
    name: str,
    split: str,
    *,
    shards: Sequence[int] | None = None,
    root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Scored near misses of a run, shaped like event rows for ranking.

    ``evidence`` holds the failed condition and ``outcome`` is ``near_miss``.
    Candidates that failed something other than evidence carry no score.
    """
    base = Path(root) if root is not None else data_root()
    path = base / "events" / name / split / "near_misses.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"near misses not found: {path}")
    selected = None if shards is None else {int(s) for s in shards}
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if "score" not in row:
                raise MissingScoreError("near miss has no score field (older run?)")
            if row["score"] is None:
                continue
            if selected is not None and int(row["shard"]) not in selected:
                continue
            row["outcome"] = "near_miss"
            row["opponents"] = [
                {
                    "id": row["opponent_id"],
                    "score": row["score"],
                    "evidence": row["failed_conditions"],
                }
            ]
            rows.append(row)
    return rows


def validate_scores(rows: Iterable[Mapping[str, Any]]) -> None:
    """Reject old runs whose events have no score information."""
    rows_list = list(rows)
    missing = sum(1 for row in rows_list if event_score(row) is None)
    if missing:
        raise MissingScoreError(
            f"run has {missing} event(s) without score; it was produced before "
            "score was added and cannot be ranked"
        )


def filter_events(
    rows: Iterable[Mapping[str, Any]],
    *,
    shards: Sequence[int] | None = None,
    types: Iterable[str] | None = None,
    min_score: float | None = None,
    max_score: float | None = None,
) -> list[Mapping[str, Any]]:
    """Apply shard/type/score filters; score filters are inclusive."""
    shard_set = None if shards is None else {int(s) for s in shards}
    type_set = None if types is None else {str(t).upper() for t in types if str(t)}
    out: list[Mapping[str, Any]] = []
    for row in rows:
        score = event_score(row)
        if score is None:
            raise MissingScoreError("event has no score (older run?)")
        if shard_set is not None and int(row.get("shard", 0)) not in shard_set:
            continue
        if type_set is not None and str(row.get("type", "")).upper() not in type_set:
            continue
        if min_score is not None and score < float(min_score) - 1e-12:
            continue
        if max_score is not None and score > float(max_score) + 1e-12:
            continue
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Ranking


def _event_key(row: Mapping[str, Any]) -> tuple:
    score = event_score(row)
    assert score is not None
    return (
        -score,
        int(row.get("shard", 0)),
        str(row.get("scenario_id", "")),
        int(row.get("subject_id", 0)),
        str(row.get("type", "")),
        str(row.get("event_id", "")),
    )


def _opponent_list(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return sorted(
        (opp for opp in (row.get("opponents", ()) or ()) if isinstance(opp, Mapping)),
        key=lambda opp: int(opp.get("id", 0)),
    )


def _evidence_list(row: Mapping[str, Any]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for opp in _opponent_list(row):
        for ev in opp.get("evidence", ()) or ():
            name = str(ev)
            if name not in seen:
                seen.add(name)
                out.append(name)
    return out


def rank_events(
    rows: Iterable[Mapping[str, Any]], *, top: int | None = None
) -> list[dict[str, Any]]:
    """Return event rows with rank, sorted deterministically."""
    ordered = sorted(rows, key=_event_key)
    if top is not None:
        ordered = ordered[: max(0, int(top))]
    out: list[dict[str, Any]] = []
    for rank, row in enumerate(ordered, start=1):
        score = event_score(row)
        assert score is not None
        out.append(
            {
                "rank": rank,
                "score": score,
                "type": str(row.get("type", "")),
                "shard": int(row.get("shard", 0)),
                "scenario_id": str(row.get("scenario_id", "")),
                "subject_id": int(row.get("subject_id", 0)),
                "event_id": str(row.get("event_id", "")),
                "opponents": [
                    {
                        "id": int(opp.get("id", 0)),
                        "score": (
                            float(opp["score"]) if _is_number(opp.get("score")) else None
                        ),
                    }
                    for opp in _opponent_list(row)
                ],
                "evidence": _evidence_list(row),
                "outcome": str(row.get("outcome", "")),
                "track_jump": bool(row.get("track_jump", False)),
                "event": row,
            }
        )
    return out


def rank_scenes(
    rows: Iterable[Mapping[str, Any]], *, top: int | None = None
) -> list[dict[str, Any]]:
    """Rank scenes by their descending event-score tuple (max first)."""
    grouped: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (int(row.get("shard", 0)), str(row.get("scenario_id", "")))
        grouped.setdefault(key, []).append(row)

    scenes: list[dict[str, Any]] = []
    for (shard, scenario_id), members in grouped.items():
        ordered = sorted(members, key=_event_key)
        scores = [event_score(row) for row in ordered]
        numeric_scores = [float(s) for s in scores if s is not None]
        if not numeric_scores:
            raise MissingScoreError("event has no score (older run?)")
        scenes.append(
            {
                "shard": shard,
                "scenario_id": scenario_id,
                "score": numeric_scores[0],
                "scores": numeric_scores,
                "event_count": len(ordered),
                "types": sorted({str(r.get("type", "")) for r in ordered}),
                "subjects": sorted({int(r.get("subject_id", 0)) for r in ordered}),
                "event_ids": [str(r.get("event_id", "")) for r in ordered],
                "top_event": ordered[0],
            }
        )
    max_events = max((len(scene["scores"]) for scene in scenes), default=0)

    def scene_key(scene: Mapping[str, Any]) -> tuple:
        # Missing later events count as zero; since all scores are >= 0,
        # padding with 0 keeps "second event, then third, ..." in order.
        desc = tuple(-float(s) for s in scene["scores"])
        padded = desc + (0.0,) * (max_events - len(desc))
        return (padded, int(scene["shard"]), str(scene["scenario_id"]))

    scenes.sort(key=scene_key)
    if top is not None:
        scenes = scenes[: max(0, int(top))]
    out: list[dict[str, Any]] = []
    for rank, scene in enumerate(scenes, start=1):
        out.append({"rank": rank, **scene})
    return out


# ---------------------------------------------------------------------------
# Table / CSV / summary


def _fmt_score(value: float | None) -> str:
    return "none" if value is None else f"{float(value):.4f}"


def _event_table_row(row: Mapping[str, Any]) -> dict[str, str]:
    opponents = ", ".join(
        f"{opp['id']}:{_fmt_score(opp['score'])}" for opp in row["opponents"]
    )
    return {
        "rank": str(row["rank"]),
        "score": _fmt_score(row["score"]),
        "type": str(row["type"]),
        "shard": str(row["shard"]),
        "scenario_id": str(row["scenario_id"]),
        "subject_id": str(row["subject_id"]),
        "opponents": opponents,
        "evidence": ",".join(row["evidence"]),
        "outcome": str(row["outcome"]),
        "track_jump": "yes" if row["track_jump"] else "",
    }


def _scene_table_row(row: Mapping[str, Any]) -> dict[str, str]:
    return {
        "rank": str(row["rank"]),
        "score": _fmt_score(row["score"]),
        "events": str(row["event_count"]),
        "scores": ",".join(_fmt_score(s) for s in row["scores"]),
        "types": ",".join(row["types"]),
        "subjects": ",".join(str(s) for s in row["subjects"]),
        "shard": str(row["shard"]),
        "scenario_id": str(row["scenario_id"]),
    }


def format_table(
    rows: Sequence[Mapping[str, Any]], *, per_scene: bool = False
) -> str:
    """Format ranked rows as an aligned plain-text table."""
    columns = SCENE_COLUMNS if per_scene else EVENT_COLUMNS
    if per_scene:
        dict_rows = [_scene_table_row(row) for row in rows]
    else:
        dict_rows = [_event_table_row(row) for row in rows]
    widths = {
        col: max([len(col), *(len(r[col]) for r in dict_rows)])
        for col in columns
    }
    lines = [
        "  ".join(col.ljust(widths[col]) for col in columns).rstrip()
    ]
    for r in dict_rows:
        lines.append(
            "  ".join(r[col].ljust(widths[col]) for col in columns).rstrip()
        )
    return "\n".join(lines)


def write_csv(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    per_scene: bool = False,
) -> Path:
    columns = SCENE_COLUMNS if per_scene else EVENT_COLUMNS
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow(_scene_table_row(row) if per_scene else _event_table_row(row))
    return out_path


# ---------------------------------------------------------------------------
# Score distribution summary


def _quantile(sorted_values: Sequence[float], q: float) -> float | None:
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_values[0])
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def score_distribution(scores: Sequence[float]) -> dict[str, Any]:
    values = sorted(float(s) for s in scores)
    quantiles = {
        f"{p}%": _quantile(values, p / 100.0) for p in range(0, 101, 10)
    }
    histogram = {f"{i / 10:.1f}-{(i + 1) / 10:.1f}": 0 for i in range(10)}
    for value in values:
        idx = min(9, max(0, int(math.floor(value * 10.0))))
        key = f"{idx / 10:.1f}-{(idx + 1) / 10:.1f}"
        histogram[key] += 1
    return {
        "count": len(values),
        "quantiles": quantiles,
        "histogram": histogram,
    }


def score_summary(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows_list = list(rows)
    all_scores: list[float] = []
    by_type: dict[str, list[float]] = {}
    for row in rows_list:
        score = event_score(row)
        if score is None:
            raise MissingScoreError("event has no score (older run?)")
        all_scores.append(score)
        by_type.setdefault(str(row.get("type", "")), []).append(score)
    counts = Counter(str(row.get("type", "")) for row in rows_list)
    return {
        "total": len(rows_list),
        "by_type_count": dict(sorted(counts.items())),
        "overall": score_distribution(all_scores),
        "by_type": {
            type_name: score_distribution(values)
            for type_name, values in sorted(by_type.items())
        },
    }


def format_summary(summary: Mapping[str, Any]) -> str:
    lines = [f"events: {summary['total']}", "counts by type:"]
    if summary["by_type_count"]:
        for type_name, count in summary["by_type_count"].items():
            lines.append(f"  {type_name}: {count}")
    else:
        lines.append("  (none)")

    def add_distribution(title: str, dist: Mapping[str, Any], indent: str = "") -> None:
        lines.append(f"{indent}{title} (n={dist['count']})")
        q_parts = [
            f"{key}:{_fmt_score(value) if value is not None else 'none'}"
            for key, value in dist["quantiles"].items()
        ]
        lines.append(f"{indent}  quantiles: " + " ".join(q_parts))
        lines.append(f"{indent}  histogram:")
        for bin_label, count in dist["histogram"].items():
            lines.append(f"{indent}    {bin_label}: {count}")

    add_distribution("overall score distribution", summary["overall"])
    if summary["by_type"]:
        lines.append("score distribution by type:")
        for type_name, dist in summary["by_type"].items():
            add_distribution(f"{type_name}", dist, indent="  ")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures


def _render_targets(
    rows: Sequence[Mapping[str, Any]], *, per_scene: bool
) -> list[tuple[int, float, Mapping[str, Any]]]:
    if per_scene:
        return [
            (int(row["rank"]), float(row["score"]), row["top_event"])
            for row in rows
        ]
    return [
        (
            int(row["rank"]),
            float(row["score"]),
            row["event"],
        )
        for row in rows
    ]


def render_ranked(
    rows: Sequence[Mapping[str, Any]],
    out_dir: str | Path,
    *,
    split: str,
    per_scene: bool = False,
    root: str | Path | None = None,
) -> list[Path]:
    """Render each ranked row with ``viz.render_case`` in ranked order."""
    from womdmine.viz import render_case

    targets = _render_targets(rows, per_scene=per_scene)
    if not targets:
        return []
    base = Path(root) if root is not None else data_root()
    needed: dict[int, set[str]] = {}
    for _rank, _score, event in targets:
        needed.setdefault(int(event.get("shard", 0)), set()).add(
            str(event.get("scenario_id", ""))
        )
    scenarios: dict[tuple[int, str], Any] = {}
    for shard, ids in sorted(needed.items()):
        path = cache_path(split, shard, base)
        if not path.exists():
            raise FileNotFoundError(f"scenario cache not found: {path}")
        remaining = set(ids)
        for scenario in iter_cache(path):
            sid = str(scenario.scenario_id)
            if sid in remaining:
                scenarios[(shard, sid)] = scenario
                remaining.discard(sid)
                if not remaining:
                    break
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    width = max(4, len(str(len(targets))))
    paths: list[Path] = []
    for rank, score, event in targets:
        shard = int(event.get("shard", 0))
        scenario_id = str(event.get("scenario_id", ""))
        scenario = scenarios.get((shard, scenario_id))
        if scenario is None:
            raise FileNotFoundError(
                f"scenario for shard {shard} not found in cache for ranked render"
            )
        ids = np.asarray(scenario.agents.ids)
        subject_matches = np.flatnonzero(ids == int(event.get("subject_id", 0)))
        if subject_matches.size == 0:
            raise ValueError(
                f"subject id not found in scenario for shard {shard}"
            )
        opponent_ids = [
            int(opp.get("id", 0)) for opp in (event.get("opponents", ()) or ())
        ]
        opponent_indices = tuple(
            int(idx)
            for oid in opponent_ids
            for idx in np.flatnonzero(ids == oid)[:1]
        )
        filename = f"rank_{rank:0{width}d}_score_{score:.4f}.png"
        path = render_case(
            scenario,
            int(subject_matches[0]),
            opponent_indices,
            out_path=out_root / filename,
        )
        paths.append(Path(path))
    return paths


# ---------------------------------------------------------------------------
# CLI


def _parse_csv_tokens(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for value in values:
        for part in str(value).split(","):
            token = part.strip()
            if token:
                out.append(token)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank saved run events by score")
    parser.add_argument("--name", required=True, help="run name")
    parser.add_argument(
        "--split",
        choices=["training", "validation", "validation_interactive"],
        default="training",
    )
    parser.add_argument(
        "--shards",
        nargs="+",
        default=None,
        help="comma-separated shard numbers/ranges, e.g. 0,20 or 0-4",
    )
    parser.add_argument(
        "--type",
        dest="types",
        nargs="+",
        default=None,
        help="comma-separated event types, e.g. A1,C1",
    )
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--max-score", type=float, default=None)
    parser.add_argument("--top", type=int, default=None)
    parser.add_argument(
        "--per-scene",
        action="store_true",
        help="rank scenes by their descending event-score tuple",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="show type counts and score distribution instead of the table",
    )
    parser.add_argument(
        "--near-misses",
        action="store_true",
        help="rank candidates that just failed one evidence threshold",
    )
    parser.add_argument("--csv", default=None, help="write the table to a CSV file")
    parser.add_argument(
        "--render",
        default=None,
        help="render ranked figures into this directory using viz.render_case",
    )
    parser.add_argument(
        "--final-eval",
        action="store_true",
        help="required to read the validation split",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.split == "validation" and not args.final_eval:
        print(
            "error: refusing to read validation without --final-eval "
            "(tuning must use training only)",
            file=sys.stderr,
        )
        return 2
    if args.top is not None and args.top < 0:
        print("error: --top must be non-negative", file=sys.stderr)
        return 2

    shards: list[int] | None = None
    if args.shards:
        try:
            shards = parse_shard_spec(",".join(args.shards))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not shards:
            print("error: no shards selected", file=sys.stderr)
            return 2
    types = _parse_csv_tokens(args.types)

    try:
        load = load_run_near_misses if args.near_misses else load_run_events
        rows = load(args.name, args.split, shards=shards)
        validate_scores(rows)
        filtered = filter_events(
            rows,
            shards=shards,
            types=types or None,
            min_score=args.min_score,
            max_score=args.max_score,
        )
    except MissingScoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.per_scene:
        ranked = rank_scenes(filtered, top=args.top)
    else:
        ranked = rank_events(filtered, top=args.top)

    if args.summary:
        print(format_summary(score_summary(filtered)))
    else:
        print(format_table(ranked, per_scene=args.per_scene))

    if args.csv:
        try:
            path = write_csv(args.csv, ranked, per_scene=args.per_scene)
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if args.summary:
            print(f"csv written: {path}")

    if args.render:
        try:
            paths = render_ranked(
                ranked,
                args.render,
                split=args.split,
                per_scene=args.per_scene,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"rendered {len(paths)} figure(s) into {Path(args.render)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
