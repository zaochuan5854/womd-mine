"""Command-line interface for blind detector evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from womdmine.evaluate.checking import parse_case_sheet
from womdmine.evaluate.common import (
    VALID_SPLITS,
    EvaluationPermissionError,
    check_split_permission,
    eval_root,
    read_json,
)
from womdmine.evaluate.pack import key_path, pack
from womdmine.evaluate.sampling import DEFAULT_COUNTS, sample
from womdmine.evaluate.scoring import (
    DEFAULT_AUDIT_FRACTION,
    DEFAULT_AUDIT_MIN,
    DEFAULT_BOOTSTRAP,
    parse_audit_sheet,
    score,
)
from womdmine.io.build_cache import parse_shard_spec
from womdmine.io.cache import data_root


def _parse_counts(tokens: list[str] | None) -> dict[str, int] | None:
    if not tokens:
        return None
    counts: dict[str, int] = {}
    for token in tokens:
        for part in str(token).split(","):
            item = part.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"count must be key=value, got {item!r}")
            key, raw = item.split("=", 1)
            key = key.strip()
            try:
                counts[key] = int(raw.strip())
            except ValueError as exc:
                raise ValueError(f"invalid count for {key!r}: {raw!r}") from exc
    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m womdmine.evaluate",
        description="Blind evaluation tools: stratified sample, blinded rater packs, scoring",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sample = sub.add_parser("sample", help="sample cases into stratified layers")
    p_sample.add_argument("--name", required=True, help="evaluation name")
    p_sample.add_argument("--run", required=True, dest="run_name", help="detector run name")
    p_sample.add_argument("--split", required=True, choices=VALID_SPLITS)
    p_sample.add_argument(
        "--shards",
        nargs="+",
        default=None,
        help="shard numbers/ranges, e.g. 0 or 0,20; default: shards from run.json",
    )
    p_sample.add_argument("--type", required=True, dest="type_id", help="event type, e.g. A1")
    p_sample.add_argument(
        "--counts",
        nargs="+",
        default=None,
        help=(
            "per-stratum counts as key=value[,key=value...], e.g. "
            "det=100,det_ambiguous=20,near=40,rand_likely=60,rand_rest=30 (default: "
            + ",".join(f"{k}={v}" for k, v in DEFAULT_COUNTS.items())
            + ")"
        ),
    )
    p_sample.add_argument("--seed", required=True, type=int, help="random seed")
    p_sample.add_argument("--root", type=Path, default=None, help="data root (default $WOMDMINE_DATA)")
    p_sample.add_argument("--final-eval", action="store_true", help="required for validation split")

    p_pack = sub.add_parser("pack", help="build blinded rater packs and answer key")
    p_pack.add_argument("--name", required=True, help="evaluation name")
    p_pack.add_argument("--seed", required=True, type=int, help="random seed")
    p_pack.add_argument("--root", type=Path, default=None, help="data root (default $WOMDMINE_DATA)")
    p_pack.add_argument("--max-opponents", type=int, default=4, help="displayed opponents cap")
    p_pack.add_argument("--final-eval", action="store_true", help="required for validation split")

    p_score = sub.add_parser("score", help="check answers, select audit cases, and score")
    p_score.add_argument("--name", required=True, help="evaluation name")
    p_score.add_argument("--rater-a", type=Path, default=None, help="rater A JSONL sheet")
    p_score.add_argument("--rater-b", type=Path, default=None, help="rater B JSONL sheet")
    p_score.add_argument(
        "--audit",
        type=Path,
        default=None,
        help="filled audit JSONL sheet (default: eval/<name>/audit/audit_sheet.jsonl)",
    )
    p_score.add_argument("--seed", required=True, type=int, help="random seed")
    p_score.add_argument("--root", type=Path, default=None, help="data root (default $WOMDMINE_DATA)")
    p_score.add_argument("--final-eval", action="store_true", help="required for validation split")
    p_score.add_argument(
        "--audit-fraction",
        type=float,
        default=DEFAULT_AUDIT_FRACTION,
        help="random sample fraction of agreed cases",
    )
    p_score.add_argument(
        "--audit-min",
        type=int,
        default=DEFAULT_AUDIT_MIN,
        help="minimum random sample count of agreed cases",
    )
    p_score.add_argument(
        "--bootstrap",
        type=int,
        default=DEFAULT_BOOTSTRAP,
        help="Monte Carlo draws per stratum for the recall posterior interval",
    )
    p_score.add_argument(
        "--check-only",
        "--check",
        dest="check_only",
        action="store_true",
        help="only validate the two answer sheets (and optional audit sheet)",
    )
    return parser


def _cmd_sample(args: argparse.Namespace) -> int:
    shards = None
    if args.shards:
        shards = parse_shard_spec(",".join(args.shards))
    counts = _parse_counts(args.counts)
    manifest = sample(
        name=args.name,
        run_name=args.run_name,
        split=args.split,
        type_id=args.type_id,
        seed=args.seed,
        shards=shards,
        counts=counts,
        root=args.root,
        final_eval=args.final_eval,
    )
    print(f"sample written: {args.name} type={manifest['type']} split={manifest['split']}")
    for stratum, meta in manifest["strata"].items():
        print(
            f"  {stratum}: population={meta['population']} sampled={meta['sampled']} "
            f"requested={meta['requested']} fraction={meta['fraction']} "
            f"truncated={meta['truncated']} scene_cap_relaxed={meta['scene_cap_relaxed']}"
        )
    if manifest.get("warnings"):
        for warning in manifest["warnings"]:
            print(f"  warning: {warning}", file=sys.stderr)
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    key = pack(
        name=args.name,
        seed=args.seed,
        root=args.root,
        max_opponents=args.max_opponents,
        final_eval=args.final_eval,
    )
    root = args.root if args.root is not None else data_root()
    out_dir = eval_root(root) / args.name / "pack"
    print(
        f"pack written: {out_dir} ({len(key['items'])} cases, raters a/b, "
        f"type={key['type']}, max_opponents={key['max_opponents']})"
    )
    print(f"key written: {key_path(args.name, root=root)}")
    return 0


def _sheet_paths(args: argparse.Namespace, root: Path) -> tuple[Path, Path]:
    eval_dir = eval_root(root) / args.name
    path_a = args.rater_a if args.rater_a is not None else eval_dir / "pack" / "rater_a" / "answer_sheet.jsonl"
    path_b = args.rater_b if args.rater_b is not None else eval_dir / "pack" / "rater_b" / "answer_sheet.jsonl"
    return Path(path_a), Path(path_b)


def _cmd_score(args: argparse.Namespace) -> int:
    base = args.root if args.root is not None else data_root()
    key_file = key_path(args.name, root=base)
    if not key_file.exists():
        print(f"error: answer key not found: {key_file}", file=sys.stderr)
        return 1
    key = read_json(key_file)
    check_split_permission(str(key.get("split", "")), args.final_eval)
    if args.check_only:
        path_a, path_b = _sheet_paths(args, base)
        _, errors_a = parse_case_sheet(path_a, key, "a")
        _, errors_b = parse_case_sheet(path_b, key, "b")
        errors = [f"rater_a: {e}" for e in errors_a] + [f"rater_b: {e}" for e in errors_b]
        if args.audit is not None:
            _, audit_errors, _ = parse_audit_sheet(Path(args.audit), key)
            errors.extend(f"audit: {e}" for e in audit_errors)
        if errors:
            for err in errors:
                print(f"error: {err}", file=sys.stderr)
            print(f"check failed: {len(errors)} error(s)", file=sys.stderr)
            return 1
        print(f"check OK: rater_a={path_a} rater_b={path_b}")
        return 0
    data = score(
        name=args.name,
        rater_a=args.rater_a,
        rater_b=args.rater_b,
        audit=args.audit,
        seed=args.seed,
        root=args.root,
        final_eval=args.final_eval,
        audit_fraction=args.audit_fraction,
        audit_min=args.audit_min,
        n_bootstrap=args.bootstrap,
    )
    eval_dir = eval_root(base) / args.name
    state = "provisional" if data["provisional"] else "final"
    print(
        f"score written: {eval_dir / 'score.md'} and {eval_dir / 'score.json'} "
        f"({state}); audit sheet: {data['audit']['sheet_path']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "sample":
            return _cmd_sample(args)
        if args.command == "pack":
            return _cmd_pack(args)
        if args.command == "score":
            return _cmd_score(args)
    except EvaluationPermissionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, KeyError, FileNotFoundError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.error(f"unknown command {args.command!r}")
    return 2


__all__ = ["build_parser", "main"]
