"""Build blinded rater packs and the answer key (``pack`` command)."""

from __future__ import annotations

import dataclasses
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from womdmine import viz
from womdmine.context import ScenarioContext
from womdmine.evaluate.common import (
    atomic_write_json,
    atomic_write_text,
    check_split_permission,
    eval_root,
    jsonl_line,
    read_json,
    rng_for,
    validate_name,
)
from womdmine.evaluate.sampling import sample_manifest_path
from womdmine.io.cache import load_scenario
from womdmine.paths import data_root
from womdmine.signals import load_imputed_signals

RATER_NAMES = ("a", "b")

_INSTRUCTIONS = """# 判定の手順

- このフォルダにあるすべての事例について、3桁の番号の画像（例: 001.png）と文章（例: 001.txt）の両方を開いて確認してください。
- `docs/eval_criteria.md` の第1〜4章に従い、`answer_sheet.jsonl` の各行に書かれた `type` の種別があるかを判定してください。
- `answer_sheet.jsonl` の各項目（`present`、`opponents`、`outcome`、`evidence`、`reject_reason`）を記入してください。値の一覧と意味は criteria 第2章のとおりです。`present` が `yes` なら `opponents` は1つ以上、`no` なら空配列にします。
- 行の `case` は変更せず、欠けた行や重複を作らないでください。JSONの形（鍵、引用符、カンマ）は崩さないでください。
- 記入後、`uv run python -m womdmine.evaluate score --name <評価名> --check-only` で形式を確認できます。
"""


def key_path(name: str, root: str | Path | None = None) -> Path:
    return eval_root(root) / name / "key" / "key.json"


def pack_dir(name: str, root: str | Path | None = None) -> Path:
    return eval_root(root) / name / "pack"


def _select_opponents(
    scenario: Any,
    subject_idx: int,
    required_track_ids: list[int],
    max_opponents: int,
) -> dict[str, Any]:
    agents = scenario.agents
    n = len(agents.ids)
    id_to_idx = {int(tid): idx for idx, tid in enumerate(agents.ids.tolist())}
    subject_track = int(agents.ids[subject_idx])
    required_idx: list[int] = []
    ignored: list[int] = []
    for raw in sorted({int(v) for v in required_track_ids}):
        idx = id_to_idx.get(raw)
        if idx is None or idx == subject_idx:
            ignored.append(raw)
            continue
        if idx not in required_idx:
            required_idx.append(idx)

    # Same neutral ranking as viz.resolve_opponents (trajectory crossing /
    # arrival-time gap, stopped/parallel penalties, distance and track-id
    # tie-breaks), but without the 20 m display cutoff so every case can be
    # filled to the same maximum number of opponents.
    neutral = viz.resolve_opponents(
        scenario,
        subject_idx,
        (),
        max_auto=max(0, n - 1),
        auto_range_m=math.inf,
    )
    rank: dict[int, int] = {idx: pos for pos, idx in enumerate(neutral)}
    missing = [i for i in range(n) if i != subject_idx and i not in rank]
    missing.sort(key=lambda i: int(agents.ids[i]))
    for idx in missing:
        rank[idx] = len(rank)
    ranked_all = neutral + missing

    selected = set(required_idx)
    for idx in ranked_all:
        if len(selected) >= max_opponents:
            break
        selected.add(idx)
    ordered = sorted(selected, key=lambda idx: (rank[idx], int(agents.ids[idx])))
    display = [
        {
            "number": number,
            "track_id": int(agents.ids[idx]),
            "agent_index": int(idx),
        }
        for number, idx in enumerate(ordered, start=1)
    ]
    return {
        "opponent_agent_indices": ordered,
        "display_opponents": display,
        "required_opponent_track_ids": sorted({int(agents.ids[i]) for i in required_idx}),
        "ignored_opponent_track_ids": sorted(set(ignored)),
        "over_limit": bool(len(required_idx) > max_opponents),
        "subject_track_id": subject_track,
    }


def _permutations(n: int, seed: int) -> dict[str, list[int]]:
    perms: dict[str, list[int]] = {}
    seen: list[list[int]] = []
    for rater in RATER_NAMES:
        rng = rng_for(seed, "pack_order", rater)
        perm = [int(v) for v in rng.permutation(n)] if n > 0 else []
        if n > 1:
            attempts = 0
            while perm in seen and attempts < n + 2:
                perm = perm[1:] + perm[:1]
                attempts += 1
        perms[rater] = perm
        seen.append(perm)
    return perms


def _build_instructions() -> str:
    return _INSTRUCTIONS


def _write_answer_template(path: Path, entries: list[dict[str, Any]], type_id: str) -> None:
    lines: list[str] = []
    for entry in sorted(entries, key=lambda e: e["number"]):
        row = {
            "case": entry["number"],
            "type": type_id,
            "present": None,
            "opponents": [],
            "outcome": None,
            "evidence": "",
            "reject_reason": None,
        }
        lines.append(jsonl_line(row))
    atomic_write_text(path, "".join(line + "\n" for line in lines))


def pack(
    *,
    name: str,
    seed: int,
    root: str | Path | None = None,
    max_opponents: int = 4,
    final_eval: bool = False,
) -> dict[str, Any]:
    """Create ``eval/<name>/pack/rater_{a,b}`` and ``eval/<name>/key/key.json``."""
    validate_name(name)
    if max_opponents < 1:
        raise ValueError("max_opponents must be >= 1")
    base = Path(root) if root is not None else data_root()
    manifest_path = sample_manifest_path(name, root=base)
    if not manifest_path.exists():
        raise FileNotFoundError(f"sample manifest not found: {manifest_path}")
    manifest = read_json(manifest_path)
    split = str(manifest["split"])
    check_split_permission(split, final_eval)
    type_id = str(manifest["type"])
    raw_items = list(manifest.get("items") or [])
    if not raw_items:
        raise ValueError("sample manifest has no items")
    raw_items.sort(
        key=lambda it: (
            str(it.get("split", split)),
            int(it["shard"]),
            str(it["scenario_id"]),
            int(it["subject_id"]),
            str(it.get("stratum", "")),
        )
    )

    out_root = eval_root(base) / name
    pack_root = pack_dir(name, root=base)
    if pack_root.exists():
        shutil.rmtree(pack_root)
    pack_root.mkdir(parents=True, exist_ok=True)

    scenario_cache: dict[tuple[str, int, int], Any] = {}
    ctx_cache: dict[tuple[str, int, int], ScenarioContext] = {}
    imputed_cache: dict[tuple[str, int], Any] = {}

    entries: list[dict[str, Any]] = []
    key_items: dict[str, Any] = {}
    for idx, raw in enumerate(raw_items):
        item_id = f"i{idx + 1:04d}"
        item_split = str(raw.get("split", split))
        shard = int(raw["shard"])
        scenario_index = int(raw["scenario_index"])
        scenario_id = str(raw["scenario_id"])
        subject_id = int(raw["subject_id"])
        scenario_key = (item_split, shard, scenario_index)

        scenario = scenario_cache.get(scenario_key)
        if scenario is None:
            scenario = load_scenario(item_split, shard, scenario_index, root=base)
            if str(scenario.scenario_id) != scenario_id:
                raise ValueError(
                    f"cache scenario mismatch for {item_split}/{shard}/{scenario_index}: "
                    f"expected {scenario_id}, got {scenario.scenario_id}"
                )
            scenario_cache[scenario_key] = scenario
        ctx = ctx_cache.get(scenario_key)
        if ctx is None:
            shard_key = (item_split, shard)
            if shard_key not in imputed_cache:
                imputed_cache[shard_key] = load_imputed_signals(
                    item_split, shard, root=base, build_if_missing=False
                )
            ctx = ScenarioContext(
                scenario,
                imputed_signals=imputed_cache[shard_key],
                load_signals=False,
            )
            ctx_cache[scenario_key] = ctx

        agents = scenario.agents
        subject_index = int(raw.get("subject_index", -1))
        if not (0 <= subject_index < len(agents.ids)) or int(agents.ids[subject_index]) != subject_id:
            matches = [
                i for i, tid in enumerate(agents.ids.tolist()) if int(tid) == subject_id
            ]
            if not matches:
                raise ValueError(
                    f"subject {subject_id} not found in scenario {scenario_id}"
                )
            subject_index = int(matches[0])

        stratum = str(raw.get("stratum", ""))
        if stratum in ("det", "det_ambiguous"):
            required_tracks = [int(v) for v in raw.get("event_opponent_ids", [])]
        elif stratum == "near":
            required_tracks = [int(v) for v in raw.get("near_miss_opponent_ids", [])]
        else:
            required_tracks = []
        opp_info = _select_opponents(scenario, subject_index, required_tracks, max_opponents)

        try:
            signal_view = ctx.signal_view
        except Exception:
            signal_view = None
        try:
            lane_track = ctx.lane_track(subject_index)
        except Exception:
            lane_track = None

        anon_ids = np.arange(1, len(agents.ids) + 1, dtype=agents.ids.dtype)
        anon_scenario = dataclasses.replace(
            scenario,
            scenario_id="blind",
            split="eval",
            shard=0,
            index=0,
            agents=dataclasses.replace(agents, ids=anon_ids),
        )
        review_case = viz.ReviewCase(
            scenario=anon_scenario,
            subject=subject_index,
            opponents=tuple(opp_info["opponent_agent_indices"]),
            lane_track=lane_track,
            signal_view=signal_view,
            render_key=(
                f"{item_split}|{shard}|{scenario_index}|{scenario_id}|{subject_id}|{item_id}"
            ),
        )

        key_item = dict(raw)
        key_item.update(
            {
                "item_id": item_id,
                "type": type_id,
                "stratum": stratum,
                "scenario_id": scenario_id,
                "subject_id": subject_id,
                "subject_index": subject_index,
                "required_opponent_track_ids": opp_info["required_opponent_track_ids"],
                "ignored_opponent_track_ids": opp_info["ignored_opponent_track_ids"],
                "display_opponents": opp_info["display_opponents"],
                "over_limit": opp_info["over_limit"],
                "lane_track_available": lane_track is not None,
                "signal_view_available": signal_view is not None,
            }
        )
        key_items[item_id] = key_item
        entries.append(
            {
                "item_id": item_id,
                "review_case": review_case,
                "type": type_id,
                "stratum": stratum,
            }
        )

    perms = _permutations(len(entries), seed)
    n_cases = len(entries)
    width = max(3, len(str(n_cases)))
    raters_key: dict[str, Any] = {}

    cache_dir_obj = tempfile.TemporaryDirectory(prefix=".render-cache-", dir=out_root)
    try:
        cache_dir = Path(cache_dir_obj.name)
        for rater in RATER_NAMES:
            rater_dir = pack_root / f"rater_{rater}"
            rater_dir.mkdir(parents=True, exist_ok=True)
            perm = perms[rater]
            order_entries: list[dict[str, Any]] = []
            case_to_item: dict[str, str] = {}
            item_to_case: dict[str, str] = {}
            cases_for_sheet: list[viz.ReviewCase] = []
            for pos, source_idx in enumerate(perm):
                entry = entries[source_idx]
                number = f"{pos + 1:0{width}d}"
                order_entries.append({"number": number, **entry})
                case_to_item[number] = entry["item_id"]
                item_to_case[entry["item_id"]] = number
                cases_for_sheet.append(entry["review_case"])
            viz.review_sheet(
                cases_for_sheet,
                rater_dir,
                id_salt=f"womdmine-eval-{name}-{seed}-{rater}",
                t_range=None,
                frame="fixed",
                id_mode="sequential",
                id_prefix="",
                shuffle=False,
                sequential_start=1,
                render_cache_dir=cache_dir,
            )
            _write_answer_template(
                rater_dir / "answer_sheet.jsonl", order_entries, type_id
            )
            atomic_write_text(rater_dir / "instructions.md", _build_instructions())
            raters_key[rater] = {
                "case_to_item_id": case_to_item,
                "item_to_case_id": item_to_case,
            }
    finally:
        cache_dir_obj.cleanup()

    key = {
        "name": name,
        "run": manifest.get("run"),
        "type": type_id,
        "split": split,
        "shards": manifest.get("shards", []),
        "seed": int(seed),
        "pack_seed": int(seed),
        "max_opponents": int(max_opponents),
        "strata": manifest.get("strata", {}),
        "requested_counts": manifest.get("requested_counts", {}),
        "notes": manifest.get("notes", {}),
        "warnings": manifest.get("warnings", []),
        "raters": raters_key,
        "items": key_items,
    }
    atomic_write_json(key_path(name, root=base), key)
    return key


__all__ = ["RATER_NAMES", "key_path", "pack", "pack_dir"]
