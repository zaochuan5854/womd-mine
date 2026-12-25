"""Stratified sampling for blind detector evaluation (``sample`` command).

Sampling units are (scenario, subject, event type).  Six strata are defined:

* ``det``: subjects with a detected event of the type whose signal_control is
  not ``ambiguous``.
* ``det_ambiguous``: detected subjects whose event(s) include
  ``signal_control == "ambiguous"``.
* ``near``: subjects in the run's near-miss file that are not detected.
* ``rand_likely``: subjects in the detector-independent broad population (see
  :mod:`womdmine.evaluate.population`) that satisfy the type's loose
  detector-independent proximity rule.
* ``rand_rest``: the rest of the broad population; neither detected nor in a
  near-miss record.

Population sizes and sampling fractions are stored in the manifest because
the recall estimator needs them.  Within a stratum at most one subject per
scenario is sampled while the stratum has enough distinct scenarios; if a
stratum needs more subjects than it has scenarios the cap is relaxed, and if
the population is smaller than requested all subjects are used.  Both cases
are recorded per stratum.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from womdmine.evaluate.common import (
    EvaluationPermissionError,
    atomic_write_json,
    check_split_permission,
    eval_root,
    read_json,
    read_jsonl,
    rng_for,
    validate_name,
)
from womdmine.evaluate.population import (
    LIKELY_RULES,
    get_population_rule,
)
from womdmine.io.cache import cache_path, iter_cache
from womdmine.lanes import LaneGraph
from womdmine.paths import data_root
from womdmine.types import subject_indices

STRATA = ("det", "det_ambiguous", "near", "rand_likely", "rand_rest")
DEFAULT_COUNTS: dict[str, int] = {
    "det": 100,
    "det_ambiguous": 20,
    "near": 40,
    "rand_likely": 60,
    "rand_rest": 30,
}


def sample_manifest_path(name: str, root: str | Path | None = None) -> Path:
    return eval_root(root) / name / "key" / "sample.json"


def _parse_counts(counts: Mapping[str, int] | None) -> dict[str, int]:
    merged = dict(DEFAULT_COUNTS)
    if counts:
        for key, value in counts.items():
            if key not in STRATA:
                raise ValueError(f"unknown stratum {key!r}; expected one of {STRATA}")
            try:
                n = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"count for {key!r} must be an integer") from exc
            if n < 0:
                raise ValueError(f"count for {key!r} must be non-negative")
            merged[key] = n
    return merged


def _run_shards(run_dir: Path) -> list[int]:
    cfg_path = run_dir / "run.json"
    if cfg_path.exists():
        cfg = read_json(cfg_path)
        shards = cfg.get("shards")
        if isinstance(shards, list) and shards:
            return sorted({int(s) for s in shards})
    shards: list[int] = []
    for path in sorted(run_dir.glob("*.jsonl")):
        if path.name in ("near_misses.jsonl", "errors.jsonl"):
            continue
        try:
            shards.append(int(path.stem))
        except ValueError:
            continue
    if not shards:
        raise FileNotFoundError(f"no event shard files found in {run_dir}")
    return sorted(set(shards))


def _item_key(row: Mapping[str, Any], default_split: str, default_shard: int | None = None):
    split = str(row.get("split", default_split))
    shard_value = row.get("shard", default_shard)
    if shard_value is None:
        raise ValueError("event/near-miss row is missing shard")
    shard = int(shard_value)
    scenario_id = str(row.get("scenario_id", ""))
    subject_id = int(row.get("subject_id", 0))
    return split, shard, scenario_id, subject_id


def _sample_stratum(
    candidates: list[dict[str, Any]],
    requested: int,
    seed: int,
    stratum: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ordered = sorted(
        candidates,
        key=lambda c: (
            str(c["split"]),
            int(c["shard"]),
            str(c["scenario_id"]),
            int(c["subject_id"]),
        ),
    )
    total = len(ordered)
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for cand in ordered:
        scene_key = (str(cand["split"]), int(cand["shard"]), str(cand["scenario_id"]))
        groups.setdefault(scene_key, []).append(cand)
    scene_keys = list(groups)  # already deterministic from canonical sort

    selected: list[dict[str, Any]] = []
    mode = "none"
    if requested > 0 and total > 0:
        rng = rng_for(seed, "sample", stratum)
        if total <= requested:
            selected = list(ordered)
            mode = "all"
        elif len(scene_keys) >= requested:
            choice = rng.choice(len(scene_keys), size=requested, replace=False)
            for gi in sorted(int(v) for v in choice):
                group = groups[scene_keys[gi]]
                pick = int(rng.integers(0, len(group)))
                selected.append(group[pick])
            mode = "one_per_scene"
        else:
            used: set[tuple[str, int, str]] = set()
            for scene_key in scene_keys:
                group = groups[scene_key]
                pick = int(rng.integers(0, len(group)))
                chosen = group[pick]
                selected.append(chosen)
                used.add(
                    (
                        str(chosen["split"]),
                        int(chosen["shard"]),
                        str(chosen["scenario_id"]),
                        int(chosen["subject_id"]),
                    )
                )
            remaining = [
                cand
                for cand in ordered
                if (
                    str(cand["split"]),
                    int(cand["shard"]),
                    str(cand["scenario_id"]),
                    int(cand["subject_id"]),
                )
                not in used
            ]
            need = requested - len(selected)
            if need > 0 and remaining:
                picks = rng.choice(len(remaining), size=min(need, len(remaining)), replace=False)
                for i in sorted(int(v) for v in picks):
                    selected.append(remaining[i])
            mode = "scene_cap_relaxed"

    selected.sort(
        key=lambda c: (
            str(c["split"]),
            int(c["shard"]),
            str(c["scenario_id"]),
            int(c["subject_id"]),
        )
    )
    scene_counts: dict[tuple[str, int, str], int] = {}
    for cand in selected:
        scene_key = (str(cand["split"]), int(cand["shard"]), str(cand["scenario_id"]))
        scene_counts[scene_key] = scene_counts.get(scene_key, 0) + 1
    multi_scenes = sum(1 for v in scene_counts.values() if v > 1)
    meta = {
        "requested": int(requested),
        "population": int(total),
        "sampled": len(selected),
        "fraction": (len(selected) / total) if total > 0 else None,
        "all_used": bool(total > 0 and len(selected) == total),
        "truncated": bool(len(selected) < requested),
        "shortfall": int(max(0, requested - len(selected))),
        "unique_scenes_population": len(scene_keys),
        "unique_scenes_sampled": len(scene_counts),
        "scene_cap": 1,
        "scene_cap_relaxed": bool(multi_scenes > 0),
        "scenes_with_multiple_sampled": int(multi_scenes),
        "selection_mode": mode,
        "note": (
            "population smaller than requested; all eligible units used"
            if len(selected) < requested
            else (
                "fewer scenes than requested; one-per-scene cap relaxed"
                if multi_scenes > 0 and total > requested
                else (
                    "all eligible units used (includes multiple subjects per scene)"
                    if multi_scenes > 0
                    else "one subject per scene"
                )
            )
        ),
    }
    return selected, meta


def sample(
    *,
    name: str,
    run_name: str,
    split: str,
    type_id: str,
    seed: int,
    shards: list[int] | None = None,
    counts: Mapping[str, int] | None = None,
    root: str | Path | None = None,
    final_eval: bool = False,
) -> dict[str, Any]:
    """Create a stratified sample manifest under ``eval/<name>/key/sample.json``."""
    validate_name(name)
    check_split_permission(split, final_eval)
    requested_counts = _parse_counts(counts)
    rule = get_population_rule(type_id)
    likely_rule = LIKELY_RULES.get(str(type_id).strip())
    base = Path(root) if root is not None else data_root()
    run_dir = base / "events" / run_name / split
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    selected_shards = sorted({int(s) for s in (shards if shards is not None else _run_shards(run_dir))})
    if not selected_shards:
        raise ValueError("no shards selected")
    shard_set = set(selected_shards)

    # ---- read run outputs -------------------------------------------------
    detected: dict[tuple, dict[str, Any]] = {}
    for shard in selected_shards:
        path = run_dir / f"{shard:05d}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"event file not found: {path}")
        for row in read_jsonl(path):
            if str(row.get("type")) != str(type_id):
                continue
            try:
                key = _item_key(row, split, shard)
            except (TypeError, ValueError):
                continue
            if key[1] not in shard_set or key[0] != split:
                continue
            info = detected.setdefault(
                key,
                {
                    "event_ids": [],
                    "signal_controls": [],
                    "outcomes": [],
                    "opponent_ids": set(),
                    "opponent_evidence": {},
                    "opponent_locations": {},
                },
            )
            eid = row.get("event_id")
            if eid is not None:
                info["event_ids"].append(str(eid))
            sc = row.get("signal_control")
            info["signal_controls"].append(None if sc is None else str(sc))
            outcome = row.get("outcome")
            if outcome is not None:
                info["outcomes"].append(str(outcome))
            for opp in row.get("opponents") or []:
                if isinstance(opp, Mapping) and opp.get("id") is not None:
                    oid = int(opp["id"])
                    info["opponent_ids"].add(oid)
                    ev_values = opp.get("evidence")
                    ev_set = info["opponent_evidence"].setdefault(oid, set())
                    if isinstance(ev_values, list):
                        ev_set.update(str(v) for v in ev_values if v is not None)
                    loc = opp.get("location")
                    if loc is not None:
                        info["opponent_locations"].setdefault(oid, set()).add(str(loc))

    near_all: dict[tuple, dict[str, Any]] = {}
    near_path = run_dir / "near_misses.jsonl"
    for row in read_jsonl(near_path):
        if str(row.get("type")) != str(type_id):
            continue
        try:
            key = _item_key(row, split)
        except (TypeError, ValueError):
            continue
        if key[1] not in shard_set or key[0] != split:
            continue
        info = near_all.setdefault(
            key,
            {"opponent_ids": set(), "failed_conditions": set()},
        )
        opp_id = row.get("opponent_id")
        if opp_id is not None:
            info["opponent_ids"].add(int(opp_id))
        for cond in row.get("failed_conditions") or []:
            info["failed_conditions"].add(str(cond))

    # ---- iterate cached scenarios -----------------------------------------
    scenario_meta: dict[tuple[str, int, str], dict[str, Any]] = {}
    rand_likely_candidates: list[dict[str, Any]] = []
    rand_rest_candidates: list[dict[str, Any]] = []
    for shard in selected_shards:
        path = cache_path(split, shard, base)
        if not path.exists():
            raise FileNotFoundError(f"scenario cache not found for {split} shard {shard}: {path}")
        for scenario in iter_cache(path):
            scn_key = (str(scenario.split), int(scenario.shard), str(scenario.scenario_id))
            ids_to_index = {
                int(track_id): idx for idx, track_id in enumerate(scenario.agents.ids.tolist())
            }
            scenario_meta[scn_key] = {
                "split": str(scenario.split),
                "shard": int(scenario.shard),
                "scenario_id": str(scenario.scenario_id),
                "index": int(scenario.index),
                "subject_index_by_id": {
                    int(track_id): idx for track_id, idx in ids_to_index.items()
                },
            }
            subjects = subject_indices(scenario)
            graph: LaneGraph | None = None
            for subject_idx in subjects:
                track_id = int(scenario.agents.ids[subject_idx])
                unit_key = (str(scenario.split), int(scenario.shard), str(scenario.scenario_id), track_id)
                if unit_key in detected or unit_key in near_all:
                    continue
                if graph is None:
                    graph = LaneGraph(scenario.map)
                if rule(scenario, subject_idx, graph):
                    is_likely = bool(likely_rule(scenario, subject_idx, graph)) if likely_rule else False
                    target = rand_likely_candidates if is_likely else rand_rest_candidates
                    target.append(
                        {
                            "split": str(scenario.split),
                            "shard": int(scenario.shard),
                            "scenario_id": str(scenario.scenario_id),
                            "scenario_index": int(scenario.index),
                            "subject_id": track_id,
                            "subject_index": int(subject_idx),
                            "type": str(type_id),
                            "stratum": "rand_likely" if is_likely else "rand_rest",
                            "detected": False,
                            "signal_control": None,
                            "event_ids": [],
                            "event_opponent_ids": [],
                            "near_miss_opponent_ids": [],
                            "near_miss_failed_conditions": [],
                        }
                    )

    warnings: list[str] = []
    det_candidates: list[dict[str, Any]] = []
    amb_candidates: list[dict[str, Any]] = []
    for key in sorted(detected):
        split_k, shard_k, scenario_id, subject_id = key
        scn_key = (split_k, shard_k, scenario_id)
        meta = scenario_meta.get(scn_key)
        if meta is None:
            warnings.append(f"detected subject without cached scenario: {key}")
            continue
        subject_index = meta["subject_index_by_id"].get(int(subject_id))
        if subject_index is None:
            warnings.append(f"detected subject id not in scenario agents: {key}")
            continue
        info = detected[key]
        controls = list(info["signal_controls"])
        ambiguous = any(sc == "ambiguous" for sc in controls)
        non_null = [sc for sc in controls if sc is not None]
        event_evidence = []
        for oid in sorted(int(v) for v in info["opponent_ids"]):
            event_evidence.append(
                {
                    "id": oid,
                    "evidence": sorted(info["opponent_evidence"].get(oid, set())),
                    "locations": sorted(info["opponent_locations"].get(oid, set())),
                }
            )
        unique_controls = sorted({sc for sc in non_null})
        item = {
            "split": split_k,
            "shard": shard_k,
            "scenario_id": scenario_id,
            "scenario_index": int(meta["index"]),
            "subject_id": int(subject_id),
            "subject_index": int(subject_index),
            "type": str(type_id),
            "stratum": "det_ambiguous" if ambiguous else "det",
            "detected": True,
            "signal_control": "ambiguous" if ambiguous else (non_null[0] if non_null else None),
            "signal_controls": unique_controls,
            "event_ids": sorted(info["event_ids"]),
            "event_opponent_ids": sorted(int(v) for v in info["opponent_ids"]),
            "event_evidence": event_evidence,
            "event_outcomes": sorted(set(info["outcomes"])),
            "near_miss_opponent_ids": [],
            "near_miss_failed_conditions": [],
        }
        if ambiguous:
            amb_candidates.append(item)
        else:
            det_candidates.append(item)

    near_candidates: list[dict[str, Any]] = []
    for key in sorted(near_all):
        if key in detected:
            continue
        split_k, shard_k, scenario_id, subject_id = key
        scn_key = (split_k, shard_k, scenario_id)
        meta = scenario_meta.get(scn_key)
        if meta is None:
            warnings.append(f"near-miss subject without cached scenario: {key}")
            continue
        subject_index = meta["subject_index_by_id"].get(int(subject_id))
        if subject_index is None:
            warnings.append(f"near-miss subject id not in scenario agents: {key}")
            continue
        info = near_all[key]
        near_candidates.append(
            {
                "split": split_k,
                "shard": shard_k,
                "scenario_id": scenario_id,
                "scenario_index": int(meta["index"]),
                "subject_id": int(subject_id),
                "subject_index": int(subject_index),
                "type": str(type_id),
                "stratum": "near",
                "detected": False,
                "signal_control": None,
                "event_ids": [],
                "event_opponent_ids": [],
                "near_miss_opponent_ids": sorted(int(v) for v in info["opponent_ids"]),
                "near_miss_failed_conditions": sorted(info["failed_conditions"]),
            }
        )

    candidates_by_stratum = {
        "det": det_candidates,
        "det_ambiguous": amb_candidates,
        "near": near_candidates,
        "rand_likely": rand_likely_candidates,
        "rand_rest": rand_rest_candidates,
    }
    items: list[dict[str, Any]] = []
    strata_meta: dict[str, Any] = {}
    for stratum in STRATA:
        selected, meta = _sample_stratum(
            candidates_by_stratum[stratum],
            requested_counts[stratum],
            seed,
            stratum,
        )
        strata_meta[stratum] = meta
        items.extend(selected)

    # The rule identity is included only in the answer manifest (never in pack).
    manifest = {
        "name": name,
        "run": run_name,
        "split": split,
        "shards": selected_shards,
        "type": str(type_id),
        "seed": int(seed),
        "requested_counts": requested_counts,
        "strata": strata_meta,
        "items": items,
        "warnings": warnings,
        "notes": {
            "unit": "(scenario, subject, type)",
            "scene_cap": 1,
            "scene_cap_effect": (
                "Sampling at most one subject per scenario changes inclusion probabilities "
                "relative to a simple random sample when scenes have different subject counts; "
                "score.py uses N/n weights as an approximation and reports this limitation."
            ),
            "rand_population": "detector-independent rule registered in evaluate.population",
            "rand_split": (
                "rand is split into rand_likely (loose detector-independent proximity rule) "
                "and rand_rest (remaining broad population)"
            ),
        },
    }
    path = sample_manifest_path(name, root=base)
    atomic_write_json(path, manifest)
    return manifest


__all__ = [
    "DEFAULT_COUNTS",
    "STRATA",
    "EvaluationPermissionError",
    "sample",
    "sample_manifest_path",
]
