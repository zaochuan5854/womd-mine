"""Scoring, audit selection, recall estimation and reports (``score`` command)."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from womomine.evaluate.checking import (
    PRESENT_VALUES,
    normalize_case_number,
    parse_case_sheet,
    validate_answer_row,
)
from womomine.evaluate.common import (
    atomic_write_json,
    atomic_write_text,
    check_split_permission,
    eval_root,
    jsonl_line,
    read_json,
    rng_for,
    validate_name,
)
from womomine.evaluate.pack import key_path
from womomine.io.cache import data_root

ANSWER_FIELDS = ("present", "opponents", "outcome", "evidence", "reject_reason")
DEFAULT_AUDIT_FRACTION = 0.15
DEFAULT_AUDIT_MIN = 10
DEFAULT_BOOTSTRAP = 2000
WILSON_Z = 1.959963984540054  # 95% two-sided normal quantile


# ---------------------------------------------------------------------------
# Statistics helpers


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> list[float] | None:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return None
    p = float(successes) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (
        z
        * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
        / denom
    )
    return [max(0.0, center - half), min(1.0, center + half)]


def cohen_kappa(a_labels: list[Any], b_labels: list[Any]) -> dict[str, Any]:
    """Observed agreement and Cohen's kappa for two label lists."""
    n = len(a_labels)
    if n == 0 or len(b_labels) != n:
        return {"n": n, "observed_agreement": None, "expected_agreement": None, "kappa": None}
    po = sum(1 for a, b in zip(a_labels, b_labels, strict=True) if a == b) / n
    ca = Counter(a_labels)
    cb = Counter(b_labels)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    kappa = (
        (1.0 if po >= 1.0 - 1e-12 else None)
        if 1.0 - pe <= 1e-12
        else (po - pe) / (1.0 - pe)
    )
    return {
        "n": int(n),
        "observed_agreement": float(po),
        "expected_agreement": float(pe),
        "kappa": None if kappa is None else float(kappa),
    }


# ---------------------------------------------------------------------------
# Answer/key helpers


def _item_maps(key: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    return (
        dict(key["raters"]["a"]["case_to_item_id"]),
        dict(key["raters"]["b"]["case_to_item_id"]),
    )


def _item_answers(
    key: dict[str, Any],
    answers_a: dict[str, dict[str, Any]],
    answers_b: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    a_by_item: dict[str, dict[str, Any]] = {}
    b_by_item: dict[str, dict[str, Any]] = {}
    for cluster, answers, out in (("a", answers_a, a_by_item), ("b", answers_b, b_by_item)):
        mapping = key["raters"][cluster]["case_to_item_id"]
        for case, item_id in mapping.items():
            answer = answers.get(case)
            if answer is not None:
                out[item_id] = answer
    return a_by_item, b_by_item


def _opponent_track_ids(answer: dict[str, Any], item: dict[str, Any]) -> set[int]:
    display = {
        int(o["number"]): int(o["track_id"])
        for o in item.get("display_opponents", [])
        if "number" in o and "track_id" in o
    }
    return {
        display[int(n)]
        for n in answer.get("opponents", [])
        if isinstance(n, int) and not isinstance(n, bool) and int(n) in display
    }


def _answer_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {field: row.get(field) for field in ANSWER_FIELDS}


def _detector_opponents(item: dict[str, Any]) -> set[int]:
    raw = item.get("event_opponent_ids")
    if raw is None:
        raw = item.get("required_opponent_track_ids", [])
    return {int(v) for v in raw or []}


# ---------------------------------------------------------------------------
# Audit selection and sheet


def select_audit_items(
    key: dict[str, Any],
    a_by_item: dict[str, dict[str, Any]],
    b_by_item: dict[str, dict[str, Any]],
    *,
    seed: int,
    fraction: float = DEFAULT_AUDIT_FRACTION,
    min_count: int = DEFAULT_AUDIT_MIN,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Choose audit cases: all disagreements/unsure/opponent mismatches plus random agreed."""
    item_ids = sorted(key["items"])
    selected: dict[str, list[str]] = {}
    counts: Counter[str] = Counter()
    for item_id in item_ids:
        a = a_by_item[item_id]
        b = b_by_item[item_id]
        item = key["items"][item_id]
        reasons: list[str] = []
        if a.get("present") != b.get("present"):
            reasons.append("disagreement")
            counts["disagreement"] += 1
        if a.get("present") == "unsure" or b.get("present") == "unsure":
            reasons.append("unsure")
            counts["unsure"] += 1
        if str(item.get("stratum", "")) in ("det", "det_ambiguous"):
            det_opps = _detector_opponents(item)
            mismatch = False
            for ans in (a, b):
                if ans.get("present") == "yes":
                    opp_tracks = _opponent_track_ids(ans, item)
                    if not (opp_tracks & det_opps):
                        mismatch = True
            if mismatch:
                reasons.append("opponent_mismatch")
                counts["opponent_mismatch"] += 1
        if reasons:
            selected[item_id] = sorted(set(reasons))

    total_agreed = sum(
        1
        for item_id in item_ids
        if a_by_item[item_id].get("present") == b_by_item[item_id].get("present")
        and a_by_item[item_id].get("present") in ("yes", "no")
    )
    eligible = [
        item_id
        for item_id in item_ids
        if item_id not in selected
        and a_by_item[item_id].get("present") == b_by_item[item_id].get("present")
        and a_by_item[item_id].get("present") in ("yes", "no")
    ]
    target = 0
    if total_agreed > 0:
        target = max(int(min_count), int(math.ceil(float(fraction) * total_agreed)))
    random_ids: list[str] = []
    if target > 0 and eligible:
        rng = rng_for(seed, "audit_sample")
        picks = rng.choice(len(eligible), size=min(target, len(eligible)), replace=False)
        random_ids = sorted(eligible[int(i)] for i in sorted(int(v) for v in picks))
        for item_id in random_ids:
            selected.setdefault(item_id, []).append("random_agreed")
            selected[item_id] = sorted(set(selected[item_id]))
    meta = {
        "seed": int(seed),
        "fraction": float(fraction),
        "min_count": int(min_count),
        "n_items": len(item_ids),
        "n_mandatory": sum(1 for v in selected.values() if any(r != "random_agreed" for r in v)),
        "n_disagreement": int(counts["disagreement"]),
        "n_unsure": int(counts["unsure"]),
        "n_opponent_mismatch": int(counts["opponent_mismatch"]),
        "n_agreed_nonunsure": int(total_agreed),
        "n_random_requested": int(target),
        "n_random_selected": len(random_ids),
        "n_selected": len(selected),
    }
    return selected, meta


def _audit_row(
    key: dict[str, Any],
    item_id: str,
    reasons: list[str],
    a_by_item: dict[str, dict[str, Any]],
    b_by_item: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    item = key["items"][item_id]
    case_a = key["raters"]["a"]["item_to_case_id"][item_id]
    case_b = key["raters"]["b"]["item_to_case_id"][item_id]
    return {
        "audit_id": item_id,
        "type": item["type"],
        "rater_a_case": case_a,
        "rater_b_case": case_b,
        "selected_for": list(reasons),
        "paths": {
            "rater_a_png": f"pack/rater_a/{case_a}.png",
            "rater_a_txt": f"pack/rater_a/{case_a}.txt",
            "rater_b_png": f"pack/rater_b/{case_b}.png",
            "rater_b_txt": f"pack/rater_b/{case_b}.txt",
        },
        "rater_a": _answer_fields(a_by_item[item_id]),
        "rater_b": _answer_fields(b_by_item[item_id]),
        "present": None,
        "opponents": [],
        "outcome": None,
        "evidence": "",
        "reject_reason": None,
    }


_AUDIT_INSTRUCTIONS = """# 監査の手順

- このフォルダの `audit_sheet.jsonl` は、判定が割れた事例・unsure の事例・検出例で相手が合わない事例・一致事例の無作為抽出です。
- 各 `audit_id` の行について、`paths` にある図と文章（`rater_a` / `rater_b` のどちらでも内容は同じです）を開き、`docs/eval_criteria.md` に従って独立に判定してください。
- 各行の `present`（yes / no / unsure）、`opponents`（表示番号の配列。yes なら1つ以上）、`outcome`、`evidence`、`reject_reason` を記入してください。書式の値は第2章のとおりです。
- `audit_id` と `type` は変更しないでください。記入後、`uv run python -m womomine.evaluate score --name <評価名>` を実行すると監査結果が最終判定に使われます。
"""


def parse_audit_sheet(
    path: Path, key: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], list[str], int]:
    """Read an audit sheet; filled rows are validated, blank rows are pending."""
    if not path.exists():
        return {}, [], 0
    errors: list[str] = []
    filled: dict[str, dict[str, Any]] = {}
    total_rows = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            total_rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"audit line {line_no}: invalid JSON: {exc}")
                continue
            if not isinstance(row, dict):
                errors.append(f"audit line {line_no}: JSON line must be an object")
                continue
            audit_id = str(row.get("audit_id", "")).strip()
            if audit_id == "" and row.get("case") is not None:
                audit_id = normalize_case_number(row.get("case"), key["items"])
            if audit_id not in key["items"]:
                errors.append(f"audit line {line_no}: unknown audit_id {row.get('audit_id')!r}")
                continue
            if audit_id in filled:
                errors.append(f"audit line {line_no}: duplicate audit_id {audit_id}")
                continue
            present = row.get("present")
            if present is None:
                # Blank template row: other audit fields may still be defaults.
                continue
            if present not in PRESENT_VALUES:
                errors.append(
                    f"audit {audit_id} (line {line_no}): invalid present {present!r}"
                )
                continue
            adapted = dict(row)
            adapted.setdefault("case", audit_id)
            item = key["items"][audit_id]
            if "type" not in adapted or adapted.get("type") is None:
                adapted["type"] = item.get("type")
            row_errors = validate_answer_row(
                adapted,
                item,
                case_label=f"audit {audit_id} (line {line_no})",
            )
            if row_errors:
                errors.extend(row_errors)
                continue
            filled[audit_id] = _answer_fields(adapted)
    return filled, errors, total_rows


def _write_audit_template(
    path: Path,
    key: dict[str, Any],
    selected: dict[str, list[str]],
    a_by_item: dict[str, dict[str, Any]],
    b_by_item: dict[str, dict[str, Any]],
) -> None:
    lines = []
    for item_id in sorted(selected):
        row = _audit_row(key, item_id, selected[item_id], a_by_item, b_by_item)
        lines.append(jsonl_line(row))
    atomic_write_text(path, "".join(line + "\n" for line in lines))


# ---------------------------------------------------------------------------
# Metrics


def _precision_block(final: dict[str, dict[str, Any]], item_ids: list[str]) -> dict[str, Any]:
    present = [final[item_id]["present"] for item_id in item_ids]
    yes = sum(1 for v in present if v == "yes")
    no = sum(1 for v in present if v == "no")
    unsure = sum(1 for v in present if v == "unsure")
    denom_excl = yes + no
    denom_all = len(item_ids)
    p_excl = (yes / denom_excl) if denom_excl > 0 else None
    p_all = (yes / denom_all) if denom_all > 0 else None
    return {
        "n": denom_all,
        "yes": yes,
        "no": no,
        "unsure": unsure,
        "exclude_unsure": {
            "denominator": denom_excl,
            "precision": p_excl,
            "wilson_95": wilson_interval(yes, denom_excl),
        },
        "unsure_as_error": {
            "denominator": denom_all,
            "precision": p_all,
            "wilson_95": wilson_interval(yes, denom_all),
        },
    }


def estimate_recall(
    key: dict[str, Any],
    final: dict[str, dict[str, Any]],
    *,
    seed: int,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
) -> dict[str, Any]:
    """Estimate recall from stratified positivity rates weighted by population."""
    strata_meta = key.get("strata", {})
    items = key["items"]
    by_stratum: dict[str, list[str]] = {}
    for item_id, item in items.items():
        by_stratum.setdefault(str(item.get("stratum", "")), []).append(item_id)

    rows: dict[str, Any] = {}
    rates: dict[str, float | None] = {}
    populations: dict[str, int] = {}
    for stratum in ("det", "det_ambiguous", "near", "rand"):
        meta = strata_meta.get(stratum, {})
        population = int(meta.get("population", 0))
        item_ids = by_stratum.get(stratum, [])
        n = len(item_ids)
        y = sum(1 for item_id in item_ids if final[item_id]["present"] == "yes")
        rate = (y / n) if n > 0 else None
        populations[stratum] = population
        rates[stratum] = rate
        rows[stratum] = {
            "population": population,
            "sampled": n,
            "sampling_fraction": (n / population) if population > 0 else None,
            "positives": y,
            "positivity_rate": rate,
            "estimated_positive": (population * rate) if rate is not None else None,
            "recorded_population": meta.get("population"),
            "recorded_sampled": meta.get("sampled"),
            "scene_cap_relaxed": bool(meta.get("scene_cap_relaxed", False)),
        }

    missing = [
        s
        for s in ("det", "det_ambiguous", "near", "rand")
        if populations.get(s, 0) > 0 and rates.get(s) is None
    ]
    if missing:
        recall_est = None
        detected_est = None
        missed_est = None
        detected_ci = [None, None]
        missed_ci = [None, None]
        recall_ci = [None, None]
        warnings = [f"cannot estimate strata with population > 0 but no sample: {missing}"]
    else:
        detected_est = 0.0
        missed_est = 0.0
        for s in ("det", "det_ambiguous"):
            r = rates.get(s) or 0.0
            detected_est += populations.get(s, 0) * r
        for s in ("near", "rand"):
            r = rates.get(s) or 0.0
            missed_est += populations.get(s, 0) * r
        total = detected_est + missed_est
        recall_est = (detected_est / total) if total > 0 else None
        warnings = []
        rng = rng_for(seed, "recall_bootstrap")
        det_vals: list[float] = []
        miss_vals: list[float] = []
        recall_vals: list[float] = []
        for _ in range(max(0, int(n_bootstrap))):
            d_b = 0.0
            m_b = 0.0
            valid = True
            for s in ("det", "det_ambiguous", "near", "rand"):
                pop = populations.get(s, 0)
                if pop <= 0:
                    continue
                item_ids = by_stratum.get(s, [])
                n = len(item_ids)
                if n <= 0:
                    valid = False
                    break
                y = sum(1 for item_id in item_ids if final[item_id]["present"] == "yes")
                # Laplace-smoothed stratified bootstrap: add one pseudo-positive
                # and one pseudo-negative per stratum so an all-zero stratum
                # still has a non-zero-width interval.
                p_smooth = (y + 1.0) / (n + 2.0)
                y_b = int(rng.binomial(n, p_smooth))
                rate_b = y_b / n
                if s in ("det", "det_ambiguous"):
                    d_b += pop * rate_b
                else:
                    m_b += pop * rate_b
            if not valid:
                continue
            tot_b = d_b + m_b
            if tot_b <= 0:
                continue
            det_vals.append(d_b)
            miss_vals.append(m_b)
            recall_vals.append(d_b / tot_b)
        if recall_vals:
            recall_ci = np.percentile(recall_vals, [2.5, 97.5]).astype(float).tolist()
            detected_ci = np.percentile(det_vals, [2.5, 97.5]).astype(float).tolist()
            missed_ci = np.percentile(miss_vals, [2.5, 97.5]).astype(float).tolist()
        else:
            recall_ci = [None, None]
            detected_ci = [None, None]
            missed_ci = [None, None]

    relaxed = [
        s for s in ("det", "det_ambiguous", "near", "rand")
        if bool(strata_meta.get(s, {}).get("scene_cap_relaxed", False))
    ]
    return {
        "strata": rows,
        "detected_positives_estimated": detected_est,
        "detected_positives_ci95": detected_ci,
        "missed_positives_estimated": missed_est,
        "missed_positives_ci95": missed_ci,
        "recall_estimated": recall_est,
        "recall_ci95": recall_ci,
        "bootstrap_replicates": int(n_bootstrap),
        "method": (
            "層別の陽性率を母集団の大きさで重み付けし、見逃し数=Σ N_s p_s、"
            "再現率=検出陽性推定/(検出陽性推定+見逃し推定)。区間は層内ブートストラップ"
            "（各層に陽性・陰性の擬似事例を1件ずつ加える平滑化で、陽性0件の層でも幅が0にならない）。"
        ),
        "outside_population_note": (
            "この再現率は rand の広い母集団（種別ごとの登録条件）と near の母集団に対する推定であり、"
            "広い母集団の条件に入らない主体の見逃しは測れない。"
        ),
        "detected_denominator_note": (
            "再現率の検出陽性には det と det_ambiguous の両方を含む（適合率は det と det_ambiguous を別に報告）。"
        ),
        "scene_cap_caveat": (
            "層内で1シーン1主体に制限したため、シーンごとの主体数が異なる場合、包含確率は単純無作為抽出と"
            "厳密には等しくない。重み付けは N_s/n_s による近似であり、制限を緩めた層: "
            + (", ".join(relaxed) if relaxed else "なし")
        ),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Score orchestration


def score(
    *,
    name: str,
    rater_a: str | Path | None = None,
    rater_b: str | Path | None = None,
    audit: str | Path | None = None,
    seed: int,
    root: str | Path | None = None,
    final_eval: bool = False,
    audit_fraction: float = DEFAULT_AUDIT_FRACTION,
    audit_min: int = DEFAULT_AUDIT_MIN,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
) -> dict[str, Any]:
    """Validate rater sheets, write audit material and score JSON/Markdown."""
    validate_name(name)
    base = Path(root) if root is not None else data_root()
    eval_dir = eval_root(base) / name
    key_file = key_path(name, root=base)
    if not key_file.exists():
        raise FileNotFoundError(f"answer key not found: {key_file}")
    key = read_json(key_file)
    split = str(key.get("split", ""))
    check_split_permission(split, final_eval)

    default_a = eval_dir / "pack" / "rater_a" / "answer_sheet.jsonl"
    default_b = eval_dir / "pack" / "rater_b" / "answer_sheet.jsonl"
    path_a = Path(rater_a) if rater_a is not None else default_a
    path_b = Path(rater_b) if rater_b is not None else default_b
    answers_a_raw, errors_a = parse_case_sheet(path_a, key, "a")
    answers_b_raw, errors_b = parse_case_sheet(path_b, key, "b")
    if errors_a or errors_b:
        details = [f"rater_a: {e}" for e in errors_a] + [f"rater_b: {e}" for e in errors_b]
        raise ValueError("answer sheet check failed:\n" + "\n".join(details))

    # Re-key raw answer sheets by canonical item id.
    a_by_item, b_by_item = _item_answers(key, answers_a_raw, answers_b_raw)
    missing_a = sorted(set(key["items"]) - set(a_by_item))
    missing_b = sorted(set(key["items"]) - set(b_by_item))
    if missing_a or missing_b:
        raise ValueError(
            f"answer sheet missing already-checked items: a={missing_a[:5]} b={missing_b[:5]}"
        )

    selected_audit, audit_meta = select_audit_items(
        key,
        a_by_item,
        b_by_item,
        seed=seed,
        fraction=audit_fraction,
        min_count=audit_min,
    )
    audit_dir = eval_dir / "audit"
    default_audit_path = audit_dir / "audit_sheet.jsonl"
    if not default_audit_path.exists():
        _write_audit_template(default_audit_path, key, selected_audit, a_by_item, b_by_item)
    else:
        existing_filled, _, _ = parse_audit_sheet(default_audit_path, key)
        if not existing_filled:
            _write_audit_template(default_audit_path, key, selected_audit, a_by_item, b_by_item)
    audit_instructions = audit_dir / "instructions.md"
    if not audit_instructions.exists():
        atomic_write_text(audit_instructions, _AUDIT_INSTRUCTIONS)

    audit_source = Path(audit) if audit is not None else default_audit_path
    if audit is not None and not audit_source.exists():
        raise FileNotFoundError(f"audit sheet not found: {audit_source}")
    filled_audit, audit_errors, audit_rows_total = parse_audit_sheet(audit_source, key)
    if audit_errors:
        raise ValueError("audit sheet check failed:\n" + "\n".join(audit_errors))

    audit_complete = bool(selected_audit) and all(
        item_id in filled_audit for item_id in selected_audit
    )
    if not selected_audit:
        audit_complete = True
    audit_provided = bool(filled_audit)
    provisional = not audit_complete

    # Final labels: audit result when present, otherwise rater agreement or
    # provisional unsure when raters disagree.
    final: dict[str, dict[str, Any]] = {}
    for item_id in sorted(key["items"]):
        if item_id in filled_audit:
            ans = dict(filled_audit[item_id])
            source = "audit"
            item_provisional = False
        else:
            a = a_by_item[item_id]
            b = b_by_item[item_id]
            if a.get("present") == b.get("present"):
                ans = _answer_fields(a)
                source = "agreement"
                item_provisional = provisional
            else:
                ans = {
                    "present": "unsure",
                    "opponents": [],
                    "outcome": None,
                    "evidence": "",
                    "reject_reason": None,
                }
                source = "provisional_disagreement"
                item_provisional = True
        final[item_id] = {**ans, "label_source": source, "provisional": bool(item_provisional)}

    # ---- agreement statistics --------------------------------------------
    item_ids = sorted(key["items"])
    present_a = [a_by_item[i].get("present") for i in item_ids]
    present_b = [b_by_item[i].get("present") for i in item_ids]
    present3 = cohen_kappa(present_a, present_b)
    binary_a: list[int] = []
    binary_b: list[int] = []
    for i in item_ids:
        pa = a_by_item[i].get("present")
        pb = b_by_item[i].get("present")
        if pa in ("yes", "no") and pb in ("yes", "no"):
            binary_a.append(1 if pa == "yes" else 0)
            binary_b.append(1 if pb == "yes" else 0)
    present2 = cohen_kappa(binary_a, binary_b)
    present2["excluded_unsure_cases"] = len(item_ids) - len(binary_a)

    opp_total = 0
    opp_agree = 0
    for i in item_ids:
        if a_by_item[i].get("present") == "yes" and b_by_item[i].get("present") == "yes":
            opp_total += 1
            if sorted(a_by_item[i].get("opponents", [])) == sorted(
                b_by_item[i].get("opponents", [])
            ):
                opp_agree += 1
    outcome_total = 0
    outcome_agree = 0
    for i in item_ids:
        oa = a_by_item[i].get("outcome")
        ob = b_by_item[i].get("outcome")
        if oa is not None and ob is not None:
            outcome_total += 1
            if oa == ob:
                outcome_agree += 1

    agreement = {
        "present_3value": present3,
        "present_binary_excluding_unsure": present2,
        "opponents": {
            "n": opp_total,
            "agreements": opp_agree,
            "agreement_rate": (opp_agree / opp_total) if opp_total > 0 else None,
            "definition": "both raters present=yes; identical opponent display-number sets",
        },
        "outcome": {
            "n": outcome_total,
            "agreements": outcome_agree,
            "agreement_rate": (outcome_agree / outcome_total) if outcome_total > 0 else None,
            "definition": "both raters gave a non-null outcome; identical outcome",
        },
    }

    # ---- precision --------------------------------------------------------
    det_ids = [i for i in item_ids if key["items"][i].get("stratum") == "det"]
    amb_ids = [i for i in item_ids if key["items"][i].get("stratum") == "det_ambiguous"]
    precision = {
        "det": _precision_block(final, det_ids),
        "det_ambiguous": _precision_block(final, amb_ids),
    }

    # ---- recall -----------------------------------------------------------
    recall = estimate_recall(key, final, seed=seed, n_bootstrap=n_bootstrap)

    # ---- error / miss / unsure lists -------------------------------------
    errors: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    unsure_examples: list[dict[str, Any]] = []
    for item_id in item_ids:
        item = key["items"][item_id]
        ans = final[item_id]
        stratum = str(item.get("stratum", ""))
        opp_tracks = sorted(_opponent_track_ids(ans, item))
        base_row = {
            "item_id": item_id,
            "type": item.get("type"),
            "stratum": stratum,
            "scenario_id": item.get("scenario_id"),
            "shard": item.get("shard"),
            "subject_id": item.get("subject_id"),
            "rater_a_case": key["raters"]["a"]["item_to_case_id"].get(item_id),
            "rater_b_case": key["raters"]["b"]["item_to_case_id"].get(item_id),
            "reported_opponents_track_ids": opp_tracks,
            "outcome": ans.get("outcome"),
            "evidence": ans.get("evidence", ""),
            "label_source": ans.get("label_source"),
            "provisional": bool(ans.get("provisional")),
        }
        if ans.get("present") == "yes" and stratum in ("near", "rand"):
            row = dict(base_row)
            row.update(
                {
                    "near_miss_failed_conditions": item.get("near_miss_failed_conditions", []),
                    "near_miss_opponent_track_ids": item.get("near_miss_opponent_ids", []),
                    "reject_reason": ans.get("reject_reason"),
                }
            )
            misses.append(row)
        if ans.get("present") == "no" and stratum in ("det", "det_ambiguous"):
            row = dict(base_row)
            row.update(
                {
                    "detector_event_ids": item.get("event_ids", []),
                    "detector_opponents_track_ids": sorted(_detector_opponents(item)),
                    "reject_reason": ans.get("reject_reason"),
                }
            )
            errors.append(row)
        if ans.get("present") == "unsure":
            row = dict(base_row)
            row["reject_reason"] = ans.get("reject_reason")
            unsure_examples.append(row)

    score_data = {
        "name": name,
        "run": key.get("run"),
        "type": key.get("type"),
        "split": split,
        "shards": key.get("shards", []),
        "seed": int(seed),
        "disclaimer": "本報告の判定はモデルによるものであり、人手の正解ではない。",
        "provisional": bool(provisional),
        "audit": {
            "selected_for": {k: list(v) for k, v in sorted(selected_audit.items())},
            "selection_meta": audit_meta,
            "sheet_path": str(default_audit_path),
            "instructions_path": str(audit_instructions),
            "source_path": str(audit_source),
            "rows_total": audit_rows_total,
            "filled_count": len(filled_audit),
            "filled_ids": sorted(filled_audit),
            "complete": bool(audit_complete),
            "provided": audit_provided,
        },
        "agreement": agreement,
        "precision": precision,
        "recall": recall,
        "error_examples": errors,
        "miss_examples": misses,
        "unsure_examples": unsure_examples,
        "label_policy": {
            "final_label": (
                "監査結果があれば監査を最終判定に使い、なければ判定者2名の一致を使う。"
                "監査未入力または割れた事例は暫定（割れは unsure 扱い）とする。"
            ),
            "precision": "det のみ。det_ambiguous は別に集計。unsure は除外と誤り扱いの両方。",
        },
    }

    score_json_path = eval_dir / "score.json"
    score_md_path = eval_dir / "score.md"
    atomic_write_json(score_json_path, score_data)
    atomic_write_text(score_md_path, format_score_markdown(score_data))
    return score_data


# ---------------------------------------------------------------------------
# Markdown report


def _pct(value: Any) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.1f}%"


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _ci(ci: Any, kind: str = "pct") -> str:
    if not ci or len(ci) != 2 or ci[0] is None or ci[1] is None:
        return "—"
    if kind == "pct":
        return f"[{_pct(ci[0])}, {_pct(ci[1])}]"
    return f"[{_num(ci[0], 1)}, {_num(ci[1], 1)}]"


def format_score_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# 評価結果: {data['name']}")
    lines.append("")
    lines.append(
        "> **注意: 本報告の判定はモデル（判定者と監査）によるものであり、人手の正解ではない。**"
    )
    if data["provisional"]:
        lines.append(
            "> **【暫定】監査結果が未入力または一部のため、暫定値を含みます。**"
        )
    else:
        lines.append("> 監査結果を最終判定に使用した。")
    lines.append("")
    lines.append(
        f"- 種別: `{data.get('type')}` / split: `{data.get('split')}` / "
        f"shards: {data.get('shards')} / seed: {data.get('seed')}"
    )
    audit = data["audit"]
    lines.append(
        f"- 監査: 選択 {audit['selection_meta']['n_selected']} 件 "
        f"（必須 {audit['selection_meta']['n_mandatory']}、無作為一致 "
        f"{audit['selection_meta']['n_random_selected']}）、記入済み {audit['filled_count']} 件、"
        f"状態: {'完了' if audit['complete'] else '暫定'}"
    )
    lines.append(f"- 監査用紙: `{audit['sheet_path']}`")
    lines.append("")

    lines.append("## 判定者間の一致")
    agree = data["agreement"]
    p3 = agree["present_3value"]
    lines.append(
        f"- `present` 3値: n={p3['n']}, 一致率={_pct(p3['observed_agreement'])}, "
        f"Cohen kappa={_num(p3['kappa'])}"
    )
    p2 = agree["present_binary_excluding_unsure"]
    lines.append(
        f"- `present` 2値（unsure除外）: n={p2['n']}（除外 {p2['excluded_unsure_cases']}）, "
        f"一致率={_pct(p2['observed_agreement'])}, Cohen kappa={_num(p2['kappa'])}"
    )
    opp = agree["opponents"]
    lines.append(
        f"- 相手の一致率: {_pct(opp['agreement_rate'])} ({opp['agreements']}/{opp['n']}; "
        "両者 yes の事例で表示番号集合が一致)"
    )
    out = agree["outcome"]
    lines.append(
        f"- `outcome` の一致率: {_pct(out['agreement_rate'])} "
        f"({out['agreements']}/{out['n']}; 両者非 null の事例で一致)"
    )
    lines.append("")

    lines.append("## 適合率（検出例のみ; `det_ambiguous` は別）")
    lines.append("")
    lines.append(
        "| 層 | n | yes | no | unsure | 除外時 適合率 (95% CI) | 誤り扱い時 適合率 (95% CI) |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for stratum in ("det", "det_ambiguous"):
        block = data["precision"][stratum]
        ex = block["exclude_unsure"]
        ee = block["unsure_as_error"]
        lines.append(
            f"| {stratum} | {block['n']} | {block['yes']} | {block['no']} | {block['unsure']} | "
            f"{_pct(ex['precision'])} {_ci(ex['wilson_95'])} | "
            f"{_pct(ee['precision'])} {_ci(ee['wilson_95'])} |"
        )
    lines.append("")
    lines.append(
        "Wilson 95%信頼区間。unsure は「除外」と「誤りとして数える」の両方を示す。"
    )
    lines.append("")

    lines.append("## 再現率の推定")
    lines.append("")
    rec = data["recall"]
    lines.append(
        "| 層 | 母集団 | 抽出 | 抽出率 | 陽性 | 陽性率 | 推定陽性数 | 1シーン制限 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for stratum in ("det", "det_ambiguous", "near", "rand"):
        row = rec["strata"][stratum]
        lines.append(
            f"| {stratum} | {row['population']} | {row['sampled']} | "
            f"{_pct(row['sampling_fraction'])} | {row['positives']} | "
            f"{_pct(row['positivity_rate'])} | "
            f"{_num(row['estimated_positive'], 1)} | "
            f"{'緩和' if row['scene_cap_relaxed'] else '1主体'} |"
        )
    lines.append("")
    lines.append(
        f"- 検出陽性の推定: {_num(rec['detected_positives_estimated'], 1)} "
        f"{_ci(rec['detected_positives_ci95'], 'num')}"
    )
    lines.append(
        f"- 見逃し数の推定: {_num(rec['missed_positives_estimated'], 1)} "
        f"{_ci(rec['missed_positives_ci95'], 'num')}"
    )
    lines.append(
        f"- 再現率の推定: {_pct(rec['recall_estimated'])} "
        f"{_ci(rec['recall_ci95'])}（ブートストラップ {rec['bootstrap_replicates']} 回）"
    )
    lines.append(f"- 方法: {rec['method']}")
    lines.append(f"- 注意: {rec['detected_denominator_note']}")
    lines.append(f"- **{rec['outside_population_note']}**")
    lines.append(f"- 注意: {rec['scene_cap_caveat']}")
    for warning in rec.get("warnings", []):
        lines.append(f"- 警告: {warning}")
    lines.append("")

    lines.append("## 誤り例（検出例で最終判定が no）")
    if not data["error_examples"]:
        lines.append("- なし")
    else:
        for row in data["error_examples"]:
            lines.append(
                f"- `{row['item_id']}`（{row['stratum']}, scenario `{row['scenario_id']}`, "
                f"subject {row['subject_id']}）: reject_reason=`{row['reject_reason']}` / "
                f"evidence={row['evidence']}"
            )
    lines.append("")

    lines.append("## 見逃し例（near/rand で最終判定が yes）")
    if not data["miss_examples"]:
        lines.append("- なし")
    else:
        for row in data["miss_examples"]:
            lines.append(
                f"- `{row['item_id']}`（{row['stratum']}, scenario `{row['scenario_id']}`, "
                f"subject {row['subject_id']}）: reject_reason=`{row['reject_reason']}` / "
                f"evidence={row['evidence']}"
            )
    lines.append("")

    lines.append("## 保留（最終判定が unsure）")
    if not data["unsure_examples"]:
        lines.append("- なし")
    else:
        for row in data["unsure_examples"]:
            lines.append(
                f"- `{row['item_id']}`（{row['stratum']}, scenario `{row['scenario_id']}`, "
                f"subject {row['subject_id']}）: evidence={row['evidence']}"
            )
    lines.append("")
    lines.append("## 注記")
    lines.append(f"- {data['label_policy']['final_label']}")
    lines.append(f"- {data['label_policy']['precision']}")
    lines.append(
        "- 監査用紙の記入後にもう一度 score を実行すると、監査結果が最終判定に使われます。"
    )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "cohen_kappa",
    "estimate_recall",
    "format_score_markdown",
    "parse_audit_sheet",
    "score",
    "select_audit_items",
    "wilson_interval",
]
