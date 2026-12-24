"""Scoring, audit selection, recall estimation and reports (``score`` command)."""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist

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
ALL_STRATA = ("det", "det_ambiguous", "near", "rand_likely", "rand_rest")
DETECTION_STRATA = ("det", "det_ambiguous")
MISS_STRATA = ("near", "rand_likely", "rand_rest")
SENSITIVITY_INCREASE = 10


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


def finite_population_factor(population: int, sampled: int) -> float:
    """Finite-population correction factor for a Beta posterior spread.

    ``0`` when the whole population was enumerated (``sampled >= population``)
    or the population has no remaining units; otherwise
    ``sqrt((N - n) / (N - 1))``.
    """
    N = int(population)
    n = int(sampled)
    if N <= 1 or n <= 0 or n >= N:
        return 0.0
    return math.sqrt(float(N - n) / float(N - 1))


def beta_posterior_summary(
    positives: int, sampled: int, fpc_factor: float
) -> dict[str, Any]:
    """Jeffreys Beta posterior summary with finite-population shrinkage.

    The base posterior is ``Beta(y + 0.5, n - y + 0.5)``.  Its deviation from
    the unsmoothed sample proportion ``p_hat = y / n`` is scaled by the
    finite-population factor, so a fully enumerated stratum has zero
    uncertainty and its posterior median/interval equal ``p_hat`` exactly.
    """
    y = int(positives)
    n = int(sampled)
    if n <= 0:
        return {"median": None, "ci95": [None, None]}
    p_hat = float(y) / float(n)
    f = float(fpc_factor)
    if f <= 0.0:
        return {"median": p_hat, "ci95": [p_hat, p_hat]}
    a = y + 0.5
    b = n - y + 0.5
    q = beta_dist.ppf([0.025, 0.5, 0.975], a, b)
    median = float(np.clip(p_hat + f * (float(q[1]) - p_hat), 0.0, 1.0))
    lo = float(np.clip(p_hat + f * (float(q[0]) - p_hat), 0.0, 1.0))
    hi = float(np.clip(p_hat + f * (float(q[2]) - p_hat), 0.0, 1.0))
    return {"median": median, "ci95": [lo, hi]}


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


def _detector_outcomes(item: dict[str, Any]) -> set[str]:
    raw = item.get("event_outcomes")
    if not isinstance(raw, list):
        raw = item.get("detector_outcomes")
    if not isinstance(raw, list):
        return set()
    return {str(v) for v in raw if v is not None}


def _item_evidence_class(item: dict[str, Any]) -> str:
    """Classify detector opponent evidence: short_pet_only / other / unknown."""
    entries = item.get("event_evidence")
    if not isinstance(entries, list) or not entries:
        return "unknown"
    lists: list[list[str]] = []
    for entry in entries:
        if isinstance(entry, dict):
            values = entry.get("evidence")
        elif isinstance(entry, list | tuple):
            values = entry
        else:
            continue
        if isinstance(values, list | tuple):
            lists.append([str(v) for v in values if v is not None])
        else:
            lists.append([])
    if not lists or all(len(values) == 0 for values in lists):
        return "unknown"
    if all(len(values) > 0 and set(values) == {"short_pet"} for values in lists):
        return "short_pet_only"
    return "other"


def _item_location_class(item: dict[str, Any]) -> str:
    locations: list[str] = []
    entries = item.get("event_evidence")
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if "locations" in entry and isinstance(entry.get("locations"), list):
                locations.extend(
                    str(v) for v in entry["locations"] if v is not None
                )
            elif entry.get("location") is not None:
                locations.append(str(entry["location"]))
    raw = item.get("event_locations")
    if isinstance(raw, list):
        locations.extend(str(v) for v in raw if v is not None)
    if not locations:
        return "unknown"
    unique = sorted(set(locations))
    return unique[0] if len(unique) == 1 else "multiple"


def _item_signal_class(item: dict[str, Any]) -> str:
    sc = item.get("signal_control")
    if sc is not None:
        return str(sc)
    raw = item.get("signal_controls")
    if isinstance(raw, list):
        values = sorted({str(v) for v in raw if v is not None})
        if len(values) == 1:
            return values[0]
        if len(values) > 1:
            return "mixed"
    return "unknown"


def _item_outcome_class(item: dict[str, Any]) -> str:
    values = sorted(_detector_outcomes(item))
    if not values:
        return "unknown"
    return values[0] if len(values) == 1 else "mixed"


def _group_precision(
    final: dict[str, dict[str, Any]],
    item_ids: list[str],
    items: dict[str, Any],
    classifier,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    groups: dict[str, list[str]] = {}
    for item_id in item_ids:
        groups.setdefault(classifier(items[item_id]), []).append(item_id)
    keys = list(categories or [])
    for key in keys:
        groups.setdefault(key, [])
    for key in sorted(groups):
        if key not in keys:
            keys.append(key)
    return {
        key: _precision_block(final, groups.get(key, []))
        for key in keys
    }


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
            det_outcomes = _detector_outcomes(item)
            opp_mismatch = False
            outcome_mismatch = False
            for ans in (a, b):
                if ans.get("present") == "yes":
                    opp_tracks = _opponent_track_ids(ans, item)
                    if not (opp_tracks & det_opps):
                        opp_mismatch = True
                    ans_outcome = ans.get("outcome")
                    if (
                        ans_outcome is not None
                        and det_outcomes
                        and str(ans_outcome) not in det_outcomes
                    ):
                        outcome_mismatch = True
            if opp_mismatch:
                reasons.append("opponent_mismatch")
                counts["opponent_mismatch"] += 1
            if outcome_mismatch:
                reasons.append("outcome_mismatch")
                counts["outcome_mismatch"] += 1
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
        "n_outcome_mismatch": int(counts["outcome_mismatch"]),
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
) -> dict[str, Any]:  # noqa: ARG001 - reasons stays internal in score.json
    item = key["items"][item_id]
    case_a = key["raters"]["a"]["item_to_case_id"][item_id]
    case_b = key["raters"]["b"]["item_to_case_id"][item_id]
    return {
        "audit_id": item_id,
        "type": item["type"],
        "rater_a_case": case_a,
        "rater_b_case": case_b,
        "case": case_a,
        "figure": f"figures/{case_a}.png",
        "description": f"figures/{case_a}.txt",
        "paths": {
            "figure": f"figures/{case_a}.png",
            "description": f"figures/{case_a}.txt",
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

- `figures/` に監査対象の図と文章（判定者Aの番号と同じ連番）をまとめています。図は `.png`、文章は `.txt` です。
- 判定者2名の回答と根拠は `answers.md` と `audit_sheet.jsonl` にあります（層・検出器の出力は含めていません）。
- 各 `audit_id` の行について、対応する図と文章を開き、`docs/eval_criteria.md` に従って独立に判定してください。
- 各行の `present`（yes / no / unsure）、`opponents`（表示番号の配列。yes なら1つ以上）、`outcome`、`evidence`、`reject_reason` を記入してください。書式の値は第2章のとおりです。
- `audit_id` と `type` は変更しないでください。記入後、`uv run python -m womomine.evaluate score --name <評価名>` を実行すると監査結果が最終判定に使われます。
"""


def _write_audit_bundle(
    eval_dir: Path,
    key: dict[str, Any],
    selected: dict[str, list[str]],
    a_by_item: dict[str, dict[str, Any]],
    b_by_item: dict[str, dict[str, Any]],
) -> Path:
    """Copy audit figures (rater-A numbering) and write an answers summary."""
    audit_dir = eval_dir / "audit"
    figures_dir = audit_dir / "figures"
    if figures_dir.exists():
        shutil.rmtree(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 監査対象の一覧",
        "",
        "番号は判定者Aの番号に対応します。図と文章は `figures/<番号>.png` と "
        "`figures/<番号>.txt` です。",
        "この一覧には層と検出器の出力は含めていません。",
        "",
    ]
    ordered_ids = sorted(
        selected,
        key=lambda iid: str(key["raters"]["a"]["item_to_case_id"].get(iid, "")),
    )
    for item_id in ordered_ids:
        item = key["items"][item_id]
        case_a = str(key["raters"]["a"]["item_to_case_id"][item_id])
        case_b = str(key["raters"]["b"]["item_to_case_id"][item_id])
        for suffix in (".png", ".txt"):
            src = eval_dir / "pack" / "rater_a" / f"{case_a}{suffix}"
            dst = figures_dir / f"{case_a}{suffix}"
            if src.exists():
                shutil.copy2(src, dst)
        a = _answer_fields(a_by_item[item_id])
        b = _answer_fields(b_by_item[item_id])
        lines.append(f"## {case_a} (type={item.get('type')}, audit_id={item_id})")
        lines.append(f"- 判定者A（番号 {case_a}）: {json.dumps(a, ensure_ascii=False)}")
        lines.append(f"- 判定者B（番号 {case_b}）: {json.dumps(b, ensure_ascii=False)}")
        lines.append(f"- 判定者Aの根拠: {a.get('evidence') or ''}")
        lines.append(f"- 判定者Bの根拠: {b.get('evidence') or ''}")
        lines.append("")
    summary = audit_dir / "answers.md"
    atomic_write_text(summary, "\n".join(lines) + "\n")
    return summary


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


def _ordered_strata(key: dict[str, Any]) -> list[str]:
    present = set(key.get("strata", {}))
    for item in key.get("items", {}).values():
        stratum = item.get("stratum")
        if stratum:
            present.add(str(stratum))
    out = list(ALL_STRATA)
    if "rand" in present and not ({"rand_likely", "rand_rest"} & present):
        out.append("rand")
    for stratum in sorted(present):
        if stratum and stratum not in out:
            out.append(stratum)
    return out


def _quantile_summary(values: np.ndarray | None) -> dict[str, Any] | None:
    if values is None or len(values) == 0:
        return None
    lo, med, hi = np.percentile(values, [2.5, 50.0, 97.5]).astype(float).tolist()
    return {"median": med, "ci95": [lo, hi]}


def estimate_recall(
    key: dict[str, Any],
    final: dict[str, dict[str, Any]],
    *,
    seed: int,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
) -> dict[str, Any]:
    """Estimate recall with Jeffreys posteriors and finite-population corrections.

    Point estimates use the unsmoothed stratum rates ``y / n`` weighted by the
    broad population size.  Intervals use independent Jeffreys posteriors
    ``Beta(y + 0.5, n - y + 0.5)`` per stratum, shrunk around ``y / n`` by the
    finite-population factor ``sqrt((N - n) / (N - 1))``; a fully enumerated
    stratum (``n == N``) therefore has zero uncertainty.  The nonlinear recall
    ratio is summarised from deterministic Monte Carlo draws (``n_bootstrap``
    draws per stratum).
    """
    strata_meta = key.get("strata", {})
    items = key["items"]
    strata_names = _ordered_strata(key)
    by_stratum: dict[str, list[str]] = {}
    for item_id, item in items.items():
        by_stratum.setdefault(str(item.get("stratum", "")), []).append(item_id)

    n_draws = max(1, int(n_bootstrap))
    rows: dict[str, Any] = {}
    populations: dict[str, int] = {}
    rates: dict[str, float | None] = {}
    fpc_factors: dict[str, float] = {}
    beta_samples: dict[str, np.ndarray | None] = {}
    rate_draws: dict[str, np.ndarray | None] = {}
    rng = rng_for(seed, "recall_posterior")

    for stratum in strata_names:
        meta = strata_meta.get(stratum, {})
        population = int(meta.get("population", 0) or 0)
        item_ids = by_stratum.get(stratum, [])
        n = len(item_ids)
        y = sum(
            1
            for item_id in item_ids
            if final.get(item_id, {}).get("present") == "yes"
        )
        rate = (y / n) if n > 0 else None
        factor = finite_population_factor(population, n) if population > 0 and n > 0 else 0.0
        census = bool(population > 0 and n >= population)
        post = beta_posterior_summary(y, n, factor) if n > 0 else {"median": None, "ci95": [None, None]}
        populations[stratum] = population
        rates[stratum] = rate
        fpc_factors[stratum] = factor

        if population > 0 and n > 0:
            p_hat = float(y) / float(n)
            if factor <= 0.0:
                beta_samples[stratum] = None
                rate_draws[stratum] = np.full(n_draws, p_hat, dtype=np.float64)
            else:
                b = rng.beta(y + 0.5, n - y + 0.5, size=n_draws)
                beta_samples[stratum] = b
                rate_draws[stratum] = np.clip(
                    p_hat + factor * (b - p_hat), 0.0, 1.0
                )
        else:
            beta_samples[stratum] = None
            rate_draws[stratum] = None

        pos_med = None
        pos_ci: list[float | None] = [None, None]
        if post["median"] is not None:
            pos_med = population * float(post["median"])
            pos_ci = [population * float(post["ci95"][0]), population * float(post["ci95"][1])]
        rows[stratum] = {
            "population": population,
            "sampled": n,
            "sampling_fraction": (n / population) if population > 0 else None,
            "positives": y,
            "positivity_rate": rate,
            "estimated_positive": (population * rate) if rate is not None else None,
            "posterior_rate_median": post["median"],
            "posterior_rate_ci95": post["ci95"],
            "posterior_positive_median": pos_med,
            "posterior_positive_ci95": pos_ci,
            "finite_population_factor": factor,
            "full_census": census,
            "zero_positive": bool(n > 0 and y == 0),
            "recorded_population": meta.get("population"),
            "recorded_sampled": meta.get("sampled"),
            "scene_cap_relaxed": bool(meta.get("scene_cap_relaxed", False)),
        }

    missing = [
        s
        for s in strata_names
        if populations.get(s, 0) > 0 and rates.get(s) is None
    ]

    def _recall_draws(
        rate_map: dict[str, np.ndarray | None], exclude: tuple[str, ...] = ()
    ) -> np.ndarray | None:
        det_arr = np.zeros(n_draws, dtype=np.float64)
        miss_arr = np.zeros(n_draws, dtype=np.float64)
        for s in strata_names:
            pop = populations.get(s, 0)
            if pop <= 0 or s in exclude:
                continue
            arr = rate_map.get(s)
            if arr is None:
                return None
            if s in DETECTION_STRATA:
                det_arr += pop * arr
            else:
                miss_arr += pop * arr
        total = det_arr + miss_arr
        valid = total > 0
        if not np.any(valid):
            return None
        return det_arr[valid] / total[valid]

    detected_est: float | None = None
    missed_est: float | None = None
    recall_est: float | None = None
    detected_ci: list[float | None] = [None, None]
    missed_ci: list[float | None] = [None, None]
    recall_ci: list[float | None] = [None, None]
    recall_draws: np.ndarray | None = None
    detected_draws: np.ndarray | None = None
    missed_draws: np.ndarray | None = None
    warnings: list[str] = []
    if missing:
        warnings = [f"cannot estimate strata with population > 0 but no sample: {missing}"]
    else:
        detected_est = 0.0
        missed_est = 0.0
        det_parts: list[np.ndarray] = []
        miss_parts: list[np.ndarray] = []
        for s in strata_names:
            pop = populations.get(s, 0)
            if pop <= 0:
                continue
            r = rates.get(s) or 0.0
            if s in DETECTION_STRATA:
                detected_est += pop * r
                arr = rate_draws.get(s)
                if arr is not None:
                    det_parts.append(pop * arr)
            else:
                missed_est += pop * r
                arr = rate_draws.get(s)
                if arr is not None:
                    miss_parts.append(pop * arr)
        total = detected_est + missed_est
        recall_est = (detected_est / total) if total > 0 else None
        if det_parts:
            detected_draws = np.sum(np.vstack(det_parts), axis=0)
        if miss_parts:
            missed_draws = np.sum(np.vstack(miss_parts), axis=0)
        recall_draws = _recall_draws(rate_draws)
        det_summary = _quantile_summary(detected_draws)
        miss_summary = _quantile_summary(missed_draws)
        rec_summary = _quantile_summary(recall_draws)
        if det_summary is not None:
            detected_ci = det_summary["ci95"]
        if miss_summary is not None:
            missed_ci = miss_summary["ci95"]
        if rec_summary is not None:
            recall_ci = rec_summary["ci95"]

    full_width = (
        float(recall_ci[1]) - float(recall_ci[0])
        if recall_ci[0] is not None and recall_ci[1] is not None
        else None
    )
    # Stratum-wise contribution to the 95% upper bound / width: fix that
    # stratum at its unsmoothed point rate while keeping the other strata.
    for stratum in strata_names:
        row = rows[stratum]
        contribution: dict[str, Any] = {
            "upper_bound_without_stratum_uncertainty": None,
            "upper_bound_shift": None,
            "lower_bound_shift": None,
            "ci_width_without_stratum_uncertainty": None,
            "ci_width_reduction": None,
        }
        if (
            recall_draws is not None
            and recall_ci[0] is not None
            and row["sampled"] > 0
            and row["population"] > 0
            and row["positivity_rate"] is not None
        ):
            fixed = dict(rate_draws)
            fixed[stratum] = np.full(
                n_draws, float(row["positivity_rate"]), dtype=np.float64
            )
            r_fixed = _recall_draws(fixed)
            summary = _quantile_summary(r_fixed)
            if summary is not None:
                upper_fixed = float(summary["ci95"][1])
                lower_fixed = float(summary["ci95"][0])
                width_fixed = upper_fixed - lower_fixed
                contribution = {
                    "upper_bound_without_stratum_uncertainty": upper_fixed,
                    "upper_bound_shift": upper_fixed - float(recall_ci[1]),
                    "lower_bound_shift": lower_fixed - float(recall_ci[0]),
                    "ci_width_without_stratum_uncertainty": width_fixed,
                    "ci_width_reduction": (
                        None if full_width is None else full_width - width_fixed
                    ),
                }
        row["uncertainty_contribution"] = contribution

    zero_strata = [
        s
        for s in strata_names
        if rows[s]["population"] > 0
        and rows[s]["sampled"] > 0
        and rows[s]["positives"] == 0
    ]
    zero_summary: dict[str, Any] = {
        "strata": zero_strata,
        "ci95_without_zero_positive_uncertainty": [None, None],
        "upper_bound_shift": 0.0,
        "lower_bound_shift": 0.0,
        "ci_width_reduction": 0.0,
    }
    if zero_strata and recall_draws is not None and recall_ci[1] is not None:
        fixed = dict(rate_draws)
        for stratum in zero_strata:
            fixed[stratum] = np.full(
                n_draws, float(rows[stratum]["positivity_rate"]), dtype=np.float64
            )
        r_fixed = _recall_draws(fixed)
        summary = _quantile_summary(r_fixed)
        if summary is not None:
            upper_fixed = float(summary["ci95"][1])
            lower_fixed = float(summary["ci95"][0])
            zero_summary = {
                "strata": zero_strata,
                "ci95_without_zero_positive_uncertainty": summary["ci95"],
                "upper_bound_shift": upper_fixed - float(recall_ci[1]),
                "lower_bound_shift": lower_fixed - float(recall_ci[0]),
                "ci_width_reduction": (
                    None
                    if full_width is None
                    else full_width - (upper_fixed - lower_fixed)
                ),
            }

    # Sensitivity: what happens to the recall CI width if one stratum's sample
    # is increased by SENSITIVITY_INCREASE (capped by its population), keeping
    # the observed point rate?
    for stratum in strata_names:
        row = rows[stratum]
        N = int(row["population"])
        n = int(row["sampled"])
        p_hat = row["positivity_rate"]
        sens: dict[str, Any] = {
            "increase_requested": SENSITIVITY_INCREASE,
            "increase_applied": 0,
            "projected_sampled": n,
            "projected_ci95": list(recall_ci),
            "projected_width": full_width,
            "width_reduction": 0.0 if full_width is not None else None,
        }
        if (
            recall_draws is not None
            and p_hat is not None
            and n < N
            and n > 0
            and full_width is not None
        ):
            add = min(SENSITIVITY_INCREASE, N - n)
            n_new = n + add
            y_new = float(p_hat) * float(n_new)
            f_new = finite_population_factor(N, n_new)
            if f_new <= 0.0:
                p_new = np.full(n_draws, float(p_hat), dtype=np.float64)
            else:
                srng = rng_for(seed, "recall_sensitivity", stratum)
                b = srng.beta(y_new + 0.5, n_new - y_new + 0.5, size=n_draws)
                p_new = np.clip(
                    float(p_hat) + f_new * (b - float(p_hat)), 0.0, 1.0
                )
            fixed = dict(rate_draws)
            fixed[stratum] = p_new
            r_new = _recall_draws(fixed)
            summary = _quantile_summary(r_new)
            if summary is not None:
                new_width = float(summary["ci95"][1]) - float(summary["ci95"][0])
                sens = {
                    "increase_requested": SENSITIVITY_INCREASE,
                    "increase_applied": int(add),
                    "projected_sampled": int(n_new),
                    "projected_ci95": summary["ci95"],
                    "projected_width": new_width,
                    "width_reduction": full_width - new_width,
                }
        row["sample_size_sensitivity"] = sens

    relaxed = [
        s for s in strata_names
        if bool(strata_meta.get(s, {}).get("scene_cap_relaxed", False))
    ]
    # Recall without the large, thinly sampled rest stratum. A few dozen negative
    # samples cannot bound thousands of subjects, so the full interval mostly
    # reflects the prior there; both values are reported.
    core_missed = sum(
        populations.get(s, 0) * (rates.get(s) or 0.0)
        for s in strata_names
        if s not in DETECTION_STRATA and s != "rand_rest"
    )
    core_total = (detected_est or 0.0) + core_missed
    core_summary = _quantile_summary(_recall_draws(rate_draws, exclude=("rand_rest",)))
    core = {
        "excluded_strata": ["rand_rest"],
        "recall_estimated": (
            detected_est / core_total if detected_est is not None and core_total > 0 else None
        ),
        "recall_ci95": [None, None] if core_summary is None else core_summary["ci95"],
    }
    rec_final_summary = _quantile_summary(recall_draws)
    det_final_summary = _quantile_summary(detected_draws)
    miss_final_summary = _quantile_summary(missed_draws)
    return {
        "strata": rows,
        "detected_positives_estimated": detected_est,
        "detected_positives_ci95": detected_ci,
        "detected_positives_posterior_median": (
            None if det_final_summary is None else det_final_summary["median"]
        ),
        "detected_positives_posterior_ci95": (
            [None, None] if det_final_summary is None else det_final_summary["ci95"]
        ),
        "missed_positives_estimated": missed_est,
        "missed_positives_ci95": missed_ci,
        "missed_positives_posterior_median": (
            None if miss_final_summary is None else miss_final_summary["median"]
        ),
        "missed_positives_posterior_ci95": (
            [None, None] if miss_final_summary is None else miss_final_summary["ci95"]
        ),
        "recall_estimated": recall_est,
        "recall_ci95": recall_ci,
        "recall_posterior_median": (
            None if rec_final_summary is None else rec_final_summary["median"]
        ),
        "recall_posterior_ci95": recall_ci,
        "core": core,
        "zero_positive": zero_summary,
        "sample_size_sensitivity_increase": SENSITIVITY_INCREASE,
        "bootstrap_replicates": int(n_bootstrap),
        "method": (
            "点推定は層ごとの陽性率 y/n（平滑化なし）を母集団の大きさで重み付けし、"
            "検出陽性=Σ_{det,det_ambiguous} N_s p_s、見逃し=Σ_{near,rand_likely,rand_rest} N_s p_s、"
            "再現率=検出陽性/(検出陽性+見逃し)。区間は層ごとに Jeffreys 事後分布 "
            "Beta(y+0.5, n−y+0.5) を有限母集団係数 sqrt((N−n)/(N−1)) で点推定の周りに縮小し"
            "（全数を調べた層 n=N は不確実性0）、再現率の比をモンテカルロ標本で評価した 95%区間。"
            "層ごとの寄与は、その層の不確実性だけを除いたときの再現率CI上限・幅の変化で示す。"
            "件数増の感度は、各層の抽出数を10件（母集団が上限）増やし、陽性率を同じと仮定したときのCI幅。"
        ),
        "outside_population_note": (
            "この再現率は rand_likely / rand_rest の広い母集団（種別ごとの登録条件）と "
            "near の母集団に対する推定であり、広い母集団の条件に入らない主体の見逃しは測れない。"
        ),
        "detected_denominator_note": (
            "再現率の検出陽性には det と det_ambiguous の両方を含む（適合率は det と det_ambiguous を別に報告）。"
        ),
        "zero_positive_note": (
            "陽性0件の層は Jeffreys 事前分布により上限側に不確実性を残す。"
            "zero_positive の upper_bound_shift / lower_bound_shift は、それらを0で確定させた場合の再現率CI上限・下限の変化（確定後−現在）。"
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
    atomic_write_text(audit_instructions, _AUDIT_INSTRUCTIONS)
    audit_answers = _write_audit_bundle(
        eval_dir, key, selected_audit, a_by_item, b_by_item
    )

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
    detected_ids = det_ids + amb_ids
    precision = {
        "det": _precision_block(final, det_ids),
        "det_ambiguous": _precision_block(final, amb_ids),
    }
    field_specs = {
        "evidence": (
            _item_evidence_class,
            ["short_pet_only", "other", "unknown"],
        ),
        "location": (
            _item_location_class,
            ["entry_crosswalk", "exit_crosswalk", "roadway", "multiple", "unknown"],
        ),
        "signal_control": (
            _item_signal_class,
            [
                "protected",
                "permissive",
                "red",
                "uncontrolled",
                "ambiguous",
                "mixed",
                "unknown",
            ],
        ),
        "outcome": (
            _item_outcome_class,
            ["yielded", "went_first", "aborted", "unresolved", "mixed", "unknown"],
        ),
    }
    breakdowns: dict[str, Any] = {}
    for field, (classifier, categories) in field_specs.items():
        per_stratum = {
            "det": _group_precision(
                final, det_ids, key["items"], classifier, categories
            ),
            "det_ambiguous": _group_precision(
                final, amb_ids, key["items"], classifier, categories
            ),
            "all_detected": _group_precision(
                final, detected_ids, key["items"], classifier, categories
            ),
        }
        breakdowns[field] = per_stratum
        precision[f"by_{field}"] = per_stratum["all_detected"]
    precision["breakdowns"] = breakdowns
    precision["type"] = key.get("type")
    precision["evidence_legend"] = {
        "short_pet_only": "検出相手の evidence がすべて short_pet のみ",
        "other": "short_pet 以外の evidence を含む",
        "unknown": "evidence が空または古い出力で不明",
    }

    # ---- recall -----------------------------------------------------------
    recall = estimate_recall(key, final, seed=seed, n_bootstrap=n_bootstrap)

    # ---- error / miss / unsure lists -------------------------------------
    errors: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    unsure_examples: list[dict[str, Any]] = []
    detector_discrepancies: list[dict[str, Any]] = []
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
        if ans.get("present") == "yes" and (stratum in MISS_STRATA or stratum == "rand"):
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
        if stratum in DETECTION_STRATA and ans.get("present") == "yes":
            det_opps = _detector_opponents(item)
            det_outcomes = _detector_outcomes(item)
            mismatch: list[str] = []
            reported_set = set(opp_tracks)
            if not (reported_set & det_opps):
                mismatch.append("opponent_mismatch")
            elif reported_set != det_opps:
                mismatch.append("opponent_partial_mismatch")
            ans_outcome = ans.get("outcome")
            if (
                ans_outcome is not None
                and det_outcomes
                and str(ans_outcome) not in det_outcomes
            ):
                mismatch.append("outcome_mismatch")
            if mismatch:
                row = dict(base_row)
                row.update(
                    {
                        "mismatches": mismatch,
                        "detector_opponents_track_ids": sorted(det_opps),
                        "opponent_intersection_track_ids": sorted(
                            reported_set & det_opps
                        ),
                        "detector_outcomes": sorted(det_outcomes),
                        "rater_a": _answer_fields(a_by_item[item_id]),
                        "rater_b": _answer_fields(b_by_item[item_id]),
                    }
                )
                detector_discrepancies.append(row)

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
            "answers_path": str(audit_answers),
            "figures_dir": str(audit_dir / "figures"),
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
        "detector_discrepancies": detector_discrepancies,
        "label_policy": {
            "final_label": (
                "監査結果があれば監査を最終判定に使い、なければ判定者2名の一致を使う。"
                "監査未入力または割れた事例は暫定（割れは unsure 扱い）とする。"
            ),
            "precision": "det のみ。det_ambiguous は別に集計。unsure は除外と誤り扱いの両方。evidence・location・signal_control・outcome 別も集計。",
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


def _precision_group_row(label: str, block: dict[str, Any]) -> str:
    ex = block["exclude_unsure"]
    ee = block["unsure_as_error"]
    return (
        f"| {label} | {block['n']} | {block['yes']} | {block['no']} | {block['unsure']} | "
        f"{_pct(ex['precision'])} {_ci(ex['wilson_95'])} | "
        f"{_pct(ee['precision'])} {_ci(ee['wilson_95'])} |"
    )


def _emit_precision_breakdown(
    lines: list[str],
    title: str,
    per_stratum: dict[str, Any],
    legend: dict[str, str] | None = None,
) -> None:
    lines.append(f"### {title}")
    if legend:
        for key, text in legend.items():
            lines.append(f"- `{key}`: {text}")
    lines.append("")
    lines.append(
        "| 層 | 区分 | n | yes | no | unsure | 除外時 適合率 (95% CI) | 誤り扱い時 適合率 (95% CI) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|---|")
    for stratum in ("det", "det_ambiguous", "all_detected"):
        groups = per_stratum.get(stratum, {})
        for key, block in groups.items():
            lines.append(_precision_group_row(f"{stratum} / {key}", block))
    lines.append("")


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
    if audit.get("answers_path"):
        lines.append(f"- 監査対象の一覧: `{audit['answers_path']}`")
    if audit.get("figures_dir"):
        lines.append(f"- 監査対象の図: `{audit['figures_dir']}`（判定者Aの番号）")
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
        lines.append(_precision_group_row(stratum, block))
    lines.append("")
    lines.append(
        "Wilson 95%信頼区間。unsure は「除外」と「誤りとして数える」の両方を示す。"
        "区分別の表でも、件数が少ない区分を含めすべてに 95%区間を付ける。"
    )
    lines.append("")
    breakdowns = data["precision"].get("breakdowns", {})
    _emit_precision_breakdown(
        lines,
        "相手の `evidence` 別（`short_pet` のみ / それ以外 / 不明）",
        breakdowns.get("evidence", {}),
        data["precision"].get("evidence_legend"),
    )
    if str(data.get("type")) == "A3":
        _emit_precision_breakdown(
            lines,
            "`location`（A3）別",
            breakdowns.get("location", {}),
        )
    else:
        lines.append("### `location`（A3のみ）")
        lines.append("- この種別では location は使わない。")
        lines.append("")
    _emit_precision_breakdown(
        lines,
        "`signal_control` 別",
        breakdowns.get("signal_control", {}),
    )
    _emit_precision_breakdown(
        lines,
        "`outcome` 別",
        breakdowns.get("outcome", {}),
    )

    lines.append("## 再現率の推定")
    lines.append("")
    rec = data["recall"]
    core = rec.get("core") or {"recall_estimated": None, "recall_ci95": [None, None]}
    strata_keys = list(rec["strata"].keys())
    lines.append(
        "| 層 | 母集団 | 抽出 | 抽出率 | 陽性 | 点推定陽性率 | 事後中央値 [95%区間] | "
        "点推定陽性数 | 事後陽性数中央値 [95%区間] | 全数 | 1シーン制限 |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---|---:|---|---|---|")
    for stratum in strata_keys:
        row = rec["strata"][stratum]
        post_rate = row.get("posterior_rate_median")
        rate_ci = row.get("posterior_rate_ci95", [None, None])
        post_pos = row.get("posterior_positive_median")
        pos_ci = row.get("posterior_positive_ci95", [None, None])
        post_rate_text = (
            "—"
            if post_rate is None
            else f"{_pct(post_rate)} [{_pct(rate_ci[0])}, {_pct(rate_ci[1])}]"
        )
        post_pos_text = (
            "—"
            if post_pos is None
            else f"{_num(post_pos, 1)} [{_num(pos_ci[0], 1)}, {_num(pos_ci[1], 1)}]"
        )
        lines.append(
            f"| {stratum} | {row['population']} | {row['sampled']} | "
            f"{_pct(row['sampling_fraction'])} | {row['positives']} | "
            f"{_pct(row['positivity_rate'])} | {post_rate_text} | "
            f"{_num(row['estimated_positive'], 1)} | {post_pos_text} | "
            f"{'全数' if row.get('full_census') else '一部'} | "
            f"{'緩和' if row['scene_cap_relaxed'] else '1主体'} |"
        )
    lines.append("")
    lines.append(
        f"- 検出陽性の推定（点推定）: {_num(rec['detected_positives_estimated'], 1)} / "
        f"事後中央値 {_num(rec.get('detected_positives_posterior_median'), 1)} "
        f"{_ci(rec.get('detected_positives_posterior_ci95'), 'num')}"
    )
    lines.append(
        f"- 見逃し数の推定（点推定）: {_num(rec['missed_positives_estimated'], 1)} / "
        f"事後中央値 {_num(rec.get('missed_positives_posterior_median'), 1)} "
        f"{_ci(rec.get('missed_positives_posterior_ci95'), 'num')}"
    )
    lines.append(
        f"- `rand_rest` を除いた再現率（near と rand_likely に対する値）: "
        f"{_pct(core['recall_estimated'])} {_ci(core['recall_ci95'])}"
    )
    lines.append(
        f"- 再現率の推定（点推定、平滑化なし）: {_pct(rec['recall_estimated'])} / "
        f"事後中央値 {_pct(rec.get('recall_posterior_median'))} "
        f"{_ci(rec['recall_posterior_ci95'])}"
        f"（モンテカルロ {rec['bootstrap_replicates']} 回）"
    )
    zero = rec.get("zero_positive", {})
    z_strata = zero.get("strata", [])
    if z_strata:
        lines.append(
            f"- 陽性0件の層: {', '.join(z_strata)}。これらを0で確定させると再現率CIは "
            f"[{_pct(rec['recall_ci95'][0])}, {_pct(rec['recall_ci95'][1])}] → "
            f"[{_pct(zero['ci95_without_zero_positive_uncertainty'][0])}, "
            f"{_pct(zero['ci95_without_zero_positive_uncertainty'][1])}]"
            f"（上限の変化 {_num(zero.get('upper_bound_shift'), 4)}, "
            f"CI幅の縮み {_num(zero.get('ci_width_reduction'), 4)}）。"
        )
    else:
        lines.append("- 陽性0件の層: なし。")
    lines.append(f"- 方法: {rec['method']}")
    lines.append(f"- 注意: {rec['detected_denominator_note']}")
    lines.append(f"- **{rec['outside_population_note']}**")
    lines.append(f"- 注意: {rec['scene_cap_caveat']}")
    for warning in rec.get("warnings", []):
        lines.append(f"- 警告: {warning}")
    lines.append("")

    lines.append("### 層ごとの区間への寄与")
    lines.append("")
    lines.append(
        "| 層 | 陽性 | 不確実性を除いたCI上限 | 上限の変化 | 下限の変化 | "
        "不確実性を除いたCI幅 | CI幅の縮み | 陽性0件 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for stratum in strata_keys:
        row = rec["strata"][stratum]
        contrib = row.get("uncertainty_contribution", {})
        lines.append(
            f"| {stratum} | {row['positives']} | "
            f"{_pct(contrib.get('upper_bound_without_stratum_uncertainty'))} | "
            f"{_num(contrib.get('upper_bound_shift'), 4)} | "
            f"{_num(contrib.get('lower_bound_shift'), 4)} | "
            f"{_pct(contrib.get('ci_width_without_stratum_uncertainty'))} | "
            f"{_num(contrib.get('ci_width_reduction'), 4)} | "
            f"{'はい' if row.get('zero_positive') else 'いいえ'} |"
        )
    lines.append("")
    lines.append(
        "各層の事後不確実性だけを取り除き（その層を点推定で固定し）、他の層は同じ事後分布のまま"
        "再現率CIを再計算したときの変化。値が大きい層ほど、その層の不確実性が現在の区間を広げている。"
    )
    lines.append("")

    lines.append("### 層の件数を増やしたときの区間幅（感度）")
    lines.append("")
    delta = rec.get("sample_size_sensitivity_increase", SENSITIVITY_INCREASE)
    lines.append(
        f"各層の抽出数を {delta} 件（母集団が上限）増やし、陽性率を現在の点推定と同じと仮定した場合。"
    )
    lines.append("")
    lines.append(
        "| 層 | 現在の抽出 | 増加件数 | 増加後の抽出 | 現在のCI幅 | 増加後のCI幅 | CI幅の縮み |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for stratum in strata_keys:
        row = rec["strata"][stratum]
        sens = row.get("sample_size_sensitivity", {})
        cur_ci = rec["recall_ci95"]
        cur_width = (
            None
            if not cur_ci or cur_ci[0] is None or cur_ci[1] is None
            else float(cur_ci[1]) - float(cur_ci[0])
        )
        lines.append(
            f"| {stratum} | {row['sampled']} | {sens.get('increase_applied', 0)} | "
            f"{sens.get('projected_sampled', row['sampled'])} | {_pct(cur_width)} | "
            f"{_pct(sens.get('projected_width'))} | {_pct(sens.get('width_reduction'))} |"
        )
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

    lines.append("## 判定と検出器の食い違い（相手・outcome）")
    if not data.get("detector_discrepancies"):
        lines.append("- なし")
    else:
        for row in data["detector_discrepancies"]:
            lines.append(
                f"- `{row['item_id']}`（{row['stratum']}, scenario `{row['scenario_id']}`, "
                f"subject {row['subject_id']}）: mismatches={row['mismatches']} / "
                f"判定の相手={row['reported_opponents_track_ids']} / "
                f"検出器の相手={row['detector_opponents_track_ids']} / "
                f"判定のoutcome=`{row['outcome']}` / 検出器のoutcome={row['detector_outcomes']}"
            )
    lines.append("")

    lines.append("## 見逃し例（near/rand_likely/rand_rest で最終判定が yes）")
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
    "beta_posterior_summary",
    "cohen_kappa",
    "estimate_recall",
    "finite_population_factor",
    "format_score_markdown",
    "parse_audit_sheet",
    "score",
    "select_audit_items",
    "wilson_interval",
]
