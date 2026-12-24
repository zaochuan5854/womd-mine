"""Validation of rater answer sheets (``score --check-only``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PRESENT_VALUES = ("yes", "no", "unsure")
OUTCOMES = ("yielded", "went_first", "aborted", "unresolved")
REJECT_REASONS = (
    "no_maneuver",
    "no_conflict",
    "no_influence",
    "signal",
    "leader_only",
    "other_type",
    "data_error",
)
REQUIRED_FIELDS = (
    "case",
    "type",
    "present",
    "opponents",
    "outcome",
    "evidence",
    "reject_reason",
)


def normalize_case_number(value: Any, expected: dict[str, Any]) -> str:
    if isinstance(value, bool):
        return str(value)
    s = str(value).strip()
    if s in expected:
        return s
    if s.isdigit() and expected:
        width = max(len(k) for k in expected)
        s2 = s.zfill(width)
        if s2 in expected:
            return s2
    return s


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_answer_row(
    row: dict[str, Any],
    item: dict[str, Any],
    *,
    case_label: str,
    require_evidence: bool = True,
) -> list[str]:
    errors: list[str] = []
    prefix = f"{case_label}: "
    for field in REQUIRED_FIELDS:
        if field not in row:
            errors.append(prefix + f"missing field {field!r}")
    present = row.get("present")
    present_valid = present in PRESENT_VALUES
    if not present_valid:
        errors.append(
            prefix + f"invalid present {present!r}; expected one of {PRESENT_VALUES}"
        )
    expected_type = item.get("type")
    if "type" in row and expected_type is not None and str(row.get("type")) != str(expected_type):
        errors.append(prefix + f"type {row.get('type')!r} does not match expected {expected_type!r}")

    allowed_numbers = {
        int(o["number"]) for o in item.get("display_opponents", []) if "number" in o
    }
    opponents = row.get("opponents")
    if "opponents" in row:
        if not isinstance(opponents, list):
            errors.append(prefix + f"opponents must be a list, got {type(opponents).__name__}")
        else:
            seen: set[int] = set()
            for value in opponents:
                if not _is_int(value):
                    errors.append(prefix + f"opponent display number must be an integer, got {value!r}")
                    continue
                if int(value) in seen:
                    errors.append(prefix + f"duplicate opponent display number {value}")
                seen.add(int(value))
                if int(value) not in allowed_numbers:
                    errors.append(
                        prefix
                        + f"opponent display number {value} out of range 1..{len(allowed_numbers)}"
                    )
            if present == "yes" and len(opponents) == 0:
                errors.append(prefix + "present is 'yes' but opponents is empty")

    outcome = row.get("outcome")
    if outcome is not None and outcome not in OUTCOMES:
        errors.append(prefix + f"invalid outcome {outcome!r}; expected one of {OUTCOMES} or null")

    evidence = row.get("evidence")
    if "evidence" in row:
        if not isinstance(evidence, str):
            errors.append(prefix + f"evidence must be a string, got {type(evidence).__name__}")
        elif require_evidence and present_valid and not evidence.strip():
            errors.append(prefix + "evidence is empty")

    reject_reason = row.get("reject_reason")
    if present == "no":
        if reject_reason not in REJECT_REASONS:
            errors.append(
                prefix
                + f"present is 'no' but reject_reason {reject_reason!r} is not a valid reason"
            )
    elif present_valid:
        if reject_reason is not None:
            errors.append(prefix + f"reject_reason must be null when present is {present!r}")
    elif "reject_reason" in row and reject_reason is not None and reject_reason not in REJECT_REASONS:
        errors.append(prefix + f"invalid reject_reason {reject_reason!r}")
    return errors


def parse_case_sheet(
    path: str | Path,
    key: dict[str, Any],
    rater: str,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Read and check one rater's JSONL answer sheet.

    Returns ``(answers_by_case, errors)``.  ``answers_by_case`` only contains
    rows that parsed and had a known case number.
    """
    sheet_path = Path(path)
    errors: list[str] = []
    expected_map = key.get("raters", {}).get(rater, {}).get("case_to_item_id", {})
    if not isinstance(expected_map, dict) or not expected_map:
        return {}, [f"key has no case map for rater {rater!r}"]
    if not sheet_path.exists():
        return {}, [f"answer sheet not found: {sheet_path}"]
    rows: list[tuple[int, Any]] = []
    with sheet_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_no}: invalid JSON: {exc}")
                continue
            if not isinstance(value, dict):
                errors.append(f"line {line_no}: JSON line must be an object")
                continue
            rows.append((line_no, value))

    answers: dict[str, dict[str, Any]] = {}
    for line_no, row in rows:
        if "case" not in row:
            errors.append(f"line {line_no}: missing field 'case'")
            continue
        case = normalize_case_number(row.get("case"), expected_map)
        if case not in expected_map:
            errors.append(f"line {line_no}: unknown case {row.get('case')!r}")
            continue
        if case in answers:
            errors.append(f"line {line_no}: duplicate case {case}")
            continue
        item_id = expected_map[case]
        item = key.get("items", {}).get(item_id)
        if not isinstance(item, dict):
            errors.append(f"line {line_no}: key has no item {item_id!r}")
            continue
        errors.extend(
            validate_answer_row(
                row,
                item,
                case_label=f"case {case} (line {line_no})",
            )
        )
        normalised = dict(row)
        normalised["case"] = case
        answers[case] = normalised

    for case in sorted(expected_map):
        if case not in answers:
            errors.append(f"missing case {case}")
    return answers, errors


def check_answer_sheet(
    path: str | Path, key: dict[str, Any], rater: str
) -> list[str]:
    _, errors = parse_case_sheet(path, key, rater)
    return errors


__all__ = [
    "OUTCOMES",
    "PRESENT_VALUES",
    "REJECT_REASONS",
    "REQUIRED_FIELDS",
    "check_answer_sheet",
    "normalize_case_number",
    "parse_case_sheet",
    "validate_answer_row",
]
