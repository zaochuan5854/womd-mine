"""Blind detector evaluation: stratified sampling, blinded packs, scoring."""

from womomine.evaluate.checking import check_answer_sheet, parse_case_sheet
from womomine.evaluate.cli import build_parser, main
from womomine.evaluate.common import EvaluationPermissionError
from womomine.evaluate.pack import key_path, pack, pack_dir
from womomine.evaluate.population import (
    POPULATION_RULES,
    available_population_types,
    get_population_rule,
    register_population,
)
from womomine.evaluate.sampling import STRATA, sample, sample_manifest_path
from womomine.evaluate.scoring import (
    cohen_kappa,
    estimate_recall,
    score,
    select_audit_items,
    wilson_interval,
)

__all__ = [
    "EvaluationPermissionError",
    "POPULATION_RULES",
    "STRATA",
    "available_population_types",
    "build_parser",
    "check_answer_sheet",
    "cohen_kappa",
    "estimate_recall",
    "get_population_rule",
    "key_path",
    "main",
    "pack",
    "pack_dir",
    "parse_case_sheet",
    "register_population",
    "sample",
    "sample_manifest_path",
    "score",
    "select_audit_items",
    "wilson_interval",
]
