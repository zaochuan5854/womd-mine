"""Blind detector evaluation: stratified sampling, blinded packs, scoring."""

from womomine.evaluate.checking import check_answer_sheet, parse_case_sheet
from womomine.evaluate.cli import build_parser, main
from womomine.evaluate.common import EvaluationPermissionError
from womomine.evaluate.pack import key_path, pack, pack_dir
from womomine.evaluate.population import (
    LIKELY_RULES,
    POPULATION_RULES,
    available_likely_types,
    available_population_types,
    get_likely_rule,
    get_population_rule,
    register_likely,
    register_population,
)
from womomine.evaluate.sampling import STRATA, sample, sample_manifest_path
from womomine.evaluate.scoring import (
    beta_posterior_summary,
    cohen_kappa,
    estimate_recall,
    finite_population_factor,
    score,
    select_audit_items,
    wilson_interval,
)

__all__ = [
    "EvaluationPermissionError",
    "LIKELY_RULES",
    "POPULATION_RULES",
    "STRATA",
    "available_likely_types",
    "available_population_types",
    "beta_posterior_summary",
    "build_parser",
    "check_answer_sheet",
    "cohen_kappa",
    "estimate_recall",
    "finite_population_factor",
    "get_likely_rule",
    "get_population_rule",
    "key_path",
    "main",
    "pack",
    "pack_dir",
    "parse_case_sheet",
    "register_likely",
    "register_population",
    "sample",
    "sample_manifest_path",
    "score",
    "select_audit_items",
    "wilson_interval",
]
