"""Selective prediction, calibration, and cross-domain drift evaluation framework."""

from evaluation.metrics import (
    compute_aurc,
    compute_aurc_oracle,
    compute_brier,
    compute_e_aurc,
    compute_ece_mce,
    compute_risk_coverage_curve,
    coverage_at_risk_oracle,
    evaluate_locked_threshold,
    paired_bootstrap_ci,
)
from evaluation.runner import evaluate_split_manifest, load_feature_records

__all__ = [
    "compute_aurc",
    "compute_aurc_oracle",
    "compute_brier",
    "compute_e_aurc",
    "compute_ece_mce",
    "compute_risk_coverage_curve",
    "coverage_at_risk_oracle",
    "evaluate_locked_threshold",
    "paired_bootstrap_ci",
    "evaluate_split_manifest",
    "load_feature_records",
]
