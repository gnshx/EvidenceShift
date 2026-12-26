"""End-to-end CPU evaluator running baselines B1-B5 and calibrated estimators M1-M4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from evidenceshift.calibration import AbstentionPolicy, fit_and_predict_method
from evidenceshift.schemas import FeatureRecord, SplitManifest
from evaluation.metrics import (
    compute_aurc,
    compute_brier,
    compute_e_aurc,
    compute_ece_mce,
    coverage_at_risk_oracle,
    evaluate_locked_threshold,
    paired_bootstrap_ci,
)


def load_feature_records(path: str | Path) -> List[FeatureRecord]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Feature JSONL not found: {p}")
    records: List[FeatureRecord] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(FeatureRecord.from_dict(json.loads(line)))
    return records


def _balance_by_domain(
    records: Sequence[FeatureRecord],
    seed: int = 42,
) -> List[FeatureRecord]:
    """Optional domain cap preventing a giant source domain (e.g., halueval) from dominating."""
    by_dom: Dict[str, List[FeatureRecord]] = {}
    for r in records:
        by_dom.setdefault(r.domain, []).append(r)
    if len(by_dom) <= 1:
        return list(records)
    cap = min(len(v) for v in by_dom.values())
    rng = np.random.default_rng(seed)
    out: List[FeatureRecord] = []
    for dom in sorted(by_dom.keys()):
        items = by_dom[dom]
        if len(items) > cap:
            idxs = rng.choice(len(items), size=cap, replace=False)
            out.extend(items[i] for i in sorted(idxs))
        else:
            out.extend(items)
    return out


def evaluate_split_manifest(
    records: Sequence[FeatureRecord],
    manifest: SplitManifest,
    methods: Sequence[str],
    target_risk_alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
    n_bootstrap: int = 500,
    n_ece_bins: int = 10,
    balance_source_domains: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all requested methods on one locked ``SplitManifest``."""
    by_id = {r.example_id: r for r in records}
    train_recs = [by_id[eid] for eid in manifest.train_ids]
    cal_recs = [by_id[eid] for eid in manifest.cal_ids]
    test_recs = [by_id[eid] for eid in manifest.test_ids]

    if balance_source_domains:
        train_recs = _balance_by_domain(train_recs, seed=seed)

    cal_y = np.asarray([r.y_supported for r in cal_recs], dtype=np.int64)
    test_y = np.asarray([r.y_supported for r in test_recs], dtype=np.int64)

    result: Dict[str, Any] = {
        "split_mode": manifest.split_mode,
        "test_domain": manifest.test_domain,
        "manifest_sha256": manifest.manifest_sha256,
        "n_train": len(train_recs),
        "n_cal": len(cal_recs),
        "n_test": len(test_recs),
        "cal_positive_rate": float(cal_y.mean()) if len(cal_y) else None,
        "test_positive_rate": float(test_y.mean()) if len(test_y) else None,
        "balance_source_domains": balance_source_domains,
        "is_mock": any(r.is_mock for r in test_recs),
        "mean_latency_ms": {
            "retrieval": float(np.mean([r.retrieval_latency_ms for r in test_recs])),
            "generation": float(np.mean([r.generation_latency_ms for r in test_recs])),
            "verification": float(np.mean([r.verification_latency_ms for r in test_recs])),
        },
        "methods": {},
    }

    for method in methods:
        est = fit_and_predict_method(
            method=method,
            train_records=train_recs,
            cal_records=cal_recs,
            test_records=test_recs,
            seed=seed,
        )
        if not est.available:
            result["methods"][method] = {
                "available": False,
                "reason": est.unavailable_reason,
            }
            continue

        aurc, aurc_lo, aurc_hi = paired_bootstrap_ci(
            compute_aurc, est.test_probs, test_y, n_bootstrap=n_bootstrap, seed=seed
        )
        e_aurc, e_lo, e_hi = paired_bootstrap_ci(
            compute_e_aurc, est.test_probs, test_y, n_bootstrap=n_bootstrap, seed=seed
        )
        cal_err = compute_ece_mce(est.test_probs, test_y, n_bins=n_ece_bins)
        brier = compute_brier(est.test_probs, test_y)

        risk_reports = {}
        for alpha in target_risk_alphas:
            policy = AbstentionPolicy.fit(
                cal_probs=est.cal_probs,
                cal_y=cal_y,
                target_risk=float(alpha),
                mode=est.policy_mode,  # type: ignore[arg-type]
            )
            locked = evaluate_locked_threshold(
                scores=est.test_probs,
                y_true=test_y,
                threshold=policy.decision.threshold,
                target_risk=float(alpha),
            )
            risk_reports[f"{alpha:.2f}"] = {
                "cal_threshold": policy.decision.threshold,
                "cal_coverage": policy.decision.cal_coverage,
                "cal_risk": policy.decision.cal_risk,
                "cal_abstain_all": policy.decision.abstain_all,
                "test_locked": locked,
                "test_oracle_coverage": coverage_at_risk_oracle(
                    est.test_probs, test_y, target_risk=float(alpha)
                ),
            }

        result["methods"][method] = {
            "available": True,
            "generator_confidence_present": est.generator_confidence_present,
            "temperature": est.temperature,
            "policy_mode": est.policy_mode,
            "answer_accuracy_full": float(test_y.mean()),
            "aurc": aurc,
            "aurc_ci95": [aurc_lo, aurc_hi],
            "e_aurc": e_aurc,
            "e_aurc_ci95": [e_lo, e_hi],
            "ece": cal_err["ece"],
            "mce": cal_err["mce"],
            "brier": brier,
            "by_target_risk": risk_reports,
            "coefficients": est.coefficients,
        }

    return result
