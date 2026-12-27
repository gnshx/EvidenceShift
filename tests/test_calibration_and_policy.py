"""Tests for abstention threshold selection, Clopper-Pearson bounds, and estimators."""

import math

import numpy as np

from evidenceshift.calibration.estimator import (
    METHOD_REGISTRY,
    adapt_label_shift_em,
    fit_and_predict_method,
)
from evidenceshift.calibration.policy import (
    clopper_pearson_upper,
    select_threshold_cal,
)
from evidenceshift.schemas import FeatureRecord
from evidenceshift.verification.features import ALL_FEATURES


def test_clopper_pearson_upper_edge_cases_and_monotonicity() -> None:
    assert clopper_pearson_upper(0, 0) == 1.0
    assert clopper_pearson_upper(5, 5) == 1.0
    assert clopper_pearson_upper(0, 100, delta=0.05) < 0.05
    assert clopper_pearson_upper(10, 100) > clopper_pearson_upper(5, 100)
    assert clopper_pearson_upper(2, 200) < clopper_pearson_upper(2, 20)


def test_select_threshold_cal_conservatism_and_unreachable_risk() -> None:
    probs = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99])
    y = np.array([0, 0, 0, 1, 1, 1, 1])

    emp = select_threshold_cal(probs, y, target_risk=0.05, mode="empirical")
    cp = select_threshold_cal(probs, y, target_risk=0.05, mode="clopper_pearson")
    cp_bonf = select_threshold_cal(
        probs, y, target_risk=0.05, mode="clopper_pearson", bonferroni_adjust=True
    )
    assert not emp.abstain_all
    assert emp.cal_risk == 0.0
    assert cp.threshold >= emp.threshold
    assert cp_bonf.threshold >= cp.threshold

    impossible = select_threshold_cal(
        np.array([0.5, 0.6]), np.array([0, 0]), target_risk=0.05, mode="empirical"
    )
    assert impossible.abstain_all
    assert math.isinf(impossible.threshold)


def _make_records(n: int, domain: str, with_gen: bool, seed: int) -> list[FeatureRecord]:
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        y = int(i % 2 == 0)
        base = 0.8 if y == 1 else 0.2
        feats = {f: 0.0 for f in ALL_FEATURES}
        feats.update(
            {
                "ret_top1": float(base * 3.0 + rng.normal(0, 0.2)),
                "ret_mean": float(base * 2.0 + rng.normal(0, 0.2)),
                "ret_gap": float(0.5 + rng.normal(0, 0.1)),
                "ret_n_docs": 3.0,
                "claim_entail_mean": float(np.clip(base + rng.normal(0, 0.1), 0, 1)),
                "claim_entail_min": float(np.clip(base - 0.1 + rng.normal(0, 0.1), 0, 1)),
                "claim_entail_frac_05": float(y),
                "claim_contra_max": float(np.clip(1.0 - base + rng.normal(0, 0.1), 0, 1)),
                "claim_neutral_mean": 0.1,
                "claim_nli_entropy_mean": 0.4,
                "lexical_overlap_ans_docs": float(np.clip(base + rng.normal(0, 0.1), 0, 1)),
                "has_gen_confidence": 1.0 if with_gen else 0.0,
                "gen_mean_logprob": float(-0.2 if y == 1 else -1.5) if with_gen else 0.0,
                "gen_min_logprob": float(-0.5 if y == 1 else -3.0) if with_gen else 0.0,
                "gen_mean_entropy": float(0.2 if y == 1 else 1.4) if with_gen else 0.0,
            }
        )
        recs.append(
            FeatureRecord(
                example_id=f"{domain}:{i}",
                group_id=f"{domain}:g{i}",
                dataset="synthetic",
                domain=domain,
                condition="normal",
                label_type="faithfulness",
                y_supported=y,
                provenance="unit_test_synthetic",
                features=feats,
                is_mock=True,
            )
        )
    return recs


def test_all_methods_run_and_flag_missing_gen_confidence() -> None:
    tr = _make_records(40, "src", with_gen=False, seed=1)
    ca = _make_records(20, "src", with_gen=False, seed=2)
    te = _make_records(20, "tgt", with_gen=False, seed=3)

    b2 = fit_and_predict_method("model_confidence", tr, ca, te)
    assert not b2.available
    assert "logprobs unavailable" in (b2.unavailable_reason or "")

    tr_g = _make_records(40, "src", with_gen=True, seed=1)
    ca_g = _make_records(20, "src", with_gen=True, seed=2)
    te_g = _make_records(20, "tgt", with_gen=True, seed=3)
    for method in METHOD_REGISTRY:
        est = fit_and_predict_method(method, tr_g, ca_g, te_g)
        assert est.available
        assert est.test_probs.shape == (20,)
        assert np.all((est.test_probs >= 0.0) & (est.test_probs <= 1.0))
        assert est.temperature > 0.0
        if method == "combined_monotone_logreg":
            assert est.coefficients is not None
            assert "n_claims" not in est.coefficients
            assert est.coefficients["claim_entail_mean"] >= 0.0
            assert est.coefficients["claim_entail_min"] >= 0.0
            assert est.coefficients["claim_contra_max"] <= 0.0
            assert est.coefficients["gen_mean_entropy"] <= 0.0


def test_adapt_label_shift_em_tracks_shifted_prior() -> None:
    rng = np.random.default_rng(0)
    # Sharp source posteriors with ~85% true positives under a 50% source prior
    probs = np.concatenate([rng.uniform(0.75, 0.98, 85), rng.uniform(0.02, 0.25, 15)])
    adapted, pi_t = adapt_label_shift_em(probs, source_prior=0.50)
    assert pi_t > 0.75
    assert float(adapted.mean()) > float(probs.mean())
