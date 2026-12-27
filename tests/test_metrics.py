"""Tests for selective prediction, calibration, and bootstrap metrics."""

import math

import numpy as np

from evaluation.metrics import (
    compute_aurc,
    compute_aurc_oracle,
    compute_brier,
    compute_e_aurc,
    compute_ece_mce,
    compute_risk_coverage_curve,
    evaluate_locked_threshold,
    paired_bootstrap_ci,
    paired_group_bootstrap_ci,
)


def test_risk_coverage_curve_is_tie_invariant() -> None:
    scores = np.array([0.8, 0.5, 0.5, 0.5, 0.2])
    y = np.array([1, 1, 0, 1, 0])
    c1, r1, t1 = compute_risk_coverage_curve(scores, y)
    perm = np.array([3, 1, 4, 2, 0])
    c2, r2, t2 = compute_risk_coverage_curve(scores[perm], y[perm])
    assert np.allclose(c1, c2)
    assert np.allclose(r1, r2)
    assert np.allclose(t1, t2)


def test_aurc_ordering_and_e_aurc() -> None:
    y = np.array([1, 1, 1, 0, 0])
    oracle = compute_aurc_oracle(y)
    good = compute_aurc(np.array([0.9, 0.8, 0.7, 0.3, 0.1]), y)
    bad = compute_aurc(np.array([0.1, 0.2, 0.3, 0.8, 0.9]), y)
    constant = compute_aurc(np.ones_like(y, dtype=float), y)
    assert oracle == pytest_approx(good)
    assert constant == pytest_approx(0.4)
    assert oracle < constant < bad
    assert compute_e_aurc(np.array([0.9, 0.8, 0.7, 0.3, 0.1]), y) == pytest_approx(0.0)


def pytest_approx(val: float, tol: float = 1e-9) -> float:
    class _Approx:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, (int, float)) and abs(float(other) - val) <= tol

    return _Approx()  # type: ignore[return-value]


def test_ece_brier_zero_coverage_and_bootstrap() -> None:
    assert compute_ece_mce(np.array([1.0, 0.0]), np.array([1, 0]))["ece"] == 0.0
    assert compute_ece_mce(np.array([0.0, 1.0]), np.array([1, 0]))["ece"] == 1.0
    assert compute_brier(np.array([0.5, 0.5]), np.array([1, 0])) == 0.25

    zero_cov = evaluate_locked_threshold(np.array([0.2, 0.3]), np.array([1, 0]), threshold=0.9, target_risk=0.1)
    assert zero_cov["coverage"] == 0.0
    assert math.isnan(zero_cov["risk"])
    assert math.isnan(zero_cov["risk_violation"])

    pt, lo, hi = paired_bootstrap_ci(
        compute_aurc, np.array([0.9, 0.7, 0.4, 0.1]), np.array([1, 1, 0, 0]), n_bootstrap=100, seed=0
    )
    assert lo <= pt <= hi

    gpt, glo, ghi = paired_group_bootstrap_ci(
        compute_aurc,
        np.array([0.9, 0.85, 0.7, 0.65, 0.4, 0.35, 0.1, 0.05]),
        np.array([1, 1, 1, 1, 0, 0, 0, 0]),
        groups=["a", "a", "b", "b", "c", "c", "d", "d"],
        n_bootstrap=100,
        seed=0,
    )
    assert glo <= gpt <= ghi
