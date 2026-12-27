"""Tie-invariant selective prediction metrics, calibration errors, and bootstrap CIs."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

import numpy as np


def compute_risk_coverage_curve(
    scores: np.ndarray,
    y_true: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact tie-grouped empirical Risk-Coverage curve.

    Returns ``(coverages, risks, thresholds)`` ordered from lowest coverage
    (strictest threshold) to coverage ``1.0`` (answer everything).
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if s.shape[0] != y.shape[0] or s.ndim != 1 or len(s) == 0:
        raise ValueError("scores and y_true must be non-empty 1D arrays of equal length")

    n = float(len(y))
    # Sort descending by score; group identical scores so ties never affect order
    uniq_desc = np.unique(s)[::-1]
    coverages: List[float] = []
    risks: List[float] = []
    thresholds: List[float] = []

    for tau in uniq_desc:
        mask = s >= tau
        n_ans = float(mask.sum())
        n_err = float((y[mask] == 0).sum())
        coverages.append(n_ans / n)
        risks.append(n_err / n_ans)
        thresholds.append(float(tau))

    return (
        np.asarray(coverages, dtype=np.float64),
        np.asarray(risks, dtype=np.float64),
        np.asarray(thresholds, dtype=np.float64),
    )


def compute_aurc(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Compute exact, tie-invariant expected discrete AURC (lower is better).

    Uses an O(N log N) sort + tie-block prefix sum. For each tied score block
    (size m, errors e) following c0 prior items with e0 errors, linearity of
    expectation over all m! intra-block orderings yields exact risk
    E[r_{c0+j}] = (e0 + j * e / m) / (c0 + j). This guarantees:
      - AURC(constant score) == overall error rate
      - AURC(oracle) == AURC(any strictly separating perfect ranking)
      - Complete invariance to input row ordering on tied scores
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if s.shape[0] != y.shape[0] or s.ndim != 1 or len(s) == 0:
        raise ValueError("scores and y_true must be non-empty 1D arrays of equal length")

    n = len(y)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    err_sorted = (y[order] == 0).astype(np.float64)

    # Identify contiguous tied-score blocks
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, n))

    # Cumulative errors before each item, interpolated linearly across tied blocks
    block_err = np.add.reduceat(err_sorted, starts)
    block_rate = block_err / counts
    prefix_err = np.cumsum(block_err) - block_err

    ranks = np.arange(1, n + 1, dtype=np.float64)
    j = ranks - np.repeat(starts, counts)  # 1..m within each block
    expected_cum_err = np.repeat(prefix_err, counts) + j * np.repeat(block_rate, counts)
    return float(np.mean(expected_cum_err / ranks))


def compute_aurc_oracle(y_true: np.ndarray) -> float:
    """Lower-bound AURC achieved by perfectly ranking all correct items before errors."""
    y = np.asarray(y_true, dtype=np.float64)
    return compute_aurc(y, y)


def compute_e_aurc(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Excess AURC = AURC - AURC_oracle (0.0 for perfect ranking)."""
    return max(0.0, compute_aurc(scores, y_true) - compute_aurc_oracle(y_true))


def compute_ece_mce(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute equal-width Expected Calibration Error (ECE) and Maximum Calibration Error."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    if len(p) == 0 or len(p) != len(y):
        raise ValueError("probs and y_true must be non-empty arrays of equal length")
    p = np.clip(p, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = float(len(p))
    ece = 0.0
    mce = 0.0

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            gap = abs(float(y[mask].mean()) - float(p[mask].mean()))
            ece += (cnt / n) * gap
            mce = max(mce, gap)

    return {"ece": float(ece), "mce": float(mce)}


def compute_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Brier score (mean squared probability error; lower is better)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def coverage_at_risk_oracle(
    scores: np.ndarray,
    y_true: np.ndarray,
    target_risk: float,
) -> float:
    """Maximum coverage on ``y_true`` with realized risk <= ``target_risk`` (oracle diagnostic)."""
    cov, risk, _ = compute_risk_coverage_curve(scores, y_true)
    feasible = cov[risk <= target_risk]
    return float(feasible.max()) if len(feasible) > 0 else 0.0


def evaluate_locked_threshold(
    scores: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    target_risk: float,
) -> Dict[str, float]:
    """Evaluate a calibration-locked threshold ``tau`` without peeking at test labels."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    mask = s >= threshold
    n_total = len(y)
    n_ans = int(mask.sum())
    cov = n_ans / n_total if n_total else 0.0
    if n_ans == 0:
        return {
            "coverage": 0.0,
            "n_answered": 0,
            "risk": math.nan,
            "selective_accuracy": math.nan,
            "risk_violation": math.nan,
            "target_risk": float(target_risk),
            "threshold": float(threshold),
        }
    risk = float((y[mask] == 0).sum() / n_ans)
    return {
        "coverage": float(cov),
        "n_answered": n_ans,
        "risk": risk,
        "selective_accuracy": 1.0 - risk,
        "risk_violation": risk - float(target_risk),
        "target_risk": float(target_risk),
        "threshold": float(threshold),
    }


def paired_bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    scores: np.ndarray,
    y_true: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute ``(point_estimate, low, high)`` percentile bootstrap CI."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    point = float(metric_fn(s, y))
    if n_bootstrap <= 0 or len(y) < 2:
        return point, point, point

    rng = np.random.default_rng(seed)
    n = len(y)
    samples = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        samples[b] = float(metric_fn(s[idx], y[idx]))

    alpha = (1.0 - ci) / 2.0
    lo = float(np.nanpercentile(samples, 100.0 * alpha))
    hi = float(np.nanpercentile(samples, 100.0 * (1.0 - alpha)))
    return point, lo, hi


def paired_group_bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    scores: np.ndarray,
    y_true: np.ndarray,
    groups: List[str] | np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Cluster/group-level percentile bootstrap CI resampling whole ``groups`` with replacement.

    Use this instead of row-level ``paired_bootstrap_ci`` whenever multiple examples
    share a source document, article, or question to avoid understating uncertainty.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    g = np.asarray(groups)
    if s.shape[0] != y.shape[0] or g.shape[0] != y.shape[0]:
        raise ValueError("scores, y_true, and groups must have equal length")

    point = float(metric_fn(s, y))
    uniq_groups = np.unique(g)
    if n_bootstrap <= 0 or len(uniq_groups) < 2:
        return point, point, point

    # Precompute index slices per cluster for fast resampling
    group_indices = [np.flatnonzero(g == ug) for ug in uniq_groups]
    rng = np.random.default_rng(seed)
    n_g = len(group_indices)
    samples = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        chosen = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([group_indices[c] for c in chosen])
        samples[b] = float(metric_fn(s[idx], y[idx]))

    alpha = (1.0 - ci) / 2.0
    lo = float(np.nanpercentile(samples, 100.0 * alpha))
    hi = float(np.nanpercentile(samples, 100.0 * (1.0 - alpha)))
    return point, lo, hi
