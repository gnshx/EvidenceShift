"""Abstention policy with threshold selection strictly confined to the calibration split."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy.stats import beta as beta_dist

PolicyMode = Literal["empirical", "clopper_pearson"]


def clopper_pearson_upper(n_errors: int, n_total: int, delta: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson (1 - delta) upper bound on binomial error rate."""
    if n_total <= 0:
        return 1.0
    if n_errors >= n_total:
        return 1.0
    if n_errors < 0:
        raise ValueError("n_errors must be non-negative")
    return float(beta_dist.ppf(1.0 - delta, n_errors + 1, n_total - n_errors))


@dataclass(frozen=True)
class AbstentionDecision:
    """Selected abstention threshold and calibration diagnostics."""

    threshold: float
    target_risk: float
    mode: PolicyMode
    cal_coverage: float
    cal_risk: float
    cal_risk_upper: Optional[float]
    cal_n_answered: int
    cal_n_total: int
    abstain_all: bool = False


def select_threshold_cal(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    target_risk: float = 0.10,
    mode: PolicyMode = "empirical",
    delta: float = 0.05,
    min_answered: int = 1,
    bonferroni_adjust: bool = False,
) -> AbstentionDecision:
    """Choose the lowest threshold ``tau`` (highest coverage) meeting target risk on ``cal``.

    If no threshold achieves the target risk bound, returns ``threshold = inf``
    and ``abstain_all = True`` rather than silently selecting an unsafe cutoff.

    Important statistical note: when ``mode="clopper_pearson"`` and
    ``bonferroni_adjust=False`` (default), the bound is *pointwise* at each
    candidate threshold and does **not** provide a simultaneous finite-sample
    risk guarantee after searching over multiple candidate thresholds. Set
    ``bonferroni_adjust=True`` to divide ``delta`` by the number of candidate
    thresholds (conservative simultaneous control on IID data), or evaluate the
    selected threshold on an independent certification split. Neither approach
    guarantees risk control under distribution or domain shift.
    """
    probs = np.asarray(cal_probs, dtype=np.float64)
    y = np.asarray(cal_y, dtype=np.int64)
    if probs.shape[0] != y.shape[0] or probs.ndim != 1:
        raise ValueError("cal_probs and cal_y must be 1D arrays of equal length")
    if not (0.0 <= target_risk <= 1.0):
        raise ValueError(f"target_risk must be in [0, 1], got {target_risk}")
    n_total = int(len(y))
    if n_total == 0:
        return AbstentionDecision(
            threshold=float("inf"),
            target_risk=target_risk,
            mode=mode,
            cal_coverage=0.0,
            cal_risk=math.nan,
            cal_risk_upper=1.0,
            cal_n_answered=0,
            cal_n_total=0,
            abstain_all=True,
        )

    # Sweep unique candidate thresholds from lowest (max coverage) to highest (strictest)
    candidates = np.unique(probs)
    eff_delta = float(delta) / max(1, len(candidates)) if bonferroni_adjust else float(delta)
    for tau in candidates:
        mask = probs >= tau
        n_ans = int(mask.sum())
        if n_ans < min_answered:
            continue
        n_err = int((y[mask] == 0).sum())
        emp_risk = n_err / n_ans
        if mode == "empirical":
            if emp_risk <= target_risk:
                return AbstentionDecision(
                    threshold=float(tau),
                    target_risk=target_risk,
                    mode=mode,
                    cal_coverage=n_ans / n_total,
                    cal_risk=emp_risk,
                    cal_risk_upper=None,
                    cal_n_answered=n_ans,
                    cal_n_total=n_total,
                    abstain_all=False,
                )
        elif mode == "clopper_pearson":
            upper = clopper_pearson_upper(n_err, n_ans, delta=eff_delta)
            if upper <= target_risk:
                return AbstentionDecision(
                    threshold=float(tau),
                    target_risk=target_risk,
                    mode=mode,
                    cal_coverage=n_ans / n_total,
                    cal_risk=emp_risk,
                    cal_risk_upper=upper,
                    cal_n_answered=n_ans,
                    cal_n_total=n_total,
                    abstain_all=False,
                )
        else:
            raise ValueError(f"Unknown policy mode: {mode!r}")

    return AbstentionDecision(
        threshold=float("inf"),
        target_risk=target_risk,
        mode=mode,
        cal_coverage=0.0,
        cal_risk=math.nan,
        cal_risk_upper=1.0,
        cal_n_answered=0,
        cal_n_total=n_total,
        abstain_all=True,
    )


class AbstentionPolicy:
    """Applies a locked calibration threshold to answer (1) or abstain (0)."""

    def __init__(self, decision: AbstentionDecision) -> None:
        self.decision = decision

    @classmethod
    def fit(
        cls,
        cal_probs: np.ndarray,
        cal_y: np.ndarray,
        target_risk: float = 0.10,
        mode: PolicyMode = "empirical",
        delta: float = 0.05,
        min_answered: int = 1,
        bonferroni_adjust: bool = False,
    ) -> "AbstentionPolicy":
        return cls(
            select_threshold_cal(
                cal_probs=cal_probs,
                cal_y=cal_y,
                target_risk=target_risk,
                mode=mode,
                delta=delta,
                min_answered=min_answered,
                bonferroni_adjust=bonferroni_adjust,
            )
        )

    def decide(self, probs: np.ndarray) -> np.ndarray:
        arr = np.asarray(probs, dtype=np.float64)
        return (arr >= self.decision.threshold).astype(np.int64)
