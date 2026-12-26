"""Baselines (B1-B5) and combined calibrated estimators (M1-M4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evidenceshift.schemas import FeatureRecord
from evidenceshift.verification.features import ALL_FEATURES, SURERAG_FEATURES

# Evidence-semantic monotonicity signs (+1 = higher supports answer, -1 = higher signals risk,
# 0 = excluded domain-prior / document-count shortcut). Fixed a priori from domain physics.
MONOTONE_SIGN_MAP: Dict[str, int] = {
    "ret_top1": 1,
    "ret_mean": 1,
    "ret_gap": 1,
    "ret_empty": -1,
    "ret_n_docs": 0,
    "claim_entail_mean": 1,
    "claim_entail_min": 1,
    "claim_entail_frac_05": 1,
    "claim_margin_mean": 1,
    "claim_contra_max": -1,
    "claim_contra_mean": -1,
    "claim_contra_frac_05": -1,
    "cross_doc_contra_max": -1,
    "cross_doc_contra_mean": -1,
    "claim_neutral_mean": -1,
    "claim_neutral_max": -1,
    "claim_nli_entropy_mean": -1,
    "lexical_overlap_q_docs": 1,
    "lexical_overlap_ans_docs": 1,
    "n_claims": 0,
    "gen_mean_logprob": 1,
    "gen_min_logprob": 1,
    "gen_std_logprob": -1,
    "gen_mean_entropy": -1,
    "gen_max_entropy": -1,
    "gen_has_refusal_cue": -1,
}

METHOD_REGISTRY: Tuple[str, ...] = (
    "always_answer",
    "model_confidence",
    "retrieval_score",
    "evidence_verification",
    "surerag_set_baseline",
    "combined_logreg",
    "combined_logreg_temp",
    "combined_logreg_zshift",
    "combined_monotone_logreg",
    "combined_monotone_em",
    "combined_conformal_risk",
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p: np.ndarray) -> np.ndarray:
    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def fit_temperature(cal_logits: np.ndarray, cal_y: np.ndarray) -> float:
    """Fit scalar temperature ``T > 0`` minimizing binary NLL strictly on ``cal``."""
    logits = np.asarray(cal_logits, dtype=np.float64)
    y = np.asarray(cal_y, dtype=np.float64)
    if len(logits) < 4 or len(np.unique(y)) < 2:
        return 1.0

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        p = _sigmoid(logits / t)
        eps = 1e-12
        return float(-np.mean(y * np.log(np.clip(p, eps, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, eps, 1.0))))

    res = minimize_scalar(nll, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    return float(np.exp(res.x)) if res.success else 1.0


def _records_to_matrix(
    records: Sequence[FeatureRecord],
    feature_names: Sequence[str],
) -> np.ndarray:
    mat = np.zeros((len(records), len(feature_names)), dtype=np.float64)
    for i, rec in enumerate(records):
        for j, name in enumerate(feature_names):
            mat[i, j] = float(rec.features.get(name, 0.0))
    return mat


def _per_domain_zscore(
    records: Sequence[FeatureRecord],
    matrix: np.ndarray,
    fallback_mean: np.ndarray,
    fallback_std: np.ndarray,
) -> np.ndarray:
    """Standardize features within each domain using *unlabeled* feature stats only.

    Small domains (<5 rows) fall back to source-domain mean/std to avoid noisy division.
    """
    out = np.empty_like(matrix, dtype=np.float64)
    by_dom: Dict[str, List[int]] = {}
    for i, r in enumerate(records):
        by_dom.setdefault(r.domain, []).append(i)
    for dom, idxs in by_dom.items():
        sub = matrix[idxs]
        if len(idxs) >= 5:
            mu = sub.mean(axis=0)
            sd = sub.std(axis=0)
            sd = np.where(sd < 1e-8, 1.0, sd)
        else:
            mu = fallback_mean
            sd = fallback_std
        out[idxs] = (sub - mu) / sd
    return out


def fit_monotone_logreg(
    X: np.ndarray,
    y: np.ndarray,
    signs: Sequence[int],
    lam: float = 1.0,
) -> Tuple[float, np.ndarray]:
    """Fit L2-regularized logistic regression with sign-constrained coefficients.

    Prevents multicollinearity sign flips (e.g., entail_min < 0 opposing entail_mean > 0)
    that break zero-shot cross-domain transfer.
    """
    n, d = X.shape
    yf = y.astype(np.float64)
    bounds = [(-10.0, 10.0)] + [
        (0.0, None) if s > 0 else (None, 0.0) for s in signs
    ]

    def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        b, w = params[0], params[1:]
        z = np.clip(X @ w + b, -40.0, 40.0)
        p = _sigmoid(z)
        eps = 1e-12
        nll = -np.mean(
            yf * np.log(np.clip(p, eps, 1.0))
            + (1.0 - yf) * np.log(np.clip(1.0 - p, eps, 1.0))
        )
        reg = 0.5 * lam * float(np.sum(w * w)) / n
        diff = (p - yf) / n
        gb = float(np.sum(diff))
        gw = X.T @ diff + (lam / n) * w
        return float(nll + reg), np.concatenate(([gb], gw))

    res = minimize(
        loss_and_grad,
        np.zeros(d + 1, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    return float(res.x[0]), res.x[1:].astype(np.float64)


def adapt_label_shift_em(
    probs: np.ndarray,
    source_prior: float,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, float]:
    """Unsupervised EM label-shift adaptation (Saerens, Latinne & Decaestecker, 2002).

    Reweights calibrated source posteriors ``P_s(y=1|x)`` to match an estimated
    target class prior ``pi_t`` using *no* target labels.
    """
    eps = 1e-6
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    pi_s = float(np.clip(source_prior, eps, 1.0 - eps))
    if len(p) < 10:
        return p, pi_s

    pi_t = pi_s
    for _ in range(max_iter):
        num = (pi_t / pi_s) * p
        den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - p)
        q = np.clip(num / np.maximum(den, eps), eps, 1.0 - eps)
        pi_new = float(np.clip(q.mean(), eps, 1.0 - eps))
        if abs(pi_new - pi_t) < tol:
            pi_t = pi_new
            break
        pi_t = pi_new

    num = (pi_t / pi_s) * p
    den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - p)
    return np.clip(num / np.maximum(den, eps), 0.0, 1.0), pi_t


def _select_active_features(
    method: str,
    train_records: Sequence[FeatureRecord],
) -> Tuple[List[str], bool]:
    has_gen = any(r.features.get("has_gen_confidence", 0.0) > 0.5 for r in train_records)
    has_ret = any(r.features.get("ret_n_docs", 0.0) > 0.0 and r.features.get("ret_top1", 0.0) != 0.0 for r in train_records)

    if method == "always_answer":
        return [], has_gen
    if method == "model_confidence":
        if not has_gen:
            return [], False
        return ["gen_mean_logprob", "gen_min_logprob", "gen_mean_entropy"], True
    if method == "retrieval_score":
        if not has_ret:
            return [], has_gen
        return ["ret_top1"], has_gen
    if method == "evidence_verification":
        return ["claim_entail_mean", "claim_entail_min"], has_gen
    if method == "surerag_set_baseline":
        return list(SURERAG_FEATURES), has_gen
    if method in ("combined_monotone_logreg", "combined_monotone_em"):
        feats = [f for f in ALL_FEATURES if MONOTONE_SIGN_MAP.get(f, 0) != 0]
        if not has_gen:
            feats = [
                f for f in feats if not f.startswith("gen_") or f == "gen_has_refusal_cue"
            ]
        return feats, has_gen
    if method in (
        "combined_logreg",
        "combined_logreg_temp",
        "combined_logreg_zshift",
        "combined_conformal_risk",
    ):
        feats = list(ALL_FEATURES)
        if not has_gen:
            feats = [
                f for f in feats if not f.startswith("gen_") or f == "gen_has_refusal_cue"
            ]
        return feats, has_gen
    raise ValueError(f"Unknown method: {method!r}")


@dataclass
class FittedEstimator:
    """Result of fitting one method strictly on ``train`` (+ ``T`` on ``cal`` if enabled)."""

    method: str
    available: bool
    feature_names: List[str]
    cal_probs: np.ndarray
    test_probs: np.ndarray
    temperature: float = 1.0
    policy_mode: str = "empirical"
    unavailable_reason: Optional[str] = None
    coefficients: Optional[Dict[str, float]] = None
    generator_confidence_present: bool = False


def fit_and_predict_method(
    method: str,
    train_records: Sequence[FeatureRecord],
    cal_records: Sequence[FeatureRecord],
    test_records: Sequence[FeatureRecord],
    C: float = 1.0,
    seed: int = 42,
) -> FittedEstimator:
    """Fit a baseline or combined calibrator with zero leakage into ``test``."""
    if method not in METHOD_REGISTRY:
        raise ValueError(f"Unknown method {method!r}; expected one of {METHOD_REGISTRY}")

    cal_y = np.asarray([r.y_supported for r in cal_records], dtype=np.int64)
    if method == "always_answer":
        return FittedEstimator(
            method=method,
            available=True,
            feature_names=[],
            cal_probs=np.ones(len(cal_records), dtype=np.float64),
            test_probs=np.ones(len(test_records), dtype=np.float64),
            temperature=1.0,
            policy_mode="empirical",
        )

    feat_names, has_gen = _select_active_features(method, train_records)
    if not feat_names:
        reason = (
            "generator token logprobs unavailable in dataset"
            if method == "model_confidence"
            else "retrieval scores unavailable in dataset"
        )
        return FittedEstimator(
            method=method,
            available=False,
            feature_names=[],
            cal_probs=np.full(len(cal_records), np.nan),
            test_probs=np.full(len(test_records), np.nan),
            unavailable_reason=reason,
            generator_confidence_present=has_gen,
        )

    y_train = np.asarray([r.y_supported for r in train_records], dtype=np.int64)
    if len(np.unique(y_train)) < 2:
        const_p = float(np.mean(y_train)) if len(y_train) else 0.5
        return FittedEstimator(
            method=method,
            available=False,
            feature_names=feat_names,
            cal_probs=np.full(len(cal_records), const_p),
            test_probs=np.full(len(test_records), const_p),
            unavailable_reason="training split contains only one class",
            generator_confidence_present=has_gen,
        )

    x_train_raw = _records_to_matrix(train_records, feat_names)
    x_cal_raw = _records_to_matrix(cal_records, feat_names)
    x_test_raw = _records_to_matrix(test_records, feat_names)

    if method == "combined_logreg_zshift":
        src_mu = x_train_raw.mean(axis=0)
        src_sd = np.where(x_train_raw.std(axis=0) < 1e-8, 1.0, x_train_raw.std(axis=0))
        x_train = _per_domain_zscore(train_records, x_train_raw, src_mu, src_sd)
        x_cal = _per_domain_zscore(cal_records, x_cal_raw, src_mu, src_sd)
        x_test = _per_domain_zscore(test_records, x_test_raw, src_mu, src_sd)
    else:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train_raw)
        x_cal = scaler.transform(x_cal_raw)
        x_test = scaler.transform(x_test_raw)

    if method in ("combined_monotone_logreg", "combined_monotone_em"):
        signs = [MONOTONE_SIGN_MAP[f] for f in feat_names]
        lam = 1.0 / max(float(C), 1e-6)
        bias, coef = fit_monotone_logreg(x_train, y_train, signs=signs, lam=lam)
        cal_logits = x_cal @ coef + bias
        test_logits = x_test @ coef + bias
    else:
        clf = LogisticRegression(C=C, max_iter=1000, random_state=seed)
        clf.fit(x_train, y_train)
        cal_logits = clf.decision_function(x_cal)
        test_logits = clf.decision_function(x_test)
        coef = clf.coef_[0]

    use_temp = method in ("combined_logreg_temp", "combined_conformal_risk", "combined_monotone_em")
    temp = fit_temperature(cal_logits, cal_y) if use_temp else 1.0

    cal_probs = _sigmoid(cal_logits / temp)
    test_probs = _sigmoid(test_logits / temp)
    if method == "combined_monotone_em":
        src_prior = float(np.mean(y_train))
        test_probs, _ = adapt_label_shift_em(test_probs, source_prior=src_prior)
    policy_mode = (
        "clopper_pearson" if method == "combined_conformal_risk" else "empirical"
    )
    coefs = {name: round(float(w), 6) for name, w in zip(feat_names, coef)}

    return FittedEstimator(
        method=method,
        available=True,
        feature_names=feat_names,
        cal_probs=cal_probs,
        test_probs=test_probs,
        temperature=temp,
        policy_mode=policy_mode,
        coefficients=coefs,
        generator_confidence_present=has_gen,
    )
