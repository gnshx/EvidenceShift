#!/usr/bin/env python3
"""Multi-seed LODO stability, paired bootstrap significance, coefficient audits, and source sensitivity.

Zero GPU required; operates purely on verified cached FeatureRecord JSONLs:
  1. HaluBench chunk+adaptive (n=3,000, 6 domains)
  2. Full ParticleMedia/RAGTruth (n=17,617, strict grounding policy)
  3. AllenAI SciFact (n=1,109; in-domain + zero-shot HaluBench -> SciFact + leave-one-source-out)
  4. Qwen2.5-3B-Instruct sufficiency suite (n=1,600, equalized k=3, patched refusal regex)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from evidenceshift.calibration import AbstentionPolicy, fit_and_predict_method
from evidenceshift.data.splits import (
    _split_groups,
    assert_no_group_leakage,
    make_group_three_way_split,
    make_lodo_splits,
)
from evidenceshift.schemas import FeatureRecord
from evaluation.metrics import compute_aurc, compute_brier, compute_ece_mce, evaluate_locked_threshold
from evaluation.runner import _balance_by_domain, load_feature_records
from experiments.evaluate_ragtruth_ablation import (
    _apply_implicit_true_policy,
    _make_official_split_manifest,
)
from experiments.evaluate_sufficiency_fixed import load_patched_records

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
SEEDS = (0, 1, 2, 3, 4)


def paired_aurc_diff_test(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    y_true: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired bootstrap test for delta = AURC(A) - AURC(B) (negative favors A)."""
    pa = np.asarray(probs_a, dtype=np.float64)
    pb = np.asarray(probs_b, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    obs = compute_aurc(pa, y) - compute_aurc(pb, y)
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        diffs[b] = compute_aurc(pa[idx], yy) - compute_aurc(pb[idx], yy)
    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    n_le = int(np.sum(diffs <= 0.0))
    n_ge = int(np.sum(diffs >= 0.0))
    p_val = min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (n_bootstrap + 1))
    return {
        "delta_aurc": float(obs),
        "ci95_low": lo,
        "ci95_high": hi,
        "p_value": float(p_val),
        "n_bootstrap": int(n_bootstrap),
    }


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _load_adaptive_halubench() -> List[FeatureRecord]:
    routing_path = TABLES / "hb_500_adaptive_routing.json"
    routing = json.loads(routing_path.read_text(encoding="utf-8"))
    bare = {
        r.example_id: r
        for r in load_feature_records(ROOT / "results/kaggle_qwen3b/outputs/raw/hb_500_chunked.jsonl")
    }
    qa = {
        r.example_id: r
        for r in load_feature_records(ROOT / "results/kaggle_qwen3b/outputs/raw/hb_500_chunked_qahyp.jsonl")
    }
    common = sorted(set(bare) & set(qa) & set(routing))
    return [qa[eid] if routing[eid] else bare[eid] for eid in common]


def _run_methods_on_split(
    tr: Sequence[FeatureRecord],
    ca: Sequence[FeatureRecord],
    te: Sequence[FeatureRecord],
    methods: Sequence[str],
    target_risk: float,
    seed: int,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], Dict[str, Dict[str, float] | None]]:
    y_ca = np.asarray([r.y_supported for r in ca], dtype=np.int64)
    y_te = np.asarray([r.y_supported for r in te], dtype=np.int64)
    metrics: Dict[str, Dict[str, float]] = {}
    probs: Dict[str, np.ndarray] = {}
    coefs: Dict[str, Dict[str, float] | None] = {}
    for mn in methods:
        est = fit_and_predict_method(mn, tr, ca, te, seed=seed)
        if not est.available:
            continue
        pol = AbstentionPolicy.fit(est.cal_probs, y_ca, target_risk=target_risk, mode=est.policy_mode)
        lk = evaluate_locked_threshold(est.test_probs, y_te, pol.decision.threshold, target_risk=target_risk)
        rv = lk["risk_violation"]
        metrics[mn] = {
            "aurc": compute_aurc(est.test_probs, y_te),
            "ece": compute_ece_mce(est.test_probs, y_te)["ece"],
            "brier": compute_brier(est.test_probs, y_te),
            "coverage": float(lk["coverage"]),
            "risk_violation": float(rv) if rv == rv else float("nan"),
        }
        probs[mn] = est.test_probs
        coefs[mn] = est.coefficients
    return metrics, probs, coefs


def _summarize_multiseed(per_seed: List[Dict[str, Dict[str, float]]], methods: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mn in methods:
        present = [s[mn] for s in per_seed if mn in s]
        if not present:
            continue
        rvs = [x["risk_violation"] for x in present if x["risk_violation"] == x["risk_violation"]]
        out[mn] = {
            "aurc": _mean_std([x["aurc"] for x in present]),
            "ece": _mean_std([x["ece"] for x in present]),
            "brier": _mean_std([x["brier"] for x in present]),
            "coverage": _mean_std([x["coverage"] for x in present]),
            "risk_violation": _mean_std(rvs) if rvs else None,
        }
    return out


def eval_halubench(hb_recs: List[FeatureRecord]) -> Dict[str, Any]:
    methods = ("surerag_set_baseline", "combined_logreg", "combined_logreg_zshift", "combined_monotone_logreg")
    by_id = {r.example_id: r for r in hb_recs}
    domains = sorted({r.domain for r in hb_recs})
    macro_per_seed: List[Dict[str, Dict[str, float]]] = []
    fold_seed_vals: Dict[str, List[Dict[str, Dict[str, float]]]] = {d: [] for d in domains}
    paired_seed42: Dict[str, Dict[str, Any]] = {}
    coef_audit: Dict[str, Any] = {}

    for seed in SEEDS:
        manifests = make_lodo_splits(hb_recs, cal_fraction_from_source=0.25, seed=seed)
        seed_folds: Dict[str, Dict[str, Dict[str, float]]] = {}
        for m in manifests:
            tr = [by_id[i] for i in m.train_ids]
            ca = [by_id[i] for i in m.cal_ids]
            te = [by_id[i] for i in m.test_ids]
            met, probs, coefs = _run_methods_on_split(tr, ca, te, methods, target_risk=0.10, seed=seed)
            fold_seed_vals[m.test_domain].append(met)
            seed_folds[m.test_domain] = met
        macro_m: Dict[str, Dict[str, float]] = {}
        for mn in methods:
            macro_m[mn] = {
                k: float(np.nanmean([seed_folds[d][mn][k] for d in domains]))
                for k in ("aurc", "ece", "brier", "coverage", "risk_violation")
            }
        macro_per_seed.append(macro_m)

    # Also compute exact seed=42 coefficient audit on DROP + pooled macro paired bootstrap over OOF seed=42 predictions
    oof_y: List[np.ndarray] = []
    oof_p: Dict[str, List[np.ndarray]] = {mn: [] for mn in methods}
    for m in make_lodo_splits(hb_recs, cal_fraction_from_source=0.25, seed=42):
        tr = [by_id[i] for i in m.train_ids]
        ca = [by_id[i] for i in m.cal_ids]
        te = [by_id[i] for i in m.test_ids]
        _, probs, coefs = _run_methods_on_split(tr, ca, te, methods, target_risk=0.10, seed=42)
        y_te = np.asarray([r.y_supported for r in te], dtype=np.int64)
        oof_y.append(y_te)
        for mn in methods:
            oof_p[mn].append(probs[mn])
        paired_seed42[m.test_domain] = {
            "m5_minus_b5": paired_aurc_diff_test(
                probs["combined_monotone_logreg"], probs["surerag_set_baseline"], y_te, 2000, seed=42
            ),
            "m5_minus_m1": paired_aurc_diff_test(
                probs["combined_monotone_logreg"], probs["combined_logreg"], y_te, 2000, seed=42
            ),
        }
        if m.test_domain == "DROP":
            coef_audit["drop_lodo_coefficients_seed42"] = {
                "surerag_set_baseline": coefs["surerag_set_baseline"],
                "combined_logreg": coefs["combined_logreg"],
                "combined_monotone_logreg": coefs["combined_monotone_logreg"],
            }
    y_all = np.concatenate(oof_y)
    pooled_oof = {
        "m5_minus_b5": paired_aurc_diff_test(
            np.concatenate(oof_p["combined_monotone_logreg"]),
            np.concatenate(oof_p["surerag_set_baseline"]),
            y_all, 2000, seed=42,
        ),
        "m5_minus_m1": paired_aurc_diff_test(
            np.concatenate(oof_p["combined_monotone_logreg"]),
            np.concatenate(oof_p["combined_logreg"]),
            y_all, 2000, seed=42,
        ),
    }
    return {
        "n_examples": len(hb_recs),
        "seeds": list(SEEDS),
        "macro_multiseed": _summarize_multiseed(macro_per_seed, methods),
        "per_domain_multiseed": {d: _summarize_multiseed(fold_seed_vals[d], methods) for d in domains},
        "paired_bootstrap_seed42": paired_seed42,
        "pooled_oof_paired_bootstrap_seed42": pooled_oof,
        "coefficient_audit": {
            "drop_lodo_coefficients_seed42": coef_audit["drop_lodo_coefficients_seed42"]
        },
    }


def eval_ragtruth() -> Dict[str, Any]:
    methods = ("surerag_set_baseline", "combined_logreg", "combined_logreg_zshift", "combined_monotone_logreg")
    raw = load_feature_records(ROOT / "results/kaggle_ragtruth/outputs/raw/ragtruth_full_deberta_base.jsonl")
    recs, _ = _apply_implicit_true_policy(raw, strict=True)
    by_id = {r.example_id: r for r in recs}
    splits = ["official_test_all_tasks"] + sorted({r.domain for r in recs})
    per_split_seeds: Dict[str, List[Dict[str, Dict[str, float]]]] = {s: [] for s in splits}
    paired_seed42: Dict[str, Dict[str, Any]] = {}

    for seed in SEEDS:
        off_m = _make_official_split_manifest(recs, seed=seed)
        tr = [by_id[i] for i in off_m.train_ids]
        ca = [by_id[i] for i in off_m.cal_ids]
        te = [by_id[i] for i in off_m.test_ids]
        met, _, _ = _run_methods_on_split(tr, ca, te, methods, target_risk=0.10, seed=seed)
        per_split_seeds["official_test_all_tasks"].append(met)

        for m in make_lodo_splits(recs, cal_fraction_from_source=0.25, seed=seed):
            tr_b = _balance_by_domain([by_id[i] for i in m.train_ids], seed=seed)
            ca_r = [by_id[i] for i in m.cal_ids]
            te_r = [by_id[i] for i in m.test_ids]
            met, _, _ = _run_methods_on_split(tr_b, ca_r, te_r, methods, target_risk=0.10, seed=seed)
            per_split_seeds[m.test_domain].append(met)

    # Paired bootstrap at canonical seed=42
    off_m = _make_official_split_manifest(recs, seed=42)
    _, probs, _ = _run_methods_on_split(
        [by_id[i] for i in off_m.train_ids],
        [by_id[i] for i in off_m.cal_ids],
        [by_id[i] for i in off_m.test_ids],
        methods, target_risk=0.10, seed=42,
    )
    y_off = np.asarray([by_id[i].y_supported for i in off_m.test_ids], dtype=np.int64)
    paired_seed42["official_test_all_tasks"] = {
        "m5_minus_b5": paired_aurc_diff_test(probs["combined_monotone_logreg"], probs["surerag_set_baseline"], y_off, 1000, seed=42),
        "m5_minus_m1": paired_aurc_diff_test(probs["combined_monotone_logreg"], probs["combined_logreg"], y_off, 1000, seed=42),
        "m3_minus_m5": paired_aurc_diff_test(probs["combined_logreg_zshift"], probs["combined_monotone_logreg"], y_off, 1000, seed=42),
    }
    for m in make_lodo_splits(recs, cal_fraction_from_source=0.25, seed=42):
        tr_b = _balance_by_domain([by_id[i] for i in m.train_ids], seed=42)
        te_r = [by_id[i] for i in m.test_ids]
        _, probs, _ = _run_methods_on_split(tr_b, [by_id[i] for i in m.cal_ids], te_r, methods, target_risk=0.10, seed=42)
        y_te = np.asarray([r.y_supported for r in te_r], dtype=np.int64)
        paired_seed42[m.test_domain] = {
            "m5_minus_b5": paired_aurc_diff_test(probs["combined_monotone_logreg"], probs["surerag_set_baseline"], y_te, 1000, seed=42),
            "m5_minus_m1": paired_aurc_diff_test(probs["combined_monotone_logreg"], probs["combined_logreg"], y_te, 1000, seed=42),
            "m3_minus_m5": paired_aurc_diff_test(probs["combined_logreg_zshift"], probs["combined_monotone_logreg"], y_te, 1000, seed=42),
        }

    return {
        "n_examples": len(recs),
        "policy": "strict_implicit_true_unsupported",
        "seeds": list(SEEDS),
        "per_split_multiseed": {s: _summarize_multiseed(per_split_seeds[s], methods) for s in splits},
        "paired_bootstrap_seed42": paired_seed42,
    }


def eval_scifact(hb_recs: List[FeatureRecord]) -> Dict[str, Any]:
    methods = ("retrieval_score", "evidence_verification", "surerag_set_baseline", "combined_logreg", "combined_monotone_logreg")
    sci_recs = load_feature_records(ROOT / "results/raw/scifact_bm25_deberta_base.jsonl")
    train_pool = [r for r in sci_recs if r.metadata.get("scifact_split") == "train"]
    dev_test = sorted([r for r in sci_recs if r.metadata.get("scifact_split") == "dev"], key=lambda r: r.example_id)
    y_dev = np.asarray([r.y_supported for r in dev_test], dtype=np.int64)

    in_dom_seeds: List[Dict[str, Dict[str, float]]] = []
    zs_seeds: List[Dict[str, Dict[str, float]]] = []
    for seed in SEEDS:
        cal_g, tr_g = _split_groups([r.group_id for r in train_pool], frac_a=0.20, seed=seed)
        tr_s = [r for r in train_pool if r.group_id in set(tr_g)]
        ca_s = [r for r in train_pool if r.group_id in set(cal_g)]
        met_in, _, _ = _run_methods_on_split(tr_s, ca_s, dev_test, methods, target_risk=0.20, seed=seed)
        in_dom_seeds.append(met_in)

        hb_cal_g, hb_tr_g = _split_groups([r.group_id for r in hb_recs], frac_a=0.25, seed=seed)
        hb_tr = [r for r in hb_recs if r.group_id in set(hb_tr_g)]
        hb_ca = [r for r in hb_recs if r.group_id in set(hb_cal_g)]
        met_zs, _, _ = _run_methods_on_split(hb_tr, hb_ca, dev_test, methods, target_risk=0.20, seed=seed)
        zs_seeds.append(met_zs)

    # Paired bootstrap at canonical seed=42
    cal_g, tr_g = _split_groups([r.group_id for r in train_pool], frac_a=0.20, seed=42)
    _, p_in, _ = _run_methods_on_split(
        [r for r in train_pool if r.group_id in set(tr_g)],
        [r for r in train_pool if r.group_id in set(cal_g)],
        dev_test, methods, target_risk=0.20, seed=42,
    )
    paired_in = {
        "m5_minus_b5": paired_aurc_diff_test(p_in["combined_monotone_logreg"], p_in["surerag_set_baseline"], y_dev, 2000, seed=42),
        "m5_minus_m1": paired_aurc_diff_test(p_in["combined_monotone_logreg"], p_in["combined_logreg"], y_dev, 2000, seed=42),
        "m5_minus_b4": paired_aurc_diff_test(p_in["combined_monotone_logreg"], p_in["evidence_verification"], y_dev, 2000, seed=42),
        "m5_minus_b3": paired_aurc_diff_test(p_in["combined_monotone_logreg"], p_in["retrieval_score"], y_dev, 2000, seed=42),
    }

    # Zero-shot uses hb_500_chunked.jsonl to match run_scifact_eval.py exactly AND also reports adaptive
    hb_chunk_only = load_feature_records(ROOT / "results/kaggle_qwen3b/outputs/raw/hb_500_chunked.jsonl")
    hb_cg42, hb_tg42 = _split_groups([r.group_id for r in hb_chunk_only], frac_a=0.25, seed=42)
    _, p_zs, _ = _run_methods_on_split(
        [r for r in hb_chunk_only if r.group_id in set(hb_tg42)],
        [r for r in hb_chunk_only if r.group_id in set(hb_cg42)],
        dev_test, methods, target_risk=0.20, seed=42,
    )
    paired_zs_chunked = {
        "m5_minus_b5": paired_aurc_diff_test(p_zs["combined_monotone_logreg"], p_zs["surerag_set_baseline"], y_dev, 2000, seed=42),
        "m5_minus_m1": paired_aurc_diff_test(p_zs["combined_monotone_logreg"], p_zs["combined_logreg"], y_dev, 2000, seed=42),
        "m5_minus_b4": paired_aurc_diff_test(p_zs["combined_monotone_logreg"], p_zs["evidence_verification"], y_dev, 2000, seed=42),
        "m5_minus_b3": paired_aurc_diff_test(p_zs["combined_monotone_logreg"], p_zs["retrieval_score"], y_dev, 2000, seed=42),
    }

    # Leave-one-source-domain-out sensitivity for HaluBench (chunk+bare, matching run_scifact_eval.py) -> SciFact dev
    source_sensitivity: Dict[str, Any] = {}
    hb_doms = sorted({r.domain for r in hb_chunk_only})
    for drop_dom in [None] + hb_doms:
        sub = hb_chunk_only if drop_dom is None else [r for r in hb_chunk_only if r.domain != drop_dom]
        cg, tg = _split_groups([r.group_id for r in sub], frac_a=0.25, seed=42)
        met, _, _ = _run_methods_on_split(
            [r for r in sub if r.group_id in set(tg)],
            [r for r in sub if r.group_id in set(cg)],
            dev_test, ("surerag_set_baseline", "combined_logreg", "combined_monotone_logreg"),
            target_risk=0.20, seed=42,
        )
        key = "all_6_domains" if drop_dom is None else f"minus_{drop_dom}"
        source_sensitivity[key] = met

    return {
        "n_train_pool": len(train_pool),
        "n_dev_test": len(dev_test),
        "seeds": list(SEEDS),
        "in_domain_multiseed": _summarize_multiseed(in_dom_seeds, methods),
        "zero_shot_adaptive_multiseed": _summarize_multiseed(zs_seeds, methods),
        "in_domain_paired_bootstrap_seed42": paired_in,
        "zero_shot_chunked_paired_bootstrap_seed42": paired_zs_chunked,
        "source_domain_sensitivity_chunked_seed42": source_sensitivity,
    }


def eval_qwen3b() -> Dict[str, Any]:
    methods = ("model_confidence", "retrieval_score", "evidence_verification", "surerag_set_baseline", "combined_logreg", "combined_logreg_zshift", "combined_monotone_logreg")
    recs, _ = load_patched_records(
        ROOT / "results/kaggle_qwen3b/outputs/raw/qwen3b_corruptions_gen.jsonl",
        ROOT / "results/kaggle_qwen3b/outputs/raw/qwen3b_corruptions_features.jsonl",
    )
    by_id = {r.example_id: r for r in recs}
    domains = sorted({r.domain for r in recs})
    in_seeds: List[Dict[str, Dict[str, float]]] = []
    lodo_seeds: Dict[str, List[Dict[str, Dict[str, float]]]] = {d: [] for d in domains}

    for seed in SEEDS:
        m_in = make_group_three_way_split(recs, cal_fraction=0.20, test_fraction=0.25, seed=seed)
        met, _, _ = _run_methods_on_split(
            [by_id[i] for i in m_in.train_ids],
            [by_id[i] for i in m_in.cal_ids],
            [by_id[i] for i in m_in.test_ids],
            methods, target_risk=0.10, seed=seed,
        )
        in_seeds.append(met)

        for m in make_lodo_splits(recs, cal_fraction_from_source=0.25, seed=seed):
            met_l, _, _ = _run_methods_on_split(
                [by_id[i] for i in m.train_ids],
                [by_id[i] for i in m.cal_ids],
                [by_id[i] for i in m.test_ids],
                methods, target_risk=0.10, seed=seed,
            )
            lodo_seeds[m.test_domain].append(met_l)

    m_in42 = make_group_three_way_split(recs, cal_fraction=0.20, test_fraction=0.25, seed=42)
    _, p_in, _ = _run_methods_on_split(
        [by_id[i] for i in m_in42.train_ids],
        [by_id[i] for i in m_in42.cal_ids],
        [by_id[i] for i in m_in42.test_ids],
        methods, target_risk=0.10, seed=42,
    )
    y_in = np.asarray([by_id[i].y_supported for i in m_in42.test_ids], dtype=np.int64)
    paired_in = {
        "m1_minus_b5": paired_aurc_diff_test(p_in["combined_logreg"], p_in["surerag_set_baseline"], y_in, 2000, seed=42),
        "m5_minus_b5": paired_aurc_diff_test(p_in["combined_monotone_logreg"], p_in["surerag_set_baseline"], y_in, 2000, seed=42),
        "m5_minus_m1": paired_aurc_diff_test(p_in["combined_monotone_logreg"], p_in["combined_logreg"], y_in, 2000, seed=42),
    }

    return {
        "n_examples": len(recs),
        "seeds": list(SEEDS),
        "in_domain_multiseed": _summarize_multiseed(in_seeds, methods),
        "lodo_multiseed": {d: _summarize_multiseed(lodo_seeds[d], methods) for d in domains},
        "in_domain_paired_bootstrap_seed42": paired_in,
    }


def main() -> None:
    t0 = time.perf_counter()
    hb_recs = _load_adaptive_halubench()
    print(f"[1/4] HaluBench adaptive (n={len(hb_recs)}) ...", flush=True)
    hb = eval_halubench(hb_recs)
    print(
        f"  Macro M5={hb['macro_multiseed']['combined_monotone_logreg']['aurc']['mean']:.4f}±"
        f"{hb['macro_multiseed']['combined_monotone_logreg']['aurc']['std']:.4f} | "
        f"B5={hb['macro_multiseed']['surerag_set_baseline']['aurc']['mean']:.4f}±"
        f"{hb['macro_multiseed']['surerag_set_baseline']['aurc']['std']:.4f} | "
        f"OOF M5-B5={hb['pooled_oof_paired_bootstrap_seed42']['m5_minus_b5']['delta_aurc']:+.4f} "
        f"(p={hb['pooled_oof_paired_bootstrap_seed42']['m5_minus_b5']['p_value']:.4f})",
        flush=True,
    )

    print("[2/4] RAGTruth full (17,617, strict) ...", flush=True)
    rt = eval_ragtruth()
    for sp, d in rt["paired_bootstrap_seed42"].items():
        print(
            f"  {sp:24s} M5-B5={d['m5_minus_b5']['delta_aurc']:+.4f} (p={d['m5_minus_b5']['p_value']:.4f}) | "
            f"M3-M5={d['m3_minus_m5']['delta_aurc']:+.4f} (p={d['m3_minus_m5']['p_value']:.4f})",
            flush=True,
        )

    print("[3/4] SciFact (in-domain + zero-shot + source sensitivity) ...", flush=True)
    sf = eval_scifact(hb_recs)
    zs = sf["zero_shot_chunked_paired_bootstrap_seed42"]
    print(
        f"  ZS M5-B5={zs['m5_minus_b5']['delta_aurc']:+.4f} (CI [{zs['m5_minus_b5']['ci95_low']:+.4f}, {zs['m5_minus_b5']['ci95_high']:+.4f}], p={zs['m5_minus_b5']['p_value']:.4f}) | "
        f"M5-M1={zs['m5_minus_m1']['delta_aurc']:+.4f} (p={zs['m5_minus_m1']['p_value']:.4f})",
        flush=True,
    )
    ins = sf["in_domain_paired_bootstrap_seed42"]
    print(
        f"  IN M5-B5={ins['m5_minus_b5']['delta_aurc']:+.4f} (p={ins['m5_minus_b5']['p_value']:.4f}) | "
        f"M5-B3={ins['m5_minus_b3']['delta_aurc']:+.4f} (p={ins['m5_minus_b3']['p_value']:.4f})",
        flush=True,
    )

    print("[4/4] Qwen2.5-3B Sufficiency (1,600, equalized k=3) ...", flush=True)
    q3 = eval_qwen3b()
    qp = q3["in_domain_paired_bootstrap_seed42"]
    print(
        f"  IN M1-B5={qp['m1_minus_b5']['delta_aurc']:+.4f} (p={qp['m1_minus_b5']['p_value']:.4f}) | "
        f"M5-B5={qp['m5_minus_b5']['delta_aurc']:+.4f} (p={qp['m5_minus_b5']['p_value']:.4f}) | "
        f"M5-M1={qp['m5_minus_m1']['delta_aurc']:+.4f} (p={qp['m5_minus_m1']['p_value']:.4f})",
        flush=True,
    )

    out_dir = TABLES / "multiseed_significance"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(
        json.dumps(
            {"halubench_adaptive": hb, "ragtruth_strict": rt, "scifact": sf, "qwen3b_sufficiency": q3},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
