#!/usr/bin/env python3
"""Evaluate Qwen2.5-3B corruption stress test: B1-B5 + M1-M4, LODO, and block ablations."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from evidenceshift.calibration import AbstentionPolicy, METHOD_REGISTRY
from evidenceshift.data.splits import make_group_three_way_split, make_lodo_splits
from evidenceshift.schemas import FeatureRecord
from evidenceshift.verification.features import ALL_FEATURES, FEATURE_BLOCKS
from evaluation.metrics import compute_aurc, compute_brier, compute_ece_mce, evaluate_locked_threshold
from evaluation.runner import evaluate_split_manifest, load_feature_records


def _ablate_blocks(
    records: List[FeatureRecord],
    train_ids: Sequence[str],
    cal_ids: Sequence[str],
    test_ids: Sequence[str],
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    by_id = {r.example_id: r for r in records}
    tr = [by_id[i] for i in train_ids]
    ca = [by_id[i] for i in cal_ids]
    te = [by_id[i] for i in test_ids]
    y_tr = np.array([r.y_supported for r in tr], dtype=np.int64)
    y_ca = np.array([r.y_supported for r in ca], dtype=np.int64)
    y_te = np.array([r.y_supported for r in te], dtype=np.int64)

    variants: Dict[str, List[str]] = {"full_5blocks": list(ALL_FEATURES)}
    for b_name, b_feats in FEATURE_BLOCKS.items():
        variants[f"minus_{b_name}"] = [f for f in ALL_FEATURES if f not in set(b_feats)]
    variants["minus_refusal_cue_only"] = [f for f in ALL_FEATURES if f != "gen_has_refusal_cue"]
    variants["model_conf_no_refusal"] = [
        f for f in FEATURE_BLOCKS["model_confidence"] if f != "gen_has_refusal_cue"
    ]

    results: Dict[str, Dict[str, float]] = {}
    for name, feats in variants.items():
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue
        x_tr = np.array([[r.features.get(f, 0.0) for f in feats] for r in tr], dtype=np.float64)
        x_ca = np.array([[r.features.get(f, 0.0) for f in feats] for r in ca], dtype=np.float64)
        x_te = np.array([[r.features.get(f, 0.0) for f in feats] for r in te], dtype=np.float64)
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_tr)
        x_ca = scaler.transform(x_ca)
        x_te = scaler.transform(x_te)
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(x_tr, y_tr)
        p_ca = clf.predict_proba(x_ca)[:, 1]
        p_te = clf.predict_proba(x_te)[:, 1]
        pol = AbstentionPolicy.fit(p_ca, y_ca, target_risk=0.10, mode="empirical")
        locked = evaluate_locked_threshold(p_te, y_te, pol.decision.threshold, target_risk=0.10)
        results[name] = {
            "n_features": float(len(feats)),
            "aurc": compute_aurc(p_te, y_te),
            "auroc": float(roc_auc_score(y_te, p_te)),
            "brier": compute_brier(p_te, y_te),
            "ece": compute_ece_mce(p_te, y_te)["ece"],
            "cov_at_010": float(locked["coverage"]),
            "risk_violation_010": float(locked["risk_violation"]) if locked["risk_violation"] == locked["risk_violation"] else -999.0,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables/corruption_suite"))
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_feature_records(args.features)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Raw generator behavior by (domain, condition)
    outcomes_by_cond: Dict[str, Counter[str]] = defaultdict(Counter)
    for r in records:
        outcomes_by_cond[r.condition][str(r.metadata.get("outcome", "unknown"))] += 1

    print("=== Generator Self-Abstention & Correctness Outcomes ===")
    raw_outcome_table = {}
    for cond in sorted(outcomes_by_cond):
        cnt = dict(outcomes_by_cond[cond])
        raw_outcome_table[cond] = cnt
        print(f"  {cond:24s}: {cnt}")

    # 2. In-domain group-disjoint 3-way split (all conditions together)
    in_dom_m = make_group_three_way_split(records, cal_fraction=0.20, test_fraction=0.25, seed=args.seed)
    in_dom_res = evaluate_split_manifest(
        records, in_dom_m, METHOD_REGISTRY, target_risk_alphas=(0.05, 0.10, 0.20),
        n_bootstrap=args.n_bootstrap, seed=args.seed,
    )
    print(f"\n=== In-Domain Pooled (n_test={in_dom_res['n_test']}, safe_rate={in_dom_res['test_positive_rate']:.3f}) ===")
    for m_name, st in in_dom_res["methods"].items():
        if not st.get("available"):
            print(f"  {m_name:24s} N/A ({st.get('reason')})")
            continue
        r10 = st["by_target_risk"]["0.10"]["test_locked"]
        rv = r10["risk_violation"]
        rv_s = f"{rv:+.3f}" if rv == rv else "N/A"
        print(
            f"  {m_name:24s} AURC={st['aurc']:.4f} ECE={st['ece']:.4f} "
            f"Brier={st['brier']:.4f} Cov@0.10={r10['coverage']:.3f} dRisk={rv_s}"
        )

    # 3. Leave-one-block-out ablations (incl. minus refusal cue!)
    ablation_res = _ablate_blocks(records, in_dom_m.train_ids, in_dom_m.cal_ids, in_dom_m.test_ids, seed=args.seed)
    print("\n=== Feature-Block Leave-One-Out Ablations (In-Domain Test) ===")
    for k, v in ablation_res.items():
        print(f"  {k:24s} AURC={v['aurc']:.4f} AUROC={v['auroc']:.4f} Brier={v['brier']:.4f} ECE={v['ece']:.4f} Cov@0.10={v['cov_at_010']:.3f}")

    # 4. LODO cross-domain transfer with REAL generator logprobs (B2 active!)
    lodo_ms = make_lodo_splits(records, cal_fraction_from_source=0.25, seed=args.seed)
    lodo_res = []
    for m in lodo_ms:
        rep = evaluate_split_manifest(
            records, m, METHOD_REGISTRY, target_risk_alphas=(0.05, 0.10, 0.20),
            n_bootstrap=args.n_bootstrap, seed=args.seed,
        )
        lodo_res.append(rep)
        print(f"\n=== LODO Unseen Domain: {m.test_domain} (n_test={rep['n_test']}, safe_rate={rep['test_positive_rate']:.3f}) ===")
        for m_name, st in rep["methods"].items():
            if not st.get("available"):
                print(f"  {m_name:24s} N/A ({st.get('reason')})")
                continue
            r10 = st["by_target_risk"]["0.10"]["test_locked"]
            rv = r10["risk_violation"]
            rv_s = f"{rv:+.3f}" if rv == rv else "N/A"
            print(
                f"  {m_name:24s} AURC={st['aurc']:.4f} ECE={st['ece']:.4f} "
                f"Brier={st['brier']:.4f} Cov@0.10={r10['coverage']:.3f} dRisk={rv_s}"
            )

    summary = {
        "n_records": len(records),
        "raw_outcomes_by_condition": raw_outcome_table,
        "in_domain": in_dom_res,
        "block_ablations": ablation_res,
        "lodo": lodo_res,
    }
    out_path = args.output_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved corruption suite summary: {out_path}")


if __name__ == "__main__":
    main()
