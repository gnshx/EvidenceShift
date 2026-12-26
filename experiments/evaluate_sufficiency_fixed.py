#!/usr/bin/env python3
"""Evaluate clean 50/50 evidence-sufficiency detection (B1-B5 + M1-M5) & Qwen2.5-3B self-abstention.

Fixes the underscore refusal regex cleanly from raw saved answer strings (zero GPU rerun)
and evaluates TWO distinct, unconfounded targets:
  1. Evidence Sufficiency (y = 1 for normal/distractor_docs, y = 0 for missing/contradictory)
     — exact 50/50 ground truth across equalized k=3 docs (ret_n_docs == 3.0 everywhere).
  2. Condition-by-condition detection & raw generator self-abstention accuracy.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from evidenceshift.calibration import AbstentionPolicy, METHOD_REGISTRY
from evidenceshift.data.splits import make_group_three_way_split, make_lodo_splits
from evidenceshift.generation.base import detect_refusal_cue
from evidenceshift.grading import grade_candidate_answer
from evidenceshift.schemas import FeatureRecord
from evidenceshift.verification.features import ALL_FEATURES, FEATURE_BLOCKS
from evaluation.metrics import compute_aurc, compute_brier, compute_ece_mce, evaluate_locked_threshold
from evaluation.runner import evaluate_split_manifest


def load_patched_records(gen_jsonl: Path, feat_jsonl: Path) -> tuple[list[FeatureRecord], dict]:
    gen_by_id = {}
    for line in gen_jsonl.open("r", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            gen_by_id[r["example_id"]] = r

    sufficiency_records: list[FeatureRecord] = []
    outcomes_by_dc: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    raw_by_cond: dict[str, Counter[str]] = defaultdict(Counter)

    for line in feat_jsonl.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        fd = json.loads(line)
        gr = gen_by_id[fd["example_id"]]
        is_ref = detect_refusal_cue(gr["answer"] or "")
        cond = fd["condition"]
        dom = fd["domain"]
        should_abstain = int(cond in ("missing_evidence", "contradictory_evidence"))

        if should_abstain:
            outcome = "true_abstention" if is_ref else "missed_abstention"
        else:
            if is_ref:
                outcome = "false_abstention"
            else:
                g = grade_candidate_answer(gr["answer"] or "", gr.get("reference_answer") or "", has_refusal_cue=False)
                outcome = "correct_answer" if g["is_correct"] == 1 else "wrong_answer"
        outcomes_by_dc[(dom, cond)][outcome] += 1
        raw_by_cond[cond]["abstained" if is_ref else "answered"] += 1

        feats = dict(fd["features"])
        feats["gen_has_refusal_cue"] = 1.0 if is_ref else 0.0
        meta = dict(fd["metadata"])
        meta["has_refusal_cue"] = is_ref
        meta["should_abstain"] = should_abstain
        meta["fixed_outcome"] = outcome

        sufficiency_records.append(
            FeatureRecord(
                example_id=fd["example_id"],
                group_id=fd["group_id"],
                dataset=fd["dataset"],
                domain=dom,
                condition=cond,
                label_type="sufficiency",
                y_supported=1 - should_abstain,
                provenance=fd["provenance"],
                features=feats,
                generation_latency_ms=float(fd.get("generation_latency_ms", 0.0)),
                verification_latency_ms=float(fd.get("verification_latency_ms", 0.0)),
                retrieval_latency_ms=float(fd.get("retrieval_latency_ms", 0.0)),
                is_mock=bool(fd.get("is_mock", False)),
                model_id=fd.get("model_id", ""),
                verifier_id=fd.get("verifier_id", ""),
                metadata=meta,
            )
        )

    stats = {
        "n_records": len(sufficiency_records),
        "raw_abstain_by_condition": {k: dict(v) for k, v in sorted(raw_by_cond.items())},
        "outcomes_by_domain_condition": {f"{d}|{c}": dict(v) for (d, c), v in sorted(outcomes_by_dc.items())},
    }
    return sufficiency_records, stats


def ablate_blocks(records: list[FeatureRecord], train_ids, cal_ids, test_ids, seed: int = 42) -> dict:
    by_id = {r.example_id: r for r in records}
    tr = [by_id[i] for i in train_ids]
    ca = [by_id[i] for i in cal_ids]
    te = [by_id[i] for i in test_ids]
    y_tr = np.array([r.y_supported for r in tr], dtype=np.int64)
    y_ca = np.array([r.y_supported for r in ca], dtype=np.int64)
    y_te = np.array([r.y_supported for r in te], dtype=np.int64)

    variants = {
        "full_5blocks": list(ALL_FEATURES),
        "minus_retrieval": [f for f in ALL_FEATURES if f not in FEATURE_BLOCKS["retrieval"]],
        "minus_agreement": [f for f in ALL_FEATURES if f not in FEATURE_BLOCKS["agreement"]],
        "minus_contradiction": [f for f in ALL_FEATURES if f not in FEATURE_BLOCKS["contradiction"]],
        "minus_missing_evidence": [f for f in ALL_FEATURES if f not in FEATURE_BLOCKS["missing_evidence"]],
        "minus_model_confidence": [f for f in ALL_FEATURES if f not in FEATURE_BLOCKS["model_confidence"]],
        "minus_refusal_cue_only": [f for f in ALL_FEATURES if f != "gen_has_refusal_cue"],
        "model_conf_no_refusal": [f for f in FEATURE_BLOCKS["model_confidence"] if f != "gen_has_refusal_cue"],
        "cross_doc_contra_only": ["cross_doc_contra_max", "cross_doc_contra_mean"],
    }
    out = {}
    for name, feats in variants.items():
        x_tr = np.array([[r.features.get(f, 0.0) for f in feats] for r in tr], dtype=np.float64)
        x_ca = np.array([[r.features.get(f, 0.0) for f in feats] for r in ca], dtype=np.float64)
        x_te = np.array([[r.features.get(f, 0.0) for f in feats] for r in te], dtype=np.float64)
        sc = StandardScaler()
        x_tr, x_ca, x_te = sc.fit_transform(x_tr), sc.transform(x_ca), sc.transform(x_te)
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed).fit(x_tr, y_tr)
        p_ca = clf.predict_proba(x_ca)[:, 1]
        p_te = clf.predict_proba(x_te)[:, 1]
        pol = AbstentionPolicy.fit(p_ca, y_ca, target_risk=0.10, mode="empirical")
        locked = evaluate_locked_threshold(p_te, y_te, pol.decision.threshold, target_risk=0.10)
        out[name] = {
            "n_features": len(feats),
            "aurc": compute_aurc(p_te, y_te),
            "auroc": float(roc_auc_score(y_te, p_te)),
            "brier": compute_brier(p_te, y_te),
            "ece": compute_ece_mce(p_te, y_te)["ece"],
            "cov_at_010": float(locked["coverage"]),
            "risk_violation_010": float(locked["risk_violation"]) if locked["risk_violation"] == locked["risk_violation"] else None,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-jsonl", type=Path, required=True)
    parser.add_argument("--feat-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables/qwen3b_sufficiency_fixed"))
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records, stats = load_patched_records(args.gen_jsonl, args.feat_jsonl)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=== FIXED Qwen2.5-3B Self-Abstention by Condition (n=400 each) ===")
    for cond, cnt in stats["raw_abstain_by_condition"].items():
        print(f"  {cond:24s}: {cnt}")

    # In-domain pooled (50/50 exact sufficiency target)
    m_in = make_group_three_way_split(records, cal_fraction=0.20, test_fraction=0.25, seed=args.seed)
    res_in = evaluate_split_manifest(
        records, m_in, METHOD_REGISTRY, target_risk_alphas=(0.05, 0.10, 0.20),
        n_bootstrap=args.n_bootstrap, seed=args.seed,
    )
    print(f"\n=== In-Domain Sufficiency (n_test={res_in['n_test']}, sufficient_rate={res_in['test_positive_rate']:.3f}) ===")
    for mn, st in res_in["methods"].items():
        r10 = st["by_target_risk"]["0.10"]["test_locked"]
        rv = r10["risk_violation"]
        rv_s = f"{rv:+.3f}" if rv == rv else "N/A"
        print(
            f"  {mn:24s} AURC={st['aurc']:.4f} ECE={st['ece']:.4f} "
            f"Brier={st['brier']:.4f} Cov@0.10={r10['coverage']:.3f} dRisk={rv_s}"
        )

    abl = ablate_blocks(records, m_in.train_ids, m_in.cal_ids, m_in.test_ids, seed=args.seed)
    print("\n=== Leave-One-Block-Out Ablations (Sufficiency, In-Domain Test) ===")
    for k, v in abl.items():
        rv = v["risk_violation_010"]
        rv_s = f"{rv:+.3f}" if rv is not None else "N/A"
        print(f"  {k:24s} AURC={v['aurc']:.4f} AUROC={v['auroc']:.4f} Brier={v['brier']:.4f} ECE={v['ece']:.4f} Cov@0.10={v['cov_at_010']:.3f} dRisk={rv_s}")

    # LODO cross-domain sufficiency detection
    lodo_ms = make_lodo_splits(records, cal_fraction_from_source=0.25, seed=args.seed)
    lodo_res = []
    for m in lodo_ms:
        rep = evaluate_split_manifest(
            records, m, METHOD_REGISTRY, target_risk_alphas=(0.05, 0.10, 0.20),
            n_bootstrap=args.n_bootstrap, seed=args.seed,
        )
        lodo_res.append(rep)
        print(f"\n=== LODO Sufficiency: {m.test_domain} (n_test={rep['n_test']}, suff_rate={rep['test_positive_rate']:.3f}) ===")
        for mn, st in rep["methods"].items():
            r10 = st["by_target_risk"]["0.10"]["test_locked"]
            rv = r10["risk_violation"]
            rv_s = f"{rv:+.3f}" if rv == rv else "N/A"
            print(
                f"  {mn:24s} AURC={st['aurc']:.4f} ECE={st['ece']:.4f} "
                f"Brier={st['brier']:.4f} Cov@0.10={r10['coverage']:.3f} dRisk={rv_s}"
            )

    summary = {"stats": stats, "in_domain": res_in, "block_ablations": abl, "lodo": lodo_res}
    out_path = args.output_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
