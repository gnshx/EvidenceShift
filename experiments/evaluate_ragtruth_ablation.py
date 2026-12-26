#!/usr/bin/env python3
"""Evaluate ParticleMedia/RAGTruth: official split, cross-task LODO, and implicit_true ablation."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import List

from evidenceshift.data.splits import (
    _split_groups,
    assert_no_group_leakage,
    make_lodo_splits,
)
from evidenceshift.schemas import FeatureRecord, SplitManifest
from evaluation.runner import evaluate_split_manifest, load_feature_records

METHODS = [
    "always_answer",
    "evidence_verification",
    "surerag_set_baseline",
    "combined_logreg",
    "combined_logreg_temp",
    "combined_logreg_zshift",
    "combined_monotone_logreg",
    "combined_monotone_em",
    "combined_conformal_risk",
]


def _make_official_split_manifest(records: List[FeatureRecord], cal_frac: float = 0.2, seed: int = 42) -> SplitManifest:
    test_recs = [r for r in records if r.metadata.get("official_split") == "test"]
    train_pool = [r for r in records if r.metadata.get("official_split") == "train"]
    test_groups = {r.group_id for r in test_recs}
    clean_pool = [r for r in train_pool if r.group_id not in test_groups]
    src_groups = sorted({r.group_id for r in clean_pool})
    cal_groups, tr_groups = _split_groups(src_groups, frac_a=cal_frac, seed=seed)
    cal_g, tr_g = set(cal_groups), set(tr_groups)

    train_ids = sorted(r.example_id for r in clean_pool if r.group_id in tr_g)
    cal_ids = sorted(r.example_id for r in clean_pool if r.group_id in cal_g)
    test_ids = sorted(r.example_id for r in test_recs)
    gt, gc, gs = assert_no_group_leakage(records, train_ids, cal_ids, test_ids)
    return SplitManifest(
        split_mode="ragtruth_official",
        seed=seed,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
        train_groups=gt,
        cal_groups=gc,
        test_groups=gs,
        test_domain="official_test_all_tasks",
    )


def _apply_implicit_true_policy(records: List[FeatureRecord], strict: bool) -> tuple[List[FeatureRecord], int]:
    """Flip implicit_true-only rows between 0 (strict) and 1 (relaxed) on exact same features."""
    out: List[FeatureRecord] = []
    flipped = 0
    for r in records:
        if r.metadata.get("implicit_true_only"):
            new_y = 0 if strict else 1
            if new_y != r.y_supported:
                flipped += 1
            out.append(replace(r, y_supported=new_y))
        else:
            out.append(r)
    return out, flipped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables/ragtruth_ablation"))
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_records = load_feature_records(args.features)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"n_records": len(raw_records), "policies": {}}

    for policy_name, strict in (("strict_implicit_true_unsupported", True), ("relaxed_implicit_true_supported", False)):
        recs, flipped = _apply_implicit_true_policy(raw_records, strict=strict)
        official_m = _make_official_split_manifest(recs, seed=args.seed)
        lodo_ms = make_lodo_splits(recs, cal_fraction_from_source=0.25, seed=args.seed)

        print(f"\n================ {policy_name} (flipped={flipped}) ================")
        policy_res = {
            "flipped_from_raw": flipped,
            "official": evaluate_split_manifest(
                recs, official_m, METHODS, target_risk_alphas=(0.05, 0.10, 0.20),
                n_bootstrap=args.n_bootstrap, seed=args.seed,
            ),
            "lodo": [],
        }
        for label, rep in [("OFFICIAL_TEST", policy_res["official"])]:
            print(f"\n--- {label} (n={rep['n_test']}, pos={rep['test_positive_rate']:.3f}) ---")
            for m_name, st in rep["methods"].items():
                if not st.get("available"):
                    continue
                r10 = st["by_target_risk"]["0.10"]["test_locked"]
                print(
                    f"  {m_name:24s} AURC={st['aurc']:.4f} ECE={st['ece']:.4f} "
                    f"Brier={st['brier']:.4f} Cov@0.10={r10['coverage']:.3f} "
                    f"dRisk={r10['risk_violation'] if r10['risk_violation']==r10['risk_violation'] else 'N/A'}"
                )

        for m in lodo_ms:
            rep = evaluate_split_manifest(
                recs, m, METHODS, target_risk_alphas=(0.05, 0.10, 0.20),
                n_bootstrap=args.n_bootstrap, balance_source_domains=True, seed=args.seed,
            )
            policy_res["lodo"].append(rep)
            print(f"\n--- LODO {m.test_domain} (n={rep['n_test']}, pos={rep['test_positive_rate']:.3f}) ---")
            for m_name, st in rep["methods"].items():
                if not st.get("available"):
                    continue
                r10 = st["by_target_risk"]["0.10"]["test_locked"]
                rv = r10["risk_violation"]
                rv_s = f"{rv:+.3f}" if rv == rv else "N/A"
                print(
                    f"  {m_name:24s} AURC={st['aurc']:.4f} ECE={st['ece']:.4f} "
                    f"Brier={st['brier']:.4f} Cov@0.10={r10['coverage']:.3f} dRisk={rv_s}"
                )
        summary["policies"][policy_name] = policy_res

    out_path = args.output_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved RAGTruth ablation summary: {out_path}")


if __name__ == "__main__":
    main()
