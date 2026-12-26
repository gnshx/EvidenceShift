#!/usr/bin/env python3
"""CPU-only Week 3 ablations on already-extracted real GPU features:
1. Domain-agnostic adaptive hypothesis routing (chunk+bare vs chunk+QA) on HaluBench.
2. Unsupervised EM label-shift adaptation (M6: combined_monotone_em) on HaluBench + RAGTruth 17.6k.
3. FinanceBench duplicate-passage BM25 bias audit & non-duplicate Jaccard diagnostic.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score

from evidenceshift.calibration import METHOD_REGISTRY
from evidenceshift.data.splits import make_lodo_splits
from evidenceshift.schemas import FeatureRecord
from evidenceshift.verification.features import should_use_qa_hypothesis
from evaluation.runner import evaluate_split_manifest, load_feature_records

_TOK_RE = re.compile(r"[a-z0-9]+")


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_TOK_RE.findall(a.lower())), set(_TOK_RE.findall(b.lower()))
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / len(sa | sb))


def build_adaptive_halubench(
    parquet_path: Path,
    chunk_bare_jsonl: Path,
    chunk_qa_jsonl: Path,
) -> tuple[List[FeatureRecord], Dict[str, Dict[str, int]]]:
    import pandas as pd

    df = pd.read_parquet(parquet_path, columns=["id", "question", "answer", "source_ds"])
    meta_by_id = {
        f"halubench:{r.id}": (str(r.question), str(r.answer))
        for r in df.itertuples(index=False)
    }
    bare = {r.example_id: r for r in load_feature_records(chunk_bare_jsonl)}
    qa = {r.example_id: r for r in load_feature_records(chunk_qa_jsonl)}
    common = sorted(set(bare) & set(qa))

    out: List[FeatureRecord] = []
    routing_counts: Dict[str, Dict[str, int]] = {}
    for eid in common:
        q, a = meta_by_id.get(eid, ("", ""))
        use_qa = should_use_qa_hypothesis(q, a)
        chosen = qa[eid] if use_qa else bare[eid]
        out.append(chosen)
        dom = chosen.domain
        d = routing_counts.setdefault(dom, {"qa": 0, "bare": 0})
        d["qa" if use_qa else "bare"] += 1
    return out, routing_counts


def run_financebench_dup_audit(gen_jsonl: Path, feat_jsonl: Path) -> Dict:
    gen_by_id = {json.loads(l)["example_id"]: json.loads(l) for l in gen_jsonl.open() if l.strip()}
    by_dom_cond: Dict[str, Dict[str, List[float]]] = {}
    fb_max_jac, fb_y = [], []
    for line in feat_jsonl.open():
        if not line.strip():
            continue
        fd = json.loads(line)
        gr = gen_by_id[fd["example_id"]]
        docs = [d["doc"]["text"] for d in gr["retrieved_docs"]]
        max_j = max((_jaccard(docs[i], docs[j]) for i, j in itertools.combinations(range(len(docs)), 2)), default=0.0)
        dom, cond = fd["domain"], fd["condition"]
        by_dom_cond.setdefault(dom, {}).setdefault(cond, []).append(max_j)
        if dom == "FinanceBench":
            fb_max_jac.append(max_j)
            fb_y.append(0 if cond in ("missing_evidence", "contradictory_evidence") else 1)

    summary = {
        dom: {cond: round(float(np.mean(vals)), 4) for cond, vals in sorted(cm.items())}
        for dom, cm in sorted(by_dom_cond.items())
    }
    fb_auc = float(roc_auc_score(fb_y, -np.array(fb_max_jac))) if fb_y else 0.5
    return {"mean_max_doc_pair_jaccard": summary, "financebench_neg_max_jaccard_auroc": fb_auc}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tables = root / "results" / "tables"
    out_dir = tables / "week3_cpu_fixes"
    out_dir.mkdir(parents=True, exist_ok=True)
    res: Dict = {}

    # 1. Adaptive hypothesis routing + M6 EM label-shift on HaluBench (exact 500/domain)
    hb_parquet = root / "data" / "raw" / "halubench" / "test-00000-of-00001.parquet"
    # On local laptop raw parquet lives on Tailnet; if absent, load questions/answers via HF cache?
    # Better: check local OR fall back to computing on remote rig.
    if hb_parquet.exists():
        chunk_bare = root / "results" / "kaggle_qwen3b" / "outputs" / "raw" / "hb_500_chunked.jsonl"
        chunk_qa = root / "results" / "kaggle_qwen3b" / "outputs" / "raw" / "hb_500_chunked_qahyp.jsonl"
        adaptive_recs, routing_counts = build_adaptive_halubench(hb_parquet, chunk_bare, chunk_qa)
        print("=== Adaptive Routing Counts (domain-agnostic word-count <= 10 & non-array) ===")
        for d, c in sorted(routing_counts.items()):
            print(f"  {d:14s}: {c}")
        lodo_ms = make_lodo_splits(adaptive_recs, cal_fraction_from_source=0.25, seed=42)
        hb_methods = [
            "surerag_set_baseline",
            "combined_logreg",
            "combined_logreg_zshift",
            "combined_monotone_logreg",
            "combined_monotone_em",
        ]
        hb_folds = []
        print("\n=== HaluBench LODO: Adaptive Hypothesis + M5 vs M6 (EM Label Shift) ===")
        for m in lodo_ms:
            rep = evaluate_split_manifest(
                adaptive_recs, m, hb_methods, target_risk_alphas=(0.10, 0.20), n_bootstrap=500, seed=42
            )
            hb_folds.append(rep)
            ms = rep["methods"]
            print(
                f"  {m.test_domain:12s} | sr={ms['surerag_set_baseline']['aurc']:.4f} "
                f"| m1={ms['combined_logreg']['aurc']:.4f} "
                f"| m5={ms['combined_monotone_logreg']['aurc']:.4f} (ECE={ms['combined_monotone_logreg']['ece']:.4f}) "
                f"| m6_em={ms['combined_monotone_em']['aurc']:.4f} (ECE={ms['combined_monotone_em']['ece']:.4f})"
            )
        res["halubench_adaptive"] = {"routing_counts": routing_counts, "folds": hb_folds}
    else:
        print(f"Skipping adaptive HaluBench (parquet not found at {hb_parquet})")

    # 2. M6 EM label-shift on full 17,617 RAGTruth
    rt_jsonl = root / "results" / "kaggle_ragtruth" / "outputs" / "raw" / "ragtruth_full_deberta_base.jsonl"
    if rt_jsonl.exists():
        rt_recs = load_feature_records(rt_jsonl)
        lodo_rt = make_lodo_splits(rt_recs, cal_fraction_from_source=0.25, seed=42)
        rt_folds = []
        print("\n=== RAGTruth Full (17,617) LODO: M5 vs M6 (EM Label Shift) ===")
        for m in lodo_rt:
            rep = evaluate_split_manifest(
                rt_recs, m,
                ["surerag_set_baseline", "combined_monotone_logreg", "combined_monotone_em"],
                target_risk_alphas=(0.10, 0.20), n_bootstrap=300, balance_source_domains=True, seed=42,
            )
            rt_folds.append(rep)
            ms = rep["methods"]
            r10_m5 = ms["combined_monotone_logreg"]["by_target_risk"]["0.10"]["test_locked"]
            r10_m6 = ms["combined_monotone_em"]["by_target_risk"]["0.10"]["test_locked"]
            print(
                f"  {m.test_domain:10s} pos={rep['test_positive_rate']:.3f} | "
                f"M5 AURC={ms['combined_monotone_logreg']['aurc']:.4f} ECE={ms['combined_monotone_logreg']['ece']:.4f} cov={r10_m5['coverage']:.3f} | "
                f"M6_EM AURC={ms['combined_monotone_em']['aurc']:.4f} ECE={ms['combined_monotone_em']['ece']:.4f} cov={r10_m6['coverage']:.3f}"
            )
        res["ragtruth_em"] = rt_folds

    # 3. FinanceBench duplicate-passage BM25 audit
    gen_j = root / "results" / "kaggle_qwen3b" / "outputs" / "raw" / "qwen3b_corruptions_gen.jsonl"
    feat_j = root / "results" / "kaggle_qwen3b" / "outputs" / "raw" / "qwen3b_corruptions_features.jsonl"
    if gen_j.exists() and feat_j.exists():
        dup = run_financebench_dup_audit(gen_j, feat_j)
        print("\n=== Mean Max Pairwise Document Jaccard by (Domain, Condition) ===")
        for dom, cm in dup["mean_max_doc_pair_jaccard"].items():
            print(f"  {dom:13s}: {cm}")
        print(f"  FinanceBench AUROC(-max_doc_jaccard) = {dup['financebench_neg_max_jaccard_auroc']:.4f}")
        res["duplicate_audit"] = dup

    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
