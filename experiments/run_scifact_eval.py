#!/usr/bin/env python3
"""Open-corpus scientific claim verification & abstention on AllenAI SciFact (real 3-way labels).

Retrieves top-k abstracts over ALL 5,183 SciFact abstracts via Okapi BM25, scores
(retrieved_abstract, claim) pairs with DeBERTa-v3-base, records retrieval recall@k,
and evaluates:
  1. In-domain SciFact (train -> cal -> locked dev=300)
  2. Per-class natural error taxonomy (SUPPORT vs CONTRADICT vs NOINFO)
  3. Zero-shot transfer if source HaluBench features JSONL is provided
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

from evidenceshift.calibration import AbstentionPolicy, fit_and_predict_method
from evidenceshift.data.scifact import load_scifact_claims, load_scifact_corpus
from evidenceshift.data.splits import _split_groups, assert_no_group_leakage
from evidenceshift.retrieval.bm25 import BM25Retriever
from evidenceshift.schemas import FeatureRecord, ModelConfidence, SplitManifest
from evidenceshift.thermal import wait_for_thermal_headroom
from evidenceshift.verification.features import extract_evidence_features
from evidenceshift.verification.hf_nli import HFNLIVerifier
from evaluation.metrics import compute_aurc, compute_brier, compute_ece_mce, evaluate_locked_threshold
from evaluation.runner import evaluate_split_manifest, load_feature_records

SCIFACT_METHODS = [
    "always_answer",
    "retrieval_score",
    "evidence_verification",
    "surerag_set_baseline",
    "combined_logreg",
    "combined_logreg_temp",
    "combined_logreg_zshift",
    "combined_monotone_logreg",
    "combined_conformal_risk",
]


def _extract_split(
    split_examples,
    retriever: BM25Retriever,
    verifier: HFNLIVerifier,
    top_k: int,
    out_file,
    max_temp_c: int = 0,
    cool_temp_c: int = 76,
) -> tuple[List[FeatureRecord], int, int]:
    recs: List[FeatureRecord] = []
    recall_hits = 0
    has_gold = 0
    for idx, ex in enumerate(split_examples, start=1):
        t_r0 = time.perf_counter()
        retrieved = retriever.retrieve(ex.candidate_answer or "", top_k=top_k)
        ret_ms = (time.perf_counter() - t_r0) * 1000.0

        gold = set(ex.metadata.get("gold_doc_ids") or [])
        if gold:
            has_gold += 1
            if gold & {r.doc.doc_id for r in retrieved}:
                recall_hits += 1

        t_v0 = time.perf_counter()
        feats, _ = extract_evidence_features(
            question=ex.question,
            answer=ex.candidate_answer or "",
            retrieved=retrieved,
            verifier=verifier,
            model_confidence=ModelConfidence(has_refusal_cue=False),
            max_claims=4,
            check_cross_doc=False,  # scientific claims vs corpus; abstracts may complement each other
            hypothesis_mode="bare",
        )
        ver_ms = (time.perf_counter() - t_v0) * 1000.0

        rec = FeatureRecord(
            example_id=ex.example_id,
            group_id=ex.group_id,
            dataset="scifact",
            domain="scifact",
            condition="normal",
            label_type="sufficiency",
            y_supported=int(ex.is_supported or 0),
            provenance="scifact_expert",
            features=feats,
            retrieval_latency_ms=ret_ms,
            verification_latency_ms=ver_ms,
            is_mock=False,
            verifier_id=verifier.model_id,
            metadata=ex.metadata,
        )
        out_file.write(json.dumps(rec.to_dict()) + "\n")
        recs.append(rec)
        if idx % 20 == 0:
            out_file.flush()
            wait_for_thermal_headroom(max_temp_c, cool_temp_c)
        if idx % 100 == 0 or idx == len(split_examples):
            out_file.flush()
            print(f"[SciFact {ex.metadata['scifact_split']}] {idx}/{len(split_examples)}", flush=True)
    return recs, recall_hits, has_gold


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with corpus.jsonl, claims_train.jsonl, claims_dev.jsonl")
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables/scifact_bm25_deberta_base"))
    parser.add_argument("--verifier-id", type=str, default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-temp-c", type=int, default=0)
    parser.add_argument("--cool-temp-c", type=int, default=76)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--source-halubench-jsonl", type=Path, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    recall_stats: Dict[str, object] = {}

    if not args.skip_extract:
        corpus = load_scifact_corpus(args.data_dir / "corpus.jsonl")
        print(f"Loaded SciFact corpus: {len(corpus)} abstracts", flush=True)
        retriever = BM25Retriever(list(corpus.values()))

        tr_exs, tr_stats = load_scifact_claims(args.data_dir / "claims_train.jsonl", "train")
        dv_exs, dv_stats = load_scifact_claims(args.data_dir / "claims_dev.jsonl", "dev")
        print(f"Claims train={tr_stats} dev={dv_stats}", flush=True)

        verifier = HFNLIVerifier(
            model_id=args.verifier_id,
            max_length=512,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
            chunk_long_premises=True,
            max_chunks_per_pair=6,
            use_bf16=args.bf16,
        )
        print(f"Loaded verifier {args.verifier_id} label_map={verifier.label_indices} bf16={verifier.use_bf16}", flush=True)

        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.output_jsonl.open("w", encoding="utf-8") as out:
            _, tr_hit, tr_gold = _extract_split(tr_exs, retriever, verifier, args.top_k, out, args.max_temp_c, args.cool_temp_c)
            _, dv_hit, dv_gold = _extract_split(dv_exs, retriever, verifier, args.top_k, out, args.max_temp_c, args.cool_temp_c)

        recall_stats = {
            "top_k": args.top_k,
            "train_recall_at_k": tr_hit / max(1, tr_gold),
            "dev_recall_at_k": dv_hit / max(1, dv_gold),
            "train_counts": tr_stats,
            "dev_counts": dv_stats,
        }
        print(f"BM25 Recall@{args.top_k}: train={recall_stats['train_recall_at_k']:.3f} dev={recall_stats['dev_recall_at_k']:.3f}", flush=True)

    records = load_feature_records(args.output_jsonl)
    train_pool = [r for r in records if r.metadata.get("scifact_split") == "train"]
    dev_test = [r for r in records if r.metadata.get("scifact_split") == "dev"]

    cal_g, tr_g = _split_groups([r.group_id for r in train_pool], frac_a=0.20, seed=args.seed)
    tr_ids = sorted(r.example_id for r in train_pool if r.group_id in set(tr_g))
    ca_ids = sorted(r.example_id for r in train_pool if r.group_id in set(cal_g))
    te_ids = sorted(r.example_id for r in dev_test)
    gt, gc, gs = assert_no_group_leakage(records, tr_ids, ca_ids, te_ids)
    manifest = SplitManifest(
        split_mode="scifact_official_dev",
        seed=args.seed,
        train_ids=tr_ids,
        cal_ids=ca_ids,
        test_ids=te_ids,
        train_groups=gt,
        cal_groups=gc,
        test_groups=gs,
        test_domain="scifact_dev",
    )

    in_dom = evaluate_split_manifest(
        records, manifest, SCIFACT_METHODS, target_risk_alphas=(0.10, 0.20, 0.30), n_bootstrap=500, seed=args.seed
    )
    print(f"\n=== SciFact In-Domain (train/cal -> locked dev n={len(dev_test)}, support_rate={in_dom['test_positive_rate']:.3f}) ===")
    for mn, st in in_dom["methods"].items():
        if not st.get("available"):
            continue
        r20 = st["by_target_risk"]["0.20"]["test_locked"]
        rv = r20["risk_violation"]
        rv_s = f"{rv:+.3f}" if rv == rv else "N/A"
        print(f"  {mn:24s} AURC={st['aurc']:.4f} ECE={st['ece']:.4f} Brier={st['brier']:.4f} Cov@0.20={r20['coverage']:.3f} dRisk={rv_s}")

    # Natural 3-way breakdown of M5 predictions (mean predicted support prob per true SciFact class)
    by_id = {r.example_id: r for r in records}
    est_m5 = fit_and_predict_method(
        "combined_monotone_logreg",
        [by_id[i] for i in tr_ids],
        [by_id[i] for i in ca_ids],
        [by_id[i] for i in te_ids],
        seed=args.seed,
    )
    class_probs: Dict[str, List[float]] = {"SUPPORT": [], "CONTRADICT": [], "NOINFO": []}
    class_ent: Dict[str, List[float]] = {"SUPPORT": [], "CONTRADICT": [], "NOINFO": []}
    class_con: Dict[str, List[float]] = {"SUPPORT": [], "CONTRADICT": [], "NOINFO": []}
    for i, eid in enumerate(te_ids):
        r = by_id[eid]
        lbl = str(r.metadata["scifact_label"])
        class_probs[lbl].append(float(est_m5.test_probs[i]))
        class_ent[lbl].append(float(r.features["claim_entail_mean"]))
        class_con[lbl].append(float(r.features["claim_contra_max"]))
    three_way = {
        lbl: {
            "n": len(vals),
            "mean_m5_prob": round(float(np.mean(vals)), 4) if vals else None,
            "mean_entail": round(float(np.mean(class_ent[lbl])), 4) if vals else None,
            "mean_contra": round(float(np.mean(class_con[lbl])), 4) if vals else None,
        }
        for lbl, vals in class_probs.items()
    }
    print("\n=== SciFact Natural 3-Way Breakdown (locked dev) ===")
    for lbl, st in three_way.items():
        print(f"  {lbl:10s}: {st}")

    summary = {
        "retrieval": recall_stats,
        "in_domain": in_dom,
        "three_way_breakdown": three_way,
        "zero_shot_from_halubench": None,
    }

    # Optional zero-shot HaluBench -> SciFact transfer (0 SciFact labels used!)
    if args.source_halubench_jsonl and args.source_halubench_jsonl.exists():
        hb = load_feature_records(args.source_halubench_jsonl)
        hb_cal_g, hb_tr_g = _split_groups([r.group_id for r in hb], frac_a=0.25, seed=args.seed)
        hb_tr = [r for r in hb if r.group_id in set(hb_tr_g)]
        hb_ca = [r for r in hb if r.group_id in set(hb_cal_g)]
        zs = {}
        print("\n=== Zero-Shot Transfer: HaluBench -> SciFact dev (0 SciFact labels) ===")
        for mn in ("retrieval_score", "evidence_verification", "surerag_set_baseline", "combined_logreg", "combined_monotone_logreg"):
            est = fit_and_predict_method(mn, hb_tr, hb_ca, dev_test, seed=args.seed)
            if not est.available:
                continue
            y_te = np.array([r.y_supported for r in dev_test], dtype=np.int64)
            y_ca = np.array([r.y_supported for r in hb_ca], dtype=np.int64)
            pol = AbstentionPolicy.fit(est.cal_probs, y_ca, target_risk=0.20, mode="empirical")
            lk = evaluate_locked_threshold(est.test_probs, y_te, pol.decision.threshold, target_risk=0.20)
            zs[mn] = {
                "aurc": compute_aurc(est.test_probs, y_te),
                "ece": compute_ece_mce(est.test_probs, y_te)["ece"],
                "brier": compute_brier(est.test_probs, y_te),
                "locked_020": lk,
            }
            rv = lk["risk_violation"]
            rv_s = f"{rv:+.3f}" if rv == rv else "N/A"
            print(f"  {mn:24s} AURC={zs[mn]['aurc']:.4f} ECE={zs[mn]['ece']:.4f} Brier={zs[mn]['brier']:.4f} Cov@0.20={lk['coverage']:.3f} dRisk={rv_s}")
        summary["zero_shot_from_halubench"] = zs

    out_path = args.output_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved SciFact summary: {out_path}")


if __name__ == "__main__":
    main()
