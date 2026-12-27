#!/usr/bin/env python3
"""Evaluate NLI cross-document contradiction across the 4-tier realism ladder.

Compares DeBERTa-v3-base (184M) and cross-encoder/nli-deberta-v3-small (44M) on:
  1. IBM WikiContradict (`diff_passage` Explicit vs Implicit real Wikipedia conflicts)
     + matched hard-BM25 non-conflict control pairs from *different* Wikipedia articles
     (measuring AUROC of cross_doc_contra_max vs lexical Jaccard).
  2. IBM WikiContradict (`same_passage`) — answer-pair contradiction diagnostic.
  3. Salesforce FaithEval-inconsistent (10 QA domains, entity-substitution conflicts).
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from evidenceshift.data.natural_conflicts import (
    ConflictPair,
    load_faitheval_inconsistent,
    load_wikicontradict,
)
from evidenceshift.retrieval.bm25 import BM25Retriever
from evidenceshift.schemas import Document
from evidenceshift.thermal import wait_for_thermal_headroom
from evidenceshift.verification.hf_nli import HFNLIVerifier

_TOK_RE = re.compile(r"[a-z0-9]+")


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_TOK_RE.findall((a or "").lower())), set(_TOK_RE.findall((b or "").lower()))
    return float(len(sa & sb) / len(sa | sb)) if sa and sb else 0.0


def _score_bidir(
    verifier: HFNLIVerifier,
    doc_pairs: Sequence[Tuple[str, str]],
    chunk_size: int = 64,
    max_temp_c: int = 0,
    cool_temp_c: int = 74,
) -> Tuple[List[float], List[float]]:
    """Return ``(max_contra, mean_contra)`` over bidirectional ``(a,b)`` and ``(b,a)`` NLI calls."""
    max_c: List[float] = []
    mean_c: List[float] = []
    for start in range(0, len(doc_pairs), chunk_size):
        batch = doc_pairs[start : start + chunk_size]
        flat: List[Tuple[str, str]] = []
        for a, b in batch:
            flat.append((a, b))
            flat.append((b, a))
        probs = verifier.predict_batch(flat)
        for i in range(len(batch)):
            c1 = probs[2 * i].contradiction
            c2 = probs[2 * i + 1].contradiction
            max_c.append(float(max(c1, c2)))
            mean_c.append(float(0.5 * (c1 + c2)))
        if max_temp_c > 0:
            wait_for_thermal_headroom(max_temp_c, cool_temp_c)
    return max_c, mean_c


def _build_hard_bm25_negatives(diff_pairs: Sequence[ConflictPair]) -> List[Tuple[str, str, str]]:
    """Pair each conflict's doc1 with the BM25-hardest passage from a *different* article."""
    corpus: List[Document] = []
    meta_group: Dict[str, str] = {}
    for p in diff_pairs:
        d1_id = f"{p.pair_id}:1"
        d2_id = f"{p.pair_id}:2"
        corpus.append(Document(doc_id=d1_id, text=p.doc1, domain=p.group_key))
        corpus.append(Document(doc_id=d2_id, text=p.doc2, domain=p.group_key))
        meta_group[d1_id] = p.group_key
        meta_group[d2_id] = p.group_key

    ret = BM25Retriever(corpus)
    neg_pairs: List[Tuple[str, str, str]] = []
    for p in diff_pairs:
        cands = ret.retrieve(p.doc1, top_k=15)
        picked = None
        for r in cands:
            if meta_group.get(r.doc.doc_id) != p.group_key and r.doc.text.strip() != p.doc1.strip():
                picked = r.doc
                break
        if picked is None:
            # Fallback to any different-article document
            picked = next(d for d in corpus if meta_group[d.doc_id] != p.group_key)
        neg_pairs.append((p.doc1, picked.text, picked.doc_id))
    return neg_pairs


def _stats(scores: Sequence[float], jacs: Sequence[float]) -> Dict[str, float]:
    s = np.asarray(scores, dtype=np.float64)
    j = np.asarray(jacs, dtype=np.float64)
    return {
        "n": int(len(s)),
        "mean_contra_max": round(float(np.mean(s)), 4),
        "median_contra_max": round(float(np.median(s)), 4),
        "recall_at_05": round(float(np.mean(s >= 0.5)), 4),
        "recall_at_08": round(float(np.mean(s >= 0.8)), 4),
        "mean_jaccard": round(float(np.mean(j)), 4),
    }


def _eval_verifier(
    verifier_id: str,
    wc_diff: List[ConflictPair],
    wc_same: List[ConflictPair],
    wc_neg: List[Tuple[str, str, str]],
    fe_pairs: List[ConflictPair],
    batch_size: int,
    bf16: bool,
    local_only: bool,
    max_temp_c: int,
    cool_temp_c: int,
) -> Dict:
    t0 = time.perf_counter()
    ver = HFNLIVerifier(
        model_id=verifier_id,
        max_length=512,
        batch_size=batch_size,
        local_files_only=local_only,
        chunk_long_premises=True,
        max_chunks_per_pair=6,
        use_bf16=bf16,
    )
    print(f"\n[{verifier_id}] label_map={ver.label_indices} bf16={ver.use_bf16}", flush=True)

    # 1. WikiContradict distinct-passage conflicts
    diff_max, diff_mean = _score_bidir(ver, [(p.doc1, p.doc2) for p in wc_diff], 64, max_temp_c, cool_temp_c)
    diff_jac = [_jaccard(p.doc1, p.doc2) for p in wc_diff]
    neg_max, _ = _score_bidir(ver, [(a, b) for a, b, _ in wc_neg], 64, max_temp_c, cool_temp_c)
    neg_jac = [_jaccard(a, b) for a, b, _ in wc_neg]

    # 2. WikiContradict same-passage answer-pair diagnostic
    same_ans_pairs = [(p.answer1, p.answer2) for p in wc_same if p.answer1 and p.answer2]
    same_ans_max, _ = _score_bidir(ver, same_ans_pairs, 64, max_temp_c, cool_temp_c)
    same_ans_jac = [_jaccard(a, b) for a, b in same_ans_pairs]

    # 3. FaithEval-inconsistent (all 10 subsets)
    fe_max, _ = _score_bidir(ver, [(p.doc1, p.doc2) for p in fe_pairs], 64, max_temp_c, cool_temp_c)
    fe_jac = [_jaccard(p.doc1, p.doc2) for p in fe_pairs]

    # Metrics
    y_wc = np.array([1] * len(diff_max) + [0] * len(neg_max), dtype=np.int64)
    auroc_nli = float(roc_auc_score(y_wc, np.array(diff_max + neg_max)))
    auroc_jac = float(roc_auc_score(y_wc, np.array(diff_jac + neg_jac)))
    # Combined by explicit vs implicit
    exp_idx = [i for i, p in enumerate(wc_diff) if p.contradict_type == "explicit"]
    imp_idx = [i for i, p in enumerate(wc_diff) if p.contradict_type == "implicit"]

    fe_by_sub: Dict[str, Dict[str, float]] = {}
    for sub in sorted({p.subset for p in fe_pairs}):
        idxs = [i for i, p in enumerate(fe_pairs) if p.subset == sub]
        fe_by_sub[sub] = _stats([fe_max[i] for i in idxs], [fe_jac[i] for i in idxs])

    out = {
        "verifier_id": verifier_id,
        "label_indices": ver.label_indices,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "wikicontradict": {
            "diff_all": _stats(diff_max, diff_jac),
            "diff_explicit": _stats([diff_max[i] for i in exp_idx], [diff_jac[i] for i in exp_idx]),
            "diff_implicit": _stats([diff_max[i] for i in imp_idx], [diff_jac[i] for i in imp_idx]),
            "hard_bm25_neg": _stats(neg_max, neg_jac),
            "auroc_contra_max_vs_hard_neg": round(auroc_nli, 4),
            "auroc_jaccard_vs_hard_neg": round(auroc_jac, 4),
            "same_passage_answer_pair": _stats(same_ans_max, same_ans_jac),
        },
        "faitheval_inconsistent": {
            "overall": _stats(fe_max, fe_jac),
            "by_subset": fe_by_sub,
        },
    }
    print(f"  WC diff_all:      {out['wikicontradict']['diff_all']}", flush=True)
    print(f"  WC diff_explicit: {out['wikicontradict']['diff_explicit']}", flush=True)
    print(f"  WC diff_implicit: {out['wikicontradict']['diff_implicit']}", flush=True)
    print(f"  WC hard_neg:      {out['wikicontradict']['hard_bm25_neg']}", flush=True)
    print(f"  WC AUROC NLI={auroc_nli:.4f} vs Jaccard={auroc_jac:.4f}", flush=True)
    print(f"  WC same_ans_pair: {out['wikicontradict']['same_passage_answer_pair']}", flush=True)
    print(f"  FE overall:       {out['faitheval_inconsistent']['overall']}", flush=True)

    # Raw pair traces saved optionally by caller? Keep summary compact.
    del ver
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wikicontradict-csv", type=Path, required=True)
    parser.add_argument("--faitheval-parquet", type=Path, required=True)
    parser.add_argument("--fe-max-per-subset", type=int, default=150)
    parser.add_argument("--verifiers", nargs="+", default=[
        "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "cross-encoder/nli-deberta-v3-small",
    ])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-temp-c", type=int, default=86)
    parser.add_argument("--cool-temp-c", type=int, default=74)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables/natural_conflicts"))
    args = parser.parse_args()

    wc_all, wc_counts = load_wikicontradict(args.wikicontradict_csv)
    wc_diff = [p for p in wc_all if not p.is_same_passage]
    wc_same = [p for p in wc_all if p.is_same_passage]
    wc_neg = _build_hard_bm25_negatives(wc_diff)
    fe_pairs, fe_counts = load_faitheval_inconsistent(args.faitheval_parquet, max_per_subset=args.fe_max_per_subset)
    print(f"Loaded WC={wc_counts} (hard_neg={len(wc_neg)}), FE={fe_counts}", flush=True)

    results = {}
    for vid in args.verifiers:
        results[vid] = _eval_verifier(
            vid, wc_diff, wc_same, wc_neg, fe_pairs,
            batch_size=args.batch_size, bf16=args.bf16,
            local_only=args.local_files_only,
            max_temp_c=args.max_temp_c, cool_temp_c=args.cool_temp_c,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "summary.json"
    out_path.write_text(
        json.dumps(
            {
                "wikicontradict_counts": wc_counts,
                "faitheval_counts": fe_counts,
                "verifiers": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
