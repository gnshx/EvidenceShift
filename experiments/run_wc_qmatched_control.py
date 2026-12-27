#!/usr/bin/env python3
"""Question-matched hard-negative control on WikiContradict + SciFact consistent-doc FPR.

Addresses the v1.6.1 shortcut-control audit where doc1-retrieved BM25 negatives
let ``q_doc_relevance_min`` hit AUROC 0.9275. Here we:
  1. Build *question-matched* hard negatives on WikiContradict (retrieving ``doc_neg``
     against the **question** from a strictly different article).
  2. Report exact article-grouped 95% bootstrap CIs (98 unique article clusters)
     for ``q_doc_relevance_min``, ``doc_pair_jaccard``, ``passage``, and
     ``DeBERTa-base/small`` with ``EVSHIFT_NO_TORCHVISION=1``.
  3. Measure **consistent-document FPR@0.5** on the 31 real multi-document SciFact
     ``SUPPORT`` abstract pairs (two real abstracts agreeing on the exact same claim!).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

if os.environ.get("EVSHIFT_NO_TORCHVISION") == "1":
    sys.modules["torchvision"] = None

import numpy as np
from sklearn.metrics import roc_auc_score

from evidenceshift.data.natural_conflicts import ConflictPair, load_wikicontradict
from evidenceshift.data.scifact import load_scifact_corpus
from evidenceshift.retrieval.bm25 import BM25Retriever
from evidenceshift.schemas import Document
from evidenceshift.verification.hf_nli import HFNLIVerifier
from evaluation.metrics import paired_group_bootstrap_ci
from experiments.run_natural_conflicts_eval import _jaccard

_TOK_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "in", "on", "at", "of",
    "for", "to", "from", "by", "with", "as", "and", "or", "but", "what", "which",
    "who", "when", "where", "how", "why", "did", "do", "does", "that", "this",
})


def _q_recall(q: str, doc: str) -> float:
    qt = {w for w in _TOK_RE.findall((q or "").lower()) if w not in _STOP}
    if not qt:
        return 0.0
    dt = set(_TOK_RE.findall((doc or "").lower()))
    return float(len(qt & dt) / len(qt))


def _auroc_fn(scores: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))


def _build_q_matched_negatives(diff_pairs: Sequence[ConflictPair]) -> List[Tuple[str, str, str]]:
    """Pair each conflict's doc1 with the BM25-hardest passage for the *question* from another article."""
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
        cands = ret.retrieve(p.question, top_k=20)
        picked = None
        for r in cands:
            if meta_group.get(r.doc.doc_id) != p.group_key and r.doc.text.strip() != p.doc1.strip():
                picked = r.doc
                break
        if picked is None:
            picked = next(d for d in corpus if meta_group[d.doc_id] != p.group_key)
        neg_pairs.append((p.doc1, picked.text, picked.doc_id))
    return neg_pairs


def _load_scifact_consistent_pairs(scifact_dir: Path) -> List[Tuple[str, str, str]]:
    """Return (claim_id, abs1, abs2) for claims where >=2 gold abstracts all SUPPORT the claim."""
    corpus = load_scifact_corpus(scifact_dir / "corpus.jsonl")
    out: List[Tuple[str, str, str]] = []
    for sp in ("train", "dev"):
        for line in (scifact_dir / f"claims_{sp}.jsonl").open("r", encoding="utf-8"):
            d = json.loads(line)
            ev = d.get("evidence") or {}
            labels = {e.get("label") for es in ev.values() for e in es}
            if len(ev) >= 2 and labels == {"SUPPORT"}:
                dids = sorted(ev.keys())
                if dids[0] in corpus and dids[1] in corpus:
                    out.append((f"{sp}:{d['id']}", corpus[dids[0]].text, corpus[dids[1]].text))
    return out


def _score_bidir_max(ver: HFNLIVerifier, pairs: Sequence[Tuple[str, str]]) -> np.ndarray:
    flat: List[Tuple[str, str]] = []
    for a, b in pairs:
        flat.append((a, b))
        flat.append((b, a))
    probs = []
    for start in range(0, len(flat), 128):
        probs.extend(ver.predict_batch(flat[start : start + 128]))
    out = np.empty(len(pairs), dtype=np.float64)
    for i in range(len(pairs)):
        out[i] = max(probs[2 * i].contradiction, probs[2 * i + 1].contradiction)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wikicontradict-csv", type=Path, required=True)
    parser.add_argument("--scifact-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tables/wc_qmatched_control/summary.json"),
    )
    args = parser.parse_args()

    wc_all, _ = load_wikicontradict(args.wikicontradict_csv)
    wc_diff = [p for p in wc_all if not p.is_same_passage]
    wc_qneg = _build_q_matched_negatives(wc_diff)
    sf_cons = _load_scifact_consistent_pairs(args.scifact_dir)

    groups = np.asarray([p.group_key for p in wc_diff] * 2)
    y = np.asarray([1] * len(wc_diff) + [0] * len(wc_qneg), dtype=np.int64)

    doc_jac = np.asarray(
        [_jaccard(p.doc1, p.doc2) for p in wc_diff] + [_jaccard(a, b) for a, b, _ in wc_qneg],
        dtype=np.float64,
    )
    q_rel_min = np.asarray(
        [min(_q_recall(p.question, p.doc1), _q_recall(p.question, p.doc2)) for p in wc_diff]
        + [min(_q_recall(p.question, a), _q_recall(p.question, b)) for p, (a, b, _) in zip(wc_diff, wc_qneg)],
        dtype=np.float64,
    )

    def _sum(scores: np.ndarray) -> Dict[str, float]:
        pt, lo, hi = paired_group_bootstrap_ci(
            _auroc_fn, scores, y, groups, n_bootstrap=args.n_bootstrap, seed=42
        )
        pos, neg = scores[y == 1], scores[y == 0]
        return {
            "auroc": round(pt, 4),
            "group_ci95_low": round(lo, 4),
            "group_ci95_high": round(hi, 4),
            "tpr_05": round(float(np.mean(pos >= 0.5)), 4),
            "fpr_05": round(float(np.mean(neg >= 0.5)), 4),
            "pos_mean": round(float(np.mean(pos)), 4),
            "neg_mean": round(float(np.mean(neg)), 4),
        }

    out: Dict[str, object] = {
        "n_pos": len(wc_diff),
        "n_neg": len(wc_qneg),
        "n_unique_article_groups": int(len(np.unique(groups))),
        "n_scifact_consistent_pairs": len(sf_cons),
        "shortcuts_qmatched": {
            "doc_pair_jaccard": _sum(doc_jac),
            "q_doc_relevance_min": _sum(q_rel_min),
        },
        "verifiers": {},
    }
    print(f"Q-matched WikiContradict: n_pos={len(wc_diff)}, n_neg={len(wc_qneg)}, groups={out['n_unique_article_groups']}", flush=True)
    for k, v in out["shortcuts_qmatched"].items():
        print(f"  {k:24s}: AUROC={v['auroc']:.4f} [{v['group_ci95_low']:.4f}, {v['group_ci95_high']:.4f}] (pos={v['pos_mean']:.3f}, neg={v['neg_mean']:.3f})", flush=True)

    pos_pairs = [(p.doc1, p.doc2) for p in wc_diff]
    neg_pairs = [(a, b) for a, b, _ in wc_qneg]
    sf_pairs = [(a, b) for _, a, b in sf_cons]

    for vid in ("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", "cross-encoder/nli-deberta-v3-small"):
        t0 = time.perf_counter()
        ver = HFNLIVerifier(
            model_id=vid,
            max_length=512,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
            chunk_long_premises=True,
            max_chunks_per_pair=6,
            use_bf16=args.bf16,
        )
        p_sc = _score_bidir_max(ver, pos_pairs)
        n_sc = _score_bidir_max(ver, neg_pairs)
        sf_sc = _score_bidir_max(ver, sf_pairs) if sf_pairs else np.array([])
        res = _sum(np.concatenate([p_sc, n_sc]))
        res["scifact_consistent_fpr_05"] = round(float(np.mean(sf_sc >= 0.5)), 4) if len(sf_sc) else None
        res["scifact_consistent_mean_contra"] = round(float(np.mean(sf_sc)), 4) if len(sf_sc) else None
        res["elapsed_s"] = round(time.perf_counter() - t0, 1)
        out["verifiers"][vid] = res
        print(
            f"  [{vid.split('/')[-1]:32s}] Q-matched AUROC={res['auroc']:.4f} "
            f"[{res['group_ci95_low']:.4f}, {res['group_ci95_high']:.4f}] "
            f"TPR={res['tpr_05']:.3f} FPR={res['fpr_05']:.3f} | "
            f"SciFact-consistent FPR={res['scifact_consistent_fpr_05']}",
            flush=True,
        )
        del ver
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
