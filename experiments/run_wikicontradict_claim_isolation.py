#!/usr/bin/env python3
"""Test whether leak-free sentence/claim isolation lifts NLI AUROC on real WikiContradict.

Compares 4 strategies on the exact same 190 distinct-passage conflicts vs 190 hard
cross-article BM25 non-conflict pairs (zero gold answers used!):
  1. passage_level (baseline from v1.3)
  2. q_top1_sent (top-1 question-anchored sentence per doc)
  3. q_top2_sent_max (max over 2x2 question-anchored sentence pairs)
  4. all_sent_pairs_max (max over up to 5x5 sentence pairs per doc pair)
Evaluates both DeBERTa-v3-base (184M) and cross-encoder/nli-deberta-v3-small (44M).
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from evidenceshift.data.natural_conflicts import load_wikicontradict
from evidenceshift.thermal import wait_for_thermal_headroom
from evidenceshift.verification.hf_nli import HFNLIVerifier
from experiments.run_natural_conflicts_eval import _build_hard_bm25_negatives, _jaccard

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOK_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "in", "on", "at", "of",
    "for", "to", "from", "by", "with", "as", "and", "or", "but", "what", "which",
    "who", "when", "where", "how", "why", "did", "do", "does", "that", "this",
})


def _split_sents(text: str, max_sents: int = 8) -> List[str]:
    sents = [s.strip() for s in _SENT_SPLIT_RE.split((text or "").strip()) if len(s.strip()) >= 12]
    if not sents:
        t = (text or "").strip()
        return [t] if t else [""]
    return sents[:max_sents]


def _q_overlap(q: str, s: str) -> float:
    qt = {w for w in _TOK_RE.findall(q.lower()) if w not in _STOP}
    if not qt:
        return 0.0
    st = {w for w in _TOK_RE.findall(s.lower()) if w not in _STOP}
    return float(len(qt & st) / len(qt))


def _rank_sents(question: str, doc: str, top_k: int) -> List[str]:
    sents = _split_sents(doc, max_sents=8)
    scored = sorted(enumerate(sents), key=lambda x: (-_q_overlap(question, x[1]), x[0]))
    return [s for _, s in scored[:top_k]]


def _score_pair_groups(
    ver: HFNLIVerifier,
    groups: Sequence[List[Tuple[str, str]]],
    max_temp_c: int,
    cool_temp_c: int,
) -> List[float]:
    flat: List[Tuple[str, str]] = []
    spans: List[Tuple[int, int]] = []
    for g in groups:
        s = len(flat)
        for a, b in g:
            flat.append((a, b))
            flat.append((b, a))
        spans.append((s, len(flat)))

    probs = []
    for start in range(0, len(flat), 128):
        probs.extend(ver.predict_batch(flat[start : start + 128]))
        if max_temp_c > 0:
            wait_for_thermal_headroom(max_temp_c, cool_temp_c)

    out: List[float] = []
    for s, e in spans:
        if e <= s:
            out.append(0.0)
        else:
            out.append(float(max(p.contradiction for p in probs[s:e])))
    return out


def _metrics(pos: Sequence[float], neg: Sequence[float]) -> Dict[str, float]:
    p_arr = np.asarray(pos, dtype=np.float64)
    n_arr = np.asarray(neg, dtype=np.float64)
    y = np.array([1] * len(p_arr) + [0] * len(n_arr), dtype=np.int64)
    auroc = float(roc_auc_score(y, np.concatenate([p_arr, n_arr])))
    tpr = float(np.mean(p_arr >= 0.5))
    fpr = float(np.mean(n_arr >= 0.5))
    return {
        "tpr_05": round(tpr, 4),
        "fpr_05": round(fpr, 4),
        "youden_j": round(tpr - fpr, 4),
        "auroc": round(auroc, 4),
        "pos_median": round(float(np.median(p_arr)), 4),
        "neg_median": round(float(np.median(n_arr)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wikicontradict-csv", type=Path, required=True)
    parser.add_argument("--verifiers", nargs="+", default=[
        "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "cross-encoder/nli-deberta-v3-small",
    ])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-temp-c", type=int, default=86)
    parser.add_argument("--cool-temp-c", type=int, default=74)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables/wc_claim_isolation"))
    args = parser.parse_args()

    wc_all, _ = load_wikicontradict(args.wikicontradict_csv)
    wc_diff = [p for p in wc_all if not p.is_same_passage]
    wc_neg = _build_hard_bm25_negatives(wc_diff)
    questions = [p.question for p in wc_diff]
    pos_docs = [(p.doc1, p.doc2) for p in wc_diff]
    neg_docs = [(a, b) for a, b, _ in wc_neg]

    y = np.array([1] * len(pos_docs) + [0] * len(neg_docs), dtype=np.int64)
    pos_jac = [_jaccard(a, b) for a, b in pos_docs]
    neg_jac = [_jaccard(a, b) for a, b in neg_docs]
    pos_s_jac = [_jaccard(_rank_sents(q, a, 1)[0], _rank_sents(q, b, 1)[0]) for q, (a, b) in zip(questions, pos_docs)]
    neg_s_jac = [_jaccard(_rank_sents(q, a, 1)[0], _rank_sents(q, b, 1)[0]) for q, (a, b) in zip(questions, neg_docs)]

    def _build_groups(mode: str, docs: Sequence[Tuple[str, str]]) -> List[List[Tuple[str, str]]]:
        groups = []
        for q, (d1, d2) in zip(questions, docs):
            if mode == "passage":
                groups.append([(d1, d2)])
            elif mode == "q_top1_sent":
                s1, s2 = _rank_sents(q, d1, 1)[0], _rank_sents(q, d2, 1)[0]
                groups.append([(s1, s2)])
            elif mode == "q_top2_sent_max":
                s1s, s2s = _rank_sents(q, d1, 2), _rank_sents(q, d2, 2)
                groups.append(list(itertools.product(s1s, s2s)))
            elif mode == "all_sent_pairs_max":
                s1s, s2s = _split_sents(d1, 5), _split_sents(d2, 5)
                groups.append(list(itertools.product(s1s, s2s)))
        return groups

    # Also test Jaccard baselines cleanly
    summary: Dict = {
        "n_pos": len(pos_docs),
        "n_neg": len(neg_docs),
        "jaccard_passage_auroc": round(float(roc_auc_score(y, pos_jac + neg_jac)), 4),
        "jaccard_q_top1_sent_auroc": round(float(roc_auc_score(y, pos_s_jac + neg_s_jac)), 4),
        "verifiers": {},
    }
    print(f"Baselines: Jaccard(passage) AUROC={summary['jaccard_passage_auroc']:.4f} | Jaccard(q_top1_sent) AUROC={summary['jaccard_q_top1_sent_auroc']:.4f}", flush=True)

    for vid in args.verifiers:
        t0 = time.perf_counter()
        ver = HFNLIVerifier(
            model_id=vid,
            max_length=512,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
            chunk_long_premises=True,
            max_chunks_per_pair=4,
            use_bf16=args.bf16,
        )
        print(f"\n[{vid}] label_map={ver.label_indices}", flush=True)
        vres: Dict[str, Dict[str, float]] = {}
        for mode in ("passage", "q_top1_sent", "q_top2_sent_max", "all_sent_pairs_max"):
            p_sc = _score_pair_groups(ver, _build_groups(mode, pos_docs), args.max_temp_c, args.cool_temp_c)
            n_sc = _score_pair_groups(ver, _build_groups(mode, neg_docs), args.max_temp_c, args.cool_temp_c)
            vres[mode] = _metrics(p_sc, n_sc)
            print(f"  {mode:20s}: {vres[mode]}", flush=True)
        summary["verifiers"][vid] = {"elapsed_s": round(time.perf_counter() - t0, 1), "modes": vres}
        del ver
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
