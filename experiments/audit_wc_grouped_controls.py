#!/usr/bin/env python3
"""Article-grouped bootstrap CIs and shortcut controls on WikiContradict.

Directly tests how much of the v1.6 gain comes from example-construction shortcuts
(shared Wikipedia article, question-doc relevance, doc-doc overlap, co-answerability)
while computing cluster-level bootstrap CIs resampled by ``WikipediaArticleTitle``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score

from evidenceshift.data.natural_conflicts import load_wikicontradict
from evaluation.metrics import paired_group_bootstrap_ci
from experiments.run_natural_conflicts_eval import _build_hard_bm25_negatives, _jaccard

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wikicontradict-csv", type=Path, required=True)
    parser.add_argument(
        "--claims-jsonl",
        type=Path,
        default=Path("results/raw/wc_claims_qwen15b.jsonl"),
    )
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tables/wc_grouped_controls/summary.json"),
    )
    args = parser.parse_args()

    wc_all, _ = load_wikicontradict(args.wikicontradict_csv)
    wc_diff = [p for p in wc_all if not p.is_same_passage]
    wc_neg = _build_hard_bm25_negatives(wc_diff)

    claims: Dict[str, Dict] = {}
    if args.claims_jsonl.exists():
        for line in args.claims_jsonl.open("r", encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                claims[d["key"]] = d

    pos_groups = [p.group_key for p in wc_diff]
    neg_groups = [p.group_key for p in wc_diff]  # paired with same source doc1 article
    groups = np.asarray(pos_groups + neg_groups)
    y = np.asarray([1] * len(wc_diff) + [0] * len(wc_neg), dtype=np.int64)

    # Shortcut baseline 1: doc-doc lexical Jaccard
    doc_jac = np.asarray(
        [_jaccard(p.doc1, p.doc2) for p in wc_diff]
        + [_jaccard(a, b) for a, b, _ in wc_neg],
        dtype=np.float64,
    )
    # Shortcut baseline 2: min(q_recall(q, d1), q_recall(q, d2)) — question-doc relevance!
    q_rel_min = np.asarray(
        [min(_q_recall(p.question, p.doc1), _q_recall(p.question, p.doc2)) for p in wc_diff]
        + [min(_q_recall(p.question, a), _q_recall(p.question, b)) for p, (a, b, _) in zip(wc_diff, wc_neg)],
        dtype=np.float64,
    )
    # Shortcut baseline 3: co-answerability gate alone (1.5B answered both docs)
    both_ans = None
    if claims:
        pos_ba = [
            float(
                not claims[f"{p.pair_id}:doc1"]["abstained"]
                and not claims[f"{p.pair_id}:doc2"]["abstained"]
            )
            for p in wc_diff
        ]
        neg_ba = [
            float(
                not claims[f"{p.pair_id}:doc1"]["abstained"]
                and not claims[f"{p.pair_id}:neg:{neg_id}"]["abstained"]
            )
            for p, (_, _, neg_id) in zip(wc_diff, wc_neg)
        ]
        both_ans = np.asarray(pos_ba + neg_ba, dtype=np.float64)

    def _summarize(name: str, scores: np.ndarray) -> Dict[str, object]:
        pt, lo, hi = paired_group_bootstrap_ci(
            _auroc_fn, scores, y, groups, n_bootstrap=args.n_bootstrap, seed=args.seed
        )
        return {
            "auroc": round(pt, 4),
            "group_ci95_low": round(lo, 4),
            "group_ci95_high": round(hi, 4),
            "pos_mean": round(float(np.mean(scores[y == 1])), 4),
            "neg_mean": round(float(np.mean(scores[y == 0])), 4),
        }

    out: Dict[str, object] = {
        "n_pos": len(wc_diff),
        "n_neg": len(wc_neg),
        "n_unique_article_groups": int(len(np.unique(groups))),
        "n_bootstrap": args.n_bootstrap,
        "baselines_group_ci95": {
            "doc_pair_jaccard": _summarize("doc_pair_jaccard", doc_jac),
            "q_doc_relevance_min": _summarize("q_doc_relevance_min", q_rel_min),
        },
    }
    if both_ans is not None:
        out["baselines_group_ci95"]["co_answerability_gate_only"] = _summarize(
            "co_answerability_gate_only", both_ans
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Unique Wikipedia article groups: {out['n_unique_article_groups']} (for {len(wc_diff)} pairs)")
    for k, v in out["baselines_group_ci95"].items():
        print(
            f"  {k:28s}: AUROC={v['auroc']:.4f} "
            f"95% grouped CI=[{v['group_ci95_low']:.4f}, {v['group_ci95_high']:.4f}] "
            f"(pos={v['pos_mean']:.3f}, neg={v['neg_mean']:.3f})"
        )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
