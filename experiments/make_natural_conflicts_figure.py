#!/usr/bin/env python3
"""Render Figure 7: 4-tier Realism Ladder, WikiContradict hard-BM25 control & 10-domain FaithEval."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NC_PATH = ROOT / "results" / "tables" / "natural_conflicts" / "summary.json"
DUP_PATH = ROOT / "results" / "tables" / "week3_cpu_fixes" / "summary.json"
Q3_FEAT = ROOT / "results" / "kaggle_qwen3b" / "outputs" / "raw" / "qwen3b_corruptions_features.jsonl"
OUT_PNG = ROOT / "results" / "figures" / "natural_conflict_realism_ladder.png"

BASE_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
SMALL_ID = "cross-encoder/nli-deberta-v3-small"


def _financebench_synth_stats() -> tuple[float, float]:
    dup = json.loads(DUP_PATH.read_text(encoding="utf-8"))
    jac = float(dup["duplicate_audit"]["mean_max_doc_pair_jaccard"]["FinanceBench"]["contradictory_evidence"])
    xs = []
    if Q3_FEAT.exists():
        for line in Q3_FEAT.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["domain"] == "FinanceBench" and r["condition"] == "contradictory_evidence":
                xs.append(float(r["features"]["cross_doc_contra_max"]))
    rec = float(np.mean(np.array(xs) >= 0.5)) if xs else 0.0
    return jac, rec


def main() -> None:
    d = json.loads(NC_PATH.read_text(encoding="utf-8"))
    vb = d["verifiers"][BASE_ID]
    vs = d["verifiers"][SMALL_ID]
    fb_jac, fb_rec = _financebench_synth_stats()

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.35), gridspec_kw={"width_ratios": [1.15, 0.95, 1.25]})

    # Panel A: 4-tier Realism Ladder
    tiers = [
        "T1: Finance\n(synth. neg.)",
        "T2: FaithEval\n(entity swap)",
        "T3: WikiContr.\nExplicit",
        "T4: WikiContr.\nImplicit",
    ]
    jacs = [
        fb_jac,
        vb["faitheval_inconsistent"]["overall"]["mean_jaccard"],
        vb["wikicontradict"]["diff_explicit"]["mean_jaccard"],
        vb["wikicontradict"]["diff_implicit"]["mean_jaccard"],
    ]
    rec_b = [
        fb_rec,
        vb["faitheval_inconsistent"]["overall"]["recall_at_05"],
        vb["wikicontradict"]["diff_explicit"]["recall_at_05"],
        vb["wikicontradict"]["diff_implicit"]["recall_at_05"],
    ]
    rec_s = [
        0.0,
        vs["faitheval_inconsistent"]["overall"]["recall_at_05"],
        vs["wikicontradict"]["diff_explicit"]["recall_at_05"],
        vs["wikicontradict"]["diff_implicit"]["recall_at_05"],
    ]
    x = np.arange(len(tiers))
    w = 0.26
    axes[0].bar(x - w, jacs, w, label="Mean Jaccard", color="#64748b")
    axes[0].bar(x, rec_b, w, label="Base Recall@0.5", color="#1e3a8a")
    axes[0].bar(x[1:] + w, rec_s[1:], w, label="Small Recall@0.5", color="#f59e0b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tiers, fontsize=7.6)
    axes[0].set_ylim(0.0, 1.22)
    axes[0].set_ylabel("Overlap / Recall@0.5")
    axes[0].set_title("A. Contradiction Realism Ladder")
    axes[0].legend(frameon=False, fontsize=7.3, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: WikiContradict Hard-BM25 Control (TPR vs FPR vs AUROC)
    labels_b = ["TPR@0.5\n(higher better)", "FPR@0.5\n(lower better)", "AUROC vs\nhard BM25 neg."]
    xb = np.arange(len(labels_b))
    wb = 0.34
    base_b = [
        vb["wikicontradict"]["diff_all"]["recall_at_05"],
        vb["wikicontradict"]["hard_bm25_neg"]["recall_at_05"],
        vb["wikicontradict"]["auroc_contra_max_vs_hard_neg"],
    ]
    small_b = [
        vs["wikicontradict"]["diff_all"]["recall_at_05"],
        vs["wikicontradict"]["hard_bm25_neg"]["recall_at_05"],
        vs["wikicontradict"]["auroc_contra_max_vs_hard_neg"],
    ]
    axes[1].bar(xb - wb / 2, base_b, wb, label="DeBERTa-base (184M)", color="#1e3a8a")
    axes[1].bar(xb + wb / 2, small_b, wb, label="DeBERTa-small (44M)", color="#f59e0b")
    axes[1].axhline(
        vb["wikicontradict"]["auroc_jaccard_vs_hard_neg"],
        color="#dc2626", linestyle="--", linewidth=1.0,
        label=f"Jaccard AUROC ({vb['wikicontradict']['auroc_jaccard_vs_hard_neg']:.4f})",
    )
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(labels_b, fontsize=7.6)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Rate / AUROC")
    axes[1].set_title("B. WikiContradict Hard-BM25 Control")
    axes[1].legend(frameon=False, fontsize=7.2, loc="upper center")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: FaithEval-Inconsistent 10-domain breakdown (sorted by base recall)
    subs = sorted(
        vb["faitheval_inconsistent"]["by_subset"].keys(),
        key=lambda s: -vb["faitheval_inconsistent"]["by_subset"][s]["recall_at_05"],
    )
    xc = np.arange(len(subs))
    wc = 0.36
    axes[2].bar(xc - wc / 2, [vb["faitheval_inconsistent"]["by_subset"][s]["recall_at_05"] for s in subs], wc, label="DeBERTa-base (184M)", color="#1e3a8a")
    axes[2].bar(xc + wc / 2, [vs["faitheval_inconsistent"]["by_subset"][s]["recall_at_05"] for s in subs], wc, label="DeBERTa-small (44M)", color="#f59e0b")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(
        [s.replace("NaturalQuestionsShort", "NQ-Short").replace("TriviaQA-web", "TriviaQA") for s in subs],
        rotation=30, ha="right", fontsize=7.3,
    )
    axes[2].set_ylim(0.0, 1.08)
    axes[2].set_ylabel("Conflict Recall@0.5")
    axes[2].set_title("C. FaithEval-Inconsistent (10 Domains)")
    axes[2].legend(frameon=False, fontsize=7.3, loc="upper right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
