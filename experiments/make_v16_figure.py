#!/usr/bin/env python3
"""Render Figure 8: WikiContradict Granularity Comparison (passage vs naive sent vs entity-resolved claims)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ISO_PATH = ROOT / "results" / "tables" / "wc_claim_isolation" / "summary.json"
ENT_PATH = ROOT / "results" / "tables" / "wc_entity_claims" / "summary.json"
OUT_PNG = ROOT / "results" / "figures" / "wc_entity_claims_comparison.png"

BASE_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
SMALL_ID = "cross-encoder/nli-deberta-v3-small"


def main() -> None:
    iso = json.loads(ISO_PATH.read_text(encoding="utf-8"))
    ent = json.loads(ENT_PATH.read_text(encoding="utf-8"))

    ib = iso["verifiers"][BASE_ID]["modes"]
    ism = iso["verifiers"][SMALL_ID]["modes"]
    eb = ent["verifiers"][BASE_ID]
    esm = ent["verifiers"][SMALL_ID]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.35), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: AUROC across all 6 strategies (base vs small)
    labels = [
        "Passage\nbaseline",
        "Naive\nq_top1_sent",
        "Entity claim\n(ungated)",
        "Entity claim\n(gated*)",
        "Blend mean\n(pass+claim)",
        "Blend max\n(pass,claim)",
    ]
    base_auroc = [
        eb["passage_baseline"]["auroc"],
        ib["q_top1_sent"]["auroc"],
        eb["claim_raw_ungated"]["auroc"],
        eb["claim_gated_not_mentioned"]["auroc"],
        eb["blend_mean_pass_claim"]["auroc"],
        eb["blend_max_pass_claim"]["auroc"],
    ]
    small_auroc = [
        esm["passage_baseline"]["auroc"],
        ism["q_top1_sent"]["auroc"],
        esm["claim_raw_ungated"]["auroc"],
        esm["claim_gated_not_mentioned"]["auroc"],
        esm["blend_mean_pass_claim"]["auroc"],
        esm["blend_max_pass_claim"]["auroc"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, base_auroc, w, label="DeBERTa-v3-base (184M)", color="#1e3a8a")
    axes[0].bar(x + w / 2, small_auroc, w, label="DeBERTa-v3-small (44M)", color="#f59e0b")
    axes[0].axhline(ent["jaccard_passage_auroc"], color="#dc2626", linestyle="--", linewidth=1.0,
                    label=f"Lexical Jaccard ({ent['jaccard_passage_auroc']:.4f})")
    axes[0].axhline(ent["both_answered_only_auroc"], color="#059669", linestyle=":", linewidth=1.1,
                    label=f"Co-answerability gate only ({ent['both_answered_only_auroc']:.4f})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.4)
    axes[0].set_ylim(0.25, 1.02)
    axes[0].set_ylabel("AUROC vs. Hard Cross-Article BM25 Neg.")
    axes[0].set_title("A. WikiContradict Granularity & Gating (Zero Gold Answers)")
    axes[0].legend(frameon=False, fontsize=7.1, loc="upper left", ncol=2)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Operating point (FPR@0.5 vs TPR@0.5) showing 16x FPR drop on small + +13.7pp TPR on base
    pts = [
        ("Base: passage", eb["passage_baseline"]["fpr_05"] * 100, eb["passage_baseline"]["tpr_05"] * 100, "#1e3a8a", "o", (5, -13)),
        ("Base: claim gated*", eb["claim_gated_not_mentioned"]["fpr_05"] * 100, eb["claim_gated_not_mentioned"]["tpr_05"] * 100, "#2563eb", "s", (6, -3)),
        ("Base: blend max", eb["blend_max_pass_claim"]["fpr_05"] * 100, eb["blend_max_pass_claim"]["tpr_05"] * 100, "#059669", "D", (6, 2)),
        ("Small: passage", esm["passage_baseline"]["fpr_05"] * 100, esm["passage_baseline"]["tpr_05"] * 100, "#f59e0b", "o", (-46, -15)),
        ("Small: claim gated*", esm["claim_gated_not_mentioned"]["fpr_05"] * 100, esm["claim_gated_not_mentioned"]["tpr_05"] * 100, "#d97706", "s", (4, 12)),
    ]
    axes[1].plot([0, 70], [0, 70], linestyle="--", color="#94a3b8", linewidth=0.9, label="Random (J = 0)")
    for lbl, fx, ty, col, mk, (dx, dy) in pts:
        axes[1].scatter(fx, ty, s=78, color=col, marker=mk, zorder=3)
        axes[1].annotate(lbl, (fx, ty), xytext=(dx, dy), textcoords="offset points", fontsize=7.0)
    # Arrow showing Small 16x FPR collapse
    axes[1].annotate(
        "",
        xy=(esm["claim_gated_not_mentioned"]["fpr_05"] * 100, esm["claim_gated_not_mentioned"]["tpr_05"] * 100),
        xytext=(esm["passage_baseline"]["fpr_05"] * 100, esm["passage_baseline"]["tpr_05"] * 100),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2, ls=":"),
        zorder=2,
    )
    axes[1].set_xlim(-3, 72)
    axes[1].set_ylim(20, 88)
    axes[1].set_xlabel("False Positive Rate @ 0.5 (%) — lower better")
    axes[1].set_ylabel("True Positive Rate @ 0.5 (%) — higher better")
    axes[1].set_title("B. Operating Points (TPR vs. FPR @ τ = 0.5)")
    axes[1].legend(frameon=False, fontsize=7.2, loc="lower right")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
