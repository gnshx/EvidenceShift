#!/usr/bin/env python3
"""Render publication-grade 2-panel figure for AllenAI SciFact results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "tables" / "scifact_bm25_deberta_base" / "summary.json"
OUT_PNG = ROOT / "results" / "figures" / "scifact_3way_and_zeroshot.png"


def main() -> None:
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    in_m = data["in_domain"]["methods"]
    zs_m = data["zero_shot_from_halubench"]
    tw = data["three_way_breakdown"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Left: In-domain vs Zero-Shot HaluBench -> SciFact AURC
    methods = [
        ("retrieval_score", "B3 BM25"),
        ("evidence_verification", "B4 NLI"),
        ("surerag_set_baseline", "B5 SURE-RAG"),
        ("combined_logreg", "M1 LogReg"),
        ("combined_monotone_logreg", "M5 Monotone"),
    ]
    x = np.arange(len(methods))
    w = 0.36
    in_vals = [in_m[k]["aurc"] for k, _ in methods]
    zs_vals = [zs_m[k]["aurc"] for k, _ in methods]
    axes[0].bar(x - w / 2, in_vals, w, label="In-domain (SciFact train→dev)", color="#2563eb")
    axes[0].bar(x + w / 2, zs_vals, w, label="Zero-shot (HaluBench→SciFact)", color="#f59e0b")
    axes[0].axhline(0.5867, color="#64748b", linestyle="--", linewidth=1.0, label="Always answer (0.587)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in methods], rotation=20, ha="right")
    axes[0].set_ylabel("AURC (lower is better)")
    axes[0].set_title("SciFact (dev n=300): In-Domain vs. Zero-Shot Transfer")
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Natural 3-way class separation (SUPPORT vs NOINFO vs CONTRADICT)
    classes = ["SUPPORT", "NOINFO", "CONTRADICT"]
    xc = np.arange(len(classes))
    wc = 0.25
    axes[1].bar(xc - wc, [tw[c]["mean_entail"] for c in classes], wc, label="Mean Entailment", color="#059669")
    axes[1].bar(xc, [tw[c]["mean_contra"] for c in classes], wc, label="Mean Contradiction", color="#dc2626")
    axes[1].bar(xc + wc, [tw[c]["mean_m5_prob"] for c in classes], wc, label="M5 P(support)", color="#1e3a8a")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels([f"{c}\n(n={tw[c]['n']})" for c in classes])
    axes[1].set_ylim(0.0, 0.92)
    axes[1].set_ylabel("Mean Score")
    axes[1].set_title("Natural 3-Way Class Separation (No Synthetic Mutation)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
