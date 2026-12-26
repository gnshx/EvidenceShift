#!/usr/bin/env python3
"""Render Figure 6: SciFact source-domain sensitivity & collinearity coefficient audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "tables" / "multiseed_significance" / "summary.json"
OUT_PNG = ROOT / "results" / "figures" / "multiseed_sensitivity_and_coefs.png"


def main() -> None:
    d = json.loads(SUMMARY.read_text(encoding="utf-8"))
    sens = d["scifact"]["source_domain_sensitivity_chunked_seed42"]
    ca = d["halubench_adaptive"]["coefficient_audit"]["drop_lodo_coefficients_seed42"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # Left: Leave-one-source-domain-out sensitivity (HaluBench -> SciFact dev)
    keys = list(sens.keys())
    labels = ["All 6\nDomains" if k == "all_6_domains" else f"−{k.replace('minus_', '')}" for k in keys]
    x = np.arange(len(keys))
    w = 0.25
    b5 = [sens[k]["surerag_set_baseline"]["aurc"] for k in keys]
    m1 = [sens[k]["combined_logreg"]["aurc"] for k in keys]
    m5 = [sens[k]["combined_monotone_logreg"]["aurc"] for k in keys]
    axes[0].bar(x - w, b5, w, label="B5 SURE-RAG (range 0.151)", color="#f59e0b")
    axes[0].bar(x, m1, w, label="M1 LogReg (range 0.100)", color="#dc2626")
    axes[0].bar(x + w, m5, w, label="M5 Monotone (range 0.010)", color="#1e3a8a")
    axes[0].axhline(0.3268, color="#059669", linestyle="--", linewidth=1.0, label="In-domain M5 (0.327)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(0.28, 0.58)
    axes[0].set_ylabel("Zero-Shot SciFact AURC (lower better)")
    axes[0].set_title("Source-Mix Sensitivity (HaluBench → SciFact dev)")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Collinearity sign-flip audit on HaluBench DROP LODO (seed=42)
    feats = [
        ("claim_entail_mean", "entail_mean (+)"),
        ("claim_margin_mean", "margin_mean (+)"),
        ("claim_contra_mean", "contra_mean (−)"),
        ("lexical_overlap_ans_docs", "ans_lex_ovlp (+)"),
        ("claim_entail_min", "entail_min (+)"),
        ("claim_entail_frac_05", "entail_≥0.5 (+)"),
        ("claim_contra_max", "contra_max (−)"),
        ("claim_neutral_mean", "neutral_mean (−)"),
        ("ret_top1", "ret_top1 (+)"),
        ("n_claims", "n_claims (excl.)"),
    ]
    y = np.arange(len(feats))[::-1]
    h = 0.25
    vb5 = [ca["surerag_set_baseline"].get(k, 0.0) for k, _ in feats]
    vm1 = [ca["combined_logreg"].get(k, 0.0) for k, _ in feats]
    vm5 = [ca["combined_monotone_logreg"].get(k, 0.0) for k, _ in feats]
    axes[1].barh(y + h, vb5, h, label="B5 SURE-RAG", color="#f59e0b")
    axes[1].barh(y, vm1, h, label="M1 LogReg (unconstrained)", color="#dc2626")
    axes[1].barh(y - h, vm5, h, label="M5 Monotone", color="#1e3a8a")
    axes[1].axvline(0.0, color="#334155", linewidth=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([lbl for _, lbl in feats], fontsize=8)
    axes[1].set_xlabel("Standardized Logistic Weight (DROP LODO)")
    axes[1].set_title("Collinearity Sign-Flip Audit (Expected Sign in Parentheses)")
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
