#!/usr/bin/env python3
"""Render Figure 8: Cross-family generalization & conflict-aware prompt mitigation (W5)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W5_PATH = ROOT / "results" / "tables" / "w5_crossfamily_cot" / "summary.json"
OUT_PNG = ROOT / "results" / "figures" / "w5_crossfamily_and_conflict_prompt.png"


def _short(tag: str) -> str:
    return (
        tag.replace("Qwen2.5-", "Qwen-")
        .replace("Mistral-7B-v0.3", "Mistral-7B")
        .replace("Llama-3.2-3B", "Llama-3.2-3B")
        .replace(" (4bit, conflict-prompt)", "\n4bit + conflict")
        .replace(" (4bit, std)", "\n4bit std")
        .replace(" (fp16, std)", "\nfp16 std")
    )


def main() -> None:
    d = json.loads(W5_PATH.read_text(encoding="utf-8"))
    models = d["models"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.45), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: grouped bars (contradiction abstention vs valid-doc false abstention)
    labels = [_short(m["tag"]) for m in models]
    contra = [m["contra_abstain_pct"] for m in models]
    false_a = [m["false_abstain_pct"] for m in models]
    x = np.arange(len(models))
    w = 0.36
    axes[0].bar(x - w / 2, contra, w, label="Contradiction Abst. % (higher better)", color="#1e3a8a")
    axes[0].bar(x + w / 2, false_a, w, label="Valid-Doc False Abst. % (lower better)", color="#f59e0b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.2)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Prompt-Abstention Rate (%)")
    axes[0].set_title(f"A. Cross-Family & Prompt Mitigation (Paired n={d['n_paired']})")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Pareto scatter (false abstention vs contradiction abstention)
    for m in models:
        is_qwen = m["tag"].startswith("Qwen")
        is_cf = "conflict" in m["tag"]
        color = "#059669" if is_cf else ("#1e3a8a" if is_qwen else "#dc2626")
        marker = "D" if is_cf else ("o" if is_qwen else "s")
        axes[1].scatter(m["false_abstain_pct"], m["contra_abstain_pct"], s=85, color=color, marker=marker, zorder=3)
        axes[1].annotate(
            _short(m["tag"]).replace("\n", " "),
            (m["false_abstain_pct"], m["contra_abstain_pct"]),
            xytext=(5, 4), textcoords="offset points", fontsize=6.7,
        )
    # Ideal corner marker
    axes[1].scatter([0], [100], s=70, color="#64748b", marker="*", zorder=2, label="Ideal (0% false, 100% contra)")
    axes[1].set_xlim(-5, 78)
    axes[1].set_ylim(0, 108)
    axes[1].set_xlabel("Valid-Doc False Abstention % (lower better)")
    axes[1].set_ylabel("Contradiction Abstention % (higher better)")
    axes[1].set_title("B. Abstention–Utility Pareto Frontier")
    axes[1].legend(frameon=False, fontsize=7.2, loc="lower right")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
