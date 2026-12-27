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
        .replace(" (4bit, conflict-prompt)", "\n4bit + conflict")
        .replace(" (4bit, std)", "\n4bit std")
        .replace(" (fp16, std)", "\nfp16 std")
    )


def main() -> None:
    d = json.loads(W5_PATH.read_text(encoding="utf-8"))
    models = d["models"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.55), gridspec_kw={"width_ratios": [1.32, 1.05]})

    # Left: grouped bars (contradiction abstention vs valid-doc false abstention)
    labels = [_short(m["tag"]) for m in models]
    contra = [m["contra_abstain_pct"] for m in models]
    false_a = [m["false_abstain_pct"] for m in models]
    x = np.arange(len(models))
    w = 0.36
    axes[0].bar(x - w / 2, contra, w, label="Contradiction Abst. % (higher better)", color="#1e3a8a")
    axes[0].bar(x + w / 2, false_a, w, label="Valid-Doc False Abst. % (lower better)", color="#f59e0b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.1)
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Prompt-Abstention Rate (%)")
    axes[0].set_title(f"A. Cross-Family & Prompt Mitigation (Paired n={d['n_paired']})")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Pareto scatter with J=0 diagonal & leader-line callouts into open whitespace
    callouts = {
        "Qwen2.5-3B (4bit, std)": (22, 86, "Qwen-3B 4bit (J=+17.5)"),
        "Qwen2.5-3B (fp16, std)": (12, 74, "Qwen-3B fp16 (J=+16.9)"),
        "Llama-3.2-3B (fp16, std)": (8, 60, "Llama-3.2-3B (J=+8.1)"),
        "Mistral-7B-v0.3 (4bit, std)": (6, 46, "Mistral-7B 4bit (J=−0.6)"),
        "Qwen2.5-7B (4bit, conflict-prompt)": (46, 94, "Qwen-7B + conflict (J=+7.5)"),
        "Qwen2.5-1.5B (fp16, std)": (52, 34, "Qwen-1.5B fp16 (J=−9.4)"),
        "Qwen2.5-7B (4bit, std)": (12, 16, "Qwen-7B 4bit std (J=+7.5)"),
    }
    by_tag = {m["tag"]: m for m in models}
    axes[1].plot([0, 82], [0, 82], linestyle="--", color="#94a3b8", linewidth=1.0, label="No discrimination (J = 0)")
    # Arrow showing parallel shift under conflict prompt (slope = 1.0!)
    if "Qwen2.5-7B (4bit, std)" in by_tag and "Qwen2.5-7B (4bit, conflict-prompt)" in by_tag:
        a = by_tag["Qwen2.5-7B (4bit, std)"]
        b = by_tag["Qwen2.5-7B (4bit, conflict-prompt)"]
        axes[1].annotate(
            "",
            xy=(b["false_abstain_pct"], b["contra_abstain_pct"]),
            xytext=(a["false_abstain_pct"], a["contra_abstain_pct"]),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6, ls=":"),
            zorder=2,
        )
        axes[1].text(27, 29, "+40.0 pp both\n(ΔJ = 0.0 pp)", fontsize=6.8, color="#047857", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#a7f3d0", lw=0.7))

    for m in models:
        is_qwen = m["tag"].startswith("Qwen")
        is_cf = "conflict" in m["tag"]
        color = "#059669" if is_cf else ("#1e3a8a" if is_qwen else "#dc2626")
        marker = "D" if is_cf else ("o" if is_qwen else "s")
        px, py = m["false_abstain_pct"], m["contra_abstain_pct"]
        axes[1].scatter(px, py, s=82, color=color, marker=marker, zorder=4)
        tx, ty, txt = callouts.get(m["tag"], (px + 4, py + 4, m["tag"]))
        axes[1].annotate(
            txt,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.5,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7, shrinkA=2, shrinkB=4),
            zorder=3,
        )
    axes[1].scatter([0], [100], s=85, color="#64748b", marker="*", zorder=4, label="Ideal (0% false, 100% contra)")
    axes[1].set_xlim(-6, 86)
    axes[1].set_ylim(0, 109)
    axes[1].set_xlabel("Valid-Doc False Abstention % (lower better)")
    axes[1].set_ylabel("Contradiction Abstention % (higher better)")
    axes[1].set_title("B. Conflict Discrimination (J = TPR − FPR) & Prompt Shift")
    axes[1].legend(frameon=False, fontsize=7.0, loc="lower right")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
