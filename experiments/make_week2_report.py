#!/usr/bin/env python3
"""Generate publication-grade Week 2 figures and Markdown summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_truncation_ablation(variants: Dict[str, Path], out_png: Path) -> List[str]:
    available = {k: _load_json(v) for k, v in variants.items() if v.exists()}
    if not available:
        return []

    first = next(iter(available.values()))
    domains = [f["test_domain"] for f in first["folds"]]
    x = np.arange(len(domains))
    width = 0.8 / len(available)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    lines = [
        "## 1. HaluBench 2x2 Truncation & Hypothesis Ablation (`n=500/domain`, `DeBERTa-v3-base`)",
        "",
        "### `combined_logreg` (`M1`) vs `combined_monotone_logreg` (`M5`) AURC ↓",
        "",
        "| Domain | " + " | ".join(f"{k} (M1/M5)" for k in available.keys()) + " |",
        "|---|" + "|".join(["---:"] * len(available)) + "|",
    ]

    dom_vals: Dict[str, Dict[str, str]] = {d: {} for d in domains}
    for i, (label, data) in enumerate(available.items()):
        vals_m5 = []
        for f in data["folds"]:
            m1 = float(f["methods"].get("combined_logreg", {}).get("aurc", np.nan))
            m5 = float(f["methods"].get("combined_monotone_logreg", {}).get("aurc", np.nan))
            vals_m5.append(m5 if np.isfinite(m5) else m1)
            dom_vals[f["test_domain"]][label] = f"{m1:.4f} / {m5:.4f}"
        ax.bar(x + (i - (len(available) - 1) / 2) * width, vals_m5, width, label=label)

    for d in domains:
        lines.append(f"| `{d}` | " + " | ".join(dom_vals[d].get(k, "N/A") for k in available.keys()) + " |")

    ax.set_xticks(x)
    ax.set_xticklabels(domains, rotation=15)
    ax.set_ylabel("AURC (lower is better)")
    ax.set_title("HaluBench LODO (M5 Monotone): Chunking × Q+A Hypothesis Ablation")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return lines


def plot_sufficiency_suite(summary_path: Path, out_png: Path) -> List[str]:
    if not summary_path.exists():
        return []
    data = _load_json(summary_path)
    methods_order = [
        "always_answer",
        "model_confidence",
        "retrieval_score",
        "evidence_verification",
        "surerag_set_baseline",
        "combined_logreg",
        "combined_logreg_zshift",
        "combined_monotone_logreg",
        "combined_conformal_risk",
    ]
    short = {
        "always_answer": "B1 Always",
        "model_confidence": "B2 Logprob",
        "retrieval_score": "B3 BM25",
        "evidence_verification": "B4 NLI",
        "surerag_set_baseline": "B5 SURE-RAG",
        "combined_logreg": "M1 LogReg",
        "combined_logreg_zshift": "M3 Z-Shift",
        "combined_monotone_logreg": "M5 Monotone",
        "combined_conformal_risk": "M4 CP-Risk",
    }

    in_dom = data["in_domain"]["methods"]
    lines = [
        "## 2. Qwen2.5-3B-Instruct Real Logprobs — Clean 50/50 Evidence Sufficiency (`k=3` uniform)",
        "",
        "### Raw Generator Prompt-Abstention (`INSUFFICIENT_EVIDENCE` regex fixed, `n=400/condition`)",
        "",
        "| Condition | Abstained | Answered | Rate |",
        "|---|---:|---:|---:|",
    ]
    for cond, cnt in data["stats"]["raw_abstain_by_condition"].items():
        ab = int(cnt.get("abstained", 0))
        an = int(cnt.get("answered", 0))
        tot = max(1, ab + an)
        lines.append(f"| `{cond}` | {ab} | {an} | {100.0 * ab / tot:.1f}% abstained |")

    lines += [
        "",
        f"### Pooled In-Domain (`n_test={data['in_domain']['n_test']}`, `sufficient_rate={data['in_domain']['test_positive_rate']:.3f}`)",
        "",
        "| Method | AURC ↓ | ECE ↓ | Brier ↓ | Cov@0.10 | dRisk@0.10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels, aurcs, covs = [], [], []
    for m in methods_order:
        st = in_dom.get(m, {})
        if not st.get("available"):
            continue
        r10 = st["by_target_risk"]["0.10"]["test_locked"]
        rv = r10["risk_violation"]
        rv_s = f"{rv:+.3f}" if isinstance(rv, (int, float)) and rv == rv else "N/A"
        lines.append(
            f"| `{m}` | {st['aurc']:.4f} | {st['ece']:.4f} | {st['brier']:.4f} | "
            f"{r10['coverage']:.3f} | {rv_s} |"
        )
        labels.append(short[m])
        aurcs.append(float(st["aurc"]))
        covs.append(float(r10["coverage"]))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(labels))
    axes[0].bar(x, aurcs, color="#2563eb")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=30, ha="right")
    axes[0].set_ylabel("AURC (lower is better)")
    axes[0].set_title("Sufficiency Detection (Real Qwen2.5-3B + k=3 BM25 + NLI): AURC")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, covs, color="#059669")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=30, ha="right")
    axes[1].set_ylabel("Locked Coverage at Target Risk α = 0.10")
    axes[1].set_title("Deployable Coverage @ α=0.10 (Threshold Locked on cal)")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    lines += [
        "",
        "### Leave-One-Block-Out Ablation (In-Domain Sufficiency)",
        "",
        "| Variant | #Feat | AURC ↓ | AUROC ↑ | Brier ↓ | ECE ↓ | Cov@0.10 | dRisk@0.10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, v in data.get("block_ablations", {}).items():
        rv = v.get("risk_violation_010")
        rv_s = f"{rv:+.3f}" if rv is not None else "N/A"
        lines.append(
            f"| `{name}` | {int(v['n_features'])} | {v['aurc']:.4f} | {v['auroc']:.4f} | "
            f"{v['brier']:.4f} | {v['ece']:.4f} | {v['cov_at_010']:.3f} | {rv_s} |"
        )

    lines += [
        "",
        "### LODO Unseen-Domain Sufficiency AURC ↓ (with Real `B2` Token Logprobs)",
        "",
        "| Domain | B2 Logprob | B3 BM25 | B4 NLI | B5 SURE-RAG | M1 LogReg | M3 Z-Shift | M5 Monotone | M1 dRisk@0.10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fold in data["lodo"]:
        ms = fold["methods"]
        r10 = ms["combined_logreg"]["by_target_risk"]["0.10"]["test_locked"]
        rv = r10["risk_violation"]
        rv_s = f"{rv:+.3f}" if isinstance(rv, (int, float)) and rv == rv else "N/A"
        lines.append(
            f"| `{fold['test_domain']}` | {ms['model_confidence']['aurc']:.4f} | "
            f"{ms['retrieval_score']['aurc']:.4f} | {ms['evidence_verification']['aurc']:.4f} | "
            f"{ms['surerag_set_baseline']['aurc']:.4f} | {ms['combined_logreg']['aurc']:.4f} | "
            f"{ms['combined_logreg_zshift']['aurc']:.4f} | {ms['combined_monotone_logreg']['aurc']:.4f} | {rv_s} |"
        )
    return lines


def plot_ragtruth_ablation(summary_path: Path, out_png: Path) -> List[str]:
    if not summary_path.exists():
        return []
    data = _load_json(summary_path)
    lines = [
        "## 3. ParticleMedia/RAGTruth Full Dataset (`n=17,617`) & `implicit_true` Sensitivity Ablation",
        "",
        "| Policy | Split | n_test | pos_rate | B5 SURE-RAG | M1 Combined | M3 Z-Shift | M5 Monotone | M5 ECE | M3 dRisk@0.10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    bar_labels, sr_vals, m1_vals, m5_vals = [], [], [], []
    for pol_name, pol in data["policies"].items():
        short_pol = "strict" if "strict" in pol_name else "relaxed"
        for rep in [pol["official"]] + pol["lodo"]:
            ms = rep["methods"]
            dname = rep["test_domain"]
            rv = ms["combined_logreg_zshift"]["by_target_risk"]["0.10"]["test_locked"]["risk_violation"]
            rv_s = f"{rv:+.3f}" if isinstance(rv, (int, float)) and rv == rv else "N/A"
            lines.append(
                f"| `{short_pol}` | `{dname}` | {rep['n_test']} | {rep['test_positive_rate']:.3f} | "
                f"{ms['surerag_set_baseline']['aurc']:.4f} | {ms['combined_logreg']['aurc']:.4f} | "
                f"{ms['combined_logreg_zshift']['aurc']:.4f} | {ms['combined_monotone_logreg']['aurc']:.4f} | "
                f"{ms['combined_monotone_logreg']['ece']:.4f} | {rv_s} |"
            )
            if short_pol == "strict":
                bar_labels.append(dname.replace("official_test_all_tasks", "Official Test"))
                sr_vals.append(ms["surerag_set_baseline"]["aurc"])
                m1_vals.append(ms["combined_logreg"]["aurc"])
                m5_vals.append(ms["combined_monotone_logreg"]["aurc"])

    x = np.arange(len(bar_labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.bar(x - w, sr_vals, w, label="B5 SURE-RAG")
    ax.bar(x, m1_vals, w, label="M1 Combined")
    ax.bar(x + w, m5_vals, w, label="M5 Monotone")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels)
    ax.set_ylabel("AURC (lower is better)")
    ax.set_title("RAGTruth (17,617 rows) Official Test & Cross-Task LODO (Strict Policy)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return lines


def main() -> None:
    root = Path("results")
    tables = root / "tables"
    figs = root / "figures"
    md = ["# EvidenceShift — Week 2 Empirical Summary", ""]

    md += plot_truncation_ablation(
        {
            "trunc512+claim": tables / "lodo_halubench_500perdom_deberta_base/summary.json",
            "chunk+claim": tables / "lodo_hb_500_chunked/summary.json",
            "trunc512+QA_hyp": tables / "lodo_hb_500_qahyp/summary.json",
            "chunk+QA_hyp": tables / "lodo_hb_500_chunked_qahyp/summary.json",
        },
        figs / "halubench_2x2_ablation.png",
    )
    md.append("")
    md += plot_sufficiency_suite(
        tables / "qwen3b_sufficiency_fixed/summary.json",
        figs / "qwen3b_sufficiency_suite.png",
    )
    md.append("")
    md += plot_ragtruth_ablation(
        tables / "ragtruth_full_ablation/summary.json",
        figs / "ragtruth_lodo_ablation.png",
    )

    out_md = tables / "WEEK2_SUMMARY.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
