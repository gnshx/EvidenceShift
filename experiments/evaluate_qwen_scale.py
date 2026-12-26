#!/usr/bin/env python3
"""Evaluate paired Qwen2.5 scale sweep (1.5B vs 3B vs 7B-4bit) on identical 640 examples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evidenceshift.calibration import METHOD_REGISTRY
from evidenceshift.data.splits import make_group_three_way_split
from evidenceshift.generation.base import detect_refusal_cue
from evaluation.runner import evaluate_split_manifest
from experiments.evaluate_sufficiency_fixed import load_patched_records

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"


def _summarize_model(label: str, precision: str, gen_path: Path, feat_path: Path, keep_ids: set[str] | None) -> Dict:
    recs, _ = load_patched_records(gen_path, feat_path)
    if keep_ids is not None:
        recs = [r for r in recs if r.example_id in keep_ids]

    miss_tot = miss_ab = con_tot = con_ab = norm_tot = norm_fa = 0
    for r in recs:
        ab = bool(r.metadata.get("has_refusal_cue"))
        if r.condition == "missing_evidence":
            miss_tot += 1
            miss_ab += int(ab)
        elif r.condition == "contradictory_evidence":
            con_tot += 1
            con_ab += int(ab)
        else:
            norm_tot += 1
            norm_fa += int(ab)

    m_in = make_group_three_way_split(recs, cal_fraction=0.20, test_fraction=0.25, seed=42)
    rep = evaluate_split_manifest(
        recs, m_in, METHOD_REGISTRY, target_risk_alphas=(0.10,), n_bootstrap=300, seed=42
    )
    ms = rep["methods"]
    return {
        "label": label,
        "precision": precision,
        "n_examples": len(recs),
        "missing_abstain_pct": 100.0 * miss_ab / max(1, miss_tot),
        "contra_abstain_pct": 100.0 * con_ab / max(1, con_tot),
        "false_abstain_pct": 100.0 * norm_fa / max(1, norm_tot),
        "b2_aurc": float(ms["model_confidence"]["aurc"]),
        "b5_aurc": float(ms["surerag_set_baseline"]["aurc"]),
        "m1_aurc": float(ms["combined_logreg"]["aurc"]),
        "m5_aurc": float(ms["combined_monotone_logreg"]["aurc"]),
        "m5_ece": float(ms["combined_monotone_logreg"]["ece"]),
        "gen_ms": float(np.mean([r.generation_latency_ms for r in recs])),
    }


def main() -> None:
    specs = [
        (
            "Qwen2.5-1.5B", "fp16",
            ROOT / "results/kaggle_w3_scale/outputs/raw/qwen15b_40_gen.jsonl",
            ROOT / "results/kaggle_w3_scale/outputs/raw/qwen15b_40_features.jsonl",
        ),
        (
            "Qwen2.5-3B", "fp16",
            ROOT / "results/kaggle_qwen3b/outputs/raw/qwen3b_corruptions_gen.jsonl",
            ROOT / "results/kaggle_qwen3b/outputs/raw/qwen3b_corruptions_features.jsonl",
        ),
        (
            "Qwen2.5-7B", "4bit-nf4",
            ROOT / "results/kaggle_w3_scale/outputs/raw/qwen7b_4bit_40_gen.jsonl",
            ROOT / "results/kaggle_w3_scale/outputs/raw/qwen7b_4bit_40_features.jsonl",
        ),
    ]
    present = [s for s in specs if s[2].exists() and s[3].exists()]
    if not present:
        raise SystemExit("No Qwen scale files found.")

    # Intersect example_ids so comparison is strictly paired across all available models
    id_sets = [
        {json.loads(l)["example_id"] for l in s[3].open() if l.strip()}
        for s in present
    ]
    common_ids = set.intersection(*id_sets)
    print(f"Paired intersection across {len(present)} models: {len(common_ids)} examples")

    rows: List[Dict] = []
    for label, prec, gp, fp in present:
        row = _summarize_model(label, prec, gp, fp, common_ids)
        rows.append(row)
        print(
            f"  {label:14s} ({prec:8s}) n={row['n_examples']} | "
            f"miss={row['missing_abstain_pct']:5.1f}% contra={row['contra_abstain_pct']:5.1f}% false={row['false_abstain_pct']:5.1f}% | "
            f"B2={row['b2_aurc']:.4f} B5={row['b5_aurc']:.4f} M1={row['m1_aurc']:.4f} M5={row['m5_aurc']:.4f} | {row['gen_ms']:.0f}ms"
        )

    out_dir = TABLES / "qwen_scale_paired"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps({"n_paired": len(common_ids), "models": rows}, indent=2), encoding="utf-8"
    )

    # Combined Week 3 Figure: Verifier Comparison (left) + Paired Qwen Scale (right)
    hb_base = json.loads((TABLES / "lodo_halubench_500perdom_deberta_base/summary.json").read_text())
    hb_sm_path = TABLES / "lodo_hb_500_deberta_small_adaptive/summary.json"
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    if hb_sm_path.exists():
        hb_sm = json.loads(hb_sm_path.read_text())
        doms = [f["test_domain"] for f in hb_sm["folds"]]
        x = np.arange(len(doms))
        w3_cpu = json.loads((TABLES / "week3_cpu_fixes/summary.json").read_text())
        b_map = {f["test_domain"]: f["methods"]["combined_monotone_logreg"]["aurc"] for f in w3_cpu["halubench_adaptive"]["folds"]}
        s_map = {f["test_domain"]: f["methods"]["combined_monotone_logreg"]["aurc"] for f in hb_sm["folds"]}
        axes[0].bar(x - 0.19, [b_map[d] for d in doms], 0.38, label="DeBERTa-v3-base (184M)")
        axes[0].bar(x + 0.19, [s_map[d] for d in doms], 0.38, label="DeBERTa-v3-small (44M)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(doms, rotation=25, ha="right")
        axes[0].set_ylabel("M5 Monotone AURC (lower is better)")
        axes[0].set_title("Verifier Scale on HaluBench (Chunk + Adaptive)")
        axes[0].legend(frameon=False)
        axes[0].grid(axis="y", alpha=0.25)

    xl = np.arange(len(rows))
    w = 0.25
    axes[1].bar(xl - w, [r["missing_abstain_pct"] for r in rows], w, label="Missing Evid. Abst. %")
    axes[1].bar(xl, [r["contra_abstain_pct"] for r in rows], w, label="Contradiction Abst. %")
    axes[1].bar(xl + w, [r["false_abstain_pct"] for r in rows], w, label="False Abst. % (lower better)")
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels([f"{r['label']}\n({r['precision']})" for r in rows])
    axes[1].set_ylabel("Prompt-Abstention Rate (%)")
    axes[1].set_title(f"Paired Qwen2.5 Self-Abstention (n={len(common_ids)})")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "week3_verifier_and_scale.png", dpi=180)
    plt.close(fig)
    print(f"Wrote {FIGS / 'week3_verifier_and_scale.png'}")


if __name__ == "__main__":
    main()
