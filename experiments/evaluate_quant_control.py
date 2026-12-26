#!/usr/bin/env python3
"""Decompose contradiction blind spot into quantization (3B fp16 vs 4-bit) vs scale (3B vs 7B 4-bit)."""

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
from evaluation.runner import evaluate_split_manifest
from experiments.evaluate_sufficiency_fixed import load_patched_records

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"


def _summarize(label: str, precision: str, gp: Path, fp: Path, keep_ids: set[str]) -> Dict:
    recs, _ = load_patched_records(gp, fp)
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
    rep = evaluate_split_manifest(recs, m_in, METHOD_REGISTRY, target_risk_alphas=(0.10,), n_bootstrap=300, seed=42)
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
        ("Qwen2.5-1.5B", "fp16", ROOT / "results/kaggle_w3_scale/outputs/raw/qwen15b_40_gen.jsonl", ROOT / "results/kaggle_w3_scale/outputs/raw/qwen15b_40_features.jsonl"),
        ("Qwen2.5-3B", "fp16", ROOT / "results/kaggle_qwen3b/outputs/raw/qwen3b_corruptions_gen.jsonl", ROOT / "results/kaggle_qwen3b/outputs/raw/qwen3b_corruptions_features.jsonl"),
        ("Qwen2.5-3B", "4bit-nf4", ROOT / "results/kaggle_w4/outputs/raw/qwen3b_4bit_40_gen.jsonl", ROOT / "results/kaggle_w4/outputs/raw/qwen3b_4bit_40_features.jsonl"),
        ("Qwen2.5-7B", "4bit-nf4", ROOT / "results/kaggle_w3_scale/outputs/raw/qwen7b_4bit_40_gen.jsonl", ROOT / "results/kaggle_w3_scale/outputs/raw/qwen7b_4bit_40_features.jsonl"),
    ]
    present = [s for s in specs if s[2].exists() and s[3].exists()]
    if len(present) < 2:
        raise SystemExit(f"Need >=2 models, found {len(present)}")
    id_sets = [{json.loads(l)["example_id"] for l in s[3].open() if l.strip()} for s in present]
    common = set.intersection(*id_sets)
    rows: List[Dict] = []
    for label, prec, gp, fp in present:
        r = _summarize(label, prec, gp, fp, common)
        rows.append(r)
        print(f"  {label:12s} {prec:8s} n={r['n_examples']} | miss={r['missing_abstain_pct']:5.1f}% contra={r['contra_abstain_pct']:5.1f}% false={r['false_abstain_pct']:5.1f}% | B2={r['b2_aurc']:.4f} M5={r['m5_aurc']:.4f} ECE={r['m5_ece']:.4f}")

    by_key = {(r["label"], r["precision"]): r for r in rows}
    decomp = {}
    if ("Qwen2.5-3B", "fp16") in by_key and ("Qwen2.5-3B", "4bit-nf4") in by_key:
        a, b = by_key[("Qwen2.5-3B", "fp16")], by_key[("Qwen2.5-3B", "4bit-nf4")]
        decomp["delta_quant_3b"] = {
            "missing_pp": round(b["missing_abstain_pct"] - a["missing_abstain_pct"], 2),
            "contra_pp": round(b["contra_abstain_pct"] - a["contra_abstain_pct"], 2),
            "false_pp": round(b["false_abstain_pct"] - a["false_abstain_pct"], 2),
        }
    if ("Qwen2.5-3B", "4bit-nf4") in by_key and ("Qwen2.5-7B", "4bit-nf4") in by_key:
        a, b = by_key[("Qwen2.5-3B", "4bit-nf4")], by_key[("Qwen2.5-7B", "4bit-nf4")]
        decomp["delta_scale_4bit"] = {
            "missing_pp": round(b["missing_abstain_pct"] - a["missing_abstain_pct"], 2),
            "contra_pp": round(b["contra_abstain_pct"] - a["contra_abstain_pct"], 2),
            "false_pp": round(b["false_abstain_pct"] - a["false_abstain_pct"], 2),
        }

    # Exact paired McNemar tests on identical prompt IDs
    from scipy.stats import binomtest
    from evidenceshift.generation.base import detect_refusal_cue

    def _ref_map(gp: Path) -> Dict[str, tuple[str, bool]]:
        return {
            r["example_id"]: (r["condition"], detect_refusal_cue(r["answer"] or ""))
            for r in (json.loads(l) for l in gp.open("r", encoding="utf-8") if l.strip())
            if r["example_id"] in common
        }

    def _mcnemar(ma: Dict[str, tuple[str, bool]], mb: Dict[str, tuple[str, bool]]) -> Dict[str, Dict]:
        out_m: Dict[str, Dict] = {}
        for cname, cset in (
            ("missing_evidence", {"missing_evidence"}),
            ("contradictory_evidence", {"contradictory_evidence"}),
            ("normal_plus_distractor", {"normal", "distractor_docs"}),
        ):
            sub = [eid for eid in common if ma[eid][0] in cset]
            n10 = sum(1 for eid in sub if ma[eid][1] and not mb[eid][1])
            n01 = sum(1 for eid in sub if not ma[eid][1] and mb[eid][1])
            pval = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
            out_m[cname] = {"n": len(sub), "a_only": n10, "b_only": n01, "p_value": pval}
        return out_m

    by_gp = {(lbl, pr): gp for lbl, pr, gp, _ in present}
    mcnemar: Dict[str, Dict] = {}
    if ("Qwen2.5-3B", "fp16") in by_gp and ("Qwen2.5-3B", "4bit-nf4") in by_gp:
        mcnemar["delta_quant_3b"] = _mcnemar(_ref_map(by_gp[("Qwen2.5-3B", "fp16")]), _ref_map(by_gp[("Qwen2.5-3B", "4bit-nf4")]))
    if ("Qwen2.5-3B", "4bit-nf4") in by_gp and ("Qwen2.5-7B", "4bit-nf4") in by_gp:
        mcnemar["delta_scale_4bit"] = _mcnemar(_ref_map(by_gp[("Qwen2.5-3B", "4bit-nf4")]), _ref_map(by_gp[("Qwen2.5-7B", "4bit-nf4")]))
    if decomp:
        print("DECOMPOSITION:", decomp)
    if mcnemar:
        print("MCNEMAR:", mcnemar)

    out_dir = TABLES / "qwen_quant_control"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps({"n_paired": len(common), "models": rows, "decomposition": decomp, "mcnemar": mcnemar}, indent=2),
        encoding="utf-8",
    )

    # Update Figure 4 with 4-bar Quantization Control + Verifier Comparison
    hb_sm_path = TABLES / "lodo_hb_500_deberta_small_adaptive/summary.json"
    w3_cpu_path = TABLES / "week3_cpu_fixes/summary.json"
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))

    if hb_sm_path.exists() and w3_cpu_path.exists():
        hb_sm = json.loads(hb_sm_path.read_text())
        doms = [f["test_domain"] for f in hb_sm["folds"]]
        x = np.arange(len(doms))
        w3_cpu = json.loads(w3_cpu_path.read_text())
        b_map = {f["test_domain"]: f["methods"]["combined_monotone_logreg"]["aurc"] for f in w3_cpu["halubench_adaptive"]["folds"]}
        s_map = {f["test_domain"]: f["methods"]["combined_monotone_logreg"]["aurc"] for f in hb_sm["folds"]}
        axes[0].bar(x - 0.19, [b_map[d] for d in doms], 0.38, label="DeBERTa-v3-base (184M)")
        axes[0].bar(x + 0.19, [s_map[d] for d in doms], 0.38, label="DeBERTa-v3-small (44M)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(doms, rotation=22, ha="right")
        axes[0].set_ylabel("M5 Monotone AURC (lower is better)")
        axes[0].set_title("Verifier Scale on HaluBench (Chunk + Adaptive)")
        axes[0].legend(frameon=False, fontsize=8)
        axes[0].grid(axis="y", alpha=0.25)

    xl = np.arange(len(rows))
    w = 0.25
    axes[1].bar(xl - w, [r["missing_abstain_pct"] for r in rows], w, label="Missing Evid. Abst. %")
    axes[1].bar(xl, [r["contra_abstain_pct"] for r in rows], w, label="Contradiction Abst. %")
    axes[1].bar(xl + w, [r["false_abstain_pct"] for r in rows], w, label="False Abst. % (lower better)")
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels([f"{r['label'].replace('Qwen2.5-', '')}\n({r['precision']})" for r in rows])
    axes[1].set_ylim(0, 118)
    axes[1].set_ylabel("Prompt-Abstention Rate (%)")
    axes[1].set_title(f"Scale vs. Quantization Control (Paired n={len(common)})")
    axes[1].legend(frameon=False, fontsize=7.6, loc="upper center", ncol=2)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "week3_verifier_and_scale.png", dpi=180)
    plt.close(fig)
    print(f"Updated {FIGS / 'week3_verifier_and_scale.png'}")


if __name__ == "__main__":
    main()
