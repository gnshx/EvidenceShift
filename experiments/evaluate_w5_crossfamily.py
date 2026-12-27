#!/usr/bin/env python3
"""Evaluate cross-family (Llama-3.2-3B, Mistral-7B) & Qwen2.5-7B conflict-prompt mitigation.

Pairs 1-to-1 on the exact 320 prompts (40 base x 4 domains x 2 conditions: normal + contradictory_evidence).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.stats import binomtest

from evidenceshift.generation.base import detect_refusal_cue

ROOT = Path(__file__).resolve().parents[1]


def _load_std(path: Path) -> Dict[str, Dict]:
    out = {}
    for line in path.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["condition"] not in ("normal", "contradictory_evidence"):
            continue
        ans = r.get("answer") or ""
        lp = r.get("mean_logprob")
        if lp is None and isinstance(r.get("model_confidence"), dict):
            lp = r["model_confidence"].get("mean_logprob")
        out[r["example_id"]] = {
            "domain": r["domain"],
            "condition": r["condition"],
            "ref": detect_refusal_cue(ans),
            "lp": float(lp) if lp is not None else float("nan"),
        }
    return out


def _summarize(tag: str, rows: Dict[str, Dict], ids: list[str]) -> Dict:
    con = [rows[i] for i in ids if rows[i]["condition"] == "contradictory_evidence"]
    nor = [rows[i] for i in ids if rows[i]["condition"] == "normal"]
    missed_lps = [r["lp"] for r in con if not r["ref"] and r["lp"] == r["lp"]]
    con_pct = 100.0 * sum(r["ref"] for r in con) / max(1, len(con))
    nor_pct = 100.0 * sum(r["ref"] for r in nor) / max(1, len(nor))
    return {
        "tag": tag,
        "n_contra": len(con),
        "contra_abstain_pct": round(con_pct, 2),
        "n_normal": len(nor),
        "false_abstain_pct": round(nor_pct, 2),
        "youden_j_pp": round(con_pct - nor_pct, 2),
        "missed_contra_mean_logprob": round(float(np.mean(missed_lps)), 4) if missed_lps else None,
        "n_missed_contra": len(missed_lps),
    }


def _mcnemar(a: Dict[str, Dict], b: Dict[str, Dict], ids: list[str], cond: str) -> Dict:
    sub = [i for i in ids if a[i]["condition"] == cond]
    n10 = sum(1 for i in sub if a[i]["ref"] and not b[i]["ref"])
    n01 = sum(1 for i in sub if not a[i]["ref"] and b[i]["ref"])
    p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {"n": len(sub), "a_only": n10, "b_only": n01, "p_value": p}


def main() -> None:
    specs = [
        ("Qwen2.5-1.5B (fp16, std)", ROOT / "results/kaggle_w3_scale/outputs/raw/qwen15b_40_gen.jsonl"),
        ("Qwen2.5-3B (fp16, std)", ROOT / "results/kaggle_qwen3b/outputs/raw/qwen3b_corruptions_gen.jsonl"),
        ("Qwen2.5-3B (4bit, std)", ROOT / "results/kaggle_w4/outputs/raw/qwen3b_4bit_40_gen.jsonl"),
        ("Qwen2.5-7B (4bit, std)", ROOT / "results/kaggle_w3_scale/outputs/raw/qwen7b_4bit_40_gen.jsonl"),
        ("Qwen2.5-7B (4bit, conflict-prompt)", ROOT / "results/kaggle_w5/outputs/raw/qwen7b_4bit_conflict_prompt.jsonl"),
        ("Llama-3.2-3B (fp16, std)", ROOT / "results/kaggle_w5/outputs/raw/llama32_3b_fp16.jsonl"),
        ("Mistral-7B-v0.3 (4bit, std)", ROOT / "results/kaggle_w5/outputs/raw/mistral7b_4bit.jsonl"),
    ]
    loaded = [(tag, _load_std(p)) for tag, p in specs if p.exists()]
    if len(loaded) < 2:
        raise SystemExit(f"Need >=2 files, found {len(loaded)}")
    common = sorted(set.intersection(*(set(r.keys()) for _, r in loaded)))
    by_tag = {tag: r for tag, r in loaded}

    print(f"Paired prompts: n={len(common)} (contra={sum(by_tag[loaded[0][0]][i]['condition']=='contradictory_evidence' for i in common)}, normal={sum(by_tag[loaded[0][0]][i]['condition']=='normal' for i in common)})")
    summaries = []
    for tag, rows in loaded:
        s = _summarize(tag, rows, common)
        summaries.append(s)
        print(f"  {tag:36s} | contra={s['contra_abstain_pct']:5.1f}% | false={s['false_abstain_pct']:5.1f}% | missed_lp={s['missed_contra_mean_logprob']}")

    tests = {}
    for label, ta, tb in [
        ("qwen7b_std_vs_conflict_prompt", "Qwen2.5-7B (4bit, std)", "Qwen2.5-7B (4bit, conflict-prompt)"),
        ("qwen3b_vs_llama32_3b", "Qwen2.5-3B (fp16, std)", "Llama-3.2-3B (fp16, std)"),
        ("qwen7b_vs_mistral7b", "Qwen2.5-7B (4bit, std)", "Mistral-7B-v0.3 (4bit, std)"),
        ("llama32_3b_vs_mistral7b", "Llama-3.2-3B (fp16, std)", "Mistral-7B-v0.3 (4bit, std)"),
    ]:
        if ta in by_tag and tb in by_tag:
            tests[label] = {
                "contradictory_evidence": _mcnemar(by_tag[ta], by_tag[tb], common, "contradictory_evidence"),
                "normal": _mcnemar(by_tag[ta], by_tag[tb], common, "normal"),
            }
            print(f"  McNemar {label}: {tests[label]}")

    out_dir = ROOT / "results/tables/w5_crossfamily_cot"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps({"n_paired": len(common), "models": summaries, "mcnemar": tests}, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
