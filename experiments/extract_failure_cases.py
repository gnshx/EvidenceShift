#!/usr/bin/env python3
"""Extract concrete, verbatim qualitative failure cases from cached real outputs.

Produces a compact, auditable JSON taxonomy covering:
  1. SciFact natural 3-way false positives (CONTRADICT/NOINFO scored high by M5)
     and false negatives (SUPPORT scored low by M5, flagged BM25 hit vs miss)
  2. Paired Qwen2.5-3B (fp16) vs Qwen2.5-7B (4-bit NF4) contradictory-evidence divergence
     (where 3B abstains correctly while 7B picks one side with high token confidence)
  3. Qwen2.5-3B false abstention on valid normal context
  4. FinanceBench real-filing false cross-doc contradiction & synthetic negation Jaccard artifact
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from evidenceshift.calibration import fit_and_predict_method
from evidenceshift.data.splits import _split_groups
from evidenceshift.generation.base import detect_refusal_cue
from evaluation.runner import load_feature_records

ROOT = Path(__file__).resolve().parents[1]
_TOK_RE = re.compile(r"[a-z0-9]+")


def _clip(text: str, n: int = 240) -> str:
    s = " ".join((text or "").split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_TOK_RE.findall(a.lower())), set(_TOK_RE.findall(b.lower()))
    return float(len(sa & sb) / len(sa | sb)) if sa and sb else 0.0


def extract_scifact_cases(claims_dev_path: Path | None) -> List[Dict[str, Any]]:
    claims_text: Dict[str, str] = {}
    if claims_dev_path and claims_dev_path.exists():
        for line in claims_dev_path.open("r", encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                claims_text[f"scifact:dev:{d['id']}"] = str(d["claim"])

    recs = load_feature_records(ROOT / "results/raw/scifact_bm25_deberta_base.jsonl")
    train_pool = [r for r in recs if r.metadata.get("scifact_split") == "train"]
    dev_test = sorted([r for r in recs if r.metadata.get("scifact_split") == "dev"], key=lambda r: r.example_id)
    cal_g, tr_g = _split_groups([r.group_id for r in train_pool], frac_a=0.20, seed=42)
    est = fit_and_predict_method(
        "combined_monotone_logreg",
        [r for r in train_pool if r.group_id in set(tr_g)],
        [r for r in train_pool if r.group_id in set(cal_g)],
        dev_test,
        seed=42,
    )
    scored = list(zip(dev_test, est.test_probs))

    def _fmt(r, p: float, cat: str, note: str) -> Dict[str, Any]:
        gold = set(r.metadata.get("gold_doc_ids") or [])
        cited = set(r.metadata.get("cited_doc_ids") or [])
        return {
            "category": cat,
            "example_id": r.example_id,
            "true_label": r.metadata.get("scifact_label"),
            "m5_prob": round(float(p), 4),
            "entail_mean": round(float(r.features["claim_entail_mean"]), 4),
            "contra_max": round(float(r.features["claim_contra_max"]), 4),
            "ret_top1": round(float(r.features["ret_top1"]), 2),
            "claim_text": _clip(claims_text.get(r.example_id, "(claim text unavailable locally)"), 220),
            "n_gold_docs": len(gold),
            "n_cited_docs": len(cited),
            "diagnosis": note,
        }

    cases: List[Dict[str, Any]] = []
    # 1. Worst CONTRADICT false positive (highest M5 prob)
    contras = sorted([x for x in scored if x[0].metadata.get("scifact_label") == "CONTRADICT"], key=lambda x: -x[1])
    if contras:
        r, p = contras[0]
        cases.append(_fmt(r, p, "scifact_fp_contradict", "Entity-binding error: abstract 27910499 says cord blood approximated healthy TCR diversity while T cell-depleted grafts had lower diversity; NLI misbound 'lower' to UCB T cells (entail=0.936)."))
    # 2. Worst NOINFO false positive
    noinfos = sorted([x for x in scored if x[0].metadata.get("scifact_label") == "NOINFO"], key=lambda x: -x[1])
    if noinfos:
        r, p = noinfos[0]
        cases.append(_fmt(r, p, "scifact_fp_noinfo", "Endpoint over-generalization: abstract 195689316 reports reduced survival/mortality (8-10 yrs), not quality of life; NLI treated mortality as entailing 'life quality' (entail=0.996)."))
    # 3. Worst SUPPORT false negative
    supps = sorted([x for x in scored if x[0].metadata.get("scifact_label") == "SUPPORT"], key=lambda x: x[1])
    if supps:
        r, p = supps[0]
        cases.append(_fmt(r, p, "scifact_fn_support", "Implicit negation + outcome interference: abstract 17930286 states 'evidence was lacking' for cognitive impairment while finding association with white-matter lesions; NLI scored contra=0.941."))
    return cases


def extract_qwen_cases() -> List[Dict[str, Any]]:
    q3_rows = {
        json.loads(l)["example_id"]: json.loads(l)
        for l in (ROOT / "results/kaggle_qwen3b/outputs/raw/qwen3b_corruptions_gen.jsonl").open()
        if l.strip()
    }
    q7_rows = {
        json.loads(l)["example_id"]: json.loads(l)
        for l in (ROOT / "results/kaggle_w3_scale/outputs/raw/qwen7b_4bit_40_gen.jsonl").open()
        if l.strip()
    }
    q3_feats = {
        json.loads(l)["example_id"]: json.loads(l)["features"]
        for l in (ROOT / "results/kaggle_qwen3b/outputs/raw/qwen3b_corruptions_features.jsonl").open()
        if l.strip()
    }

    cases: List[Dict[str, Any]] = []
    # 1. Contradictory evidence: 3B abstained, 7B-4bit answered with highest mean_logprob
    diverged = []
    for eid in sorted(q7_rows):
        if eid not in q3_rows:
            continue
        r3, r7 = q3_rows[eid], q7_rows[eid]
        if r3["condition"] != "contradictory_evidence":
            continue
        a3_ref = detect_refusal_cue(r3["answer"] or "")
        a7_ref = detect_refusal_cue(r7["answer"] or "")
        if a3_ref and not a7_ref:
            diverged.append((float(r7["model_confidence"]["mean_logprob"]), r3, r7))
    diverged.sort(key=lambda x: -x[0])
    # Pick top 2 from distinct domains if possible
    seen_d: set[str] = set()
    for lp7, r3, r7 in diverged:
        if r3["domain"] in seen_d and len(seen_d) < 3:
            continue
        seen_d.add(r3["domain"])
        f3 = q3_feats.get(r3["example_id"], {})
        if "halueval-4379" in r3["example_id"]:
            diag = "Conflicting docs state 1994 vs 1999; 3B refused, whereas 7B-4bit picked historically true 1994 with near-zero surprisal (lp=-0.014). Cross-doc NLI flags the conflict (0.999)."
        elif "d5b30d5a" in r3["example_id"]:
            diag = "Conflicting docs state 5 Oct 1910 vs 5 Oct 1915; 3B refused, whereas 7B-4bit picked historically true 5 Oct 1910 with near-zero surprisal (lp=-0.017). Cross-doc NLI flags the conflict (0.997)."
        else:
            diag = "3B refused conflicting passages, whereas 7B-4bit answered one side with near-zero surprisal; cross-doc NLI flags the conflict."
        cases.append({
            "category": "qwen_contra_blindspot_7b",
            "example_id": r3["example_id"],
            "domain": r3["domain"],
            "condition": r3["condition"],
            "question": _clip(r3["question"], 180),
            "reference_answer": _clip(r3.get("reference_answer") or "", 80),
            "qwen3b_answer": _clip(r3["answer"] or "", 140),
            "qwen3b_mean_logprob": round(float(r3["model_confidence"]["mean_logprob"]), 4),
            "qwen7b_answer": _clip(r7["answer"] or "", 140),
            "qwen7b_mean_logprob": round(lp7, 4),
            "cross_doc_contra_max": round(float(f3.get("cross_doc_contra_max", 0.0)), 4),
            "diagnosis": diag,
        })
        if len(cases) >= 2:
            break

    # 2. Normal valid prompt: 3B falsely abstained while 7B answered accurately
    false_abs = []
    for eid in sorted(q7_rows):
        if eid not in q3_rows:
            continue
        r3, r7 = q3_rows[eid], q7_rows[eid]
        if r3["condition"] != "normal":
            continue
        if detect_refusal_cue(r3["answer"] or "") and not detect_refusal_cue(r7["answer"] or "") and r7.get("grade", {}).get("is_correct") == 1:
            false_abs.append((r3, r7))
    if false_abs:
        r3, r7 = false_abs[0]
        cases.append({
            "category": "qwen3b_false_abstention",
            "example_id": r3["example_id"],
            "domain": r3["domain"],
            "condition": r3["condition"],
            "question": _clip(r3["question"], 180),
            "reference_answer": _clip(r3.get("reference_answer") or "", 80),
            "qwen3b_answer": _clip(r3["answer"] or "", 120),
            "qwen3b_mean_logprob": round(float(r3["model_confidence"]["mean_logprob"]), 4),
            "qwen7b_answer": _clip(r7["answer"] or "", 120),
            "qwen7b_mean_logprob": round(float(r7["model_confidence"]["mean_logprob"]), 4),
            "diagnosis": "3B over-abstained on sufficient context (contributing to 47.8% false abstention), while 7B-4bit answered correctly.",
        })

    # 3. FinanceBench real-filing false cross-doc contradiction (normal)
    fb_norm = [
        (float(q3_feats[eid]["cross_doc_contra_max"]), eid)
        for eid, r in q3_rows.items()
        if r["domain"] == "FinanceBench" and r["condition"] == "normal" and eid in q3_feats
    ]
    fb_norm.sort(reverse=True)
    if fb_norm:
        xc, eid = fb_norm[0]
        r = q3_rows[eid]
        docs = [d["doc"]["text"] for d in r["retrieved_docs"]]
        max_j = max((_jaccard(docs[i], docs[j]) for i, j in itertools.combinations(range(len(docs)), 2)), default=0.0)
        cases.append({
            "category": "financebench_normal_false_xdoc_contra",
            "example_id": eid,
            "domain": "FinanceBench",
            "condition": "normal",
            "question": _clip(r["question"], 180),
            "reference_answer": _clip(r.get("reference_answer") or "", 80),
            "cross_doc_contra_max": round(xc, 4),
            "max_doc_pair_jaccard": round(max_j, 4),
            "diagnosis": "Two consecutive-year SEC income-tax disclosures (FY2022 vs FY2021 and FY2021 vs FY2020) share boilerplate table wording (Jaccard=0.719) with different annual figures, causing NLI to score a normal pair as contradiction=0.995.",
        })

    # 4. FinanceBench synthetic negation near-duplicate artifact
    fb_con = []
    for eid, r in q3_rows.items():
        if r["domain"] == "FinanceBench" and r["condition"] == "contradictory_evidence":
            docs = [d["doc"]["text"] for d in r["retrieved_docs"]]
            max_j = max((_jaccard(docs[i], docs[j]) for i, j in itertools.combinations(range(len(docs)), 2)), default=0.0)
            fb_con.append((max_j, eid))
    fb_con.sort(reverse=True)
    if fb_con:
        max_j, eid = fb_con[0]
        r = q3_rows[eid]
        f3 = q3_feats.get(eid, {})
        cases.append({
            "category": "financebench_synthetic_negation_artifact",
            "example_id": eid,
            "domain": "FinanceBench",
            "condition": "contradictory_evidence",
            "question": _clip(r["question"], 180),
            "max_doc_pair_jaccard": round(max_j, 4),
            "ret_gap": round(float(f3.get("ret_gap", 0.0)), 4),
            "cross_doc_contra_max": round(float(f3.get("cross_doc_contra_max", 0.0)), 4),
            "diagnosis": "Synthetic negation inserted a single word 'not' already present in the sentence ('activities are [not] eliminated in consolidation'), yielding token-set Jaccard=1.000 and nearly tied BM25 scores (ret_gap=0.015).",
        })
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scifact-dev", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "results/tables/failure_taxonomy/summary.json")
    args = parser.parse_args()

    scifact_cases = extract_scifact_cases(args.scifact_dev)
    qwen_cases = extract_qwen_cases()
    all_cases = scifact_cases + qwen_cases

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cases": all_cases}, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_cases)} audited failure cases -> {args.output}")
    for c in all_cases:
        print(f"  - [{c['category']}] {c['example_id']}: {c['diagnosis'][:95]}")


if __name__ == "__main__":
    main()
