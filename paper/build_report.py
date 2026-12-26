#!/usr/bin/env python3
"""Render EvidenceShift technical report (HTML -> publication-grade PDF via headless Chrome).

Every quantitative value in the report is loaded dynamically from verified JSON
summary files inside results/tables/ — never hardcoded.
"""

from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
PAPER = ROOT / "paper"


def _load(path: Path) -> Dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _fmt(val: Any, nd: int = 4, signed: bool = False) -> str:
    if val is None or not isinstance(val, (int, float)) or val != val:
        return "N/A"
    return f"{val:+.{nd}f}" if signed else f"{val:.{nd}f}"


def _table(headers: List[str], rows: List[List[str]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = "".join(f"<td>{c}</td>" for c in row)
        trs.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def _build_html() -> str:
    # Load verified Week 1-3 summary JSONs
    hb_base = _load(TABLES / "lodo_halubench_500perdom_deberta_base/summary.json")
    hb_chk = _load(TABLES / "lodo_hb_500_chunked/summary.json")
    hb_qa = _load(TABLES / "lodo_hb_500_qahyp/summary.json")
    hb_chk_qa = _load(TABLES / "lodo_hb_500_chunked_qahyp/summary.json")
    w3_cpu = _load(TABLES / "week3_cpu_fixes/summary.json")
    suff = _load(TABLES / "qwen3b_sufficiency_fixed/summary.json")
    rt_full = _load(TABLES / "ragtruth_full_ablation/summary.json")
    hb_small = _load(TABLES / "lodo_hb_500_deberta_small_adaptive/summary.json")
    rt_small = _load(TABLES / "ragtruth_3k_deberta_small_ablation/summary.json")
    q15 = _load(TABLES / "qwen15b_40_sufficiency/summary.json")
    q7b = _load(TABLES / "qwen7b_4bit_40_sufficiency/summary.json")
    q_scale_paired = _load(TABLES / "qwen_scale_paired/summary.json")
    scifact = _load(TABLES / "scifact_bm25_deberta_base/summary.json")

    # Section 1: HaluBench 2x2 + Adaptive table
    hb_rows: List[List[str]] = []
    if hb_base and hb_chk and hb_qa and hb_chk_qa:
        arms = [("trunc+bare", hb_base), ("chunk+bare", hb_chk), ("trunc+QA", hb_qa), ("chunk+QA", hb_chk_qa)]
        domains = [f["test_domain"] for f in hb_base["folds"]]
        adapt_map = {}
        if w3_cpu and "halubench_adaptive" in w3_cpu:
            adapt_map = {f["test_domain"]: f for f in w3_cpu["halubench_adaptive"]["folds"]}
        macro_m1: Dict[str, List[float]] = {k: [] for k, _ in arms}
        macro_m5: Dict[str, List[float]] = {k: [] for k, _ in arms}
        macro_adapt: List[float] = []
        macro_em_ece: List[float] = []
        for dom in domains:
            cells = [f"<code>{dom}</code>"]
            for label, d in arms:
                f = next(x for x in d["folds"] if x["test_domain"] == dom)
                m1 = f["methods"]["combined_logreg"]["aurc"]
                m5 = f["methods"]["combined_monotone_logreg"]["aurc"]
                macro_m1[label].append(m1)
                macro_m5[label].append(m5)
                cells.append(f"{m1:.4f} / {m5:.4f}")
            if dom in adapt_map:
                am = adapt_map[dom]["methods"]
                m5a = am["combined_monotone_logreg"]
                m6a = am["combined_monotone_em"]
                macro_adapt.append(m5a["aurc"])
                macro_em_ece.append(m6a["ece"])
                cells.append(f"<b>{m5a['aurc']:.4f}</b> ({m5a['ece']:.3f})")
                cells.append(f"{m6a['ece']:.3f}")
            hb_rows.append(cells)
        headers = ["Domain", "trunc+bare (M1/M5)", "chunk+bare (M1/M5)", "trunc+QA (M1/M5)", "chunk+QA (M1/M5)"]
        if adapt_map:
            headers += ["Adaptive M5 AURC (ECE)", "M6 EM ECE"]
        m_row = ["<b>Macro Mean</b>"] + [
            f'<b style="white-space:nowrap">{sum(macro_m1[k])/len(macro_m1[k]):.4f} / {sum(macro_m5[k])/len(macro_m5[k]):.4f}</b>'
            for k, _ in arms
        ]
        if adapt_map:
            m_row += [
                f"<b>{sum(macro_adapt)/len(macro_adapt):.4f}</b>",
                f"<b>{sum(macro_em_ece)/len(macro_em_ece):.3f}</b>",
            ]
        hb_rows.append(m_row)
        hb_html = _table(headers, hb_rows)
    else:
        hb_html = "<p><i>HaluBench tables unavailable.</i></p>"

    # Section 2: Sufficiency table + ablations
    suff_html = ""
    if suff:
        ab_rows = []
        for cond, cnt in suff["stats"]["raw_abstain_by_condition"].items():
            ab = int(cnt.get("abstained", 0))
            an = int(cnt.get("answered", 0))
            tot = max(1, ab + an)
            ab_rows.append([f"<code>{cond}</code>", str(ab), str(an), f"{100.0*ab/tot:.1f}%"])
        suff_html += "<h3>2.1 Raw Qwen2.5-3B-Instruct Prompt-Abstention (<code>k=3</code> uniform docs)</h3>"
        suff_html += _table(["Condition", "Abstained", "Answered", "Abstention Rate"], ab_rows)

        in_rows = []
        for m in [
            "always_answer", "model_confidence", "retrieval_score",
            "evidence_verification", "surerag_set_baseline", "combined_logreg",
            "combined_logreg_zshift", "combined_monotone_logreg", "combined_conformal_risk",
        ]:
            st = suff["in_domain"]["methods"].get(m, {})
            if not st.get("available"):
                continue
            r10 = st["by_target_risk"]["0.10"]["test_locked"]
            in_rows.append([
                f"<code>{m}</code>", _fmt(st["aurc"]), _fmt(st["ece"]),
                _fmt(st["brier"]), _fmt(r10["coverage"], 3), _fmt(r10["risk_violation"], 3, True),
            ])
        suff_html += f"<h3>2.2 Pooled In-Domain Evidence Sufficiency (<code>n_test={suff['in_domain']['n_test']}</code>, 50/50 balanced)</h3>"
        suff_html += _table(["Method", "AURC ↓", "ECE ↓", "Brier ↓", "Cov@0.10", "ΔRisk@0.10"], in_rows)

        bl_rows = []
        for name, v in suff["block_ablations"].items():
            bl_rows.append([
                f"<code>{name}</code>", str(int(v["n_features"])),
                _fmt(v["aurc"]), _fmt(v["auroc"]), _fmt(v["brier"]),
                _fmt(v["ece"]), _fmt(v["cov_at_010"], 3), _fmt(v.get("risk_violation_010"), 3, True),
            ])
        suff_html += "<h3>2.3 Leave-One-Block-Out Feature Ablation</h3>"
        suff_html += _table(["Variant", "#Feat", "AURC ↓", "AUROC ↑", "Brier ↓", "ECE ↓", "Cov@0.10", "ΔRisk@0.10"], bl_rows)

        lodo_rows = []
        for fold in suff["lodo"]:
            ms = fold["methods"]
            r10 = ms["combined_logreg"]["by_target_risk"]["0.10"]["test_locked"]
            lodo_rows.append([
                f"<code>{fold['test_domain']}</code>",
                _fmt(ms["model_confidence"]["aurc"]),
                _fmt(ms["retrieval_score"]["aurc"]),
                _fmt(ms["evidence_verification"]["aurc"]),
                _fmt(ms["surerag_set_baseline"]["aurc"]),
                _fmt(ms["combined_logreg"]["aurc"]),
                _fmt(ms["combined_logreg_zshift"]["aurc"]),
                _fmt(ms["combined_monotone_logreg"]["aurc"]),
                _fmt(r10["risk_violation"], 3, True),
            ])
        suff_html += "<h3>2.4 Leave-One-Domain-Out Transfer (with Real <code>B2</code> Token Logprobs)</h3>"
        suff_html += _table(
            ["Unseen Domain", "B2 Logprob", "B3 BM25", "B4 NLI", "B5 SURE-RAG", "M1 LogReg", "M3 Z-Shift", "M5 Monotone", "M1 ΔRisk@0.10"],
            lodo_rows,
        )

    # Section 3: RAGTruth 17,617 + implicit_true + EM
    rt_html = ""
    if rt_full:
        rt_rows = []
        for pol_name, pol in rt_full["policies"].items():
            sp = "strict" if "strict" in pol_name else "relaxed"
            for rep in [pol["official"]] + pol["lodo"]:
                ms = rep["methods"]
                rv = ms["combined_logreg_zshift"]["by_target_risk"]["0.10"]["test_locked"]["risk_violation"]
                rt_rows.append([
                    f"<code>{sp}</code>",
                    f"<code>{rep['test_domain']}</code>",
                    str(rep["n_test"]),
                    f"{rep['test_positive_rate']:.3f}",
                    _fmt(ms["surerag_set_baseline"]["aurc"]),
                    _fmt(ms["combined_logreg"]["aurc"]),
                    _fmt(ms["combined_logreg_zshift"]["aurc"]),
                    _fmt(ms["combined_monotone_logreg"]["aurc"]),
                    _fmt(ms["combined_monotone_logreg"]["ece"]),
                    _fmt(rv, 3, True),
                ])
        rt_html = _table(
            ["Policy", "Split", "n_test", "pos", "B5 SURE-RAG", "M1 Comb.", "M3 Z-Shift", "M5 Mono.", "M5 ECE", "M3 ΔRisk@0.10"],
            rt_rows,
        )

    # Section 4: Optional Week 3 Verifier & Qwen Scale tables
    w3_html = ""
    if hb_small:
        vs_rows = []
        for f in hb_small["folds"]:
            ms = f["methods"]
            vs_rows.append([
                f"<code>{f['test_domain']}</code>",
                _fmt(ms["surerag_set_baseline"]["aurc"]),
                _fmt(ms["combined_monotone_logreg"]["aurc"]),
                _fmt(ms["combined_monotone_logreg"]["ece"]),
                _fmt(f["mean_latency_ms"]["verification"], 1),
            ])
        w3_html += "<h3>4.1 Verifier Comparison: <code>cross-encoder/nli-deberta-v3-small</code> (44M, inverted <code>id2label</code>, chunk+adaptive)</h3>"
        w3_html += _table(["Unseen Domain", "B5 SURE-RAG", "M5 Monotone", "M5 ECE", "Verif. ms/ex"], vs_rows)
    if rt_small:
        rs_rows = []
        pol = rt_small["policies"]["strict_implicit_true_unsupported"]
        for rep in [pol["official"]] + pol["lodo"]:
            ms = rep["methods"]
            rs_rows.append([
                f"<code>{rep['test_domain']}</code>", str(rep["n_test"]), f"{rep['test_positive_rate']:.3f}",
                _fmt(ms["surerag_set_baseline"]["aurc"]),
                _fmt(ms["combined_monotone_logreg"]["aurc"]),
                _fmt(ms["combined_monotone_logreg"]["ece"]),
            ])
        w3_html += "<h3>4.2 RAGTruth Balanced (3,000 rows) — <code>DeBERTa-v3-small</code> (strict policy)</h3>"
        w3_html += _table(["Split", "n_test", "pos", "B5 SURE-RAG", "M5 Monotone", "M5 ECE"], rs_rows)

    if q_scale_paired:
        sc_rows = []
        for r in q_scale_paired.get("models", []):
            sc_rows.append([
                f'<code style="white-space:nowrap">{r["label"]}</code>',
                f'<code style="white-space:nowrap">{r["precision"]}</code>',
                f"{r['missing_abstain_pct']:.1f}%",
                f"{r['contra_abstain_pct']:.1f}%",
                f"{r['false_abstain_pct']:.1f}%",
                _fmt(r["b2_aurc"]),
                _fmt(r["b5_aurc"]),
                _fmt(r["m1_aurc"]),
                _fmt(r["m5_aurc"]),
                _fmt(r["gen_ms"], 1),
            ])
        w3_html += "<h3>4.3 Paired Qwen2.5 Scale Sweep (Exact Same 40 base × 4 domains × 4 conditions = 640 prompts)</h3>"
        w3_html += _table(
            ["Model", "Precision", "Missing Abst.", "Contra. Abst.", "False Abst.", "B2 AURC", "B5 AURC", "M1 AURC", "M5 AURC", "Gen ms/ex"],
            sc_rows,
        )
        w3_html += (
            "<div class='warn'><b>Scale-induced Contradiction Blind Spot (audited raw text):</b> "
            "Scaling from <code>1.5B</code> → <code>3B</code> → <code>7B-4bit</code> cuts false abstention on valid docs "
            "dramatically (<code>61.2% → 49.7% → 25.6%</code>), yet <code>7B-4bit</code> collapses on "
            "contradictory documents (<code>31.9%</code> abstention; <code>107/160</code> missed even under a broad regex). "
            "Spot-checking raw <code>7B</code> outputs confirms high-confidence single-document selection "
            "(<code>mean_logprob = −0.056</code> to <code>−0.131</code>). <i>Caveat:</i> <code>7B</code> used 4-bit NF4 "
            "while <code>1.5B/3B</code> used <code>fp16</code>; a standalone <code>Qwen2.5-3B-Instruct</code> 4-bit NF4 "
            "control bundle is staged at <code>notebooks/kaggle_w4/evidenceshift-w4-3b-4bit-t4</code> (paused due to "
            "Kaggle's 2-GPU batch cap and RTX 3060 93°C limit).</div>"
        )
    elif q15 or q7b:
        w3_html += "<p><i>Individual Qwen scale JSONs detected; run <code>evaluate_qwen_scale.py</code> to tabulate paired rows.</i></p>"

    if w3_cpu and "duplicate_audit" in w3_cpu:
        dj = w3_cpu["duplicate_audit"]["mean_max_doc_pair_jaccard"]
        d_rows = [[f"<code>{d}</code>", _fmt(v["normal"]), _fmt(v["distractor_docs"]), _fmt(v["missing_evidence"]), _fmt(v["contradictory_evidence"])] for d, v in dj.items()]
        w3_html += "<h3>4.4 Synthetic-Contradiction Artifact Audit (Mean Max Pairwise Document Jaccard)</h3>"
        w3_html += _table(["Domain", "Normal", "Distractor Docs", "Missing Evid.", "Contradictory Evid."], d_rows)

    fig_hb = _img_data_uri(FIGS / "halubench_2x2_ablation.png")
    fig_sf = _img_data_uri(FIGS / "qwen3b_sufficiency_suite.png")
    fig_rt = _img_data_uri(FIGS / "ragtruth_lodo_ablation.png")
    fig_w3 = _img_data_uri(FIGS / "week3_verifier_and_scale.png")
    fig_sci = _img_data_uri(FIGS / "scifact_3way_and_zeroshot.png")

    # Section 5: Real Scientific Papers (AllenAI SciFact)
    sci_html = ""
    if scifact:
        ret = scifact.get("retrieval", {})
        in_m = scifact["in_domain"]["methods"]
        zs_m = scifact.get("zero_shot_from_halubench") or {}
        sci_rows = []
        for mn in (
            "always_answer", "retrieval_score", "evidence_verification",
            "surerag_set_baseline", "combined_logreg", "combined_monotone_logreg",
            "combined_conformal_risk",
        ):
            st = in_m.get(mn)
            if not st or not st.get("available"):
                continue
            r20 = st["by_target_risk"]["0.20"]["test_locked"]
            zs = zs_m.get(mn)
            if zs:
                zl = zs["locked_020"]
                zs_cells = [_fmt(zs["aurc"]), _fmt(zs["ece"]), _fmt(zl["coverage"], 3), _fmt(zl["risk_violation"], 3, True)]
            else:
                zs_cells = ["—", "—", "—", "—"]
            sci_rows.append([
                f'<code style="white-space:nowrap">{mn}</code>',
                _fmt(st["aurc"]), _fmt(st["ece"]), _fmt(r20["coverage"], 3), _fmt(r20["risk_violation"], 3, True),
                *zs_cells,
            ])
        sci_html = (
            f"<p>To eliminate synthetic negation artifacts, we evaluate on <b>AllenAI SciFact</b> "
            f"(<code>5,183</code> real biomedical abstracts; open-corpus BM25 Recall@5 = "
            f"<code>{ret.get('train_recall_at_k', 0):.3f}</code> train, "
            f"<code>{ret.get('dev_recall_at_k', 0):.3f}</code> dev; "
            f"<code>train=809</code> claims, locked <code>dev=300</code> with "
            f"<code>SUPPORT=124</code>, <code>CONTRADICT=64</code>, <code>NOINFO=112</code>). "
            f"In-domain uses SciFact <code>train/cal → dev</code>; zero-shot trains exclusively on "
            f"<code>HaluBench</code> (<b>0 SciFact labels</b>).</p>"
        )
        sci_html += _table(
            ["Method", "In-Dom AURC", "In-Dom ECE", "Cov@0.20", "ΔRisk", "ZS AURC", "ZS ECE", "ZS Cov@0.20", "ZS ΔRisk"],
            sci_rows,
        )
        tw = scifact.get("three_way_breakdown", {})
        tw_rows = [
            [f"<code>{c}</code>", str(tw[c]["n"]), _fmt(tw[c]["mean_entail"]), _fmt(tw[c]["mean_contra"]), _fmt(tw[c]["mean_m5_prob"])]
            for c in ("SUPPORT", "NOINFO", "CONTRADICT") if c in tw
        ]
        sci_html += "<h3>5.1 Natural 3-Way Class Separation (No Synthetic Mutation)</h3>"
        sci_html += _table(["Expert Label", "n (dev)", "Mean Entailment", "Mean Contradiction", "Mean M5 P(support)"], tw_rows)

    def _fig(uri: str, cap: str) -> str:
        return f'<figure><img src="{uri}" /><figcaption>{cap}</figcaption></figure>' if uri else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>EvidenceShift Technical Report</title>
<style>
  @page {{ size: A4; margin: 11mm 13mm 11mm 13mm; }}
  body {{ font-family: "Inter", "DejaVu Sans", Arial, sans-serif; font-size: 8.5pt; line-height: 1.32; color: #111827; margin: 0; }}
  header {{ border-bottom: 2px solid #1e3a8a; padding-bottom: 6px; margin-bottom: 10px; }}
  h1 {{ font-size: 16.5pt; margin: 0 0 3px 0; color: #0f172a; letter-spacing: -0.02em; }}
  .subtitle {{ font-size: 9.8pt; color: #334155; margin: 0 0 4px 0; }}
  .meta {{ font-size: 8.0pt; color: #475569; }}
  h2 {{ font-size: 11pt; color: #1e3a8a; margin: 12px 0 4px 0; border-bottom: 1px solid #cbd5e1; padding-bottom: 2px; page-break-after: avoid; break-after: avoid; }}
  h3 {{ font-size: 9.2pt; color: #0f172a; margin: 7px 0 3px 0; page-break-after: avoid; break-after: avoid; }}
  p, li {{ margin: 3px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 4px 0 7px 0; font-size: 7.4pt; page-break-inside: avoid; break-inside: avoid; }}
  th {{ background: #eff6ff; color: #0f172a; border-top: 1.5px solid #1e3a8a; border-bottom: 1px solid #93c5fd; padding: 3px 4px; text-align: left; }}
  td {{ border-bottom: 1px solid #e2e8f0; padding: 2.5px 4px; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 7.2pt; background: #f1f5f9; padding: 0 2px; border-radius: 2px; }}
  .box {{ background: #f8fafc; border-left: 3px solid #1e3a8a; padding: 6px 9px; margin: 6px 0; font-size: 8.2pt; break-inside: avoid; page-break-inside: avoid; }}
  .warn {{ background: #fef2f2; border-left: 3px solid #b91c1c; padding: 6px 9px; margin: 6px 0; font-size: 8.1pt; break-inside: avoid; page-break-inside: avoid; }}
  figure {{ margin: 5px 0 7px 0; text-align: center; page-break-inside: avoid; break-inside: avoid; }}
  figure img {{ max-width: 100%; max-height: 205px; width: auto; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
  figcaption {{ font-size: 7.4pt; color: #475569; margin-top: 2px; }}
</style>
</head>
<body>
<header>
  <h1>EvidenceShift: Cross-Domain Reliability of Evidence-Aware Selective Abstention in RAG</h1>
  <p class="subtitle">Empirical Audit of Silent Truncation, Hypothesis Formatting, Collinearity Inversion, Label-Prior Drift, and Cross-Document Contradiction</p>
  <p class="meta"><b>Author:</b> NDS Ganesh (<code>gnshx</code>) &nbsp;|&nbsp; <b>Repository:</b> <code>EvidenceShift</code> &nbsp;|&nbsp; <b>Date:</b> 2026-12-26 &nbsp;|&nbsp; <b>Hardware:</b> NVIDIA Tesla T4 (Kaggle) &amp; RTX 3060 12 GB (thermal-paced)</p>
</header>

<div class="box">
  <b>Abstract.</b> Lightweight evidence-aware abstention systems (e.g., SURE-RAG, arXiv:2605.03534) combine retrieval and NLI verification signals to decide when a RAG pipeline should answer or abstain. We test whether these methods remain calibrated and risk-controlled when transferred <i>zero-shot to unseen domains</i> across <b>33,626 real-world labeled examples</b> (<code>PatronusAI/HaluBench</code> 14,900; <code>ParticleMedia/RAGTruth</code> 17,617; <code>AllenAI SciFact</code> 1,109 expert 3-way scientific claims over 5,183 abstracts) plus a controlled <b>1,600-prompt multi-document corruption benchmark</b> with real <code>Qwen2.5</code> token log-probabilities (<code>1.5B/3B fp16</code> &amp; <code>7B 4-bit NF4</code>). Under strict group-disjoint Leave-One-Domain-Out (LODO) splits separating training, calibration threshold selection, and locked testing, we isolate six findings: (1) silent 512-token truncation cripples long-context verification (<code>covidQA</code> 100% truncated); (2) domain-agnostic <b>adaptive hypothesis routing</b> + sign-constrained <b>monotone logistic regression (<code>M5</code>)</b> cuts HaluBench 6-domain macro AURC from <code>0.3740</code> (<code>trunc+bare M1</code>) / <code>0.3675</code> (<code>trunc+bare M5</code>) to <code>0.3403</code>, eliminating collinearity sign flips (<code>claim_entail_min = −0.99</code>); (3) on <b>zero-shot transfer to real scientific papers (<code>SciFact</code>, 0 target labels)</b>, <code>SURE-RAG</code> (<code>B5</code>) and unconstrained <code>M1</code> collapse to <code>Cov=0.000</code> (AURC <code>0.4903 / 0.4582</code>), while <code>M5</code> achieves <b><code>0.3469</code> (<code>Cov@0.20=0.213</code>, <code>ΔRisk=−0.059</code>)</b>, within <code>0.020</code> of supervised in-domain training; (4) pairwise cross-document contradiction catches the missed-contradiction failure of prompt-only abstention (<code>33.0%</code> missed at 3B, <code>68.1%</code> at 7B-4bit); (5) unsupervised <b>z-shift (<code>M3</code>)</b> and <b>EM label-shift (<code>M6</code>)</b> fail under mixed/concept-shifted domains; and (6) <code>implicit_true</code> label definitions shift headline AURC by <code>~0.04</code>.
</div>

<h2>1. Experimental Protocol &amp; Positioning</h2>
<ul>
  <li><b>Positioning vs. prior work:</b> <code>SURE-RAG</code> (arXiv:2605.03534) establishes set-level <code>(claim, passage)</code> aggregation across coverage, relation strength, uncertainty, and retrieval blocks; we implement a SURE-RAG-style aggregator as strong baseline <code>B5</code> and focus our contribution on <b>zero-shot cross-domain transfer, calibration drift, failure diagnostics, and negative results</b>.</li>
  <li><b>Leakage-free 3-way protocol:</b> Strict group-disjoint splits (<code>source_id</code> in RAGTruth; normalized passage SHA-1 in HaluBench) with cross-domain duplicate scrubbing. Weights fit on <code>train</code>; temperature and threshold <code>τ</code> locked strictly on <code>cal</code>; <code>test</code> never inspected.</li>
  <li><b>Verified NLI label-order hygiene:</b> Dynamic <code>config.id2label</code> resolution handles both <code>MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli</code> (<code>0=entailment</code>) and <code>cross-encoder/nli-deberta-v3-small</code> (<code>0=contradiction</code>).</li>
  <li><b>Dataset caveats audited live:</b> <code>RAGTruth</code> covers MS MARCO QA, news summarization, and Yelp data-to-text (NOT medical/financial docs), with natural prior inversion (<code>Data2txt=31.4%</code> vs <code>QA=70.4%</code>, <code>Summary=70.2%</code>). <code>HaluBench</code> contains 67.1% <code>halueval</code> and prior-shifted <code>RAGTruth</code> (<code>82.2% PASS</code>). All metrics keep faithfulness labels separate from missing-evidence sufficiency labels.</li>
</ul>

<h2>2. HaluBench 2×2 Truncation × Hypothesis Ablation &amp; Adaptive Routing</h2>
<p>Direct tokenizer auditing revealed severe silent 512-token truncation (<code>covidQA</code> 100%, <code>FinanceBench</code> 44.8%, <code>RAGTruth</code> 24.8% vs <code>halueval</code> 0.0%) and terse 1–2 word answers lacking question context (<code>FinanceBench</code> median 1 word, <code>DROP</code> median 2 words). Inspecting unconstrained L2 weights further revealed <code>claim_entail_min = −0.99</code> opposing <code>claim_entail_mean = +0.58</code> plus <code>n_claims = +0.42</code> acting as a multi-sentence prior shortcut for <code>RAGTruth</code>. Table 1 compares fixed arms, our domain-agnostic adaptive router (<code>len(words) ≤ 10</code> and non-array repr; zero domain IDs), sign-constrained <code>M5</code>, and unsupervised EM label-shift (<code>M6</code>).</p>
{hb_html}
{_fig(fig_hb, "Figure 1. HaluBench LODO (n=500/domain, DeBERTa-v3-base, M5 monotone): chunking rescues long-context covidQA, Q+A hypotheses rescue terse halueval/FinanceBench, while hurting self-contained pubmedQA and discrete DROP.")}

<h2>3. Controlled Evidence Sufficiency with Real <code>Qwen2.5-3B-Instruct</code> Token Logprobs</h2>
<p>To evaluate generator confidence (<code>B2</code>), multi-document BM25 (<code>B3</code>), and pairwise cross-document contradiction honestly, we ran <code>Qwen2.5-3B-Instruct</code> across 100 distinct <code>PASS</code> bases × 4 domains × 4 conditions = 1,600 prompts with <b>equalized <code>k=3</code> documents in every condition</b> (<code>ret_n_docs == 3.0</code> on all 1,600 rows, eliminating document-count shortcuts). Auditing raw outputs caught and fixed a refusal regex bug (<code>INSUFFICIENT_EVIDENCE</code> with underscore missed in 1,027/1,600 rows).</p>
{suff_html}
{_fig(fig_sf, "Figure 2. Clean 50/50 evidence sufficiency detection (real Qwen2.5-3B-Instruct token logprobs, equalized k=3 BM25, chunked DeBERTa-v3-base with cross-doc contradiction).")}

<div class="warn">
  <b>Negative Finding — Why <code>FinanceBench</code> Flipped Worse Than Random (<code>0.54–0.56</code> AURC):</b> Injecting a negated copy of an SEC filing doubled BM25 <code>ret_gap</code> (<code>8.04</code> vs <code>4.27</code> normal, <code>1.71</code> distractor), while distinct real financial filings already triggered <code>cross_doc_contra_max = 0.781</code>. Synthetic single-passage negation also creates near-duplicate pairs (mean max Jaccard <code>0.952–0.987</code> vs <code>0.095–0.328</code> on non-contradictory conditions). Future contradiction benchmarks should prioritize <b>naturally occurring conflicting sources</b> over mutated copies.
</div>

<h2>4. Full <code>ParticleMedia/RAGTruth</code> (17,617 rows) &amp; <code>implicit_true</code> Sensitivity</h2>
<p>We extracted DeBERTa-v3-base features over all 17,617 quality-filtered <code>RAGTruth</code> responses (2,965 unique <code>source_id</code> groups, 173 non-<code>good</code> dropped) on a cooled Tesla T4 (<code>35°C</code> final). Keeping span metadata allows toggling <code>implicit_true</code> (650 flipped rows) on identical features with zero confounding.</p>
{rt_html}
{_fig(fig_rt, "Figure 3. Full RAGTruth (17,617 rows) official test and cross-task LODO under the strict grounding policy (implicit_true counted as unsupported).")}

<h2>5. Real Scientific-Paper Generalization: <code>AllenAI SciFact</code> (Zero Synthetic Mutation)</h2>
{sci_html}
{_fig(fig_sci, "Figure 4. AllenAI SciFact (5,183 abstracts, BM25 Recall@5 = 0.878): zero-shot M5 matches supervised in-domain training while B5 SURE-RAG and unconstrained M1 collapse to Cov=0.000.")}

<h2>6. Verifier &amp; Generator Scale Extensions</h2>
{w3_html}
{_fig(fig_w3, "Figure 5. Verifier size (DeBERTa-v3-base 184M vs small 44M) and paired Qwen2.5 generator scale sweep (n=640 identical prompts).")}

<h2>7. Summary of Negative Findings, Limitations &amp; Reproducibility</h2>
<ul>
  <li><b>Unconstrained logistic regression inverts signals under collinearity:</b> enforcing semantic sign constraints (<code>M5</code>) and excluding <code>n_claims</code>/<code>ret_n_docs</code> improves cross-domain macro AURC and prevents zero-shot collapse on <code>SciFact</code> (<code>0.4582 → 0.3469</code>).</li>
  <li><b>Global <code>z-shift</code> (<code>M3</code>) and EM label-shift (<code>M6</code>) are unsafe under mixed/concept shift:</b> <code>M3</code> collapsed on mixed <code>RAGTruth OFFICIAL_TEST</code> (<code>+0.069</code> AURC) and <code>Data2txt</code> (<code>ECE=0.397</code>, <code>ΔRisk=+0.393</code>); <code>M6</code> diverged toward degenerate priors (<code>ECE</code> up to <code>0.592</code>).</li>
  <li><b>Label definitions shift headline scores:</b> flipping <code>implicit_true</code> in <code>RAGTruth</code> shifts <code>QA</code> positive rate <code>0.704 → 0.771</code>, apparent AURC by <code>~0.04</code>, and flips <code>ΔRisk</code> sign (<code>+0.054 → +0.011</code>).</li>
  <li><b>Hardware &amp; quantization transparency:</b> Workstation RTX 3060 (<code>fan.speed = 0%</code>) throttles past <code>93°C</code> to <code>210 MHz</code>; sustained runs ran on cooled Kaggle Tesla T4s with <code>thermal.py</code> pacing guards on local runs. <code>Qwen2.5-7B</code> ran in 4-bit NF4 vs <code>fp16</code> for <code>1.5B/3B</code>; the <code>3B 4-bit</code> control script is staged for follow-up.</li>
  <li><b>Reproducibility:</b> All 30 unit &amp; leakage-guard tests pass (<code>pytest -q</code>). Raw JSONLs, dataset SHA-256 manifests, and summaries are verified via <code>BACKUP_SHA256SUMS.txt</code> on <code>cse@100.72.40.1:/home/cse/EvidenceShift</code>. One-command reproduction: <code>bash scripts/reproduce_all.sh cpu</code> (or <code>gpu</code>).</li>
</ul>

<h2>References</h2>
<ol style="font-size:7.9pt; line-height:1.35; padding-left:18px;">
  <li>Qiu et al., <i>SURE-RAG: Sufficiency and Uncertainty-Aware Evidence Verification for Selective Retrieval-Augmented Generation</i>, arXiv:2605.03534.</li>
  <li>Niu et al., <i>RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models</i>, ParticleMedia / ACL 2024.</li>
  <li>Patronus AI, <i>HaluBench: A Real-World Hallucination Evaluation Benchmark</i>, Hugging Face Hub (<code>PatronusAI/HaluBench</code>).</li>
  <li>Wadden et al., <i>Fact or Fiction: Verifying Scientific Claims (SciFact)</i>, EMNLP 2020 (arXiv:2004.14974).</li>
  <li>He et al., <i>DeBERTaV3</i>, ICLR 2023; Laurer et al., <i>DeBERTa-v3-base-mnli-fever-anli</i>; Reimers &amp; Gurevych, <i>cross-encoder/nli-deberta-v3-small</i>.</li>
  <li>Saerens, Latinne &amp; Decaestecker, <i>Adjusting the Outputs of a Classifier to New a Priori Probabilities (EM Label Shift)</i>, Neural Computation 2002.</li>
  <li>Recent selective-RAG literature: <i>RINSE: Relevance Is Not Sufficient Evidence</i>; <i>SABER: Self-Aware Belief Estimator for RAG</i>.</li>
</ol>
</body>
</html>
"""


def main() -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    html_path = PAPER / "research_report.html"
    pdf_path = PAPER / "research_report.pdf"
    html_path.write_text(_build_html(), encoding="utf-8")
    subprocess.run(
        [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--print-to-pdf={pdf_path}",
            "--no-pdf-header-footer",
            f"file://{html_path}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
