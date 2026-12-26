# EvidenceShift: Research Specification & Locked Experimental Protocol

**Version:** 0.1 (Week 1 — pre-registered design before running benchmark experiments)  
**Target Artifact:** Reproducible open-source benchmark + technical report (`paper/research_report.pdf`)  
**Hardware Targets:**
- CPU-only laptop: unit tests, schema verification, calibration sweeps, plotting.
- Remote RTX 3060 12 GB (`user@10.10.220.106` via two-hop Tailnet jump host): open-weight generation (`Qwen2.5-1.5B-Instruct`, `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`) + encoder NLI (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, `cross-encoder/nli-deberta-v3-small`). *Monitor `nvidia-smi` temp/power/clocks (`fan.speed = 0%`; throttles past ~93°C).*
- Kaggle (`nahiwin`): optional overflow for 14B–32B generators or multi-seed sweeps exceeding 12 GB VRAM.

---

## 1. Research Question & Falsifiable Hypotheses

**Core Question:**  
When a RAG system receives incomplete, distractor-heavy, or contradictory documents, can a lightweight confidence estimator reliably decide **when to abstain** — and do its **calibration error and target-risk threshold** hold when transferred zero-shot to unseen domains?

**Hypotheses (falsifiable — negative results are publishable findings):**
- **H1 (Ranking — In-Domain):** Combining 5 lightweight signal blocks (*retrieval, claim–evidence agreement, contradiction, missing-evidence indicators, generator confidence*) achieves lower AURC (and higher coverage at fixed risk $\alpha = 0.10$) than any single signal (`B2`, `B3`, `B4`).
- **H2 (Comparison vs. SURE-RAG-style Baseline):** Adding generator uncertainty and explicit cross-document contradiction / missing-evidence features yields measurable AURC reduction over a SURE-RAG-style set-level verifier aggregator (`B5`) *or* reveals where verifier features already saturate.
- **H3 (Cross-Domain Threshold Drift):** Thresholds $\tau_{\text{cal}}$ chosen on source domains to guarantee risk $\le \alpha$ systematically **violate** target risk on unseen domains (especially under label-prior shift like `HaluBench/RAGTruth` at 82.2% PASS vs. 50% balanced domains, or domain vocabulary shift in `FinanceBench`/`pubmedQA`).
- **H4 (Mitigation Check):** Unsupervised target-domain feature standardization (`zshift`) and/or conservative Clopper-Pearson / conformal upper-bound threshold selection (`conformal_risk`) reduces silent risk-target violations relative to raw logistic regression without collapsing coverage to zero.

---

## 2. Prior Work Positioning

| Work | Focus | How EvidenceShift Uses / Differs From It |
|---|---|---|
| **SURE-RAG** ([arXiv:2605.03534](https://arxiv.org/abs/2605.03534)) | Set-level `(claim, passage)` verifier aggregated into *coverage, relation strength, uncertainty, retrieval* blocks; 3-way decision on HotpotQA-RAG v3 & boundary test on HaluBench. | Included as **baseline `B5`** (set-level NLI+retrieval aggregator). EvidenceShift tests **zero-shot cross-domain transfer, prior/threshold drift, and generator uncertainty addition**, rather than claiming set-level aggregation as novel. |
| **RINSE** | *Relevance Is Not Sufficient Evidence* — pre-generation sufficiency gap checking. | Motivates separating retrieval relevance (`B3`) from claim/passage sufficiency (`B4`, `B5`, missing-evidence block). |
| **SABER** | *Self-Aware Belief Estimator for RAG* — parametric vs. contextual conflict tracking. | Motivates explicit contradiction features + combining model confidence with evidence verification. |
| **FeedbackRAG** (prior repo) | MLFQ dynamic escalation ($L_0 \to L_3$) with LLM-prompted JSON signals (`S1–S4`). | EvidenceShift replaces LLM-as-judge checks with **dedicated NLI encoders + exact token logprobs** and adds strict `train/cal/test` locking. |

---

## 3. Experimental Matrix

### Methods Compared
| ID | Method | Signals Used | Learnable Params |
|---|---|---|---|
| `B1` | `always_answer` | Constant `1.0` | None |
| `B2` | `model_confidence` | Generator mean/min token logprob + negative entropy (1D calibrated) | Optional 1D Platt |
| `B3` | `retrieval_score` | Top-1 BM25 score | Optional 1D Platt |
| `B4` | `evidence_verification` | Mean/min claim entailment probability | Optional 1D Platt |
| `B5` | `surerag_set_baseline` | Interpretable set-level blocks: coverage, relation strength, NLI uncertainty, retrieval (NO generator uncertainty, NO cross-domain norm) | L2 Logistic Regression |
| `M1` | `combined_logreg` | All 5 blocks (retrieval, agreement, contradiction, missing-evidence, model confidence) | L2 Logistic Regression |
| `M2` | `combined_logreg_temp` | `M1` + scalar temperature scaling fit **strictly on `cal` split** | L2 LogReg + $T$ |
| `M3` | `combined_logreg_zshift` | `M1` with unsupervised per-domain z-normalization (mean/std computed on unlabeled split features) | L2 LogReg + target feature stats |
| `M4` | `combined_conformal_risk` | `M2` probabilities + Clopper-Pearson upper-risk threshold selection on `cal` split | L2 LogReg + $T$ + $\tau_{\text{cp}}$ |

*Note:* When evaluating pre-generated datasets without generator logprobs (e.g., off-the-shelf `HaluBench` answer triples), `B2` is marked `unavailable (N/A)` rather than imputed or faked, and `M1` clearly logs `generator_confidence_present=false`. End-to-end RAG runs (`run_gpu_pipeline.py`) populate real token logprobs and entropy via HF Transformers (`Qwen2.5-1.5B/3B-Instruct`).

### Conditions Evaluated
1. `normal` — original passage(s) / standard BM25 retrieval.
2. `missing_evidence` — supporting passage dropped (or essential sentence masked when single-passage), ground-truth `should_abstain=1`.
3. `distractor_docs` — hard lexically similar non-supporting passages added while preserving supporting passage.
4. `contradictory_evidence` — deterministically perturbed conflicting passage injected alongside supporting passage (`provenance="synthetic_contradiction"`, **never** conflated with natural conflicts).
5. `unseen_domain` — Leave-One-Domain-Out (LODO) evaluation across distinct real-world domains (`FinanceBench`, `pubmedQA`, `covidQA`, `DROP`, `RAGTruth`, `halueval`, plus optional `SciFact` / tech docs in Week 2–3).

---

## 4. Strict Data-Leakage & Split Protocol

1. **Grouping rule:** Split strictly by `group_id` (`source_id` in RAGTruth; normalized `passage` SHA-1 prefix in HaluBench). Assert `len(train_groups & cal_groups) == 0`, `len(train_groups & test_groups) == 0`, and `len(cal_groups & test_groups) == 0`.
2. **Three-way separation:**
   - `train`: fit feature scaler + logistic regression weights.
   - `cal`: fit post-hoc temperature $T$ and select abstention threshold $\tau$ for target error rate $\alpha$ **only**.
   - `test`: locked evaluation. Never inspected for hyperparameters or threshold choice.
3. **Imbalance control:** Because `HaluBench/halueval` is 67% of the benchmark (`10,000 / 14,900`), pooled source training supports an explicit `balance_domains=True` cap so `halueval` does not drown out `FinanceBench`, `pubmedQA`, `covidQA`, and `DROP`. Unbalanced natural priors (like `RAGTruth` 82.2% PASS) are preserved on held-out `test` folds to measure realistic prior-shift impact!
4. **Separate label semantics:**
   - Track `label_type="faithfulness"` (RAGTruth / HaluBench: is candidate answer supported by context?) separately from `label_type="sufficiency"` (controlled missing-evidence / abstention stress tests).

---

## 5. Metrics & Uncertainty Reporting

- **Answer accuracy (full coverage)** and **selective accuracy** (among answered examples).
- **Risk–Coverage curve:** exact threshold sweep across sorted confidence scores; risk is `NaN` when coverage is `0` (never silently `0`).
- **AURC** (lower is better) and **E-AURC** = $\text{AURC} - \text{AURC}_{\text{oracle}}$.
- **Calibration:** `ECE` (10 equal-width bins), `MCE`, `Brier score`.
- **Target-risk violation (drift metric):** $\Delta_{\text{risk}}(\alpha) = \widehat{R}_{\text{test}}(\tau_{\text{cal}}(\alpha)) - \alpha$. Positive values indicate unsafe under-abstention.
- **Coverage at fixed error rate $\alpha$:** report *both*:
  - **Deployable coverage & realized risk** at locked $\tau_{\text{cal}}$ (primary metric).
  - **Oracle coverage** at the best test threshold achieving risk $\le \alpha$ (upper-bound ranking diagnostic, clearly labeled `oracle`).
- **Inference latency:** separately log `retrieval_latency_ms`, `generation_latency_ms`, `verification_latency_ms` (never mix cached and uncached timings).
- **Uncertainty:** 1,000-resample paired bootstrap 95% CIs on AURC, E-AURC, ECE, Brier, and $\Delta_{\text{risk}}$ deltas.

---

## 6. Four-Week Roadmap (Realistic Scope at 1–2 hrs/day)

| Week | Deliverables | Exit Criterion |
|---|---|---|
| **Week 1 (Current)** | Repo scaffold, verified `RAGTruth`/`HaluBench` loaders, dynamic-`id2label` NLI wrapper, HF logprob generator, BM25 retriever, corruptions, group-aware splits, B1–B5 + M1–M4, evaluation metrics, CPU unit tests. | All CPU-safe tests pass; remote RTX 3060 downloads & verifies dataset manifests; smoke test works on real tensors. |
| **Week 2** | Run NLI verifier on `HaluBench` (balanced cross-domain subset + full `RAGTruth` subset) and generate `Qwen2.5-3B-Instruct` answers with real token logprobs on QA/corruption splits. Validate claim splitter failure cases manually (50-sample audit). | Cached JSONL features with SHA-256 hashes and real latency telemetry. |
| **Week 3** | Full LODO cross-domain matrix, 4-condition corruption stress test, feature-block leave-one-out ablations, model size sweep (`1.5B` vs `3B` vs `7B` on RTX 3060; optional `14B` on Kaggle `nahiwin`), 2 NLI encoder comparison (`DeBERTa-v3-base` vs `small`). | Curated tables + raw logs + error taxonomy of top failure cases (incl. negative findings). |
| **Week 4** | Publication-grade figures, `paper/research_report.pdf`, exact reproduction script, clean README with verified tables only. | Clean clone reproduces every table from cached features or raw data. |
