# EvidenceShift

[![CI](https://github.com/gnshx/EvidenceShift/actions/workflows/ci.yml/badge.svg)](https://github.com/gnshx/EvidenceShift/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Report PDF](https://img.shields.io/badge/Report-PDF-red.svg)](paper/research_report.pdf)

**Can lightweight evidence-aware abstention stay reliable on domains it has never seen?**

EvidenceShift is a reproducible experimental research repository studying **cross-domain evidence sufficiency, hallucination risk, and selective abstention calibration** in Retrieval-Augmented Generation (RAG). Full technical report: [paper/research_report.pdf](paper/research_report.pdf).

> **Portfolio positioning:**
> 1. Systems serving — [InferenceForge](https://github.com/gnshx/InferenceForge)
> 2. Adaptive escalation routing — [FeedbackRAG](https://github.com/gnshx/Agentic-RAG-with-Multilevel-Feedback)
> 3. Cross-domain abstention reliability — **EvidenceShift** (this repo)

## Headline Verified Findings (33,879 Real-World Examples + 1,500 Entity-Swapped Conflicts + 7-Run Multi-Family Suite)

*All metrics come from strict group-disjoint Leave-One-Domain-Out (LODO) splits (`train` weights → `cal` temperature & threshold τ → locked `test`). Zero mock numbers.*

### 0. Real Scientific Papers: `AllenAI SciFact` (Zero Synthetic Mutation, `5,183` Abstracts)
Open-corpus BM25 `Recall@5` = **`0.899` train / `0.878` dev** (`train=809`, locked `dev=300`: `SUPPORT=124`, `CONTRADICT=64`, `NOINFO=112`).

| Method | In-Dom AURC ↓ | In-Dom Cov@0.20 | In-Dom ΔRisk | Zero-Shot `HaluBench → SciFact` AURC ↓ | ZS Cov@0.20 | ZS ΔRisk |
|---|---:|---:|---:|---:|---:|---:|
| `always_answer` | 0.5867 | 0.000 | N/A | — | — | — |
| `retrieval_score` (`B3`) | 0.4613 | 0.000 | N/A | 0.7336 | 0.000 | N/A |
| `surerag_set_baseline` (`B5`) | 0.3308 | 0.193 | −0.079 | 0.4903 | 0.000 | N/A |
| `combined_logreg` (`M1`) | 0.3295 | **0.250** | −0.053 | 0.4582 | 0.000 | N/A |
| **`combined_monotone_logreg` (`M5`)** | **0.3268** | 0.227 | −0.053 | **0.3469** | **0.213** | **−0.059** |

With **zero scientific-paper labels**, `B5 SURE-RAG` and unconstrained `M1` collapse to `Cov=0.000`, whereas monotone sign-constrained **`M5`** reaches **`0.3469` (`Δ=−0.1413` vs `B5`, `p=0.001`; `Δ=−0.1074` vs `M1`, `p=0.001`; `Cov@0.20=0.213`, `ΔRisk=−0.059`)** — within `0.020` of supervised in-domain training. On ranking, `M5` ties bare `B4` NLI zero-shot (`p=0.885`) while shrinking 5-seed `Cov@0.20` std **6.2×** (`0.118 → 0.019`). Leave-one-source-domain-out sensitivity reveals dropping prior-shifted `RAGTruth` (`82.2% PASS`) rescues `B5` (`0.4882 → 0.3873`), whereas `M5` stays flat (`0.3467–0.3571`, **14.5× narrower range** than `B5`). Natural 3-way class separation on `dev`: `SUPPORT` (`ent=0.774, con=0.193, P=0.573`), `NOINFO` (`ent=0.443, con=0.253, P=0.285`), `CONTRADICT` (`ent=0.417, con=0.613, P=0.237`).

### 1. HaluBench 2×2 Truncation × Hypothesis Ablation + Adaptive Routing (`n=500/domain`, `DeBERTa-v3-base`, AURC ↓)
Direct tokenizer auditing exposed silent 512-token truncation (`covidQA` 100%, `FinanceBench` 44.8%, `RAGTruth` 24.8%) and collinearity sign flips in **both** `M1` and `B5 SURE-RAG` (e.g., DROP LODO: `claim_entail_min = −0.985` / `−0.616`, `claim_neutral_mean = +0.005` / `+0.274`, `n_claims = +0.134`). Adding **sliding-window chunking**, a **domain-agnostic adaptive hypothesis router** (`len(words) ≤ 10` & non-array repr), and **sign-constrained monotone logistic regression (`M5`)** cuts 6-domain macro AURC from **`0.3740`** (`trunc+bare M1`) / **`0.3675`** (`trunc+bare M5`) → **`0.3417 ± 0.0018`** (5-seed mean; `0.3403` seed 42; `RAGTruth` `−0.0390, p=0.015` vs `B5`), shrinking DROP LODO to 4 nonzero weights (`entail_mean`, `margin_mean`, `contra_mean`, `ans_lex_ovlp`).

### 2. Paired `Qwen2.5` Scale vs. Quantization Control (`n=640` identical prompts, `k=3` uniform docs, real logprobs)
| Model | Precision | Missing Abst. | Contradiction Abst. | False Abst. (valid docs) | `B2` Logprob AURC | `B5` SURE-RAG | `M1` LogReg | `M5` Monotone | `M5` ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` | `fp16` | 77.5% | 54.4% | 61.2% | 0.4910 | 0.2786 | **0.2549** | 0.2647 | 0.1165 |
| `Qwen2.5-3B` | `fp16` | **95.0%** | 68.8% | 49.7% | **0.3857** | 0.2563 | 0.2436 | 0.2429 | 0.0856 |
| `Qwen2.5-3B` | `4bit-nf4` | 93.8% | **73.1%** | 56.9% | 0.3971 | 0.2638 | 0.2504 | 0.2503 | **0.0441** |
| `Qwen2.5-7B` | `4bit-nf4` | 90.0% | **31.9%** | **25.6%** | 0.4180 | 0.2453 | 0.2460 | **0.2363** | 0.0644 |

**Observed scale vs. quantization comparison under tested configurations:** holding size fixed (`3B fp16 → 4bit-nf4`), quantization slightly *raises* contradiction abstention (`+4.38 pp`, exact McNemar `p = 0.248`) and false abstention (`+7.19 pp`, `p = 0.0032`). Holding precision fixed (`4bit-nf4`, `3B → 7B`), the larger checkpoint exhibits lower false abstention (`−31.25 pp`, `p = 1.2×10⁻²⁰`) **alongside a −41.25 pp drop in contradiction abstention** (`73.1% → 31.9%`, `68` vs `2` discordant prompts, **`p = 4.2×10⁻¹⁸`**; `mean_logprob = −0.056` to `−0.131`). These paired comparisons support an observed difference between the tested configurations; they do not isolate every possible cause (e.g., training mixture, post-training alignment, or calibration differences). Audited paired prompts (`1994 vs 1999`, `5 Oct 1910 vs 1915`) suggest parametric prior override, with `cross_doc_contra_max > 0.997`.

#### Cross-Family Check & Explicit Conflict-Prompt Mitigation (`n=320` paired: 160 normal + 160 contra)
| Model / Prompt | Contra. Abst. ↑ | False Abst. ↓ | Youden `J` (`TPR−FPR`) | Missed Contra. Mean LP |
|---|---:|---:|---:|---:|
| `Qwen2.5-1.5B (fp16, std)` | 54.4% | 63.8% | `−9.4 pp` | −0.2842 |
| `Qwen2.5-3B (fp16, std)` | 68.8% | 51.9% | `+16.9 pp` | −0.1693 |
| `Qwen2.5-3B (4bit, std)` | **73.1%** | 55.6% | **`+17.5 pp`** | −0.2037 |
| `Qwen2.5-7B (4bit, std)` | 31.9% | **24.4%** | `+7.5 pp` | **−0.1112** |
| `Qwen2.5-7B (4bit, conflict-prompt)` | 71.9% | 64.4% | **`+7.5 pp` (`ΔJ=0.0!`)** | −0.1278 |
| `Llama-3.2-3B (fp16, std)` | 63.8% | 55.6% | `+8.1 pp` | −0.1682 |
| `Mistral-7B-v0.3 (4bit, std)` | 56.2% | 56.9% | `−0.6 pp` | −0.1471 |

Explicit conflict-checking instructions shifted `Qwen2.5-7B-4bit` refusal upward by **`+40.0 pp` on contradictory (`p=9.7×10⁻¹⁷`) AND `+40.0 pp` on valid normal documents (`p=1.8×10⁻¹⁸`)** — zero gain in conflict discrimination (`ΔJ = 0.0 pp`). Weak prompt-level conflict discrimination persists across `Llama-3.2-3B` (blanket `95–100%` refusal on `pubmedQA`) and `Mistral-7B-v0.3` (`J = −0.6 pp`), reinforcing the need for external calibrated verification.

### 3. Natural Multi-Document Conflicts: `WikiContradict` & `FaithEval-inconsistent`
| Benchmark / Split | Mean Jaccard | `DeBERTa-base` (184M) R/FPR@0.5 | `DeBERTa-small` (44M) R/FPR@0.5 |
|---|---:|---:|---:|
| `WikiContradict diff_all` (real, `n=190`) | 0.204 | 0.595 | 0.605 |
| `WikiContradict explicit` (real, `n=121`) | 0.220 | 0.653 | 0.612 |
| `WikiContradict implicit` (real, `n=69`) | 0.174 | 0.493 | 0.594 |
| `WikiContradict hard_bm25_neg` (**FPR ↓**, `n=190`) | 0.109 | **0.111** | **0.590** |
| `WikiContradict same_ans` (isolated, `n=63`) | 0.042 | 0.937 | **0.984** |
| `FaithEval-inconsistent` (10 dom., `n=1,500`) | 0.895 | **0.599** | 0.209 |

- **Hard-BM25 AUROC:** `DeBERTa-base` **`0.8149`** *(vs lexical `Jaccard = 0.7985`, only `+0.016` margin!)*; `DeBERTa-small` **`0.5043` (random chance!)** due to 59.0% false alarms. Across `FaithEval`, `base` ranges from `SQuAD 82.0%` down to `TextbookQA 22.0%` (`small`: `6.0%`). Once conflicting claims are isolated (`same_ans`), recall hits `93.7–98.4%`.
- **Negative result — naive sentence-pair isolation hurts:** On `WikiContradict` (`n=190` vs `190` hard BM25 non-conflicts, zero gold answers), `q_top1_sent` / `q_top2_sent_max` / `all_sent_pairs_max` drop `DeBERTa-base` AUROC from **`0.8149` → `0.6717 / 0.7156 / 0.7222`** (`FPR` up to `40.5%`) and invert `DeBERTa-small` below random (`0.5043 → 0.3577–0.3907`, `FPR 67–82%`). Dropping document context strips entity anchors; conflict detection requires entity-resolved answer extraction, not raw sentence chopping.
- **Breakthrough + mechanistic ablation — entity-resolved claim extraction + co-answerability gating (`Qwen2.5-1.5B bf16`, zero gold answers):** Running `Qwen2.5-1.5B` *independently* per passage (`claim` or `NOT_MENTIONED`) achieves `56.8%` (`108/190`) co-answerability on real conflicts vs `3.7%` (`7/190`) on hard cross-article BM25 negatives (`gate-only AUROC = 0.7658`):
  - **`DeBERTa-base` (`184M`):** zero-shot unweighted `blend_mean(pass, claim_gated)` reaches **`AUROC = 0.8680`** (**`+0.0531` vs passage, `p = 0.001`**; **`+0.0694` vs Jaccard, `p = 0.013`**); `blend_max` boosts `TPR@0.5` **`59.5% → 73.2%`** at identical `11.1% FPR` (`J = 0.484 → 0.621`).
  - **`DeBERTa-small` (`44M`):** `claim_gated` rescues it from random chance (**`0.5043 → 0.7577`, `+0.2534, p = 0.001`**), cutting `FPR` **16×** (`59.0% → 3.7%`).
  - **Qualitatively verified wins & error mode:** Rescues missed implicit conflicts (`wc:31` Cayor vs Dagana: `0.003 → 0.999`; `wc:225` town vs village: `0.002 → 0.996`; `wc:3` Phobos grooves: `0.004 → 0.997`), while **`6/7`** hard-negative false positives share one **question-entity-copy hallucination** (`1920 ↔ 1927 Volta a Catalunya`).
  - **Important shortcut-control caveat (`results/tables/wc_grouped_controls/summary.json`, 98 article clusters):** Adding a simple `min(q_recall(q, d1), q_recall(q, d2))` relevance baseline achieves **`AUROC = 0.9275` (`95% grouped CI [0.8865, 0.9623]`, `pos=0.514` vs `neg=0.105`)** — exceeding `blend_mean` (`0.8680`) and `co_answerability_gate_only` (`0.7658 [0.7249, 0.8065]`). Because cross-article BM25 negatives were retrieved against `doc1` rather than the **question**, much of the separation between positives and negatives reflects **question-document relevance** rather than pure contradiction reasoning. Future validation should use **question-matched** hard negatives where both documents answer the same question without contradicting.

### 4. Verifier Scale (`DeBERTa-v3-base` 184M vs `cross-encoder/nli-deberta-v3-small` 44M)
- **HaluBench (`chunk+adaptive`, `M5` AURC ↓):** `base` beats `small` on `covidQA` (`0.3176` vs `0.4021`), `halueval` (`0.3197` vs `0.4696`), `pubmedQA` (`0.3072` vs `0.4010`), `DROP` (`0.4598` vs `0.4842`), `FinanceBench` (`0.5085` vs `0.5149`). (`small M5` won only on `RAGTruth`: `0.0872` vs `0.1290`.)
- **RAGTruth (`3k small` vs `17,617 base`, strict policy):** `base` wins every split — `OFFICIAL_TEST` (`0.1512` vs `0.2135`), `Data2txt` (`0.5398` vs `0.5782`, where `small` inverted `AUC(-con)=0.406` on structured JSON), `QA` (`0.1418` vs `0.1587`), `Summary` (`0.1744` vs `0.1835`).

### 5. Negative Findings & Failure Modes
- **Unsupervised `z-shift` (`M3`) collapses under mixed/inverted priors:** `RAGTruth OFFICIAL_TEST` `M3−M5 = +0.0692` (`p=0.002`, `0.1512 → 0.2204`); `Data2txt` `M3−M5 = +0.0286` (`p=0.002`), `ECE=0.3968`, `ΔRisk@0.10=+0.393`.
- **Unsupervised EM label-shift (`M6`) diverges under concept shift:** `ECE` blew up to `0.500–0.592` on HaluBench and `0.296–0.314` on RAGTruth.
- **`FinanceBench` synthetic-contradiction artifact & template false positives:** mutated copies yield `0.952–0.987` pairwise Jaccard vs `0.095–0.328` non-contradictory (`id_01777` inserts a single `'not'` already present → `Jaccard=1.000`), while consecutive-year SEC income-tax tables (`id_04151`, `normal`) trigger `cross_doc_contra_max=0.995`.
- **Audited `SciFact` error modes:** entity-binding mismatch (`1336`, `CONTRADICT`), mortality→life-quality over-generalization (`870`, `NOINFO`, `entail=0.996`), and implicit negation interference (`501`, `SUPPORT`, `contra=0.941`). Full verbatim taxonomy: `results/tables/failure_taxonomy/summary.json`.
- **Label-definition sensitivity (`implicit_true`, 650 flipped RAGTruth rows):** relaxing `implicit_true → 1` shifts `QA` positive rate `0.704 → 0.771`, drops apparent AURC by `~0.04` (`0.1418 → 0.1020`), and flips `ΔRisk` (`+0.054 → +0.011`).

## Repository Structure

```text
EvidenceShift/
├── configs/                      # Default & experiment YAML configs
├── docs/                         # RESEARCH_SPEC.md, DATASET_AUDIT.md, SESSION_STATE.md
├── src/evidenceshift/            # data/, retrieval/, generation/, verification/, calibration/, thermal.py, grading.py
├── evaluation/                   # Tie-invariant O(N log N) AURC, ECE/Brier, locked-risk evaluation, CIs
├── experiments/                  # Dataset prep, GPU runners, tmux orchestrators, multi-seed & failure CLIs
├── notebooks/                    # Kaggle Tesla T4 self-contained kernel builders (`nahiwin`)
├── scripts/reproduce_all.sh      # One-command CPU / GPU reproduction
├── paper/                        # build_report.py, research_report.html, research_report.pdf
├── results/                      # tables/ (summaries, wc_entity_claims/, w5_crossfamily_cot/, natural_conflicts/, multiseed_significance/, failure_taxonomy/), figures/ (9 PNGs)
└── tests/                        # 32 CPU-safe unit & leakage-guard tests
```

## Quick Reproduction

```bash
# Run all 32 CPU-safe unit & leakage-guard tests + rebuild summaries, figures & PDF
bash scripts/reproduce_all.sh cpu

# Full GPU reproduction (CUDA required; downloads HaluBench + RAGTruth)
bash scripts/reproduce_all.sh gpu
```

*Note: Raw bulk JSONLs and frozen datasets (with SHA-256 manifests) are archived on Tailnet (`cse@100.72.40.1:/home/cse/EvidenceShift`).*
