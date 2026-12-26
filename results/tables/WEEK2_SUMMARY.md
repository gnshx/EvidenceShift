# EvidenceShift — Week 2 Empirical Summary

## 1. HaluBench 2x2 Truncation & Hypothesis Ablation (`n=500/domain`, `DeBERTa-v3-base`)

### `combined_logreg` (`M1`) vs `combined_monotone_logreg` (`M5`) AURC ↓

| Domain | trunc512+claim (M1/M5) | chunk+claim (M1/M5) | trunc512+QA_hyp (M1/M5) | chunk+QA_hyp (M1/M5) |
|---|---:|---:|---:|---:|
| `DROP` | 0.4655 / 0.4389 | 0.4774 / 0.4430 | 0.4916 / 0.5027 | 0.4903 / 0.5023 |
| `FinanceBench` | 0.4974 / 0.5169 | 0.5120 / 0.5235 | 0.4822 / 0.4878 | 0.4940 / 0.4957 |
| `RAGTruth` | 0.2154 / 0.1356 | 0.2222 / 0.1350 | 0.2088 / 0.1258 | 0.2119 / 0.1227 |
| `covidQA` | 0.4019 / 0.4113 | 0.3759 / 0.3800 | 0.3902 / 0.3590 | 0.3399 / 0.3181 |
| `halueval` | 0.3255 / 0.3702 | 0.3400 / 0.4026 | 0.2818 / 0.2830 | 0.2796 / 0.2855 |
| `pubmedQA` | 0.3380 / 0.3320 | 0.3384 / 0.3293 | 0.3825 / 0.3997 | 0.3814 / 0.3975 |

## 2. Qwen2.5-3B-Instruct Real Logprobs — Clean 50/50 Evidence Sufficiency (`k=3` uniform)

### Raw Generator Prompt-Abstention (`INSUFFICIENT_EVIDENCE` regex fixed, `n=400/condition`)

| Condition | Abstained | Answered | Rate |
|---|---:|---:|---:|
| `contradictory_evidence` | 268 | 132 | 67.0% abstained |
| `distractor_docs` | 191 | 209 | 47.8% abstained |
| `missing_evidence` | 377 | 23 | 94.2% abstained |
| `normal` | 191 | 209 | 47.8% abstained |

### Pooled In-Domain (`n_test=400`, `sufficient_rate=0.500`)

| Method | AURC ↓ | ECE ↓ | Brier ↓ | Cov@0.10 | dRisk@0.10 |
|---|---:|---:|---:|---:|---:|
| `always_answer` | 0.5000 | 0.5000 | 0.5000 | 0.000 | N/A |
| `model_confidence` | 0.3785 | 0.0449 | 0.2328 | 0.018 | +0.329 |
| `retrieval_score` | 0.3491 | 0.0460 | 0.2203 | 0.043 | +0.076 |
| `evidence_verification` | 0.3895 | 0.0560 | 0.2380 | 0.013 | -0.100 |
| `surerag_set_baseline` | 0.2810 | 0.0584 | 0.1800 | 0.170 | +0.018 |
| `combined_logreg` | 0.2481 | 0.0459 | 0.1577 | 0.260 | -0.004 |
| `combined_logreg_zshift` | 0.2399 | 0.0322 | 0.1564 | 0.215 | -0.019 |
| `combined_monotone_logreg` | 0.2589 | 0.0628 | 0.1709 | 0.280 | -0.002 |
| `combined_conformal_risk` | 0.2481 | 0.0606 | 0.1575 | 0.000 | N/A |

### Leave-One-Block-Out Ablation (In-Domain Sufficiency)

| Variant | #Feat | AURC ↓ | AUROC ↑ | Brier ↓ | ECE ↓ | Cov@0.10 | dRisk@0.10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_5blocks` | 26 | 0.2481 | 0.8436 | 0.1577 | 0.0459 | 0.260 | -0.004 |
| `minus_retrieval` | 21 | 0.2672 | 0.7786 | 0.1912 | 0.0726 | 0.160 | -0.069 |
| `minus_agreement` | 22 | 0.2474 | 0.8419 | 0.1577 | 0.0498 | 0.292 | -0.006 |
| `minus_contradiction` | 21 | 0.2848 | 0.8078 | 0.1811 | 0.0611 | 0.165 | +0.036 |
| `minus_missing_evidence` | 20 | 0.2482 | 0.8382 | 0.1602 | 0.0676 | 0.278 | -0.010 |
| `minus_model_confidence` | 20 | 0.2513 | 0.8402 | 0.1609 | 0.0513 | 0.330 | +0.029 |
| `minus_refusal_cue_only` | 25 | 0.2492 | 0.8425 | 0.1594 | 0.0556 | 0.315 | +0.003 |
| `model_conf_no_refusal` | 5 | 0.3895 | 0.6319 | 0.2329 | 0.0774 | 0.007 | +0.233 |
| `cross_doc_contra_only` | 2 | 0.3408 | 0.7186 | 0.2195 | 0.0816 | 0.005 | -0.100 |

### LODO Unseen-Domain Sufficiency AURC ↓ (with Real `B2` Token Logprobs)

| Domain | B2 Logprob | B3 BM25 | B4 NLI | B5 SURE-RAG | M1 LogReg | M3 Z-Shift | M5 Monotone | M1 dRisk@0.10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DROP` | 0.3950 | 0.3412 | 0.4237 | 0.2859 | 0.2622 | 0.2499 | 0.2612 | +0.069 |
| `FinanceBench` | 0.4211 | 0.4935 | 0.4355 | 0.5623 | 0.5407 | 0.5114 | 0.5531 | +0.429 |
| `halueval` | 0.3690 | 0.2492 | 0.3102 | 0.2195 | 0.2274 | 0.2104 | 0.2048 | -0.084 |
| `pubmedQA` | 0.3328 | 0.1888 | 0.3480 | 0.2357 | 0.1999 | 0.1881 | 0.1955 | -0.032 |

## 3. ParticleMedia/RAGTruth Full Dataset (`n=17,617`) & `implicit_true` Sensitivity Ablation

| Policy | Split | n_test | pos_rate | B5 SURE-RAG | M1 Combined | M3 Z-Shift | M5 Monotone | M5 ECE | M3 dRisk@0.10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `strict` | `official_test_all_tasks` | 2675 | 0.647 | 0.1527 | 0.1514 | 0.2204 | 0.1512 | 0.0633 | N/A |
| `strict` | `Data2txt` | 6195 | 0.314 | 0.5472 | 0.5577 | 0.5684 | 0.5398 | 0.0710 | +0.393 |
| `strict` | `QA` | 5767 | 0.704 | 0.1404 | 0.1498 | 0.1504 | 0.1418 | 0.1569 | N/A |
| `strict` | `Summary` | 5655 | 0.702 | 0.1702 | 0.1709 | 0.1815 | 0.1744 | 0.0867 | -0.100 |
| `relaxed` | `official_test_all_tasks` | 2675 | 0.666 | 0.1399 | 0.1388 | 0.2092 | 0.1392 | 0.0446 | N/A |
| `relaxed` | `Data2txt` | 6195 | 0.338 | 0.5247 | 0.5313 | 0.5372 | 0.5164 | 0.0755 | +0.388 |
| `relaxed` | `QA` | 5767 | 0.771 | 0.1014 | 0.1068 | 0.1095 | 0.1020 | 0.0937 | N/A |
| `relaxed` | `Summary` | 5655 | 0.722 | 0.1565 | 0.1563 | 0.1674 | 0.1601 | 0.0781 | -0.100 |
