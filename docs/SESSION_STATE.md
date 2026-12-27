# EvidenceShift — Session State & Multi-Host Backup Manifest

**Last Updated:** 2026-12-27 (`Asia/Kolkata`)  
**Status:** **v1.6.0 Research Flagship COMPLETE & PUBLISHED** (`https://github.com/gnshx/EvidenceShift`, GitHub Actions CI green on Python `3.11`/`3.12`, `32/32` unit tests, **entity-resolved claim extraction + co-answerability gating lifting `WikiContradict` AUROC to `0.8680` (`p=0.001`) and rescuing `DeBERTa-small` 16× lower FPR**, 7-run multi-family suite + conflict-prompt mitigation, closed `Qwen2.5-3B` 4-bit quantization control, `AllenAI SciFact`, 5-seed stability & paired bootstrap significance, 9 PNG figures, visually audited `paper/research_report.pdf`, SHA-256-verified on Tailnet).

## Locations (Synced)
| Host | Path | Role |
|---|---|---|
| GitHub | `https://github.com/gnshx/EvidenceShift` | Public repo (`main`, tag `v1.6.0`), green CI (`ci.yml`), MIT `LICENSE`, `CITATION.cff` (`1.6.0`) |
| Local laptop | `/home/ganesh/desktop/EvidenceShift` | Code, configs, tests (`32/32`), PDF report, curated tables & 9 PNG figures (disk tight: `~700 MB` free on `/`) |
| Tailnet jump host (`cse@100.72.40.1`) | `/home/cse/EvidenceShift` | Durable full archive incl. `.git`, all 5 raw datasets & all Kaggle/rig raw JSONLs (`822 GB` free) |
| GPU rig (`user@10.10.220.106`, via Hop 1 — **no `ssh -J`**) | `/home/user/EvidenceShift` | RTX 3060 12 GB (`EVSHIFT_NO_TORCHVISION=1` works around host `torchvision-0.26.0` CUDA 13.0 mismatch) |
| Kaggle (`nahiwin`, private kernels) | All 7 EvidenceShift kernels | **All 7 COMPLETE** on cooled Tesla T4s |

*`/home/ganesh/Desktop` stays empty per user rules.*

## Final Deliverable Artifacts
- **9 Publication Figures (`results/figures/`):** `halubench_2x2_ablation.png`, `qwen3b_sufficiency_suite.png`, `ragtruth_lodo_ablation.png`, `scifact_3way_and_zeroshot.png`, `week3_verifier_and_scale.png`, `w5_crossfamily_and_conflict_prompt.png`, `natural_conflict_realism_ladder.png`, **`wc_entity_claims_comparison.png`**, `multiseed_sensitivity_and_coefs.png`
- **Key Summary Tables (`results/tables/`):** `WEEK2_SUMMARY.md`, `hb_500_adaptive_routing.json`, HaluBench 2×2 + small, RAGTruth 17.6k + 3k small, Qwen scale + 3B-4bit McNemar, `w5_crossfamily_cot/`, `scifact_bm25_deberta_base/`, `natural_conflicts/`, `wc_claim_isolation/`, **`wc_entity_claims/summary.json`**, `multiseed_significance/`, `failure_taxonomy/`
