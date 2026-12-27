# EvidenceShift — Session State & Multi-Host Backup Manifest

**Last Updated:** 2026-12-27 (`Asia/Kolkata`)  
**Status:** **v1.5 Research Flagship COMPLETE & PUBLISHED** (`https://github.com/gnshx/EvidenceShift`, GitHub Actions CI, `32/32` unit tests, **7-run multi-family suite + explicit conflict-prompt mitigation**, `WikiContradict` + `FaithEval-inconsistent` realism ladder + claim-isolation negative result, closed `Qwen2.5-3B` 4-bit quantization control, `AllenAI SciFact` real 3-way scientific benchmark, 5-seed stability & paired bootstrap significance, 8-case verbatim failure taxonomy, 8 PNG figures, visually audited `paper/research_report.pdf`, SHA-256-verified on Tailnet).

## Locations (Synced)
| Host | Path | Role |
|---|---|---|
| GitHub | `https://github.com/gnshx/EvidenceShift` | Public/remote repo (`main` tracks `origin/main`), CI (`ci.yml`), MIT `LICENSE`, `CITATION.cff` (`v1.5.0`) |
| Local laptop | `/home/ganesh/desktop/EvidenceShift` | Code, configs, tests (`32/32`), PDF report, curated tables & 8 PNG figures (disk tight: `~380 MB` free on `/`) |
| Tailnet jump host (`cse@100.72.40.1`) | `/home/cse/EvidenceShift` | Durable full archive incl. `.git`, all 5 raw datasets & all Kaggle raw JSONLs (`822 GB` free) |
| GPU rig (`user@10.10.220.106`, via Hop 1 — **no `ssh -J`**) | `/home/user/EvidenceShift` | RTX 3060 12 GB (`fan.speed = 0%`; `thermal.py` guard safe for encoder runs) |
| Kaggle (`nahiwin`, private kernels) | `w2-ragtruth-full-t4`, `w2-ablation-qwen3b-t4`, `w3-verifiers-small-t4`, `w3-qwen-scale-t4`, `w4-quant-scifact-t4`, `w4-3b-4bit-t4`, **`w5-crossfamily-cot-t4`** | **All 7 COMPLETE** on cooled Tesla T4s (token never printed) |

*`/home/ganesh/Desktop` stays empty per user rules.*

## Final Deliverable Artifacts
- **PDF Report:** `paper/research_report.pdf` (dynamic HTML→PDF via headless Chrome, zero hardcoded metrics)
- **One-Command Repro:** `scripts/reproduce_all.sh` (`cpu` / `gpu`)
- **8 Publication Figures (`results/figures/`):**
  - `halubench_2x2_ablation.png`, `qwen3b_sufficiency_suite.png`, `ragtruth_lodo_ablation.png`, `scifact_3way_and_zeroshot.png`, `week3_verifier_and_scale.png`, **`w5_crossfamily_and_conflict_prompt.png`**, `natural_conflict_realism_ladder.png`, `multiseed_sensitivity_and_coefs.png`
- **Key Summary Tables (`results/tables/`):**
  - `WEEK2_SUMMARY.md`, `hb_500_adaptive_routing.json`
  - `lodo_halubench_500perdom_deberta_base/`, `lodo_hb_500_chunked/`, `lodo_hb_500_qahyp/`, `lodo_hb_500_chunked_qahyp/`, `lodo_hb_500_deberta_small_adaptive/`
  - `ragtruth_full_ablation/` (`17,617`), `ragtruth_3k_deberta_small_ablation/`
  - `qwen3b_sufficiency_fixed/` (`1,600`), `qwen15b_40_sufficiency/`, `qwen3b_4bit_40_sufficiency/`, `qwen7b_4bit_40_sufficiency/`, `qwen_scale_paired/`, `qwen_quant_control/`
  - **`w5_crossfamily_cot/summary.json`** (`7` runs × `320` paired prompts, Youden `J`, exact McNemar)
  - `scifact_bm25_deberta_base/` (`5,183` abstracts, `train=809`, `dev=300`)
  - `natural_conflicts/summary.json` (`WikiContradict 253` + `FaithEval-inconsistent 1,500`), `wc_claim_isolation/summary.json`
  - `week3_cpu_fixes/`, `multiseed_significance/`, `failure_taxonomy/`
