# EvidenceShift — Session State & Multi-Host Backup Manifest

**Last Updated:** 2026-12-26 (`Asia/Kolkata`)  
**Status:** **v1.2 Research Flagship COMPLETE** (`30/30` unit tests passing, `AllenAI SciFact` real 3-way scientific benchmark, **closed `Qwen2.5-3B` 4-bit NF4 vs `fp16` quantization control with exact McNemar tests**, 5-seed LODO stability & paired bootstrap significance, source-mix sensitivity, 8-case verbatim failure taxonomy, 6 PNG figures, visually audited 6-page `paper/research_report.pdf`, SHA-256-verified on Tailnet).

## Locations (Synced)
| Host | Path | Role |
|---|---|---|
| Local laptop | `/home/ganesh/desktop/EvidenceShift` | Code, configs, tests (`30/30`), `paper/research_report.pdf`, curated tables & 6 PNG figures (disk tight: `~900 MB` free on `/`) |
| Tailnet jump host (`cse@100.72.40.1`) | `/home/cse/EvidenceShift` | Durable full archive incl. `.git`, `data/raw/` (`halubench`, `ragtruth`, `scifact`) & all Kaggle raw JSONLs (`822 GB` free) |
| GPU rig (`user@10.10.220.106`, via Hop 1 — **no `ssh -J`**) | `/home/user/EvidenceShift` | RTX 3060 12 GB (`fan.speed = 0%`; idle `54°C` / `174 MiB`, `657 GB` free; unsafe for sustained 4-bit LLM loads) |
| Kaggle (`nahiwin`, private kernels) | `w2-ragtruth-full-t4`, `w2-ablation-qwen3b-t4`, `w3-verifiers-small-t4`, `w3-qwen-scale-t4`, **`w4-quant-scifact-t4`** | **All 5 COMPLETE** on cooled Tesla T4s (token never printed). *Note: duplicate queued `evidenceshift-w4-3b-4bit-t4` can be cancelled in Kaggle UI.* |

*`/home/ganesh/Desktop` stays empty per user rules.*

## Final Deliverable Artifacts
- **PDF Report:** `paper/research_report.pdf` (6 pages, dynamic HTML→PDF via headless Chrome, zero hardcoded metrics)
- **One-Command Repro:** `scripts/reproduce_all.sh` (`cpu` / `gpu`)
- **6 Publication Figures (`results/figures/`):**
  - `halubench_2x2_ablation.png`
  - `qwen3b_sufficiency_suite.png`
  - `ragtruth_lodo_ablation.png`
  - `scifact_3way_and_zeroshot.png`
  - `week3_verifier_and_scale.png` (now includes **4-bar** `1.5B fp16 / 3B fp16 / 3B 4bit-nf4 / 7B 4bit-nf4` control!)
  - `multiseed_sensitivity_and_coefs.png`
- **Key Summary Tables (`results/tables/`):**
  - `WEEK2_SUMMARY.md`, `hb_500_adaptive_routing.json`
  - `lodo_halubench_500perdom_deberta_base/summary.json`, `lodo_hb_500_chunked/summary.json`, `lodo_hb_500_qahyp/summary.json`, `lodo_hb_500_chunked_qahyp/summary.json`, `lodo_hb_500_deberta_small_adaptive/summary.json`
  - `ragtruth_full_ablation/summary.json` (`17,617` rows), `ragtruth_3k_deberta_small_ablation/summary.json`
  - `qwen3b_sufficiency_fixed/summary.json` (`n=1,600`), `qwen15b_40_sufficiency/summary.json`, `qwen3b_4bit_40_sufficiency/summary.json`, `qwen7b_4bit_40_sufficiency/summary.json`, `qwen_scale_paired/summary.json`, **`qwen_quant_control/summary.json`** (`Δ_quant` vs `Δ_scale` + exact McNemar tests)
  - `scifact_bm25_deberta_base/summary.json` (`5,183` abstracts, `train=809`, `dev=300`)
  - `week3_cpu_fixes/summary.json` (adaptive routing, M6 EM negative result, Jaccard audit)
  - `multiseed_significance/summary.json` (5-seed LODO mean±SD, paired bootstrap CIs/p-values, source-mix sensitivity, DROP LODO coefficient audit)
  - `failure_taxonomy/summary.json` (8 verbatim audited failure cases across SciFact, Qwen 3B/7B, FinanceBench)

## Optional Future Extensions (Post-v1.2)
- Cancel redundant queued `nahiwin/evidenceshift-w4-3b-4bit-t4` kernel in Kaggle UI (its exact outputs are already completed inside `w4-quant-scifact-t4`).
- Optional `Qwen2.5-7B-Instruct` `fp16` verification on >15 GB VRAM and `cross-encoder/nli-deberta-v3-small` on `SciFact`.
- Optional disk cleanup on laptop (`/` has `~900 MB` free) by pruning duplicate Kaggle raw JSONLs already SHA-256-verified on Tailnet.
- Create/push a public GitHub remote when ready.
