# EvidenceShift — Session State & Multi-Host Backup Manifest

**Last Updated:** 2026-12-26 (`Asia/Kolkata`)  
**Status:** **v1.0 Research Flagship COMPLETE** (`30/30` unit tests passing, `AllenAI SciFact` real 3-way scientific benchmark complete, `paper/research_report.pdf` visually audited, clean local `git` commit, all raw JSONLs + tables + 5 PNGs SHA-256-verified on Tailnet).

## Locations (Synced)
| Host | Path | Role |
|---|---|---|
| Local laptop | `/home/ganesh/desktop/EvidenceShift` | Code, configs, tests (`29/29`), `paper/research_report.pdf`, curated tables & 4 PNG figures (`2.3 GB` free on `/`) |
| Tailnet jump host (`cse@100.72.40.1`) | `/home/cse/EvidenceShift` | Durable full archive incl. `data/raw/` & all Kaggle raw JSONLs (`822 GB` free) |
| GPU rig (`user@10.10.220.106`, via Hop 1 — **no `ssh -J`**) | `/home/user/EvidenceShift` | RTX 3060 12 GB (`fan.speed = 0%`; idle at `174 MiB`, `thermal.py` guard available) |
| Kaggle (`nahiwin`, private kernels) | `w2-ragtruth-full-t4`, `w2-ablation-qwen3b-t4`, `w3-verifiers-small-t4`, `w3-qwen-scale-t4` | **All 4 COMPLETE** on cooled Tesla T4s (token never printed) |

*`/home/ganesh/Desktop` stays empty per user rules.*

## Final Deliverable Artifacts
- **PDF Report:** `paper/research_report.pdf` (dynamic HTML→PDF via headless Chrome, zero hardcoded metrics)
- **One-Command Repro:** `scripts/reproduce_all.sh` (`cpu` / `gpu`)
- **4 Publication Figures (`results/figures/`):**
  - `halubench_2x2_ablation.png`
  - `qwen3b_sufficiency_suite.png`
  - `ragtruth_lodo_ablation.png`
  - `week3_verifier_and_scale.png`
- **All Key Summary Tables (`results/tables/`):**
  - `WEEK2_SUMMARY.md`
  - `lodo_halubench_500perdom_deberta_base/summary.json`, `lodo_hb_500_chunked/summary.json`, `lodo_hb_500_qahyp/summary.json`, `lodo_hb_500_chunked_qahyp/summary.json`
  - `lodo_hb_500_deberta_small_adaptive/summary.json`
  - `ragtruth_full_ablation/summary.json` (17,617 rows), `ragtruth_3k_deberta_small_ablation/summary.json`
  - `qwen3b_sufficiency_fixed/summary.json` (`n=1,600`), `qwen15b_40_sufficiency/summary.json`, `qwen7b_4bit_40_sufficiency/summary.json`, `qwen_scale_paired/summary.json` (`n=640` paired)
  - `week3_cpu_fixes/summary.json` (adaptive routing, M6 EM negative result, Jaccard duplicate audit)

## Optional Future Work (Post-v1.0)
- Run `Qwen2.5-7B-Instruct` in `fp16` (A100/H100 or dual T4) to separate 4-bit NF4 quantization from scale in the contradiction blind-spot result.
- Add naturally occurring conflicting-evidence QA benchmarks (replacing synthetic single-passage negation in `FinanceBench`).
- Add a clean `git init` / GitHub remote push (excluding `data/raw/` and `results/raw/` via `.gitignore`) when ready to publish publicly.
