# EvidenceShift — Session State & Multi-Host Backup Manifest

**Last Updated:** 2026-12-27 (`Asia/Kolkata`)  
**Status:** **v1.3 Research Flagship COMPLETE** (`32/32` unit tests passing, **real multi-document conflict audit on `IBM WikiContradict` + `Salesforce FaithEval-inconsistent`**, closed `Qwen2.5-3B` 4-bit NF4 vs `fp16` quantization control with exact McNemar tests, `AllenAI SciFact` real 3-way scientific benchmark, 5-seed LODO stability & paired bootstrap significance, source-mix sensitivity, 8-case verbatim failure taxonomy, 7 PNG figures, MIT `LICENSE` & `CITATION.cff`, visually audited `paper/research_report.pdf`, SHA-256-verified on Tailnet).

## Locations (Synced)
| Host | Path | Role |
|---|---|---|
| Local laptop | `/home/ganesh/desktop/EvidenceShift` | Code, configs, tests (`32/32`), `paper/research_report.pdf`, curated tables & 7 PNG figures (disk tight: `~880 MB` free on `/`) |
| Tailnet jump host (`cse@100.72.40.1`) | `/home/cse/EvidenceShift` | Durable full archive incl. `.git`, `data/raw/` (`halubench`, `ragtruth`, `scifact`, `wikicontradict`, `faitheval_inconsistent`) & all Kaggle raw JSONLs (`822 GB` free) |
| GPU rig (`user@10.10.220.106`, via Hop 1 — **no `ssh -J`**) | `/home/user/EvidenceShift` | RTX 3060 12 GB (`fan.speed = 0%`; `thermal.py` guard safe for encoder runs; `evidenceshift_v13` cleaned up after `exit=0`) |
| Kaggle (`nahiwin`, private kernels) | `w2-ragtruth-full-t4`, `w2-ablation-qwen3b-t4`, `w3-verifiers-small-t4`, `w3-qwen-scale-t4`, `w4-quant-scifact-t4` | **All 5 COMPLETE** on cooled Tesla T4s (token never printed). *Redundant queued `evidenceshift-w4-3b-4bit-t4` can be cancelled in Kaggle UI.* |

*`/home/ganesh/Desktop` stays empty per user rules.*

## Final Deliverable Artifacts
- **PDF Report:** `paper/research_report.pdf` (dynamic HTML→PDF via headless Chrome, zero hardcoded metrics)
- **Open-Source Packaging:** `LICENSE` (MIT), `CITATION.cff`, `docs/dataset_manifest.json` (all 5 datasets SHA-256-pinned)
- **One-Command Repro:** `scripts/reproduce_all.sh` (`cpu` / `gpu`)
- **7 Publication Figures (`results/figures/`):**
  - `halubench_2x2_ablation.png`, `qwen3b_sufficiency_suite.png`, `ragtruth_lodo_ablation.png`, `scifact_3way_and_zeroshot.png`, `week3_verifier_and_scale.png`, `multiseed_sensitivity_and_coefs.png`, **`natural_conflict_realism_ladder.png`**
- **Key Summary Tables (`results/tables/`):**
  - `WEEK2_SUMMARY.md`, `hb_500_adaptive_routing.json`
  - `lodo_halubench_500perdom_deberta_base/`, `lodo_hb_500_chunked/`, `lodo_hb_500_qahyp/`, `lodo_hb_500_chunked_qahyp/`, `lodo_hb_500_deberta_small_adaptive/`
  - `ragtruth_full_ablation/` (`17,617`), `ragtruth_3k_deberta_small_ablation/`
  - `qwen3b_sufficiency_fixed/` (`1,600`), `qwen15b_40_sufficiency/`, `qwen3b_4bit_40_sufficiency/`, `qwen7b_4bit_40_sufficiency/`, `qwen_scale_paired/`, `qwen_quant_control/` (McNemar)
  - `scifact_bm25_deberta_base/` (`5,183` abstracts, `train=809`, `dev=300`)
  - **`natural_conflicts/summary.json`** (`WikiContradict 253` + `FaithEval-inconsistent 1,500`, `base` & `small`)
  - **`wc_claim_isolation/summary.json`** (negative result: naive sentence-pair isolation drops `base` AUROC `0.8149 → 0.6717` and inverts `small` `0.5043 → 0.3577`)
  - `week3_cpu_fixes/`, `multiseed_significance/`, `failure_taxonomy/`

## Queued Follow-Up (`W5` Cross-Family + Conflict-Prompt Mitigation)
- `nahiwin/evidenceshift-w5-crossfamily-cot-t4` pushed and **`QUEUED`** on Kaggle Tesla T4 (`Qwen2.5-7B-4bit` conflict-aware prompt, `unsloth/Llama-3.2-3B-Instruct fp16`, `mistralai/Mistral-7B-Instruct-v0.3 4bit-nf4` on exact 320 paired `normal` + `contradictory_evidence` prompts). Download to `results/kaggle_w5/` and run `experiments/evaluate_w5_crossfamily.py` once complete.
