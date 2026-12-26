#!/usr/bin/env bash
set -euo pipefail

# Thermally-paced persistent tmux runner for Week 3 on RTX 3060 12 GB (fan.speed=0% safe).
# Runs:
#   1. Verifier comparison: cross-encoder/nli-deberta-v3-small (44M, inverted id2label)
#      - HaluBench 500/domain (chunk + adaptive hypothesis)
#      - RAGTruth 1000/task (3,000 rows, bare hypothesis)
#   2. Paired Qwen2.5 scale sweep (exact same 40 base x 4 domains x 4 conditions = 640 prompts)
#      - Qwen2.5-1.5B-Instruct (bfloat16)
#      - Qwen2.5-7B-Instruct (4-bit NF4 via bitsandbytes)
#   3. Paired evaluation & Week 3 figure + summary JSONs
#
# Usage: bash experiments/run_tmux_week3.sh [session_name]

SESSION="${1:-evidenceshift_w3}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$HOME/miniforge3/bin/python}"
LOG_OUT="results/raw/week3_rig.log"
GPU_CSV="results/raw/week3_rig_gpu.csv"
EXIT_FILE="results/raw/week3_rig.exit"

mkdir -p "$REPO_DIR/results/raw" "$REPO_DIR/results/tables" "$REPO_DIR/results/figures"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "ERROR: tmux session '$SESSION' already exists. Attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

INNER_CMD="cd '$REPO_DIR' && rm -f '$EXIT_FILE' && ( set -euo pipefail; \
  echo \"[WEEK3-RIG START] \$(date -Is) host=\$(hostname)\"; \
  nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv; \
  \
  echo \"--- JOB W3-1A: HaluBench 500/dom DeBERTa-v3-small (chunk + adaptive) ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_gpu_pipeline.py \
    --config configs/default.yaml \
    --dataset halubench \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --max-per-domain 500 --batch-size 64 --bf16 \
    --verifier-id cross-encoder/nli-deberta-v3-small \
    --chunk-long-premises --max-chunks-per-pair 16 \
    --hypothesis-mode adaptive \
    --max-temp-c 88 --cool-temp-c 78 --thermal-check-every 25 \
    --resume --output results/raw/hb_500_deberta_small_adaptive.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/run_week1_baselines.py \
    --features results/raw/hb_500_deberta_small_adaptive.jsonl \
    --config configs/experiments/lodo_halubench.yaml \
    --output-dir results/tables/lodo_hb_500_deberta_small_adaptive; \
  \
  echo \"--- JOB W3-1B: RAGTruth 1000/task (3000) DeBERTa-v3-small (bare) ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_gpu_pipeline.py \
    --config configs/default.yaml \
    --dataset ragtruth \
    --max-per-domain 1000 --batch-size 64 --bf16 --local-files-only \
    --verifier-id cross-encoder/nli-deberta-v3-small \
    --hypothesis-mode bare \
    --max-temp-c 88 --cool-temp-c 78 --thermal-check-every 25 \
    --resume --output results/raw/ragtruth_3k_deberta_small.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/evaluate_ragtruth_ablation.py \
    --features results/raw/ragtruth_3k_deberta_small.jsonl \
    --output-dir results/tables/ragtruth_3k_deberta_small_ablation; \
  \
  echo \"--- JOB W3-2A: Qwen2.5-1.5B-Instruct (bfloat16, 40 base x 4 dom x 4 cond = 640) ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_corruption_gen_pipeline.py \
    --config configs/default.yaml \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --domains FinanceBench pubmedQA DROP halueval \
    --max-base-per-domain 40 --max-doc-chars 4500 \
    --generator-id Qwen/Qwen2.5-1.5B-Instruct \
    --gen-dtype bfloat16 --nli-bf16 \
    --max-new-tokens 48 --hypothesis-mode adaptive \
    --batch-size 32 --local-files-only \
    --max-temp-c 88 --cool-temp-c 78 --thermal-check-every 15 \
    --gen-output results/raw/qwen15b_40_gen.jsonl \
    --output results/raw/qwen15b_40_features.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/evaluate_sufficiency_fixed.py \
    --gen-jsonl results/raw/qwen15b_40_gen.jsonl \
    --feat-jsonl results/raw/qwen15b_40_features.jsonl \
    --output-dir results/tables/qwen15b_40_sufficiency; \
  \
  echo \"--- JOB W3-2B: Qwen2.5-7B-Instruct (4-bit NF4, 40 base x 4 dom x 4 cond = 640) ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_corruption_gen_pipeline.py \
    --config configs/default.yaml \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --domains FinanceBench pubmedQA DROP halueval \
    --max-base-per-domain 40 --max-doc-chars 4500 \
    --generator-id Qwen/Qwen2.5-7B-Instruct \
    --gen-dtype bfloat16 --load-in-4bit --nli-bf16 \
    --max-new-tokens 48 --hypothesis-mode adaptive \
    --batch-size 32 --local-files-only \
    --max-temp-c 88 --cool-temp-c 78 --thermal-check-every 15 \
    --gen-output results/raw/qwen7b_4bit_40_gen.jsonl \
    --output results/raw/qwen7b_4bit_40_features.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/evaluate_sufficiency_fixed.py \
    --gen-jsonl results/raw/qwen7b_4bit_40_gen.jsonl \
    --feat-jsonl results/raw/qwen7b_4bit_40_features.jsonl \
    --output-dir results/tables/qwen7b_4bit_40_sufficiency; \
  \
  echo \"[WEEK3-RIG DONE] \$(date -Is) exit_code=0\"; \
) 2>&1 | tee -a '$LOG_OUT'; RC=\${PIPESTATUS[0]}; echo \$RC > '$EXIT_FILE'; echo \"[EXIT_RECORDED] rc=\$RC\"; exec bash"

GPU_CMD="cd '$REPO_DIR' && echo 'timestamp,memory_used_mib,memory_total_mib,temp_c,power_w,sm_clock_mhz,util_gpu_pct' > '$GPU_CSV' && \
  while [ ! -f '$EXIT_FILE' ]; do \
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,utilization.gpu --format=csv,noheader,nounits >> '$GPU_CSV' 2>/dev/null || true; \
    sleep 15; \
  done; echo 'Telemetry stopped.'; exec bash"

tmux new-session -d -s "$SESSION" -n "run" -x 200 -y 50 "$INNER_CMD"
tmux new-window -t "$SESSION" -n "gpu" "$GPU_CMD"
tmux select-window -t "$SESSION:run"

echo "Launched tmux session '$SESSION' (windows: run, gpu)"
echo "  Log:       $REPO_DIR/$LOG_OUT"
echo "  Telemetry: $REPO_DIR/$GPU_CSV"
echo "  Exit code: $REPO_DIR/$EXIT_FILE"
echo "  Attach:    tmux attach -t $SESSION"
