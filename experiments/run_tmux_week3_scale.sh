#!/usr/bin/env bash
set -euo pipefail

# Focused fast Week 3 tmux runner for RTX 3060 (fan.speed=0% guarded at 89C->78C):
#   1. Paired Qwen2.5-1.5B-Instruct (bf16, 40 base x 4 dom x 4 cond = 640 prompts)
#   2. Paired Qwen2.5-7B-Instruct (4-bit NF4, exact same 640 prompts)
#   3. Fast RAGTruth DeBERTa-v3-small comparison (300/task = 900 rows, resumes from 125)
# Usage: bash experiments/run_tmux_week3_scale.sh [session_name]

SESSION="${1:-evidenceshift_w3_scale}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$HOME/miniforge3/bin/python}"
LOG_OUT="results/raw/week3_scale.log"
GPU_CSV="results/raw/week3_scale_gpu.csv"
EXIT_FILE="results/raw/week3_scale.exit"

mkdir -p "$REPO_DIR/results/raw" "$REPO_DIR/results/tables" "$REPO_DIR/results/figures"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "ERROR: tmux session '$SESSION' already exists." >&2
  exit 1
fi

INNER_CMD="cd '$REPO_DIR' && rm -f '$EXIT_FILE' && ( set -euo pipefail; \
  echo \"[WEEK3-SCALE START] \$(date -Is) host=\$(hostname)\"; \
  nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv; \
  \
  echo \"--- JOB W3-2A: Qwen2.5-1.5B-Instruct (bf16, 640 prompts) ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_corruption_gen_pipeline.py \
    --config configs/default.yaml \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --domains FinanceBench pubmedQA DROP halueval \
    --max-base-per-domain 40 --max-doc-chars 4500 \
    --generator-id Qwen/Qwen2.5-1.5B-Instruct \
    --gen-dtype bfloat16 --nli-bf16 \
    --max-new-tokens 48 --hypothesis-mode adaptive \
    --batch-size 32 --local-files-only \
    --max-temp-c 89 --cool-temp-c 78 --thermal-check-every 20 \
    --gen-output results/raw/qwen15b_40_gen.jsonl \
    --output results/raw/qwen15b_40_features.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/evaluate_sufficiency_fixed.py \
    --gen-jsonl results/raw/qwen15b_40_gen.jsonl \
    --feat-jsonl results/raw/qwen15b_40_features.jsonl \
    --output-dir results/tables/qwen15b_40_sufficiency; \
  \
  echo \"--- JOB W3-2B: Qwen2.5-7B-Instruct (4-bit NF4, 640 prompts) ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_corruption_gen_pipeline.py \
    --config configs/default.yaml \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --domains FinanceBench pubmedQA DROP halueval \
    --max-base-per-domain 40 --max-doc-chars 4500 \
    --generator-id Qwen/Qwen2.5-7B-Instruct \
    --gen-dtype bfloat16 --load-in-4bit --nli-bf16 \
    --max-new-tokens 48 --hypothesis-mode adaptive \
    --batch-size 32 --local-files-only \
    --max-temp-c 89 --cool-temp-c 78 --thermal-check-every 20 \
    --gen-output results/raw/qwen7b_4bit_40_gen.jsonl \
    --output results/raw/qwen7b_4bit_40_features.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/evaluate_sufficiency_fixed.py \
    --gen-jsonl results/raw/qwen7b_4bit_40_gen.jsonl \
    --feat-jsonl results/raw/qwen7b_4bit_40_features.jsonl \
    --output-dir results/tables/qwen7b_4bit_40_sufficiency; \
  \
  echo \"--- JOB W3-1B-FAST: RAGTruth 300/task (900 rows) DeBERTa-v3-small ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_gpu_pipeline.py \
    --config configs/default.yaml \
    --dataset ragtruth \
    --max-per-domain 300 --batch-size 64 --bf16 --local-files-only \
    --verifier-id cross-encoder/nli-deberta-v3-small \
    --hypothesis-mode bare \
    --max-temp-c 89 --cool-temp-c 78 --thermal-check-every 25 \
    --resume --output results/raw/ragtruth_900_deberta_small.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/evaluate_ragtruth_ablation.py \
    --features results/raw/ragtruth_900_deberta_small.jsonl \
    --output-dir results/tables/ragtruth_900_deberta_small_ablation; \
  \
  echo \"[WEEK3-SCALE DONE] \$(date -Is) exit_code=0\"; \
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
