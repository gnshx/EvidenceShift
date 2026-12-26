#!/usr/bin/env bash
set -euo pipefail

SESSION="${1:-evidenceshift_w4}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$HOME/miniforge3/bin/python}"
LOG_OUT="results/raw/w4_rig.log"
GPU_CSV="results/raw/w4_rig_gpu.csv"
EXIT_FILE="results/raw/w4_rig.exit"

mkdir -p "$REPO_DIR/results/raw" "$REPO_DIR/results/tables"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "ERROR: tmux session '$SESSION' already exists." >&2
  exit 1
fi

INNER_CMD="cd '$REPO_DIR' && rm -f '$EXIT_FILE' && ( set -euo pipefail; \
  echo \"[W4-RIG START] \$(date -Is) host=\$(hostname)\"; \
  nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv; \
  \
  echo \"--- W4-1: AllenAI SciFact (5,183 abstracts, 1,109 expert 3-way claims, BM25 top-5) ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_scifact_eval.py \
    --data-dir data/raw/scifact/data \
    --output-jsonl results/raw/scifact_bm25_deberta_base.jsonl \
    --output-dir results/tables/scifact_bm25_deberta_base \
    --top-k 5 --batch-size 32 --bf16 --local-files-only \
    --max-temp-c 88 --cool-temp-c 78 \
    --source-halubench-jsonl results/raw/hb_500_chunked.jsonl; \
  \
  echo \"--- W4-2: Quantization Control Qwen2.5-3B-Instruct 4-bit NF4 (exact 640 prompts) ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_corruption_gen_pipeline.py \
    --config configs/default.yaml \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --domains FinanceBench pubmedQA DROP halueval \
    --max-base-per-domain 40 --max-doc-chars 4500 \
    --generator-id Qwen/Qwen2.5-3B-Instruct \
    --gen-dtype bfloat16 --load-in-4bit --nli-bf16 \
    --max-new-tokens 48 --hypothesis-mode adaptive \
    --batch-size 32 --local-files-only \
    --max-temp-c 88 --cool-temp-c 78 --thermal-check-every 15 \
    --gen-output results/raw/qwen3b_4bit_40_gen.jsonl \
    --output results/raw/qwen3b_4bit_40_features.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/evaluate_sufficiency_fixed.py \
    --gen-jsonl results/raw/qwen3b_4bit_40_gen.jsonl \
    --feat-jsonl results/raw/qwen3b_4bit_40_features.jsonl \
    --output-dir results/tables/qwen3b_4bit_40_sufficiency; \
  \
  echo \"[W4-RIG DONE] \$(date -Is) exit_code=0\"; \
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
