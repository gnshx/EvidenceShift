#!/usr/bin/env bash
set -euo pipefail

# Thermally-paced persistent tmux orchestrator for RTX 3060 (fan.speed=0% safe!).
# Pauses automatically if temp >= 84C until <= 66C so clocks stay unthrottled (~1880 MHz).
# Usage: bash experiments/run_tmux_week2.sh [session_name]

SESSION="${1:-evidenceshift_w2_safe}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$HOME/miniforge3/bin/python}"
LOG_OUT="results/raw/week2_safe.log"
GPU_CSV="results/raw/week2_safe_gpu.csv"
EXIT_FILE="results/raw/week2_safe.exit"

mkdir -p "$REPO_DIR/results/raw" "$REPO_DIR/results/tables"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "ERROR: tmux session '$SESSION' already exists. Attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

INNER_CMD="cd '$REPO_DIR' && rm -f '$EXIT_FILE' && ( set -euo pipefail; \
  echo \"[WEEK2-SAFE START] \$(date -Is) host=\$(hostname)\"; \
  nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv; \
  \
  echo \"--- JOB 1A: Resume HaluBench 500/dom CHUNKED -> 3000 ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_gpu_pipeline.py \
    --config configs/default.yaml \
    --dataset halubench \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --max-per-domain 500 --batch-size 32 --bf16 --local-files-only \
    --chunk-long-premises --max-chunks-per-pair 16 \
    --max-temp-c 86 --cool-temp-c 74 --thermal-check-every 25 \
    --resume --output results/raw/hb_500_chunked.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/run_week1_baselines.py \
    --features results/raw/hb_500_chunked.jsonl \
    --config configs/experiments/lodo_halubench.yaml \
    --output-dir results/tables/lodo_hb_500_chunked; \
  \
  echo \"--- JOB 1C: HaluBench 500/dom CHUNKED + Q+A HYPOTHESIS ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_gpu_pipeline.py \
    --config configs/default.yaml \
    --dataset halubench \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --max-per-domain 500 --batch-size 32 --bf16 --local-files-only \
    --chunk-long-premises --max-chunks-per-pair 16 --question-conditioned-hypothesis \
    --max-temp-c 86 --cool-temp-c 74 --thermal-check-every 25 \
    --resume --output results/raw/hb_500_chunked_qahyp.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/run_week1_baselines.py \
    --features results/raw/hb_500_chunked_qahyp.jsonl \
    --config configs/experiments/lodo_halubench.yaml \
    --output-dir results/tables/lodo_hb_500_chunked_qahyp; \
  \
  echo \"--- JOB 2: Qwen2.5-3B-Instruct Real Logprobs Corruption Suite (60 base x 4 dom x 4 cond = 960) ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_corruption_gen_pipeline.py \
    --config configs/default.yaml \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --domains FinanceBench pubmedQA DROP halueval \
    --max-base-per-domain 60 \
    --max-doc-chars 4500 \
    --generator-id Qwen/Qwen2.5-3B-Instruct \
    --gen-dtype bfloat16 --nli-bf16 \
    --max-new-tokens 64 \
    --batch-size 32 --local-files-only \
    --max-temp-c 86 --cool-temp-c 74 --thermal-check-every 10 \
    --gen-output results/raw/qwen3b_corruptions_gen.jsonl \
    --output results/raw/qwen3b_corruptions_features.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/evaluate_corruption_suite.py \
    --features results/raw/qwen3b_corruptions_features.jsonl \
    --output-dir results/tables/qwen3b_corruption_suite; \
  \
  echo \"--- JOB 3: RAGTruth Balanced 1000/task (3000 rows) + implicit_true ablation ---\"; \
  PYTHONPATH=src:. '$PY' experiments/run_gpu_pipeline.py \
    --config configs/default.yaml \
    --dataset ragtruth \
    --max-per-domain 1000 --batch-size 32 --bf16 --local-files-only \
    --max-temp-c 86 --cool-temp-c 74 --thermal-check-every 25 \
    --resume --output results/raw/ragtruth_3k_deberta_base.jsonl; \
  PYTHONPATH=src:. '$PY' experiments/evaluate_ragtruth_ablation.py \
    --features results/raw/ragtruth_3k_deberta_base.jsonl \
    --output-dir results/tables/ragtruth_3k_ablation; \
  \
  echo \"[WEEK2-SAFE DONE] \$(date -Is) exit_code=0\"; \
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
