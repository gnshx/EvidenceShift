#!/usr/bin/env bash
set -euo pipefail

# Persistent tmux launcher for EvidenceShift GPU runs (survives SSH/IP drops).
# Usage: bash experiments/run_tmux_halubench.sh [session_name] [max_per_domain]

SESSION="${1:-evidenceshift}"
MAX_PER_DOMAIN="${2:-500}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$HOME/miniforge3/bin/python}"
JOB="halubench_${MAX_PER_DOMAIN}perdom_deberta_base"
RAW_OUT="results/raw/${JOB}.jsonl"
LOG_OUT="results/raw/${JOB}.log"
GPU_CSV="results/raw/${JOB}_gpu.csv"
EXIT_FILE="results/raw/${JOB}.exit"
TABLE_DIR="results/tables/lodo_${JOB}"

mkdir -p "$REPO_DIR/results/raw" "$REPO_DIR/results/tables"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "ERROR: tmux session '$SESSION' already exists. Attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

# Window 0: main extraction + LODO evaluation pipeline (stays open on completion)
INNER_CMD="cd '$REPO_DIR' && rm -f '$EXIT_FILE' && set -o pipefail && { \
  echo \"[START] \$(date -Is) host=\$(hostname) job=$JOB\"; \
  nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv; \
  PYTHONPATH=src:. '$PY' experiments/run_gpu_pipeline.py \
    --config configs/default.yaml \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --max-per-domain '$MAX_PER_DOMAIN' \
    --resume \
    --output '$RAW_OUT' && \
  PYTHONPATH=src:. '$PY' experiments/run_week1_baselines.py \
    --features '$RAW_OUT' \
    --config configs/experiments/lodo_halubench.yaml \
    --output-dir '$TABLE_DIR'; \
  RC=\$?; echo \$RC > '$EXIT_FILE'; \
  echo \"[DONE] \$(date -Is) exit_code=\$RC\"; \
} 2>&1 | tee -a '$LOG_OUT'; exec bash"

# Window 1: continuous GPU thermal/power/VRAM telemetry (fan.speed=0% rig safety)
GPU_CMD="cd '$REPO_DIR' && echo 'timestamp,memory_used_mib,memory_total_mib,temp_c,power_w,sm_clock_mhz,util_gpu_pct' > '$GPU_CSV' && \
  while [ ! -f '$EXIT_FILE' ]; do \
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,utilization.gpu --format=csv,noheader,nounits >> '$GPU_CSV' 2>/dev/null || true; \
    sleep 15; \
  done; echo 'Telemetry stopped: job finished.'; exec bash"

tmux new-session -d -s "$SESSION" -n "run" -x 200 -y 50 "$INNER_CMD"
tmux new-window -t "$SESSION" -n "gpu" "$GPU_CMD"
tmux select-window -t "$SESSION:run"

echo "Launched tmux session '$SESSION' (windows: run, gpu)"
echo "  Log:       $REPO_DIR/$LOG_OUT"
echo "  Output:    $REPO_DIR/$RAW_OUT"
echo "  Tables:    $REPO_DIR/$TABLE_DIR/summary.json"
echo "  Telemetry: $REPO_DIR/$GPU_CSV"
echo "  Exit code: $REPO_DIR/$EXIT_FILE"
echo "  Attach:    tmux attach -t $SESSION"
