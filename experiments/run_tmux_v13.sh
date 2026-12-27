#!/usr/bin/env bash
set -euo pipefail

SESSION="${1:-evidenceshift_v13}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$HOME/miniforge3/bin/python}"
LOG_OUT="results/raw/v13_conflicts.log"
GPU_CSV="results/raw/v13_conflicts_gpu.csv"
EXIT_FILE="results/raw/v13_conflicts.exit"

mkdir -p "$REPO_DIR/results/raw" "$REPO_DIR/results/tables/natural_conflicts"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "ERROR: tmux session '$SESSION' already exists." >&2
  exit 1
fi

INNER_CMD="cd '$REPO_DIR' && rm -f '$EXIT_FILE' && ( set -euo pipefail; \
  echo \"[V13 START] \$(date -Is) host=\$(hostname)\"; \
  nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv; \
  PYTHONPATH=src:. '$PY' experiments/run_natural_conflicts_eval.py \
    --wikicontradict-csv data/raw/wikicontradict/WikiContradict_dataset_v1_rag_qa.csv \
    --faitheval-parquet data/raw/faitheval_inconsistent/test-00000-of-00001.parquet \
    --fe-max-per-subset 150 \
    --batch-size 32 --bf16 --local-files-only \
    --max-temp-c 86 --cool-temp-c 74 \
    --output-dir results/tables/natural_conflicts; \
  echo \"[V13 DONE] \$(date -Is) exit_code=0\"; \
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
