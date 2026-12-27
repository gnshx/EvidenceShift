#!/usr/bin/env bash
set -euo pipefail

SESSION="${1:-evidenceshift_v14_claims}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$HOME/miniforge3/bin/python}"
LOG_OUT="results/raw/v14_claims.log"
EXIT_FILE="results/raw/v14_claims.exit"

mkdir -p "$REPO_DIR/results/raw" "$REPO_DIR/results/tables/wc_claim_isolation"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "ERROR: tmux session '$SESSION' already exists." >&2
  exit 1
fi

INNER_CMD="cd '$REPO_DIR' && rm -f '$EXIT_FILE' && ( set -euo pipefail; \
  echo \"[V14-CLAIMS START] \$(date -Is)\"; \
  PYTHONPATH=src:. '$PY' experiments/run_wikicontradict_claim_isolation.py \
    --wikicontradict-csv data/raw/wikicontradict/WikiContradict_dataset_v1_rag_qa.csv \
    --batch-size 32 --bf16 --local-files-only \
    --max-temp-c 86 --cool-temp-c 74 \
    --output-dir results/tables/wc_claim_isolation; \
  echo \"[V14-CLAIMS DONE] \$(date -Is) exit_code=0\"; \
) 2>&1 | tee -a '$LOG_OUT'; RC=\${PIPESTATUS[0]}; echo \$RC > '$EXIT_FILE'; exec bash"

tmux new-session -d -s "$SESSION" -n "run" -x 200 -y 50 "$INNER_CMD"
echo "Launched tmux session '$SESSION'"
