#!/usr/bin/env bash
set -euo pipefail

SESSION="${1:-evidenceshift_v16_claims}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$HOME/miniforge3/bin/python}"
LOG_OUT="results/raw/v16_entity_claims.log"
EXIT_FILE="results/raw/v16_entity_claims.exit"

mkdir -p "$REPO_DIR/results/raw" "$REPO_DIR/results/tables/wc_entity_claims"
tmux kill-session -t "$SESSION" 2>/dev/null || true
rm -f "$REPO_DIR/$EXIT_FILE"

cat > "$REPO_DIR/results/raw/_run_v16_inner.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
echo "[V16 FAST RUN] $(date -Is)"
EVSHIFT_NO_TORCHVISION=1 PYTHONPATH=src:. "${PYTHON_BIN:-$HOME/miniforge3/bin/python}" experiments/run_wc_claim_extraction.py \
  --wikicontradict-csv data/raw/wikicontradict/WikiContradict_dataset_v1_rag_qa.csv \
  --extractor-id Qwen/Qwen2.5-1.5B-Instruct \
  --max-new-tokens 40 --batch-size 32 --bf16 --local-files-only \
  --max-temp-c 0 \
  --output-dir results/tables/wc_entity_claims
echo "[V16 FAST DONE] $(date -Is) exit_code=0"
EOF
chmod +x "$REPO_DIR/results/raw/_run_v16_inner.sh"

tmux new-session -d -s "$SESSION" -n "run" -x 200 -y 50 \
  "bash '$REPO_DIR/results/raw/_run_v16_inner.sh' 2>&1 | tee -a '$REPO_DIR/$LOG_OUT'; echo \${PIPESTATUS[0]} > '$REPO_DIR/$EXIT_FILE'; exec bash"
echo "Launched $SESSION (unpaused, EVSHIFT_NO_TORCHVISION=1)"
