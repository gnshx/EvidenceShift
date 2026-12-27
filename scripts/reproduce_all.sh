#!/usr/bin/env bash
set -euo pipefail

# EvidenceShift one-command reproducibility script.
# Mode "cpu": runs unit tests + all CPU evaluations + report/PDF from cached features.
# Mode "gpu": additionally downloads raw datasets and regenerates GPU features (CUDA required).

MODE="${1:-cpu}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"

cd "$REPO_DIR"
export PYTHONPATH="src:."

echo "[1/3] Running CPU-safe unit & leakage-guard test suite..."
"$PY" -m pytest -q

if [ "$MODE" = "gpu" ]; then
  echo "[2/3] Preparing raw datasets & extracting GPU features..."
  "$PY" experiments/prepare_datasets.py --output-dir data/raw --datasets halubench ragtruth
  "$PY" experiments/run_gpu_pipeline.py \
    --config configs/default.yaml --dataset halubench \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --max-per-domain 500 --batch-size 32 --chunk-long-premises --hypothesis-mode adaptive \
    --output results/raw/hb_500_chunked_adaptive.jsonl
  "$PY" experiments/run_corruption_gen_pipeline.py \
    --config configs/default.yaml \
    --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet \
    --domains FinanceBench pubmedQA DROP halueval \
    --max-base-per-domain 100 --max-doc-chars 4500 \
    --generator-id Qwen/Qwen2.5-3B-Instruct --gen-dtype float16 --max-new-tokens 64 \
    --hypothesis-mode adaptive --batch-size 32 \
    --gen-output results/raw/qwen3b_corruptions_gen.jsonl \
    --output results/raw/qwen3b_corruptions_features.jsonl
  "$PY" experiments/run_gpu_pipeline.py \
    --config configs/default.yaml --dataset ragtruth \
    --max-per-domain 0 --batch-size 64 \
    --output results/raw/ragtruth_full_deberta_base.jsonl
  if [ -d data/raw/scifact/data ]; then
    "$PY" experiments/run_scifact_eval.py \
      --data-dir data/raw/scifact/data \
      --output-jsonl results/raw/scifact_bm25_deberta_base.jsonl \
      --output-dir results/tables/scifact_bm25_deberta_base \
      --top-k 5 --batch-size 32 --bf16 \
      --source-halubench-jsonl results/raw/hb_500_chunked_adaptive.jsonl
  fi
  if [ -f data/raw/wikicontradict/WikiContradict_dataset_v1_rag_qa.csv ] && [ -f data/raw/faitheval_inconsistent/test-00000-of-00001.parquet ]; then
    "$PY" experiments/run_natural_conflicts_eval.py \
      --wikicontradict-csv data/raw/wikicontradict/WikiContradict_dataset_v1_rag_qa.csv \
      --faitheval-parquet data/raw/faitheval_inconsistent/test-00000-of-00001.parquet \
      --fe-max-per-subset 150 --batch-size 32 --bf16 \
      --output-dir results/tables/natural_conflicts
    "$PY" experiments/run_wikicontradict_claim_isolation.py \
      --wikicontradict-csv data/raw/wikicontradict/WikiContradict_dataset_v1_rag_qa.csv \
      --batch-size 32 --bf16 \
      --output-dir results/tables/wc_claim_isolation
    "$PY" experiments/run_wc_claim_extraction.py \
      --wikicontradict-csv data/raw/wikicontradict/WikiContradict_dataset_v1_rag_qa.csv \
      --extractor-id Qwen/Qwen2.5-1.5B-Instruct \
      --max-new-tokens 40 --batch-size 32 --bf16 --max-temp-c 0 \
      --output-dir results/tables/wc_entity_claims
  fi
fi

echo "[3/3] Re-generating tables, figures, and paper/research_report.pdf..."
"$PY" experiments/make_week2_report.py
if [ -f experiments/evaluate_quant_control.py ] && [ -f results/kaggle_w4/outputs/raw/qwen3b_4bit_40_gen.jsonl ]; then
  "$PY" experiments/evaluate_quant_control.py
fi
if [ -f experiments/make_scifact_figure.py ] && [ -f results/tables/scifact_bm25_deberta_base/summary.json ]; then
  "$PY" experiments/make_scifact_figure.py
fi
if [ -f experiments/make_multiseed_figure.py ] && [ -f results/tables/multiseed_significance/summary.json ]; then
  "$PY" experiments/make_multiseed_figure.py
fi
if [ -f experiments/make_natural_conflicts_figure.py ] && [ -f results/tables/natural_conflicts/summary.json ]; then
  "$PY" experiments/make_natural_conflicts_figure.py
fi
if [ -f experiments/evaluate_w5_crossfamily.py ] && [ -f results/kaggle_w5/outputs/raw/qwen7b_4bit_conflict_prompt.jsonl ]; then
  "$PY" experiments/evaluate_w5_crossfamily.py
fi
if [ -f experiments/make_w5_figure.py ] && [ -f results/tables/w5_crossfamily_cot/summary.json ]; then
  "$PY" experiments/make_w5_figure.py
fi
if [ -f experiments/make_v16_figure.py ] && [ -f results/tables/wc_entity_claims/summary.json ]; then
  "$PY" experiments/make_v16_figure.py
fi
if [ -f paper/build_report.py ]; then
  "$PY" paper/build_report.py
fi
echo "DONE (mode=$MODE)"
