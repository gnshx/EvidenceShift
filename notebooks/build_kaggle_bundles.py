#!/usr/bin/env python3
"""Build self-contained Kaggle Tesla T4 script kernels embedding EvidenceShift source."""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "notebooks" / "kaggle_build"

INCLUDE_DIRS = ("src", "evaluation", "experiments", "configs")


def build_code_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_dir in INCLUDE_DIRS:
            base = ROOT / rel_dir
            for path in sorted(base.rglob("*")):
                if path.is_dir():
                    continue
                if "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                tf.add(path, arcname=str(path.relative_to(ROOT)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_runner_script(code_b64: str, commands_py: str, title: str) -> str:
    return f'''"""Auto-generated Kaggle T4 runner: {title}."""
import base64, io, os, subprocess, sys, tarfile, time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/tmp/evidenceshift")
REPO.mkdir(parents=True, exist_ok=True)

CODE_B64 = "{code_b64}"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_B64)), mode="r:gz") as tf:
    tf.extractall(REPO)

env = dict(os.environ)
env["PYTHONPATH"] = f"{{REPO}}/src:{{REPO}}"
env["PYTHONUNBUFFERED"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"

def run(cmd):
    print(f"\\n>>> RUN: {{cmd}}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, shell=True, cwd=REPO, env=env)
    dt = time.time() - t0
    print(f"<<< RC={{proc.returncode}} elapsed={{dt:.1f}}s", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

run("nvidia-smi")
run("python3 -c 'import torch, transformers, sklearn, pandas, pyarrow, yaml, matplotlib; print(torch.__version__, torch.cuda.get_device_name(0), transformers.__version__)'")

# Save results back to /kaggle/working/outputs
{commands_py}

run(f"nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv > {{OUT}}/gpu_final.csv")
run(f"cp -r {{REPO}}/results/* {{OUT}}/ 2>/dev/null || true")
run(f"cp {{REPO}}/data/raw/dataset_manifest.json {{OUT}}/ 2>/dev/null || true")
run("find " + str(OUT) + " -maxdepth 4 -type f -exec ls -lh {{}} +")
print("\\n=== ALL DONE ===", flush=True)
'''


def write_kernel(slug: str, title: str, code_b64: str, commands_py: str) -> None:
    kdir = OUT_ROOT / slug
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"{slug}.py"
    (kdir / py_name).write_text(make_runner_script(code_b64, commands_py, title), encoding="utf-8")
    meta = {
        "id": f"nahiwin/{slug}",
        "title": title,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["gpu"],
        "dataset_sources": [],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    size_kb = (kdir / py_name).stat().st_size / 1024
    print(f"Built {kdir}/{py_name} ({size_kb:.1f} KB)")


def main() -> None:
    code_b64 = build_code_b64()

    # Kernel 1: HaluBench 2x2 ablation (chunking x Q+A hyp) + Qwen2.5-3B real logprob corruption suite
    k1_cmds = '''
run("python3 experiments/prepare_datasets.py --output-dir data/raw --datasets halubench")

# 1A: HaluBench 500/dom CHUNKED only (fp32 safe on T4 Turing!)
run("python3 experiments/run_gpu_pipeline.py --config configs/default.yaml --dataset halubench --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet --max-per-domain 500 --batch-size 32 --chunk-long-premises --max-chunks-per-pair 16 --output results/raw/hb_500_chunked.jsonl")
run("python3 experiments/run_week1_baselines.py --features results/raw/hb_500_chunked.jsonl --config configs/experiments/lodo_halubench.yaml --output-dir results/tables/lodo_hb_500_chunked")

# 1B: HaluBench 500/dom Q+A HYPOTHESIS only
run("python3 experiments/run_gpu_pipeline.py --config configs/default.yaml --dataset halubench --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet --max-per-domain 500 --batch-size 32 --question-conditioned-hypothesis --output results/raw/hb_500_qahyp.jsonl")
run("python3 experiments/run_week1_baselines.py --features results/raw/hb_500_qahyp.jsonl --config configs/experiments/lodo_halubench.yaml --output-dir results/tables/lodo_hb_500_qahyp")

# 1C: HaluBench 500/dom CHUNKED + Q+A HYPOTHESIS
run("python3 experiments/run_gpu_pipeline.py --config configs/default.yaml --dataset halubench --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet --max-per-domain 500 --batch-size 32 --chunk-long-premises --max-chunks-per-pair 16 --question-conditioned-hypothesis --output results/raw/hb_500_chunked_qahyp.jsonl")
run("python3 experiments/run_week1_baselines.py --features results/raw/hb_500_chunked_qahyp.jsonl --config configs/experiments/lodo_halubench.yaml --output-dir results/tables/lodo_hb_500_chunked_qahyp")

# 2: Qwen2.5-3B-Instruct real token logprobs & entropy corruption suite (fp16 on T4, fp32 DeBERTa)
run("python3 experiments/run_corruption_gen_pipeline.py --config configs/default.yaml --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet --domains FinanceBench pubmedQA DROP halueval --max-base-per-domain 100 --max-doc-chars 4500 --generator-id Qwen/Qwen2.5-3B-Instruct --gen-dtype float16 --max-new-tokens 64 --batch-size 32 --gen-output results/raw/qwen3b_corruptions_gen.jsonl --output results/raw/qwen3b_corruptions_features.jsonl")
run("python3 experiments/evaluate_corruption_suite.py --features results/raw/qwen3b_corruptions_features.jsonl --output-dir results/tables/qwen3b_corruption_suite")
'''
    write_kernel(
        slug="evidenceshift-w2-ablation-qwen3b-t4",
        title="EvidenceShift W2 Ablation Qwen3B T4",
        code_b64=code_b64,
        commands_py=k1_cmds,
    )

    # Kernel 2: Full ParticleMedia/RAGTruth (17,617 rows) + official split + cross-task LODO + implicit_true ablation
    k2_cmds = '''
run("python3 experiments/prepare_datasets.py --output-dir data/raw --datasets ragtruth")
run("python3 experiments/run_gpu_pipeline.py --config configs/default.yaml --dataset ragtruth --max-per-domain 0 --batch-size 64 --output results/raw/ragtruth_full_deberta_base.jsonl")
run("python3 experiments/evaluate_ragtruth_ablation.py --features results/raw/ragtruth_full_deberta_base.jsonl --output-dir results/tables/ragtruth_full_ablation")
'''
    write_kernel(
        slug="evidenceshift-w2-ragtruth-full-t4",
        title="EvidenceShift W2 RAGTruth Full T4",
        code_b64=code_b64,
        commands_py=k2_cmds,
    )


if __name__ == "__main__":
    main()
