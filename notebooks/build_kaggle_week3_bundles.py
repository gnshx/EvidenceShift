#!/usr/bin/env python3
"""Build fast, focused Week 3 Kaggle Tesla T4 kernels (verifier comparison + Qwen scale)."""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "notebooks" / "kaggle_w3"
INCLUDE_DIRS = ("src", "evaluation", "experiments", "configs")


def build_code_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_dir in INCLUDE_DIRS:
            base = ROOT / rel_dir
            for path in sorted(base.rglob("*")):
                if path.is_dir() or "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                tf.add(path, arcname=str(path.relative_to(ROOT)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_script(code_b64: str, body: str, title: str) -> str:
    return f'''"""Auto-generated Kaggle T4 Week 3 runner: {title}."""
import base64, io, os, subprocess, tarfile, time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/tmp/evidenceshift")
REPO.mkdir(parents=True, exist_ok=True)

with tarfile.open(fileobj=io.BytesIO(base64.b64decode("{code_b64}")), mode="r:gz") as tf:
    tf.extractall(REPO)

env = dict(os.environ)
env["PYTHONPATH"] = str(REPO / "src") + ":" + str(REPO)
env["PYTHONUNBUFFERED"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"

def run(cmd, allow_fail=False):
    print("\\n>>> RUN: " + cmd, flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, shell=True, cwd=REPO, env=env)
    print(f"<<< RC={{proc.returncode}} elapsed={{time.time() - t0:.1f}}s", flush=True)
    if proc.returncode != 0 and not allow_fail:
        raise SystemExit(proc.returncode)
    return proc.returncode

run("nvidia-smi")
run("python3 -c 'import torch, transformers, sklearn, pandas, pyarrow, yaml, matplotlib; print(torch.__version__, torch.cuda.get_device_name(0), transformers.__version__)'")

{body}

run("nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv > " + str(OUT / "gpu_final.csv"))
run("cp -r " + str(REPO / "results") + "/* " + str(OUT) + "/ 2>/dev/null || true")
run("find " + str(OUT) + " -maxdepth 4 -type f -exec ls -lh {{}} +")
print("\\n=== WEEK 3 KERNEL DONE ===", flush=True)
'''


def write_kernel(slug: str, title: str, code_b64: str, body: str) -> None:
    kdir = OUT_ROOT / slug
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"{slug}.py"
    (kdir / py_name).write_text(make_script(code_b64, body, title), encoding="utf-8")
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
    print(f"Built {kdir / py_name} ({(kdir / py_name).stat().st_size / 1024:.1f} KB)")


def main() -> None:
    code_b64 = build_code_b64()

    # Kernel 1: 2nd NLI encoder (cross-encoder/nli-deberta-v3-small, inverted id2label!)
    # + adaptive hypothesis routing on HaluBench 500/dom AND RAGTruth 1000/task
    k1_body = '''
run("python3 experiments/prepare_datasets.py --output-dir data/raw --datasets halubench ragtruth")

# HaluBench 500/domain: DeBERTa-v3-small (44M, inverted id2label: 0=contra, 1=entail, 2=neutral)
run("python3 experiments/run_gpu_pipeline.py --config configs/default.yaml --dataset halubench --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet --max-per-domain 500 --batch-size 64 --verifier-id cross-encoder/nli-deberta-v3-small --chunk-long-premises --max-chunks-per-pair 16 --hypothesis-mode adaptive --output results/raw/hb_500_deberta_small_adaptive.jsonl")
run("python3 experiments/run_week1_baselines.py --features results/raw/hb_500_deberta_small_adaptive.jsonl --config configs/experiments/lodo_halubench.yaml --output-dir results/tables/lodo_hb_500_deberta_small_adaptive")

# RAGTruth 1000/task (3000 rows): DeBERTa-v3-small
run("python3 experiments/run_gpu_pipeline.py --config configs/default.yaml --dataset ragtruth --max-per-domain 1000 --batch-size 64 --verifier-id cross-encoder/nli-deberta-v3-small --hypothesis-mode bare --output results/raw/ragtruth_3k_deberta_small.jsonl")
run("python3 experiments/evaluate_ragtruth_ablation.py --features results/raw/ragtruth_3k_deberta_small.jsonl --output-dir results/tables/ragtruth_3k_deberta_small_ablation")
'''
    write_kernel(
        slug="evidenceshift-w3-verifiers-t4",
        title="EvidenceShift W3 Verifiers Small T4",
        code_b64=code_b64,
        body=k1_body,
    )

    # Kernel 2: Paired Qwen2.5 scale sweep (1.5B fp16 & 7B 4-bit NF4) on exact 40x4x4=640 subset
    k2_body = '''
run("python3 experiments/prepare_datasets.py --output-dir data/raw --datasets halubench")
run("python3 -c 'import bitsandbytes' || pip install -q bitsandbytes", allow_fail=True)

# 1.5B fp16 (fast!)
run("python3 experiments/run_corruption_gen_pipeline.py --config configs/default.yaml --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet --domains FinanceBench pubmedQA DROP halueval --max-base-per-domain 40 --max-doc-chars 4500 --generator-id Qwen/Qwen2.5-1.5B-Instruct --gen-dtype float16 --max-new-tokens 48 --hypothesis-mode adaptive --batch-size 32 --gen-output results/raw/qwen15b_40_gen.jsonl --output results/raw/qwen15b_40_features.jsonl")
run("python3 experiments/evaluate_sufficiency_fixed.py --gen-jsonl results/raw/qwen15b_40_gen.jsonl --feat-jsonl results/raw/qwen15b_40_features.jsonl --output-dir results/tables/qwen15b_40_sufficiency")

# 7B 4-bit NF4 (fits cleanly on 15 GB T4!)
rc_bnb = run("python3 -c 'import bitsandbytes; print(bitsandbytes.__version__)'", allow_fail=True)
if rc_bnb == 0:
    run("python3 experiments/run_corruption_gen_pipeline.py --config configs/default.yaml --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet --domains FinanceBench pubmedQA DROP halueval --max-base-per-domain 40 --max-doc-chars 4500 --generator-id Qwen/Qwen2.5-7B-Instruct --gen-dtype float16 --load-in-4bit --max-new-tokens 48 --hypothesis-mode adaptive --batch-size 32 --gen-output results/raw/qwen7b_4bit_40_gen.jsonl --output results/raw/qwen7b_4bit_40_features.jsonl")
    run("python3 experiments/evaluate_sufficiency_fixed.py --gen-jsonl results/raw/qwen7b_4bit_40_gen.jsonl --feat-jsonl results/raw/qwen7b_4bit_40_features.jsonl --output-dir results/tables/qwen7b_4bit_40_sufficiency")
else:
    print("WARNING: bitsandbytes unavailable; skipped Qwen2.5-7B 4-bit honestly.", flush=True)
'''
    write_kernel(
        slug="evidenceshift-w3-qwen-scale-t4",
        title="EvidenceShift W3 Qwen Scale T4",
        code_b64=code_b64,
        body=k2_body,
    )


if __name__ == "__main__":
    main()
