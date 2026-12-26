#!/usr/bin/env python3
"""Build fast Week 4 Kaggle T4 kernel: 3B 4-bit quantization control + real AllenAI SciFact."""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "notebooks" / "kaggle_w4"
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


def main() -> None:
    code_b64 = build_code_b64()
    slug = "evidenceshift-w4-quant-scifact-t4"
    title = "EvidenceShift W4 Quant SciFact T4"
    kdir = OUT_ROOT / slug
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"{slug}.py"

    script = f'''"""Auto-generated Kaggle T4 Week 4 runner: {title}."""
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

# 1. AllenAI SciFact (3.0 MB official archive, 5,183 abstracts, 1,109 labeled claims)
run("mkdir -p data/raw/scifact && curl -sL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o data/raw/scifact/scifact.tar.gz && sha256sum data/raw/scifact/scifact.tar.gz && tar -xzf data/raw/scifact/scifact.tar.gz -C data/raw/scifact")
run("python3 experiments/prepare_datasets.py --output-dir data/raw --datasets halubench")
run("python3 experiments/run_gpu_pipeline.py --config configs/default.yaml --dataset halubench --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet --max-per-domain 300 --batch-size 32 --chunk-long-premises --max-chunks-per-pair 8 --hypothesis-mode adaptive --output results/raw/hb_300_for_scifact_zs.jsonl")
run("python3 experiments/run_scifact_eval.py --data-dir data/raw/scifact/data --output-jsonl results/raw/scifact_bm25_deberta_base.jsonl --output-dir results/tables/scifact_bm25_deberta_base --top-k 5 --batch-size 32 --source-halubench-jsonl results/raw/hb_300_for_scifact_zs.jsonl")

# 2. Quantization control: Qwen2.5-3B-Instruct in 4-bit NF4 on exact same 40x4x4=640 prompts
run("python3 -c 'import bitsandbytes' || pip install -q bitsandbytes", allow_fail=True)
rc_bnb = run("python3 -c 'import bitsandbytes; print(bitsandbytes.__version__)'", allow_fail=True)
if rc_bnb == 0:
    run("python3 experiments/run_corruption_gen_pipeline.py --config configs/default.yaml --halubench-parquet data/raw/halubench/test-00000-of-00001.parquet --domains FinanceBench pubmedQA DROP halueval --max-base-per-domain 40 --max-doc-chars 4500 --generator-id Qwen/Qwen2.5-3B-Instruct --gen-dtype float16 --load-in-4bit --max-new-tokens 48 --hypothesis-mode adaptive --batch-size 32 --gen-output results/raw/qwen3b_4bit_40_gen.jsonl --output results/raw/qwen3b_4bit_40_features.jsonl")
    run("python3 experiments/evaluate_sufficiency_fixed.py --gen-jsonl results/raw/qwen3b_4bit_40_gen.jsonl --feat-jsonl results/raw/qwen3b_4bit_40_features.jsonl --output-dir results/tables/qwen3b_4bit_40_sufficiency")
else:
    print("WARNING: bitsandbytes unavailable; skipped 3B-4bit control.", flush=True)

run("nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw --format=csv > " + str(OUT / "gpu_final.csv"))
run("cp -r " + str(REPO / "results") + "/* " + str(OUT) + "/ 2>/dev/null || true")
run("find " + str(OUT) + " -maxdepth 4 -type f -exec ls -lh {{}} +")
print("\\n=== WEEK 4 KERNEL DONE ===", flush=True)
'''
    (kdir / py_name).write_text(script, encoding="utf-8")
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


if __name__ == "__main__":
    main()
