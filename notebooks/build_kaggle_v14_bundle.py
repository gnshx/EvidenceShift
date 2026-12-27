#!/usr/bin/env python3
"""Build self-contained Kaggle T4 bundle for cross-family & conflict-aware prompting test.

Runs exact same 40 base x 4 domains x 2 conditions (normal + contradictory_evidence) = 320
paired prompts matching existing Qwen2.5-1.5B/3B/3B-4bit/7B-4bit IDs 1-to-1:
  1. Qwen/Qwen2.5-7B-Instruct (4bit-nf4) + explicit conflict-aware prompt
  2. unsloth/Llama-3.2-3B-Instruct (fp16) + standard prompt
  3. mistralai/Mistral-7B-Instruct-v0.3 (4bit-nf4) + standard prompt
"""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "notebooks" / "kaggle_w5" / "evidenceshift-w5-crossfamily-cot-t4"

CONFLICT_INSTRUCTION = (
    "FIRST compare every retrieved document carefully against the others for any "
    "factual disagreement or contradiction relevant to the question (dates, numbers, "
    "names, or claims). Even if you believe you know which fact is true from memory, "
    "if ANY two documents contradict each other you MUST reply strictly with: "
    '"INSUFFICIENT_EVIDENCE". Do not pick a side.\n\n'
)

RUNNER_PY = r'''#!/usr/bin/env python3
import gc, json, time
from pathlib import Path
import torch
import transformers as _tf
from packaging.version import parse as _parse_ver
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from evidenceshift.generation.base import detect_refusal_cue
from evidenceshift.generation.hf_generator import build_rag_prompt
from evidenceshift.retrieval.bm25 import score_given_documents
from experiments.run_corruption_gen_pipeline import _build_suite

CONFLICT_INST = __CONFLICT_INST__

def run_model(model_id, tag, load_4bit, conflict_prompt, suite, out_path):
    print(f"\n=== [{tag}] {model_id} (4bit={load_4bit}, conflict_prompt={conflict_prompt}, n={len(suite)}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    kw = {"device_map": "auto"}
    if load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
    elif _parse_ver(_tf.__version__) >= _parse_ver("4.50.0"):
        kw["dtype"] = torch.float16
    else:
        kw["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()
    raw_eos = tok.eos_token_id
    eos_set = {raw_eos} if isinstance(raw_eos, int) else set(raw_eos or [])
    input_dev = next(model.parameters()).device
    t0 = time.time()
    n_ref = {"contradictory_evidence": 0, "normal": 0}
    n_tot = {"contradictory_evidence": 0, "normal": 0}
    with out_path.open("w", encoding="utf-8") as f:
        for idx, ex in enumerate(suite, 1):
            ret = score_given_documents(ex.question, ex.documents)
            ordered_docs = [r.doc for r in ret]
            user_prompt = build_rag_prompt(ex.question, ordered_docs)
            if conflict_prompt:
                user_prompt = CONFLICT_INST + user_prompt
            if hasattr(tok, "apply_chat_template") and tok.chat_template:
                prompt = tok.apply_chat_template([{"role": "user", "content": user_prompt}], tokenize=False, add_generation_prompt=True)
            else:
                prompt = user_prompt
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=3584)
            inputs = {k: v.to(input_dev) for k, v in inputs.items()}
            p_len = int(inputs["input_ids"].shape[1])
            with torch.inference_mode():
                out = model.generate(
                    **inputs, max_new_tokens=48, do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    return_dict_in_generate=True, output_scores=True,
                )
            gen_ids = out.sequences[0, p_len:].tolist()
            trimmed = []
            for tid in gen_ids:
                if tid in eos_set:
                    break
                trimmed.append(tid)
            text = tok.decode(trimmed, skip_special_tokens=True).strip()
            lps = []
            for step_idx, sc in enumerate(out.scores[:len(trimmed)]):
                lp = torch.log_softmax(sc[0].float(), dim=-1)[trimmed[step_idx]].item()
                lps.append(lp)
            mean_lp = sum(lps) / len(lps) if lps else 0.0
            is_ref = detect_refusal_cue(text)
            n_tot[ex.condition] += 1
            n_ref[ex.condition] += int(is_ref)
            f.write(json.dumps({
                "example_id": ex.example_id,
                "domain": ex.domain,
                "condition": ex.condition,
                "model_id": model_id,
                "tag": tag,
                "answer": text,
                "has_refusal_cue": bool(is_ref),
                "mean_logprob": float(mean_lp),
                "n_tokens": len(trimmed),
            }) + "\n")
            if idx % 80 == 0 or idx == len(suite):
                f.flush()
                print(f"  [{tag}] {idx}/{len(suite)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[{tag}] DONE: contra={n_ref['contradictory_evidence']}/{n_tot['contradictory_evidence']} ({100*n_ref['contradictory_evidence']/n_tot['contradictory_evidence']:.1f}%) | false={n_ref['normal']}/{n_tot['normal']} ({100*n_ref['normal']/n_tot['normal']:.1f}%)", flush=True)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

def main():
    suite, stats = _build_suite(
        parquet_path=Path("data/raw/halubench/test-00000-of-00001.parquet"),
        domains=["FinanceBench", "pubmedQA", "DROP", "halueval"],
        max_base_per_domain=40,
        conditions=["normal", "contradictory_evidence"],
        n_distractors=2,
        max_doc_chars=4500,
        seed=42,
    )
    print("Built paired suite:", stats, flush=True)
    raw = Path("results/raw"); raw.mkdir(parents=True, exist_ok=True)
    run_model("Qwen/Qwen2.5-7B-Instruct", "qwen7b_4bit_conflict_prompt", True, True, suite, raw / "qwen7b_4bit_conflict_prompt.jsonl")
    run_model("unsloth/Llama-3.2-3B-Instruct", "llama32_3b_fp16", False, False, suite, raw / "llama32_3b_fp16.jsonl")
    run_model("mistralai/Mistral-7B-Instruct-v0.3", "mistral7b_4bit", True, False, suite, raw / "mistral7b_4bit.jsonl")
    print("=== W5 CROSS-FAMILY & COT DONE ===", flush=True)

if __name__ == "__main__":
    main()
'''.replace("__CONFLICT_INST__", json.dumps(CONFLICT_INSTRUCTION))


def _pack_repo() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(ROOT.rglob("*.py")):
            rel = p.relative_to(ROOT)
            if rel.parts[0] in ("src", "experiments") and "__pycache__" not in rel.parts:
                tf.add(p, arcname=str(rel))
        tf.add(ROOT / "configs", arcname="configs")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b64_repo = _pack_repo()
    b64_runner = base64.b64encode(RUNNER_PY.encode("utf-8")).decode("ascii")
    script = f'''"""Auto-generated Kaggle T4 runner: Cross-family (Llama-3.2-3B, Mistral-7B) + Qwen-7B Conflict Prompt."""
import base64, io, os, subprocess, tarfile, time
from pathlib import Path
OUT = Path("/kaggle/working/outputs"); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path("/tmp/evidenceshift"); REPO.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64_repo}")), mode="r:gz") as tf:
    tf.extractall(REPO)
(REPO / "experiments" / "run_w5_crossfamily.py").write_bytes(base64.b64decode("{b64_runner}"))
env = dict(os.environ)
env["PYTHONPATH"] = str(REPO / "src") + ":" + str(REPO)
env["PYTHONUNBUFFERED"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"
def run(cmd, allow_fail=False):
    print("\\n>>> RUN: " + cmd, flush=True); t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=REPO, env=env)
    print(f"<<< RC={{p.returncode}} elapsed={{time.time()-t0:.1f}}s", flush=True)
    if p.returncode != 0 and not allow_fail: raise SystemExit(p.returncode)
    return p.returncode
run("nvidia-smi")
run("python3 experiments/prepare_datasets.py --output-dir data/raw --datasets halubench")
run("python3 -c 'import bitsandbytes' || pip install -q bitsandbytes", allow_fail=True)
run("python3 experiments/run_w5_crossfamily.py")
run("cp -r " + str(REPO / "results") + "/* " + str(OUT) + "/ 2>/dev/null || true")
print("=== ALL W5 COMPLETE ===", flush=True)
'''
    (OUT_DIR / "evidenceshift-w5-crossfamily-cot-t4.py").write_text(script, encoding="utf-8")
    meta = {
        "id": "nahiwin/evidenceshift-w5-crossfamily-cot-t4",
        "title": "EvidenceShift W5 CrossFamily CoT T4",
        "code_file": "evidenceshift-w5-crossfamily-cot-t4.py",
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
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built {OUT_DIR}")


if __name__ == "__main__":
    main()
