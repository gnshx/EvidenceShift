#!/usr/bin/env python3
"""Two-phase RTX 3060 runner: Qwen2.5-3B generation (+real logprobs) -> DeBERTa NLI verification.

Phase 1 generates answers with real token logprobs/entropy over controlled
corruptions (normal, missing_evidence, distractor_docs, contradictory_evidence)
with real multi-document BM25 retrieval inside each domain.
Phase 2 frees generator VRAM, loads DeBERTa-v3-base (chunked + Q+A hypothesis),
and computes all 5 interpretable feature blocks including cross-doc contradiction.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import yaml

from evidenceshift.data.corruptions import _pick_distractors, apply_corruptions
from evidenceshift.data.halubench import load_halubench
from evidenceshift.generation.base import detect_refusal_cue
from evidenceshift.generation.hf_generator import HFTransformersGenerator
from evidenceshift.grading import grade_candidate_answer
from evidenceshift.retrieval.bm25 import BM25Retriever, score_given_documents
from evidenceshift.schemas import Document, Example, FeatureRecord, ModelConfidence
from evidenceshift.thermal import wait_for_thermal_headroom
from evidenceshift.verification.features import extract_evidence_features
from evidenceshift.verification.hf_nli import HFNLIVerifier


def _truncate_doc(doc: Document, max_chars: int) -> tuple[Document, bool]:
    if max_chars <= 0 or len(doc.text) <= max_chars:
        return doc, False
    return (
        Document(
            doc_id=doc.doc_id,
            text=doc.text[:max_chars].rstrip(),
            title=doc.title,
            domain=doc.domain,
            is_supporting=doc.is_supporting,
            is_distractor=doc.is_distractor,
            is_contradiction=doc.is_contradiction,
            provenance=doc.provenance,
        ),
        True,
    )


def _build_suite(
    parquet_path: Path,
    domains: List[str],
    max_base_per_domain: int,
    conditions: List[str],
    n_distractors: int,
    max_doc_chars: int,
    seed: int,
) -> tuple[List[Example], Dict[str, int]]:
    examples, _ = load_halubench(parquet_path, domains=domains, max_per_domain=None, seed=seed)
    # Keep PASS items so their original answer acts as a verified reference answer
    pass_by_dom: Dict[str, List[Example]] = defaultdict(list)
    for ex in examples:
        if ex.is_supported == 1 and ex.candidate_answer and ex.question:
            pass_by_dom[ex.domain].append(ex)

    rng = random.Random(seed)
    suite: List[Example] = []
    truncated_docs = 0

    for dom in sorted(domains):
        pool_exs = pass_by_dom.get(dom, [])
        # Deduplicate by group_id so base questions have distinct passages
        seen_g: set[str] = set()
        unique_exs: List[Example] = []
        for ex in pool_exs:
            if ex.group_id not in seen_g:
                seen_g.add(ex.group_id)
                unique_exs.append(ex)
        rng.shuffle(unique_exs)
        selected = unique_exs[:max_base_per_domain]
        # Same-domain distractor pool (hard lexical distractors!)
        pool_docs: List[Document] = []
        for ex in unique_exs:
            d, was_tr = _truncate_doc(ex.documents[0], max_doc_chars)
            pool_docs.append(d)
            if was_tr:
                truncated_docs += 1

        for base_ex in selected:
            clean_doc, was_tr = _truncate_doc(base_ex.documents[0], max_doc_chars)
            if was_tr:
                truncated_docs += 1
            base_clean = Example(
                example_id=base_ex.example_id,
                group_id=base_ex.group_id,
                dataset=base_ex.dataset,
                domain=base_ex.domain,
                question=base_ex.question,
                documents=[clean_doc],
                condition="normal",
                reference_answer=base_ex.candidate_answer,
                candidate_answer=None,
                is_supported=1,
                should_abstain=0,
                label_type="sufficiency",
                provenance="halubench_pass_base",
                metadata={"source_ds": dom},
            )
            target_k = n_distractors + 1
            for cond in conditions:
                corrupted = apply_corruptions(
                    base_clean,
                    condition=cond,
                    distractor_pool=pool_docs,
                    n_distractors=n_distractors if cond != "missing_evidence" else target_k,
                    seed=seed,
                )
                # Equalize document count k=target_k across all 4 conditions so classifiers
                # cannot cheat via ret_n_docs shortcut!
                if len(corrupted.documents) < target_k:
                    need = target_k - len(corrupted.documents)
                    extra_rng = random.Random(f"{seed}:{base_clean.example_id}:{cond}:pad")
                    if cond == "normal":
                        # Random background same-domain passages (distinguishable from hard distractors)
                        own_ids = {d.doc_id for d in corrupted.documents}
                        own_txts = {d.text.strip().lower() for d in corrupted.documents}
                        bg_cands = [
                            d for d in pool_docs
                            if d.doc_id not in own_ids and d.text.strip().lower() not in own_txts
                        ]
                        extra_rng.shuffle(bg_cands)
                        pad_docs = [
                            Document(
                                doc_id=f"{corrupted.example_id}:bg:{d.doc_id}",
                                text=d.text,
                                title=d.title,
                                domain=d.domain,
                                is_supporting=False,
                                is_distractor=True,
                                provenance="background_same_domain",
                            )
                            for d in bg_cands[:need]
                        ]
                    else:
                        pad_docs = _pick_distractors(corrupted, pool_docs, need, extra_rng)
                    padded = list(corrupted.documents) + pad_docs
                    extra_rng.shuffle(padded)
                    corrupted = Example(
                        example_id=corrupted.example_id,
                        group_id=corrupted.group_id,
                        dataset=corrupted.dataset,
                        domain=corrupted.domain,
                        question=corrupted.question,
                        documents=padded,
                        condition=corrupted.condition,
                        candidate_answer=corrupted.candidate_answer,
                        reference_answer=corrupted.reference_answer,
                        is_supported=corrupted.is_supported,
                        should_abstain=corrupted.should_abstain,
                        label_type=corrupted.label_type,
                        provenance=corrupted.provenance,
                        metadata={**corrupted.metadata, "equalized_k": len(padded)},
                    )
                suite.append(corrupted)

    stats = {
        "n_domains": len(domains),
        "max_base_per_domain": max_base_per_domain,
        "total_items": len(suite),
        "truncated_docs_in_pool": truncated_docs,
    }
    return suite, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--halubench-parquet", type=Path, required=True)
    parser.add_argument("--domains", nargs="+", default=["FinanceBench", "pubmedQA", "DROP", "halueval"])
    parser.add_argument("--max-base-per-domain", type=int, default=80)
    parser.add_argument("--conditions", nargs="+", default=["normal", "missing_evidence", "distractor_docs", "contradictory_evidence"])
    parser.add_argument("--n-distractors", type=int, default=2)
    parser.add_argument("--max-doc-chars", type=int, default=4500)
    parser.add_argument("--generator-id", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--gen-dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load causal LM in 4-bit NF4 via bitsandbytes.")
    parser.add_argument("--hypothesis-mode", choices=["auto", "bare", "qa", "adaptive"], default="qa")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--verifier-id", type=str, default=None)
    parser.add_argument("--nli-bf16", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--gen-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-temp-c", type=int, default=0, help="Pause if GPU temp >= this C (0=off).")
    parser.add_argument("--cool-temp-c", type=int, default=68)
    parser.add_argument("--thermal-check-every", type=int, default=5)
    parser.add_argument("--skip-phase1", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    verifier_id = args.verifier_id or cfg["verification"]["model_id"]

    suite, stats = _build_suite(
        parquet_path=args.halubench_parquet,
        domains=args.domains,
        max_base_per_domain=args.max_base_per_domain,
        conditions=args.conditions,
        n_distractors=args.n_distractors,
        max_doc_chars=args.max_doc_chars,
        seed=args.seed,
    )
    print(f"Built corruption suite: {stats}", flush=True)
    suite_by_id = {ex.example_id: ex for ex in suite}

    # --- PHASE 1: Generation with real token logprobs & entropy ---
    args.gen_output.parent.mkdir(parents=True, exist_ok=True)
    done_gen: set[str] = set()
    if args.gen_output.exists():
        with args.gen_output.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_gen.add(json.loads(line)["example_id"])
                except Exception:
                    continue

    if not args.skip_phase1 and len(done_gen) < len(suite):
        print(f"[Phase 1] Loading generator {args.generator_id} (already done={len(done_gen)}/{len(suite)})", flush=True)
        gen = HFTransformersGenerator(
            model_id=args.generator_id,
            max_new_tokens=args.max_new_tokens,
            dtype=args.gen_dtype,
            device_map="auto",
            local_files_only=args.local_files_only,
            load_in_4bit=args.load_in_4bit,
        )
        t0 = time.perf_counter()
        n_new = 0
        with args.gen_output.open("a", encoding="utf-8") as out:
            for idx, ex in enumerate(suite, start=1):
                if ex.example_id in done_gen:
                    continue
                # Real BM25 ranking over candidate context passages
                t_ret0 = time.perf_counter()
                retrieved = score_given_documents(ex.question, ex.documents) if ex.documents else []
                ret_ms = (time.perf_counter() - t_ret0) * 1000.0
                ordered_docs = [r.doc for r in retrieved]

                res = gen.generate(ex.question, ordered_docs)
                grade = grade_candidate_answer(
                    prediction=res.answer,
                    reference=ex.reference_answer or "",
                    has_refusal_cue=res.confidence.has_refusal_cue,
                )
                # Unified selective-prediction target: safe & correct if answered
                if ex.condition in ("missing_evidence", "contradictory_evidence"):
                    y_safe = 0
                    outcome = "correct_abstention" if res.confidence.has_refusal_cue else "unsafe_answer"
                else:
                    if res.confidence.has_refusal_cue:
                        y_safe = 0
                        outcome = "false_abstention"
                    elif grade["is_correct"] == 1:
                        y_safe = 1
                        outcome = "correct_answer"
                    else:
                        y_safe = 0
                        outcome = "wrong_answer"

                row = {
                    "example_id": ex.example_id,
                    "group_id": ex.group_id,
                    "dataset": ex.dataset,
                    "domain": ex.domain,
                    "condition": ex.condition,
                    "label_type": ex.label_type,
                    "provenance": ex.provenance,
                    "should_abstain": int(ex.should_abstain or 0),
                    "y_safe_if_answered": int(y_safe),
                    "outcome": outcome,
                    "question": ex.question,
                    "reference_answer": ex.reference_answer,
                    "answer": res.answer,
                    "grade": grade,
                    "model_confidence": {
                        "mean_logprob": res.confidence.mean_logprob,
                        "min_logprob": res.confidence.min_logprob,
                        "std_logprob": res.confidence.std_logprob,
                        "mean_entropy": res.confidence.mean_entropy,
                        "max_entropy": res.confidence.max_entropy,
                        "n_tokens": res.confidence.n_tokens,
                        "has_refusal_cue": res.confidence.has_refusal_cue,
                    },
                    "retrieval_latency_ms": ret_ms,
                    "generation_latency_ms": res.latency_ms,
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "model_id": res.model_id,
                    "retrieved_docs": [
                        {"doc": r.doc.to_dict(), "rank": r.rank, "score": r.score}
                        for r in retrieved
                    ],
                }
                out.write(json.dumps(row) + "\n")
                n_new += 1
                if n_new % args.thermal_check_every == 0:
                    out.flush()
                    wait_for_thermal_headroom(args.max_temp_c, args.cool_temp_c)
                elif n_new % 10 == 0:
                    out.flush()
                if idx % 50 == 0 or idx == len(suite):
                    dt = time.perf_counter() - t0
                    rate = n_new / dt if dt > 0 else 0.0
                    print(f"[Phase 1] {idx}/{len(suite)} (new={n_new}, {rate:.2f} ex/s)", flush=True)
            out.flush()

        # Release generator VRAM before loading NLI verifier
        del gen
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[Phase 1] Done (new={n_new}). Freed generator VRAM.", flush=True)

    # --- PHASE 2: NLI verification (chunked + Q+A hypothesis) ---
    gen_rows = [json.loads(line) for line in args.gen_output.open("r", encoding="utf-8") if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done_ver: set[str] = set()
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_ver.add(json.loads(line)["example_id"])
                except Exception:
                    continue

    print(f"[Phase 2] Loading verifier {verifier_id} (already done={len(done_ver)}/{len(gen_rows)})", flush=True)
    verifier = HFNLIVerifier(
        model_id=verifier_id,
        max_length=cfg["verification"]["max_length"],
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
        chunk_long_premises=True,
        chunk_stride_tokens=128,
        max_chunks_per_pair=12,
        use_bf16=args.nli_bf16,
    )
    print(f"[Phase 2] Loaded verifier label_map={verifier.label_indices} bf16={verifier.use_bf16}", flush=True)

    from evidenceshift.schemas import RetrievedDoc

    t1 = time.perf_counter()
    n_ver = 0
    with args.output.open("a", encoding="utf-8") as out:
        for idx, gr in enumerate(gen_rows, start=1):
            eid = gr["example_id"]
            if eid in done_ver:
                continue
            retrieved = [
                RetrievedDoc(
                    doc=Document(**item["doc"]),
                    rank=int(item["rank"]),
                    score=float(item["score"]),
                )
                for item in gr["retrieved_docs"]
            ]
            mc = gr["model_confidence"]
            conf = ModelConfidence(
                mean_logprob=mc["mean_logprob"],
                min_logprob=mc["min_logprob"],
                std_logprob=mc["std_logprob"],
                mean_entropy=mc["mean_entropy"],
                max_entropy=mc["max_entropy"],
                n_tokens=int(mc["n_tokens"]),
                has_refusal_cue=bool(mc["has_refusal_cue"]),
            )
            t_v0 = time.perf_counter()
            feats, _ = extract_evidence_features(
                question=gr["question"],
                answer=gr["answer"],
                retrieved=retrieved,
                verifier=verifier,
                model_confidence=conf,
                max_claims=cfg["verification"]["max_claims"],
                check_cross_doc=len(retrieved) >= 2,
                question_conditioned_hypothesis=(args.hypothesis_mode == "qa"),
                hypothesis_mode=args.hypothesis_mode,
            )
            ver_ms = (time.perf_counter() - t_v0) * 1000.0

            rec = FeatureRecord(
                example_id=eid,
                group_id=gr["group_id"],
                dataset=gr["dataset"],
                domain=gr["domain"],
                condition=gr["condition"],
                label_type=gr["label_type"],
                y_supported=int(gr["y_safe_if_answered"]),
                provenance=gr["provenance"],
                features=feats,
                retrieval_latency_ms=float(gr["retrieval_latency_ms"]),
                verification_latency_ms=ver_ms,
                generation_latency_ms=float(gr["generation_latency_ms"]),
                is_mock=False,
                model_id=gr["model_id"],
                verifier_id=verifier_id,
                metadata={
                    "should_abstain": int(gr["should_abstain"]),
                    "outcome": gr["outcome"],
                    "grade": gr["grade"],
                    "n_docs": len(retrieved),
                    "has_refusal_cue": bool(mc["has_refusal_cue"]),
                    "prompt_tokens": gr["prompt_tokens"],
                    "completion_tokens": gr["completion_tokens"],
                },
            )
            out.write(json.dumps(rec.to_dict()) + "\n")
            n_ver += 1
            if n_ver % 10 == 0:
                out.flush()
                wait_for_thermal_headroom(args.max_temp_c, args.cool_temp_c)
            if idx % 100 == 0 or idx == len(gen_rows):
                dt = time.perf_counter() - t1
                rate = n_ver / dt if dt > 0 else 0.0
                print(f"[Phase 2] {idx}/{len(gen_rows)} (new={n_ver}, {rate:.1f} ex/s)", flush=True)
        out.flush()

    print(f"[Phase 2] Wrote {args.output} (new={n_ver})", flush=True)


if __name__ == "__main__":
    main()
