#!/usr/bin/env python3
"""Remote GPU CLI: extract real NLI features for HaluBench or RAGTruth to JSONL."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import yaml

from evidenceshift.data.halubench import load_halubench
from evidenceshift.data.ragtruth import load_ragtruth
from evidenceshift.generation.base import detect_refusal_cue
from evidenceshift.retrieval.bm25 import score_given_documents
from evidenceshift.schemas import FeatureRecord, ModelConfidence
from evidenceshift.thermal import wait_for_thermal_headroom
from evidenceshift.verification.features import extract_evidence_features
from evidenceshift.verification.hf_nli import HFNLIVerifier


def _cap_per_domain(examples, max_per_domain: int, seed: int):
    if max_per_domain <= 0:
        return examples
    by_dom = defaultdict(list)
    for ex in examples:
        by_dom[ex.domain].append(ex)
    rng = random.Random(seed)
    out = []
    for dom in sorted(by_dom):
        items = by_dom[dom]
        if len(items) > max_per_domain:
            # Group-aware cap keeps official split & group integrity balanced
            by_g = defaultdict(list)
            for ex in items:
                by_g[ex.group_id].append(ex)
            groups = sorted(by_g)
            rng.shuffle(groups)
            picked = []
            for g in groups:
                if len(picked) >= max_per_domain:
                    break
                picked.extend(by_g[g])
            out.extend(picked[:max_per_domain])
        else:
            out.extend(items)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--dataset", choices=["halubench", "ragtruth"], default="halubench")
    parser.add_argument("--halubench-parquet", type=Path, default=None)
    parser.add_argument("--ragtruth-source-info", type=Path, default=Path("data/raw/ragtruth/source_info.jsonl"))
    parser.add_argument("--ragtruth-response", type=Path, default=Path("data/raw/ragtruth/response.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-per-domain", type=int, default=200, help="0 = keep all examples.")
    parser.add_argument("--verifier-id", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--chunk-long-premises", action="store_true")
    parser.add_argument("--chunk-stride-tokens", type=int, default=128)
    parser.add_argument("--max-chunks-per-pair", type=int, default=16)
    parser.add_argument("--question-conditioned-hypothesis", action="store_true")
    parser.add_argument("--hypothesis-mode", choices=["auto", "bare", "qa", "adaptive"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-temp-c", type=int, default=0, help="Pause if GPU temp >= this C (0=off).")
    parser.add_argument("--cool-temp-c", type=int, default=68)
    parser.add_argument("--thermal-check-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="Skip example_ids already in output JSONL.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    verifier_id = args.verifier_id or cfg["verification"]["model_id"]
    batch_size = args.batch_size or int(cfg["verification"]["batch_size"])

    if args.dataset == "halubench":
        if args.halubench_parquet is None:
            raise SystemExit("--halubench-parquet is required when --dataset halubench")
        cap = args.max_per_domain if args.max_per_domain > 0 else None
        examples, stats = load_halubench(
            args.halubench_parquet,
            max_per_domain=cap,
            seed=args.seed,
        )
    else:
        examples, stats = load_ragtruth(
            args.ragtruth_source_info,
            args.ragtruth_response,
            exclude_bad_quality=bool(cfg["datasets"]["ragtruth"].get("exclude_bad_quality", True)),
            count_implicit_true_as_unsupported=True,
        )
        examples = _cap_per_domain(examples, args.max_per_domain, args.seed)
        stats["after_cap_examples"] = len(examples)

    print(f"Loaded {len(examples)} {args.dataset} examples ({stats})", flush=True)

    done_ids: set[str] = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.output.exists():
        with args.output.open("r", encoding="utf-8") as existing:
            for line in existing:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_ids.add(json.loads(line)["example_id"])
                except Exception:
                    continue
        print(f"Resuming: skipping {len(done_ids)} already-completed examples", flush=True)

    verifier = HFNLIVerifier(
        model_id=verifier_id,
        max_length=cfg["verification"]["max_length"],
        batch_size=batch_size,
        local_files_only=args.local_files_only,
        chunk_long_premises=args.chunk_long_premises,
        chunk_stride_tokens=args.chunk_stride_tokens,
        max_chunks_per_pair=args.max_chunks_per_pair,
        use_bf16=args.bf16,
    )
    print(
        f"Loaded verifier {verifier_id} label_map={verifier.label_indices} "
        f"bf16={verifier.use_bf16} chunk={verifier.chunk_long_premises} "
        f"qa_hyp={args.question_conditioned_hypothesis}",
        flush=True,
    )

    open_mode = "a" if (args.resume and args.output.exists()) else "w"
    processed = 0
    total_chunked_pairs = 0
    total_truncated_pairs = 0
    t_start = time.perf_counter()
    with args.output.open(open_mode, encoding="utf-8") as out:
        for i, ex in enumerate(examples, start=1):
            if ex.example_id in done_ids:
                continue
            t_ret0 = time.perf_counter()
            retrieved = score_given_documents(ex.question, ex.documents)
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0

            # Pre-generated dataset answers lack token logprobs (recorded honestly as unavailable)
            conf = ModelConfidence(has_refusal_cue=detect_refusal_cue(ex.candidate_answer or ""))

            t_ver0 = time.perf_counter()
            feats, _ = extract_evidence_features(
                question=ex.question,
                answer=ex.candidate_answer or "",
                retrieved=retrieved,
                verifier=verifier,
                model_confidence=conf,
                max_claims=cfg["verification"]["max_claims"],
                check_cross_doc=len(retrieved) >= 2,
                question_conditioned_hypothesis=args.question_conditioned_hypothesis,
                hypothesis_mode=args.hypothesis_mode,
            )
            ver_ms = (time.perf_counter() - t_ver0) * 1000.0
            total_chunked_pairs += verifier.last_chunked_pairs
            total_truncated_pairs += verifier.last_truncated_pairs

            meta = dict(ex.metadata)
            meta["nli_chunk_long_premises"] = args.chunk_long_premises
            meta["nli_qa_hypothesis"] = args.question_conditioned_hypothesis
            meta["nli_hypothesis_mode"] = args.hypothesis_mode
            meta["nli_chunked_pairs"] = verifier.last_chunked_pairs
            meta["nli_truncated_pairs"] = verifier.last_truncated_pairs
            meta["nli_total_windows"] = verifier.last_total_windows

            rec = FeatureRecord(
                example_id=ex.example_id,
                group_id=ex.group_id,
                dataset=ex.dataset,
                domain=ex.domain,
                condition=ex.condition,
                label_type=ex.label_type,
                y_supported=int(ex.is_supported),  # type: ignore[arg-type]
                provenance=ex.provenance,
                features=feats,
                retrieval_latency_ms=ret_ms,
                verification_latency_ms=ver_ms,
                is_mock=False,
                verifier_id=verifier_id,
                metadata=meta,
            )
            out.write(json.dumps(rec.to_dict()) + "\n")
            processed += 1
            if processed % args.thermal_check_every == 0:
                out.flush()
                wait_for_thermal_headroom(args.max_temp_c, args.cool_temp_c)
            elif processed % 10 == 0:
                out.flush()
            if i % 100 == 0 or i == len(examples):
                elapsed = time.perf_counter() - t_start
                rate = processed / elapsed if elapsed > 0 else 0.0
                print(
                    f"Processed {i}/{len(examples)} (new={processed}, {rate:.1f} ex/s, "
                    f"chunked_pairs={total_chunked_pairs}, trunc_pairs={total_truncated_pairs})",
                    flush=True,
                )
        out.flush()

    elapsed = time.perf_counter() - t_start
    print(
        f"Wrote features to {args.output} (new={processed}, skipped={len(done_ids)}, "
        f"elapsed={elapsed:.1f}s, chunked_pairs={total_chunked_pairs}, trunc_pairs={total_truncated_pairs})",
        flush=True,
    )


if __name__ == "__main__":
    main()
