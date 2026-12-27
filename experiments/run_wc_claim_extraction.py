#!/usr/bin/env python3
"""Leak-free entity-resolved claim extraction vs. passage NLI on IBM WikiContradict.

Hypothesis (motivated by v1.3 same_ans=93.7-98.4% vs v1.4 naive q_top1_sent=0.6717):
Extracting a single self-contained, entity-named claim *independently* from each
passage given only the question (zero cross-doc peeking, zero gold answers) should
  (a) preserve entity/topic anchors,
  (b) abstain ("NOT_MENTIONED") on unrelated cross-article BM25 negatives, and
  (c) lift bidirectional NLI contradiction AUROC above passage-level DeBERTa (0.8149)
      and lexical Jaccard (0.7985) — while testing whether it rescues DeBERTa-small (0.5043).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

if os.environ.get("EVSHIFT_NO_TORCHVISION") == "1":
    sys.modules["torchvision"] = None

import numpy as np
from sklearn.metrics import roc_auc_score

from evidenceshift.data.natural_conflicts import load_wikicontradict
from evidenceshift.generation.base import detect_refusal_cue
from evidenceshift.thermal import wait_for_thermal_headroom
from evidenceshift.verification.hf_nli import HFNLIVerifier
from experiments.run_natural_conflicts_eval import _build_hard_bm25_negatives, _jaccard

_NOT_MENTIONED_RE = re.compile(r"\bnot[_\s]+mentioned\b", flags=re.IGNORECASE)


def is_claim_abstained(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    return bool(_NOT_MENTIONED_RE.search(t) or detect_refusal_cue(t))


def build_claim_prompt(question: str, passage: str) -> str:
    return (
        "Read the passage carefully. Write ONE short, self-contained factual sentence "
        "that directly answers the question using ONLY the passage, explicitly naming "
        "the main subject/entity from the passage. "
        'If the passage does not contain an answer to the question, reply exactly: "NOT_MENTIONED".\n\n'
        f"Passage: {passage}\n"
        f"Question: {question}\n"
        "Claim:"
    )


def paired_auroc_diff_bootstrap(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired stratified-safe bootstrap for delta = AUROC(A) - AUROC(B)."""
    obs = float(roc_auc_score(y_true, score_a) - roc_auc_score(y_true, score_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yy = y_true[idx]
        if len(np.unique(yy)) < 2:
            diffs[b] = obs
        else:
            diffs[b] = float(roc_auc_score(yy, score_a[idx]) - roc_auc_score(yy, score_b[idx]))
    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    p = min(1.0, 2.0 * (min(int(np.sum(diffs <= 0.0)), int(np.sum(diffs >= 0.0))) + 1) / (n_bootstrap + 1))
    return {
        "delta_auroc": round(obs, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "p_value": round(float(p), 4),
    }


def _metrics(y: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    pos = scores[y == 1]
    neg = scores[y == 0]
    tpr = float(np.mean(pos >= threshold))
    fpr = float(np.mean(neg >= threshold))
    return {
        "auroc": round(float(roc_auc_score(y, scores)), 4),
        "tpr_05": round(tpr, 4),
        "fpr_05": round(fpr, 4),
        "youden_j": round(tpr - fpr, 4),
        "pos_mean": round(float(np.mean(pos)), 4),
        "neg_mean": round(float(np.mean(neg)), 4),
    }


def _extract_claims(
    model_id: str,
    unique_items: List[Tuple[str, str, str]],
    cache_path: Path,
    local_only: bool,
    max_new_tokens: int,
    max_temp_c: int,
    cool_temp_c: int,
) -> Dict[str, Dict]:
    """Extract claims with resume cache keyed by item_key."""
    cache: Dict[str, Dict] = {}
    if cache_path.exists():
        for line in cache_path.open("r", encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                cache[d["key"]] = d

    todo = [x for x in unique_items if x[0] not in cache]
    if not todo:
        print(f"[Phase 1] All {len(unique_items)} claims already cached at {cache_path}", flush=True)
        return cache

    import torch
    from packaging.version import parse as _parse_ver
    import transformers as _tf
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[Phase 1] Loading {model_id} in bf16 (todo={len(todo)}/{len(unique_items)})", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    kw = {"device_map": "auto", "local_files_only": local_only}
    if _parse_ver(_tf.__version__) >= _parse_ver("4.50.0"):
        kw["dtype"] = torch.bfloat16
    else:
        kw["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()
    dev = next(model.parameters()).device
    eos_set = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])

    t0 = time.perf_counter()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as out:
        for i, (key, question, passage) in enumerate(todo, 1):
            user_prompt = build_claim_prompt(question, passage)
            if hasattr(tok, "apply_chat_template") and tok.chat_template:
                prompt = tok.apply_chat_template([{"role": "user", "content": user_prompt}], tokenize=False, add_generation_prompt=True)
            else:
                prompt = user_prompt
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=2048)
            inputs = {k: v.to(dev) for k, v in inputs.items()}
            p_len = int(inputs["input_ids"].shape[1])
            with torch.inference_mode():
                gen_out = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            gen_ids = gen_out[0, p_len:].tolist()
            trimmed = []
            for tid in gen_ids:
                if tid in eos_set:
                    break
                trimmed.append(tid)
            claim = tok.decode(trimmed, skip_special_tokens=True).strip()
            rec = {
                "key": key,
                "question": question,
                "claim": claim,
                "abstained": is_claim_abstained(claim),
                "model_id": model_id,
            }
            out.write(json.dumps(rec) + "\n")
            cache[key] = rec
            if i % 10 == 0:
                out.flush()
                wait_for_thermal_headroom(max_temp_c, cool_temp_c)
            if i % 50 == 0 or i == len(todo):
                out.flush()
                dt = time.perf_counter() - t0
                print(f"[Phase 1] {i}/{len(todo)} ({i/dt:.2f} docs/s)", flush=True)

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache


def _score_bidir_max(
    ver: HFNLIVerifier,
    pairs: Sequence[Tuple[str, str]],
    max_temp_c: int,
    cool_temp_c: int,
) -> np.ndarray:
    flat: List[Tuple[str, str]] = []
    for a, b in pairs:
        flat.append((a, b))
        flat.append((b, a))
    probs = []
    for start in range(0, len(flat), 128):
        probs.extend(ver.predict_batch(flat[start : start + 128]))
        if max_temp_c > 0:
            wait_for_thermal_headroom(max_temp_c, cool_temp_c)
    out = np.empty(len(pairs), dtype=np.float64)
    for i in range(len(pairs)):
        out[i] = max(probs[2 * i].contradiction, probs[2 * i + 1].contradiction)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wikicontradict-csv", type=Path, required=True)
    parser.add_argument("--extractor-id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--verifiers", nargs="+", default=[
        "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "cross-encoder/nli-deberta-v3-small",
    ])
    parser.add_argument("--cache-jsonl", type=Path, default=Path("results/raw/wc_claims_qwen15b.jsonl"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-temp-c", type=int, default=82)
    parser.add_argument("--cool-temp-c", type=int, default=70)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tables/wc_entity_claims"))
    args = parser.parse_args()

    wc_all, _ = load_wikicontradict(args.wikicontradict_csv)
    wc_diff = [p for p in wc_all if not p.is_same_passage]
    wc_neg = _build_hard_bm25_negatives(wc_diff)

    # Deduplicate (pair_id, side) cleanly so doc1 has an identical claim in pos & neg pairs!
    unique_items: List[Tuple[str, str, str]] = []
    pos_keys: List[Tuple[str, str]] = []
    neg_keys: List[Tuple[str, str]] = []
    for p, (d1, dneg, dneg_id) in zip(wc_diff, wc_neg):
        k1 = f"{p.pair_id}:doc1"
        k2 = f"{p.pair_id}:doc2"
        kn = f"{p.pair_id}:neg:{dneg_id}"
        unique_items.append((k1, p.question, p.doc1))
        unique_items.append((k2, p.question, p.doc2))
        unique_items.append((kn, p.question, dneg))
        pos_keys.append((k1, k2))
        neg_keys.append((k1, kn))

    claims = _extract_claims(
        args.extractor_id, unique_items, args.cache_jsonl,
        local_only=args.local_files_only, max_new_tokens=args.max_new_tokens,
        max_temp_c=args.max_temp_c, cool_temp_c=args.cool_temp_c,
    )

    pos_both_ans = np.array([not claims[k1]["abstained"] and not claims[k2]["abstained"] for k1, k2 in pos_keys], dtype=bool)
    neg_both_ans = np.array([not claims[k1]["abstained"] and not claims[kn]["abstained"] for k1, kn in neg_keys], dtype=bool)
    both_ans = np.concatenate([pos_both_ans, neg_both_ans])
    y = np.array([1] * len(wc_diff) + [0] * len(wc_neg), dtype=np.int64)
    exp_mask = np.array([p.contradict_type == "explicit" for p in wc_diff], dtype=bool)
    imp_mask = ~exp_mask

    jac = np.array(
        [_jaccard(p.doc1, p.doc2) for p in wc_diff] + [_jaccard(a, b) for a, b, _ in wc_neg],
        dtype=np.float64,
    )
    print(
        f"\nExtraction coverage (both docs answered question): "
        f"pos={pos_both_ans.sum()}/{len(pos_both_ans)} ({100*pos_both_ans.mean():.1f}%) | "
        f"neg={neg_both_ans.sum()}/{len(neg_both_ans)} ({100*neg_both_ans.mean():.1f}%) | "
        f"both_ans_only AUROC={roc_auc_score(y, both_ans.astype(float)):.4f}",
        flush=True,
    )

    pos_pass = [(p.doc1, p.doc2) for p in wc_diff]
    neg_pass = [(a, b) for a, b, _ in wc_neg]
    pos_clm = [(claims[k1]["claim"], claims[k2]["claim"]) for k1, k2 in pos_keys]
    neg_clm = [(claims[k1]["claim"], claims[kn]["claim"]) for k1, kn in neg_keys]

    summary: Dict = {
        "extractor_id": args.extractor_id,
        "n_pos": len(wc_diff),
        "n_neg": len(wc_neg),
        "both_answered_pos_rate": round(float(pos_both_ans.mean()), 4),
        "both_answered_neg_rate": round(float(neg_both_ans.mean()), 4),
        "both_answered_only_auroc": round(float(roc_auc_score(y, both_ans.astype(float))), 4),
        "jaccard_passage_auroc": round(float(roc_auc_score(y, jac)), 4),
        "verifiers": {},
    }

    for vid in args.verifiers:
        t0 = time.perf_counter()
        ver = HFNLIVerifier(
            model_id=vid, max_length=512, batch_size=args.batch_size,
            local_files_only=args.local_files_only, chunk_long_premises=True,
            max_chunks_per_pair=6, use_bf16=args.bf16,
        )
        print(f"\n[{vid}] label_map={ver.label_indices}", flush=True)
        p_pass = _score_bidir_max(ver, pos_pass, args.max_temp_c, args.cool_temp_c)
        n_pass = _score_bidir_max(ver, neg_pass, args.max_temp_c, args.cool_temp_c)
        s_pass = np.concatenate([p_pass, n_pass])

        # Score claim pairs only where both claims are non-abstained (abstained => 0.0)
        p_clm_raw = _score_bidir_max(ver, pos_clm, args.max_temp_c, args.cool_temp_c)
        n_clm_raw = _score_bidir_max(ver, neg_clm, args.max_temp_c, args.cool_temp_c)
        s_clm_raw = np.concatenate([p_clm_raw, n_clm_raw])
        s_clm_gated = np.where(both_ans, s_clm_raw, 0.0)
        # Zero-shot unweighted blends (no target labels fit!)
        s_blend_mean = 0.5 * s_pass + 0.5 * s_clm_gated
        s_blend_max = np.maximum(s_pass, s_clm_gated)

        # Subset diagnostic: among pairs where both docs yielded a claim
        sub_metrics = None
        if both_ans.sum() >= 10 and len(np.unique(y[both_ans])) == 2:
            sub_metrics = {
                "n_pos": int(pos_both_ans.sum()),
                "n_neg": int(neg_both_ans.sum()),
                "passage_auroc": round(float(roc_auc_score(y[both_ans], s_pass[both_ans])), 4),
                "claim_auroc": round(float(roc_auc_score(y[both_ans], s_clm_raw[both_ans])), 4),
            }

        vres = {
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "passage_baseline": _metrics(y, s_pass),
            "claim_raw_ungated": _metrics(y, s_clm_raw),
            "claim_gated_not_mentioned": _metrics(y, s_clm_gated),
            "blend_mean_pass_claim": _metrics(y, s_blend_mean),
            "blend_max_pass_claim": _metrics(y, s_blend_max),
            "both_answered_subset": sub_metrics,
            "explicit_recall_05": {
                "passage": round(float(np.mean(p_pass[exp_mask] >= 0.5)), 4),
                "claim_gated": round(float(np.mean(s_clm_gated[: len(wc_diff)][exp_mask] >= 0.5)), 4),
                "blend_mean": round(float(np.mean(s_blend_mean[: len(wc_diff)][exp_mask] >= 0.5)), 4),
            },
            "implicit_recall_05": {
                "passage": round(float(np.mean(p_pass[imp_mask] >= 0.5)), 4),
                "claim_gated": round(float(np.mean(s_clm_gated[: len(wc_diff)][imp_mask] >= 0.5)), 4),
                "blend_mean": round(float(np.mean(s_blend_mean[: len(wc_diff)][imp_mask] >= 0.5)), 4),
            },
            "paired_bootstrap_vs_passage": {
                "claim_gated_minus_passage": paired_auroc_diff_bootstrap(y, s_clm_gated, s_pass),
                "blend_mean_minus_passage": paired_auroc_diff_bootstrap(y, s_blend_mean, s_pass),
                "claim_gated_minus_jaccard": paired_auroc_diff_bootstrap(y, s_clm_gated, jac),
                "blend_mean_minus_jaccard": paired_auroc_diff_bootstrap(y, s_blend_mean, jac),
            },
        }
        for k in ("passage_baseline", "claim_raw_ungated", "claim_gated_not_mentioned", "blend_mean_pass_claim", "blend_max_pass_claim"):
            print(f"  {k:26s}: {vres[k]}", flush=True)
        print(f"  both_answered_subset      : {sub_metrics}", flush=True)
        print(f"  bootstrap claim-passage   : {vres['paired_bootstrap_vs_passage']['claim_gated_minus_passage']}", flush=True)
        print(f"  bootstrap blend-passage   : {vres['paired_bootstrap_vs_passage']['blend_mean_minus_passage']}", flush=True)

        # Save top 3 wins & top 2 misses (only for base) for qualitative audit
        if "base" in vid:
            examples_audit = []
            gains = [(s_clm_gated[i] - p_pass[i], i) for i in range(len(wc_diff))]
            gains.sort(reverse=True)
            for diff_val, i in gains[:3]:
                p = wc_diff[i]
                k1, k2 = pos_keys[i]
                examples_audit.append({
                    "kind": "win",
                    "pair_id": p.pair_id,
                    "type": p.contradict_type,
                    "question": p.question,
                    "claim1": claims[k1]["claim"],
                    "claim2": claims[k2]["claim"],
                    "passage_contra": round(float(p_pass[i]), 4),
                    "claim_contra": round(float(s_clm_gated[i]), 4),
                })
            # Top false positive in negatives under claim_gated
            neg_scores = s_clm_gated[len(wc_diff) :]
            fp_idx = int(np.argmax(neg_scores))
            kn1, kn2 = neg_keys[fp_idx]
            examples_audit.append({
                "kind": "hard_neg_fp",
                "pair_id": wc_diff[fp_idx].pair_id,
                "question": wc_diff[fp_idx].question,
                "claim1": claims[kn1]["claim"],
                "claim2": claims[kn2]["claim"],
                "passage_contra": round(float(n_pass[fp_idx]), 4),
                "claim_contra": round(float(neg_scores[fp_idx]), 4),
            })
            summary["qualitative_audit_base"] = examples_audit

        summary["verifiers"][vid] = vres
        del ver
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
