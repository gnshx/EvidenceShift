"""Lazy Hugging Face NLI verifier with dynamic ``id2label`` and optional chunking."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from evidenceshift.schemas import NLIProbs
from evidenceshift.verification.base import NLIVerifier


def build_token_chunks(
    token_ids: Sequence[int],
    window_size: int,
    stride: int = 128,
    max_chunks: int = 16,
) -> List[List[int]]:
    """Slice a long token sequence into overlapping windows covering start-to-end.

    If the sequence fits in ``window_size``, returns a single chunk unchanged.
    If there are more than ``max_chunks`` windows, evenly samples windows across
    the entire span so the tail of long documents is never silently discarded.
    """
    ids = list(token_ids)
    w = max(16, int(window_size))
    if len(ids) <= w:
        return [ids]
    step = max(16, w - max(0, int(stride)))
    starts = list(range(0, max(1, len(ids) - w + 1), step))
    if starts[-1] + w < len(ids):
        starts.append(len(ids) - w)
    if max_chunks > 0 and len(starts) > max_chunks:
        # Evenly sample indices spanning [0, len(starts) - 1]
        picks = [
            round(i * (len(starts) - 1) / (max_chunks - 1))
            if max_chunks > 1
            else 0
            for i in range(max_chunks)
        ]
        # Preserve order while deduplicating
        starts = [starts[idx] for idx in dict.fromkeys(picks)]
    return [ids[s : s + w] for s in starts]


def aggregate_chunk_probs(chunk_probs: Sequence[NLIProbs]) -> NLIProbs:
    """Aggregate NLI distributions across chunks of one (premise, hypothesis) pair.

    Chooses the strongest decisive chunk: if any chunk strongly contradicts
    (contradiction > entailment and contradiction >= 0.5), surface the maximum
    contradiction chunk; otherwise surface the maximum entailment chunk.
    """
    if not chunk_probs:
        return NLIProbs(entailment=0.0, neutral=1.0, contradiction=0.0)
    if len(chunk_probs) == 1:
        return chunk_probs[0]
    best_ent = max(chunk_probs, key=lambda p: p.entailment)
    best_con = max(chunk_probs, key=lambda p: p.contradiction)
    if best_con.contradiction >= 0.5 and best_con.contradiction > best_ent.entailment:
        return best_con
    return best_ent


def resolve_nli_label_indices(id2label: Dict[object, str]) -> Dict[str, int]:
    """Map canonical NLI class names to logit indices using model config.

    Prevents silent label-order bugs across DeBERTa NLI checkpoints
    (e.g., MoritzLaurer orders 0=entailment, cross-encoder orders 0=contradiction).
    """
    resolved: Dict[str, int] = {}
    for raw_idx, raw_label in id2label.items():
        idx = int(raw_idx)
        name = str(raw_label).strip().lower()
        if "entail" in name:
            resolved["entailment"] = idx
        elif "neutral" in name:
            resolved["neutral"] = idx
        elif "contra" in name:
            resolved["contradiction"] = idx
    required = {"entailment", "neutral", "contradiction"}
    if set(resolved.keys()) != required:
        raise ValueError(
            f"Could not resolve all NLI labels from id2label={id2label}; got {resolved}"
        )
    return resolved


class HFNLIVerifier(NLIVerifier):
    """Cross-encoder NLI model scoring ``(premise, hypothesis)`` pairs in batches."""

    def __init__(
        self,
        model_id: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        max_length: int = 512,
        batch_size: int = 16,
        device: str | None = None,
        local_files_only: bool = False,
        chunk_long_premises: bool = False,
        chunk_stride_tokens: int = 128,
        max_chunks_per_pair: int = 16,
        use_bf16: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_id = model_id
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.chunk_long_premises = bool(chunk_long_premises)
        self.chunk_stride_tokens = int(chunk_stride_tokens)
        self.max_chunks_per_pair = int(max_chunks_per_pair)
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = bool(
            use_bf16
            and self.device.startswith("cuda")
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        self.model.to(self.device)
        self.model.eval()
        self.label_indices = resolve_nli_label_indices(self.model.config.id2label)
        self.last_chunked_pairs = 0
        self.last_truncated_pairs = 0
        self.last_total_windows = 0

    def _forward_batches(self, flat_pairs: Sequence[Tuple[str, str]]) -> List[NLIProbs]:
        torch = self._torch
        e_idx = self.label_indices["entailment"]
        n_idx = self.label_indices["neutral"]
        c_idx = self.label_indices["contradiction"]
        results: List[NLIProbs] = []
        for start in range(0, len(flat_pairs), self.batch_size):
            batch = flat_pairs[start : start + self.batch_size]
            premises = [p for p, _ in batch]
            hypotheses = [h for _, h in batch]
            enc = self.tokenizer(
                premises,
                hypotheses,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                if self.use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = self.model(**enc).logits.float()
                else:
                    logits = self.model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row in probs:
                results.append(
                    NLIProbs(
                        entailment=float(row[e_idx]),
                        neutral=float(row[n_idx]),
                        contradiction=float(row[c_idx]),
                    )
                )
        return results

    def predict_batch(self, pairs: Sequence[Tuple[str, str]]) -> List[NLIProbs]:
        if not pairs:
            self.last_chunked_pairs = 0
            self.last_truncated_pairs = 0
            self.last_total_windows = 0
            return []

        if not self.chunk_long_premises:
            self.last_chunked_pairs = 0
            self.last_truncated_pairs = 0
            self.last_total_windows = len(pairs)
            return self._forward_batches(pairs)

        flat_pairs: List[Tuple[str, str]] = []
        spans: List[Tuple[int, int]] = []
        chunked_pairs = 0
        truncated_pairs = 0
        # Reserve space for special tokens ([CLS], [SEP], [SEP] + safety margin)
        special_budget = max(3, int(self.tokenizer.num_special_tokens_to_add(pair=True)))

        for premise, hypothesis in pairs:
            hyp_ids = self.tokenizer.encode(hypothesis, add_special_tokens=False)
            # Cap hypothesis reservation so ultra-long answers still leave premise room
            hyp_len = min(len(hyp_ids), max(32, self.max_length // 3))
            prem_budget = max(64, self.max_length - hyp_len - special_budget)
            prem_ids = self.tokenizer.encode(premise, add_special_tokens=False)

            if len(prem_ids) <= prem_budget:
                start_idx = len(flat_pairs)
                flat_pairs.append((premise, hypothesis))
                spans.append((start_idx, start_idx + 1))
                continue

            chunked_pairs += 1
            chunks = build_token_chunks(
                prem_ids,
                window_size=prem_budget,
                stride=self.chunk_stride_tokens,
                max_chunks=self.max_chunks_per_pair,
            )
            if len(prem_ids) > prem_budget * self.max_chunks_per_pair:
                truncated_pairs += 1
            start_idx = len(flat_pairs)
            for chunk_ids in chunks:
                chunk_text = self.tokenizer.decode(chunk_ids, skip_special_tokens=True)
                flat_pairs.append((chunk_text, hypothesis))
            spans.append((start_idx, len(flat_pairs)))

        self.last_chunked_pairs = chunked_pairs
        self.last_truncated_pairs = truncated_pairs
        self.last_total_windows = len(flat_pairs)
        flat_probs = self._forward_batches(flat_pairs)
        return [aggregate_chunk_probs(flat_probs[s:e]) for s, e in spans]
