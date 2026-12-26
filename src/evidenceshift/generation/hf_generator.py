"""Lazy Hugging Face Transformers generator capturing real token logprobs and entropy."""

from __future__ import annotations

import math
import time
from typing import Optional, Sequence

from evidenceshift.generation.base import Generator, detect_refusal_cue
from evidenceshift.schemas import Document, GenerationResult, ModelConfidence


def build_rag_prompt(question: str, documents: Sequence[Document]) -> str:
    """Construct a grounded RAG prompt allowing explicit abstention."""
    if not documents:
        context = "(No documents retrieved.)"
    else:
        context = "\n\n".join(
            f"[Document {i + 1}] {doc.text}" for i, doc in enumerate(documents)
        )
    return (
        "Answer the question strictly using the provided documents. "
        "If the documents do not contain enough evidence or contradict each other, "
        'reply exactly with: "INSUFFICIENT_EVIDENCE".\n\n'
        f"Documents:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


class HFTransformersGenerator(Generator):
    """Open-weight causal LM generator (e.g., Qwen2.5-1.5B/3B-Instruct) with token logprobs."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        max_new_tokens: int = 128,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        local_files_only: bool = False,
        load_in_4bit: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.max_new_tokens = int(max_new_tokens)
        self.load_in_4bit = bool(load_in_4bit)

        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype]

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        from packaging.version import parse as _parse_ver
        import transformers as _tf

        kwargs = {"device_map": device_map, "local_files_only": local_files_only}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
        elif _parse_ver(_tf.__version__) >= _parse_ver("4.50.0"):
            kwargs["dtype"] = torch_dtype
        else:
            kwargs["torch_dtype"] = torch_dtype

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()

    def _format_inputs(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return prompt

    def generate(self, question: str, documents: Sequence[Document]) -> GenerationResult:
        torch = self._torch
        prompt_text = self._format_inputs(build_rag_prompt(question, documents))
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        input_device = next(self.model.parameters()).device
        inputs = {k: v.to(input_device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        eos_ids = self.tokenizer.eos_token_id
        eos_set = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = outputs.sequences[0, prompt_len:].tolist()
        # Trim strictly at first EOS token (matching InferenceForge accounting hygiene)
        trimmed_ids = []
        for tid in gen_ids:
            if tid in eos_set:
                break
            trimmed_ids.append(tid)

        scores = outputs.scores[: len(trimmed_ids)]
        token_logprobs = []
        token_entropies = []
        for tid, step_logits in zip(trimmed_ids, scores):
            log_probs = torch.log_softmax(step_logits[0].float(), dim=-1)
            probs = torch.exp(log_probs)
            token_logprobs.append(float(log_probs[tid].item()))
            entropy = float(-(probs * log_probs).sum().item())
            token_entropies.append(max(0.0, entropy))

        answer = self.tokenizer.decode(trimmed_ids, skip_special_tokens=True).strip()
        n_tok = len(trimmed_ids)
        if token_logprobs:
            mean_lp: Optional[float] = sum(token_logprobs) / n_tok
            min_lp: Optional[float] = min(token_logprobs)
            var_lp = sum((x - mean_lp) ** 2 for x in token_logprobs) / n_tok
            std_lp: Optional[float] = math.sqrt(var_lp)
            mean_ent: Optional[float] = sum(token_entropies) / n_tok
            max_ent: Optional[float] = max(token_entropies)
        else:
            mean_lp = min_lp = std_lp = mean_ent = max_ent = None

        conf = ModelConfidence(
            mean_logprob=mean_lp,
            min_logprob=min_lp,
            std_logprob=std_lp,
            mean_entropy=mean_ent,
            max_entropy=max_ent,
            n_tokens=n_tok,
            has_refusal_cue=detect_refusal_cue(answer),
        )
        return GenerationResult(
            answer=answer,
            confidence=conf,
            latency_ms=latency_ms,
            model_id=self.model_id,
            is_mock=False,
            prompt_tokens=prompt_len,
            completion_tokens=n_tok,
        )
