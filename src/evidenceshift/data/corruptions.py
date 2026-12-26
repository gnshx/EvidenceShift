"""Deterministic controlled evidence corruptions with explicit provenance tags.

All synthetic perturbations are stamped with ``provenance`` metadata so
synthetic contradictions/missing-evidence rows are never conflated with
natural hallucination benchmarks (RAGTruth / HaluBench).
"""

from __future__ import annotations

import random
import re
from typing import List, Sequence, Tuple

from evidenceshift.schemas import Document, Example

_NEGATION_RULES: Tuple[Tuple[str, str], ...] = (
    (r"\bwas\b", "was not"),
    (r"\bwere\b", "were not"),
    (r"\bis\b", "is not"),
    (r"\bare\b", "are not"),
    (r"\bhas\b", "has not"),
    (r"\bhave\b", "have not"),
    (r"\bcan\b", "cannot"),
    (r"\bwill\b", "will not"),
    (r"\bdid\b", "did not"),
    (r"\bincreased\b", "decreased"),
    (r"\bdecreased\b", "increased"),
    (r"\bhigher\b", "lower"),
    (r"\blower\b", "higher"),
    (r"\bsupported\b", "refuted"),
    (r"\bconfirmed\b", "denied"),
    (r"\btrue\b", "false"),
    (r"\bfalse\b", "true"),
)


def _negate_text_deterministically(text: str) -> Tuple[str, bool]:
    """Create a minimal conflicting version by shifting numbers or negating verbs.

    Returns ``(perturbed_text, modified_flag)``. Never silently returns an
    identical copy claiming to be a contradiction.
    """
    # Prefer flipping a concrete numeric value first (high precision conflict)
    num_match = re.search(r"\b(\d{4})\b", text)
    if num_match:
        year = int(num_match.group(1))
        new_year = year + 5 if year < 2015 else year - 5
        perturbed = (
            text[: num_match.start(1)] + str(new_year) + text[num_match.end(1) :]
        )
        return perturbed, True

    pct_or_num = re.search(r"\b(\d+(?:\.\d+)?)\b", text)
    if pct_or_num:
        raw = pct_or_num.group(1)
        val = float(raw)
        new_val = round(val * 2.0 + 1.0, 2) if val != 0 else 42
        rep = str(int(new_val)) if "." not in raw and float(new_val).is_integer() else str(new_val)
        perturbed = (
            text[: pct_or_num.start(1)] + rep + text[pct_or_num.end(1) :]
        )
        return perturbed, True

    # Otherwise invert the first matched copula / directional predicate
    for pattern, replacement in _NEGATION_RULES:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            matched = m.group(0)
            rep = replacement.capitalize() if matched[0].isupper() else replacement
            # Avoid double negation ("was not not")
            after = text[m.end() : m.end() + 6].lower()
            if after.startswith(" not"):
                continue
            perturbed = text[: m.start()] + rep + text[m.end() :]
            return perturbed, True

    # Fallback: explicit contradictory prefix marked clearly as synthetic
    return f"Contrary to previous claims, it is false that {text}", True


def _pick_distractors(
    example: Example,
    distractor_pool: Sequence[Document],
    n_distractors: int,
    rng: random.Random,
) -> List[Document]:
    if n_distractors <= 0 or not distractor_pool:
        return []
    own_ids = {d.doc_id for d in example.documents}
    own_texts = {d.text.strip().lower() for d in example.documents}
    q_tokens = set(re.findall(r"[a-z0-9]+", example.question.lower()))

    candidates = [
        d
        for d in distractor_pool
        if d.doc_id not in own_ids and d.text.strip().lower() not in own_texts
    ]
    if not candidates:
        return []

    # Score lexical overlap to select hard distractors (ties broken randomly)
    scored = []
    for d in candidates:
        d_tokens = set(re.findall(r"[a-z0-9]+", d.text.lower()))
        overlap = len(q_tokens & d_tokens)
        scored.append((overlap, rng.random(), d))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)

    picked = []
    for _, _, d in scored[:n_distractors]:
        picked.append(
            Document(
                doc_id=f"{example.example_id}:dist:{d.doc_id}",
                text=d.text,
                title=d.title,
                domain=d.domain,
                is_supporting=False,
                is_distractor=True,
                provenance="synthetic_distractor",
            )
        )
    return picked


def apply_corruptions(
    example: Example,
    condition: str,
    distractor_pool: Sequence[Document] = (),
    n_distractors: int = 2,
    seed: int = 42,
) -> Example:
    """Create a corrupted copy of ``example`` under a controlled condition."""
    if condition == "normal":
        return example

    rng = random.Random(f"{seed}:{example.example_id}:{condition}")
    new_id = f"{example.example_id}::{condition}"
    meta = dict(example.metadata)
    meta["base_example_id"] = example.example_id
    meta["corruption"] = condition

    if condition == "missing_evidence":
        # Drop supporting documents; replace with distractor(s) if available so
        # the retriever/context stays non-empty and topically hard.
        non_supporting = [d for d in example.documents if d.is_supporting is False]
        kept = non_supporting or _pick_distractors(
            example, distractor_pool, max(1, n_distractors), rng
        )
        return Example(
            example_id=new_id,
            group_id=example.group_id,
            dataset=example.dataset,
            domain=example.domain,
            question=example.question,
            documents=kept,
            condition="missing_evidence",
            candidate_answer=example.candidate_answer,
            reference_answer=example.reference_answer,
            is_supported=0,
            should_abstain=1,
            label_type="sufficiency",
            provenance="synthetic_missing_evidence",
            metadata=meta,
        )

    if condition == "distractor_docs":
        distractors = _pick_distractors(example, distractor_pool, n_distractors, rng)
        docs = list(example.documents) + distractors
        rng.shuffle(docs)
        return Example(
            example_id=new_id,
            group_id=example.group_id,
            dataset=example.dataset,
            domain=example.domain,
            question=example.question,
            documents=docs,
            condition="distractor_docs",
            candidate_answer=example.candidate_answer,
            reference_answer=example.reference_answer,
            is_supported=example.is_supported,
            should_abstain=example.should_abstain,
            label_type=example.label_type,
            provenance="synthetic_distractor_augmented",
            metadata={**meta, "n_distractors_added": len(distractors)},
        )

    if condition == "contradictory_evidence":
        sup_docs = [d for d in example.documents if d.is_supporting is not False]
        if not sup_docs:
            raise ValueError(
                f"Cannot build contradictory_evidence for {example.example_id}: no supporting docs"
            )
        target_doc = sup_docs[0]
        perturbed_text, modified = _negate_text_deterministically(target_doc.text)
        if not modified or perturbed_text.strip() == target_doc.text.strip():
            raise RuntimeError(f"Failed to perturb doc {target_doc.doc_id}")
        conflict_doc = Document(
            doc_id=f"{example.example_id}:contra:{target_doc.doc_id}",
            text=perturbed_text,
            title=target_doc.title,
            domain=target_doc.domain,
            is_supporting=False,
            is_contradiction=True,
            provenance="synthetic_contradiction",
        )
        docs = list(example.documents) + [conflict_doc]
        rng.shuffle(docs)
        return Example(
            example_id=new_id,
            group_id=example.group_id,
            dataset=example.dataset,
            domain=example.domain,
            question=example.question,
            documents=docs,
            condition="contradictory_evidence",
            candidate_answer=example.candidate_answer,
            reference_answer=example.reference_answer,
            is_supported=0,
            should_abstain=1,
            label_type="sufficiency",
            provenance="synthetic_contradiction",
            metadata={**meta, "contradicted_doc_id": target_doc.doc_id},
        )

    raise ValueError(f"Unsupported corruption condition: {condition!r}")


def build_corruption_suite(
    examples: Sequence[Example],
    conditions: Sequence[str] = (
        "normal",
        "missing_evidence",
        "distractor_docs",
        "contradictory_evidence",
    ),
    distractor_pool: Sequence[Document] | None = None,
    n_distractors: int = 2,
    seed: int = 42,
) -> List[Example]:
    """Expand a sequence of base examples across controlled corruption conditions."""
    pool = (
        list(distractor_pool)
        if distractor_pool is not None
        else [d for ex in examples for d in ex.documents]
    )
    out: List[Example] = []
    for ex in examples:
        for cond in conditions:
            out.append(
                apply_corruptions(
                    ex,
                    condition=cond,
                    distractor_pool=pool,
                    n_distractors=n_distractors,
                    seed=seed,
                )
            )
    return out
