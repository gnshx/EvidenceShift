"""Deterministic lightweight claim splitter (zero LLM-judge cost)."""

from __future__ import annotations

import re
from typing import List

# Split on sentence punctuation without breaking common abbreviations or decimals.
_ABBREV_RE = re.compile(
    r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No|Inc|Ltd|Corp)\.$",
    flags=re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WHITESPACE_RE = re.compile(r"\s+")


def split_claims(text: str, max_claims: int = 12, min_chars: int = 8) -> List[str]:
    """Split a candidate answer into atomic-like sentence claims.

    Deterministic and auditable; known limitations (e.g., compound clauses joined
    by semicolons or 'and' inside long sentences) should be audited in Week 2.
    """
    cleaned = _WHITESPACE_RE.sub(" ", (text or "").strip())
    if not cleaned:
        return []

    raw_parts = _SENT_SPLIT_RE.split(cleaned)
    merged: List[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if merged and _ABBREV_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)

    # Also split long semicolon-separated independent clauses when present
    claims: List[str] = []
    for sent in merged:
        if len(sent) > 120 and ";" in sent:
            sub = [c.strip() for c in sent.split(";") if len(c.strip()) >= min_chars]
            claims.extend(sub if sub else [sent])
        else:
            claims.append(sent)

    filtered = [c for c in claims if len(c) >= min_chars]
    if not filtered:
        # Short factual answers (e.g., "42", "Paris", "Yes") remain a single claim
        return [cleaned]
    return filtered[:max_claims]
