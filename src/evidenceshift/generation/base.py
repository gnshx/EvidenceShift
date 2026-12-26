"""Abstract generator protocol and refusal cue helper."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Sequence

from evidenceshift.schemas import Document, GenerationResult

_REFUSAL_PATTERNS = (
    r"\binsufficient[_\s]+evidence\b",
    r"\bnot enough (?:information|evidence|context)\b",
    r"\bcannot (?:answer|determine|verify|confirm|conclude)\b",
    r"\bunable to (?:answer|determine|verify|confirm)\b",
    r"\bdo(?:es)? not (?:contain|provide|mention|state|specify)\b",
    r"\bi don'?t know\b",
    r"\bno (?:information|evidence|mention)\b",
    r"\bcontradictory\b",
    r"\bconflicting (?:information|evidence|sources|statements)\b",
)
_REFUSAL_RE = re.compile("|".join(_REFUSAL_PATTERNS), flags=re.IGNORECASE)


def detect_refusal_cue(text: str) -> bool:
    """Return True if generated text expresses explicit abstention or conflict refusal."""
    return bool(_REFUSAL_RE.search(text or ""))


class Generator(ABC):
    """Interface for RAG answer generators."""

    model_id: str

    @abstractmethod
    def generate(self, question: str, documents: Sequence[Document]) -> GenerationResult:
        """Generate a candidate answer and token-level confidence summary."""
