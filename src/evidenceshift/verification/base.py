"""Abstract NLI verifier interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence, Tuple

from evidenceshift.schemas import NLIProbs


class NLIVerifier(ABC):
    """Evaluates (premise, hypothesis) pairs into normalized (entail, neutral, contradict)."""

    model_id: str

    @abstractmethod
    def predict_batch(self, pairs: Sequence[Tuple[str, str]]) -> Sequence[NLIProbs]:
        """Return 3-way probabilities aligned 1:1 with input ``(premise, hypothesis)`` pairs."""
