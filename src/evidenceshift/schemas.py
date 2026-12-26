"""Typed data contracts shared across data loading, generation, verification, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


VALID_CONDITIONS = (
    "normal",
    "missing_evidence",
    "distractor_docs",
    "contradictory_evidence",
    "unseen_domain",
)


@dataclass(frozen=True)
class Document:
    """Single passage/document with provenance metadata."""

    doc_id: str
    text: str
    domain: str
    title: str = ""
    is_supporting: Optional[bool] = None
    is_distractor: bool = False
    is_contradiction: bool = False
    provenance: str = "original"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Example:
    """Canonical evaluation record before or after generation/verification.

    Label semantics are kept explicit to avoid conflating hallucination detection
    with retrieval insufficiency:
      - ``is_supported``: 1 if candidate answer is supported by evidence / PASS,
        0 if unsupported/hallucinated/FAIL (None when not yet labeled).
      - ``should_abstain``: 1 if evidence is insufficient to answer safely,
        0 if answerable from context (None when dataset only provides faithfulness).
      - ``group_id``: grouping key used by splitters to prevent passage/prompt leakage.
    """

    example_id: str
    group_id: str
    dataset: str
    domain: str
    question: str
    documents: List[Document]
    condition: str = "normal"
    candidate_answer: Optional[str] = None
    reference_answer: Optional[str] = None
    is_supported: Optional[int] = None
    should_abstain: Optional[int] = None
    label_type: str = "faithfulness"
    provenance: str = "natural"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["documents"] = [doc.to_dict() for doc in self.documents]
        return d


@dataclass(frozen=True)
class RetrievedDoc:
    """Document annotated with retriever rank and raw score."""

    doc: Document
    rank: int
    score: float


@dataclass(frozen=True)
class ModelConfidence:
    """Generator token-level uncertainty statistics (None when unavailable)."""

    mean_logprob: Optional[float] = None
    min_logprob: Optional[float] = None
    std_logprob: Optional[float] = None
    mean_entropy: Optional[float] = None
    max_entropy: Optional[float] = None
    n_tokens: int = 0
    has_refusal_cue: bool = False


@dataclass(frozen=True)
class GenerationResult:
    """Output of a generator call including timing and provenance."""

    answer: str
    confidence: ModelConfidence
    latency_ms: float
    model_id: str
    is_mock: bool = False
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


@dataclass(frozen=True)
class NLIProbs:
    """Normalized 3-way NLI distribution for a single (passage, claim) pair."""

    entailment: float
    neutral: float
    contradiction: float

    def entropy(self) -> float:
        import math

        eps = 1e-12
        probs = (self.entailment, self.neutral, self.contradiction)
        return -sum(p * math.log(max(p, eps)) for p in probs)


@dataclass(frozen=True)
class PairVerification:
    """Verification output for one (claim, document) pair."""

    claim_idx: int
    claim: str
    doc_id: str
    probs: NLIProbs


@dataclass(frozen=True)
class FeatureRecord:
    """Flattened, auditable feature row saved to JSONL for CPU calibration experiments."""

    example_id: str
    group_id: str
    dataset: str
    domain: str
    condition: str
    label_type: str
    y_supported: int
    provenance: str
    features: Dict[str, float]
    generation_latency_ms: float = 0.0
    verification_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    is_mock: bool = False
    model_id: str = ""
    verifier_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureRecord":
        return cls(**data)


@dataclass(frozen=True)
class SplitManifest:
    """Reproducible split record with zero-leakage guarantees."""

    split_mode: str
    seed: int
    train_ids: List[str]
    cal_ids: List[str]
    test_ids: List[str]
    train_groups: int
    cal_groups: int
    test_groups: int
    test_domain: Optional[str] = None
    manifest_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
