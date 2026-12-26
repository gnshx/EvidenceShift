"""Tests for claim splitting, dynamic NLI label resolution, and 5-block features."""

import pytest

from evidenceshift.schemas import Document, ModelConfidence, NLIProbs, RetrievedDoc
from evidenceshift.verification.base import NLIVerifier
from evidenceshift.verification.claims import split_claims
from evidenceshift.verification.features import extract_evidence_features
from evidenceshift.verification.hf_nli import resolve_nli_label_indices


class _RuleMockVerifier(NLIVerifier):
    model_id = "mock-nli"

    def predict_batch(self, pairs):
        out = []
        for premise, hyp in pairs:
            if "not" in premise.lower() and "not" not in hyp.lower():
                out.append(NLIProbs(entailment=0.05, neutral=0.10, contradiction=0.85))
            elif any(w in premise.lower() for w in hyp.lower().split() if len(w) > 4):
                out.append(NLIProbs(entailment=0.85, neutral=0.10, contradiction=0.05))
            else:
                out.append(NLIProbs(entailment=0.10, neutral=0.80, contradiction=0.10))
        return out


def test_split_claims_preserves_abbreviations_and_short_answers() -> None:
    claims = split_claims("Dr. Smith joined Acme in 2020. Revenue doubled in 2021.")
    assert len(claims) == 2
    assert claims[0].startswith("Dr. Smith")
    assert split_claims("Paris") == ["Paris"]
    assert split_claims("") == []


def test_resolve_nli_label_indices_handles_both_orders() -> None:
    assert resolve_nli_label_indices({0: "entailment", 1: "neutral", 2: "contradiction"}) == {
        "entailment": 0, "neutral": 1, "contradiction": 2
    }
    assert resolve_nli_label_indices({0: "contradiction", 1: "entailment", 2: "neutral"}) == {
        "contradiction": 0, "entailment": 1, "neutral": 2
    }
    with pytest.raises(ValueError, match="Could not resolve"):
        resolve_nli_label_indices({0: "positive", 1: "negative"})


def test_extract_features_detects_cross_doc_contradiction_and_missing_docs() -> None:
    verifier = _RuleMockVerifier()
    retrieved = [
        RetrievedDoc(Document("d1", "Acme revenue increased in 2021.", "fin"), rank=0, score=2.1),
        RetrievedDoc(Document("d2", "Acme revenue did not increase in 2021.", "fin"), rank=1, score=1.9),
    ]
    feats, traces = extract_evidence_features(
        question="Did Acme revenue increase?",
        answer="Acme revenue increased.",
        retrieved=retrieved,
        verifier=verifier,
        model_confidence=ModelConfidence(has_refusal_cue=False),
    )
    assert len(traces) == 2
    assert feats["claim_entail_mean"] > 0.7
    assert feats["claim_contra_max"] > 0.7
    assert feats["cross_doc_contra_max"] > 0.7
    assert feats["has_gen_confidence"] == 0.0

    empty_feats, empty_traces = extract_evidence_features(
        question="Anything?",
        answer="Some claim.",
        retrieved=[],
        verifier=verifier,
    )
    assert empty_traces == []
    assert empty_feats["ret_empty"] == 1.0
    assert empty_feats["claim_neutral_mean"] == 1.0
