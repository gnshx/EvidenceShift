"""Tests for chunked NLI windowing, Q+A hypothesis formatting, and answer grading."""

from evidenceshift.grading import grade_candidate_answer, numeric_match, token_f1, unwrap_reference_answer
from evidenceshift.schemas import Document, NLIProbs, RetrievedDoc
from evidenceshift.verification.base import NLIVerifier
from evidenceshift.verification.features import extract_evidence_features, format_claim_hypothesis
from evidenceshift.verification.hf_nli import aggregate_chunk_probs, build_token_chunks


def test_build_token_chunks_short_and_long_even_coverage() -> None:
    short = list(range(50))
    assert build_token_chunks(short, window_size=100) == [short]

    long_ids = list(range(2000))
    chunks = build_token_chunks(long_ids, window_size=200, stride=50, max_chunks=5)
    assert len(chunks) == 5
    # First chunk covers start, last chunk covers very end
    assert chunks[0][0] == 0
    assert chunks[-1][-1] == 1999


def test_aggregate_chunk_probs_surfaces_contradiction_over_neutral() -> None:
    probs = [
        NLIProbs(0.05, 0.90, 0.05),
        NLIProbs(0.10, 0.15, 0.75),
        NLIProbs(0.20, 0.70, 0.10),
    ]
    agg = aggregate_chunk_probs(probs)
    assert agg.contradiction == 0.75

    ent_probs = [
        NLIProbs(0.05, 0.90, 0.05),
        NLIProbs(0.85, 0.10, 0.05),
    ]
    assert aggregate_chunk_probs(ent_probs).entailment == 0.85


class _CaptureVerifier(NLIVerifier):
    model_id = "capture"

    def __init__(self):
        self.seen = []

    def predict_batch(self, pairs):
        self.seen.extend(pairs)
        return [NLIProbs(0.8, 0.1, 0.1) for _ in pairs]


def test_question_conditioned_hypothesis_formats_terse_answer() -> None:
    assert format_claim_hypothesis("What is margin?", "3.9%", True) == "Question: What is margin?\nAnswer: 3.9%"
    assert format_claim_hypothesis("What is margin?", "3.9%", False) == "3.9%"

    v = _CaptureVerifier()
    extract_evidence_features(
        question="What was FY23 margin?",
        answer="3.9%",
        retrieved=[RetrievedDoc(Document("d1", "FY23 margin was 3.9%.", "fin"), rank=0, score=2.0)],
        verifier=v,
        question_conditioned_hypothesis=True,
    )
    assert v.seen[0][1] == "Question: What was FY23 margin?\nAnswer: 3.9%"


def test_grading_handles_numbers_drop_arrays_and_refusals() -> None:
    assert unwrap_reference_answer("['90.9', '90.9']") == "90.9"
    assert numeric_match("The margin was 3.9%", "3.9%") is True
    assert numeric_match("It rose to $12.50 per share", "$12.50") is True
    assert numeric_match("The margin was 5.1%", "3.9%") is False
    assert numeric_match("Yes, treatment helped patients", "Yes, effective") is None
    assert token_f1("Christopher Nolan", "christopher nolan") == 1.0

    ref_res = grade_candidate_answer("INSUFFICIENT_EVIDENCE", "3.9%", has_refusal_cue=True)
    assert ref_res["is_refusal"] is True
    assert ref_res["is_correct"] == 0

    ok_res = grade_candidate_answer("Acme reported $12.50 EPS.", "$12.50", has_refusal_cue=False)
    assert ok_res["is_correct"] == 1


def test_detect_refusal_cue_matches_underscore_token() -> None:
    from evidenceshift.generation.base import detect_refusal_cue

    assert detect_refusal_cue("INSUFFICIENT_EVIDENCE") is True
    assert detect_refusal_cue("INSUFFICIENT_Evidence") is True
    assert detect_refusal_cue("insufficient evidence in context") is True
    assert detect_refusal_cue("The margin was 3.9%.") is False


def test_should_use_qa_hypothesis_routing() -> None:
    from evidenceshift.verification.features import should_use_qa_hypothesis

    assert should_use_qa_hypothesis("What was FY23 margin?", "3.9%") is True
    assert should_use_qa_hypothesis("Who won?", "Paris") is True
    assert should_use_qa_hypothesis("What values?", "['90.9', '90.9']") is False
    long_conclusion = "Yes, the intervention significantly reduced hospital readmission rates across elderly patients over twelve months."
    assert should_use_qa_hypothesis("Did it help?", long_conclusion) is False
