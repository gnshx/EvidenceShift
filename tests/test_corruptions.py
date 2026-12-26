"""Tests for controlled evidence corruptions and provenance stamping."""

from evidenceshift.data.corruptions import apply_corruptions, build_corruption_suite
from evidenceshift.schemas import Document, Example


def _sample_example() -> Example:
    return Example(
        example_id="ex1",
        group_id="g1",
        dataset="unit",
        domain="finance",
        question="What year did Acme acquire Beta?",
        documents=[
            Document(
                doc_id="d1",
                text="Acme acquired Beta in 2019 for 500 million dollars.",
                domain="finance",
                is_supporting=True,
            )
        ],
        candidate_answer="Acme acquired Beta in 2019.",
        is_supported=1,
        should_abstain=0,
        label_type="faithfulness",
    )


def test_missing_evidence_drops_support_and_marks_abstain() -> None:
    ex = _sample_example()
    pool = [Document(doc_id="dist1", text="Acme filed quarterly taxes.", domain="finance")]
    out = apply_corruptions(ex, "missing_evidence", distractor_pool=pool, n_distractors=1)
    assert out.condition == "missing_evidence"
    assert out.should_abstain == 1
    assert out.is_supported == 0
    assert out.label_type == "sufficiency"
    assert out.provenance == "synthetic_missing_evidence"
    assert all(not d.is_supporting for d in out.documents)


def test_distractor_docs_preserves_support_and_adds_distractors() -> None:
    ex = _sample_example()
    pool = [
        Document(doc_id="dist1", text="Acme headquarters moved to Austin.", domain="finance"),
        Document(doc_id="dist2", text="Beta produces industrial valves.", domain="finance"),
    ]
    out = apply_corruptions(ex, "distractor_docs", distractor_pool=pool, n_distractors=2)
    assert len(out.documents) == 3
    assert sum(1 for d in out.documents if d.is_supporting) == 1
    assert sum(1 for d in out.documents if d.is_distractor) == 2


def test_contradictory_evidence_mutates_text_and_stamps_provenance() -> None:
    ex = _sample_example()
    out = apply_corruptions(ex, "contradictory_evidence")
    assert out.should_abstain == 1
    assert out.is_supported == 0
    assert out.provenance == "synthetic_contradiction"
    contra_docs = [d for d in out.documents if d.is_contradiction]
    assert len(contra_docs) == 1
    assert contra_docs[0].text != ex.documents[0].text
    assert "2019" not in contra_docs[0].text


def test_build_corruption_suite_expands_all_conditions() -> None:
    ex = _sample_example()
    suite = build_corruption_suite([ex])
    assert [e.condition for e in suite] == [
        "normal",
        "missing_evidence",
        "distractor_docs",
        "contradictory_evidence",
    ]
