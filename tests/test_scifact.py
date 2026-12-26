"""Unit tests for AllenAI SciFact loader and 3-way label mapping."""

import json
from pathlib import Path

from evidenceshift.data.scifact import load_scifact_claims, load_scifact_corpus


def test_scifact_corpus_and_three_way_labels(tmp_path: Path) -> None:
    corpus_file = tmp_path / "corpus.jsonl"
    claims_file = tmp_path / "claims_dev.jsonl"

    corpus_file.write_text(
        json.dumps({"doc_id": 10, "title": "Study A", "abstract": ["Line one.", "Line two."]}) + "\n",
        encoding="utf-8",
    )
    claims = [
        {"id": 1, "claim": "Supported claim.", "evidence": {"10": [{"sentences": [0], "label": "SUPPORT"}]}, "cited_doc_ids": [10]},
        {"id": 2, "claim": "Contradicted claim.", "evidence": {"10": [{"sentences": [1], "label": "CONTRADICT"}]}, "cited_doc_ids": [10]},
        {"id": 3, "claim": "Mixed claim.", "evidence": {"10": [{"sentences": [0], "label": "SUPPORT"}, {"sentences": [1], "label": "CONTRADICT"}]}, "cited_doc_ids": [10]},
        {"id": 4, "claim": "No info claim.", "evidence": {}, "cited_doc_ids": [10]},
    ]
    claims_file.write_text("\n".join(json.dumps(c) for c in claims), encoding="utf-8")

    corpus = load_scifact_corpus(corpus_file)
    assert corpus["10"].text == "Study A. Line one. Line two."

    exs, stats = load_scifact_claims(claims_file, "dev")
    assert stats == {"total": 4, "SUPPORT": 1, "CONTRADICT": 2, "NOINFO": 1}
    assert [e.is_supported for e in exs] == [1, 0, 0, 0]
    assert [e.should_abstain for e in exs] == [0, 1, 1, 1]
    assert [e.metadata["scifact_label"] for e in exs] == ["SUPPORT", "CONTRADICT", "CONTRADICT", "NOINFO"]
