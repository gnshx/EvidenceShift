"""Unit tests for natural-conflict loaders (WikiContradict & FaithEval-inconsistent)."""

from __future__ import annotations

import csv
from pathlib import Path

from evidenceshift.data.natural_conflicts import load_wikicontradict, split_faitheval_documents


def test_split_faitheval_documents_inline_marker() -> None:
    raw = "Document: First passage here. Document: Second passage with Hulu instead of Sky."
    docs = split_faitheval_documents(raw)
    assert len(docs) == 2
    assert docs[0] == "First passage here."
    assert docs[1] == "Second passage with Hulu instead of Sky."


def test_load_wikicontradict_separates_same_and_diff_passages(tmp_path: Path) -> None:
    csv_path = tmp_path / "wc.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "question_ID", "question", "context1", "context2",
                "answer1", "answer2", "contradictType", "samepassage", "WikipediaArticleTitle",
            ],
        )
        w.writeheader()
        w.writerow({
            "question_ID": "1",
            "question": "When did X happen?",
            "context1": "X happened in 1990.",
            "context2": "X occurred in 1994.",
            "answer1": "1990",
            "answer2": "1994",
            "contradictType": "Explicit",
            "samepassage": "Different",
            "WikipediaArticleTitle": "Article A",
        })
        w.writerow({
            "question_ID": "2",
            "question": "Who led Y?",
            "context1": "Same text containing both 1911 and 1890s.",
            "context2": "Same text containing both 1911 and 1890s.",
            "answer1": "1911",
            "answer2": "1890s",
            "contradictType": "Implicit (reasoning required)",
            "samepassage": "Same",
            "WikipediaArticleTitle": "Article B",
        })
        # Guard: even if samepassage flag says Different, identical text is treated as same_passage
        w.writerow({
            "question_ID": "3",
            "question": "Dup?",
            "context1": "Identical paragraph.",
            "context2": "Identical paragraph.",
            "answer1": "Yes",
            "answer2": "No",
            "contradictType": "Explicit",
            "samepassage": "Different",
            "WikipediaArticleTitle": "Article C",
        })

    pairs, counts = load_wikicontradict(csv_path)
    assert counts["total"] == 3
    assert counts["diff_passage"] == 1
    assert counts["same_passage"] == 2
    assert counts["explicit"] == 2
    assert counts["implicit"] == 1
    assert pairs[0].is_same_passage is False
    assert pairs[1].is_same_passage is True
    assert pairs[2].is_same_passage is True
