"""Tests for HaluBench and RAGTruth loaders and label policy handling."""

import json
from pathlib import Path

import pandas as pd
import pytest

from evidenceshift.data.halubench import parse_halubench_df
from evidenceshift.data.ragtruth import load_ragtruth


def test_parse_halubench_df_maps_labels_and_groups_passages() -> None:
    df = pd.DataFrame(
        [
            {"id": "1", "passage": "Alpha revenue rose 10%.", "question": "Q1", "answer": "Rose 10%.", "label": "PASS", "source_ds": "FinanceBench"},
            {"id": "2", "passage": "Alpha  revenue rose 10%.", "question": "Q2", "answer": "Fell 50%.", "label": "FAIL", "source_ds": "FinanceBench"},
            {"id": "3", "passage": "Drug X lowered fever.", "question": "Q3", "answer": "Lowered fever.", "label": "PASS", "source_ds": "pubmedQA"},
            {"id": "4", "passage": "Drug Y failed trial.", "question": "Q4", "answer": "Succeeded.", "label": "FAIL", "source_ds": "pubmedQA"},
        ]
    )
    exs, stats = parse_halubench_df(df)
    assert stats["kept_examples"] == 4
    assert exs[0].is_supported == 1
    assert exs[1].is_supported == 0
    assert exs[0].should_abstain is None
    assert exs[0].label_type == "faithfulness"
    # Whitespace-normalized duplicate passage gets identical group_id
    assert exs[0].group_id == exs[1].group_id


def test_parse_halubench_df_rejects_bad_label() -> None:
    df = pd.DataFrame(
        [{"id": "1", "passage": "P", "question": "Q", "answer": "A", "label": "MAYBE", "source_ds": "DROP"}]
    )
    with pytest.raises(ValueError, match="Unexpected HaluBench label"):
        parse_halubench_df(df)


def test_load_ragtruth_quality_and_implicit_true_policies(tmp_path: Path) -> None:
    src_file = tmp_path / "source_info.jsonl"
    resp_file = tmp_path / "response.jsonl"

    sources = [
        {"source_id": "s1", "task_type": "Summary", "source": "CNN/DM", "source_info": "Anne Frank died in 1945.", "prompt": "Summarize"},
        {"source_id": "s2", "task_type": "QA", "source": "MS MARCO", "source_info": {"question": "Who?", "passages": "P1 text.\n\nP2 text."}, "prompt": "Answer"},
        {"source_id": "s3", "task_type": "Data2txt", "source": "Yelp", "source_info": {"name": "Cafe", "stars": 4}, "prompt": "Write review"},
    ]
    responses = [
        {"id": "r1", "source_id": "s1", "model": "gpt-4", "temperature": 0.7, "labels": [], "split": "train", "quality": "good", "response": "Anne Frank died in 1945."},
        # implicit_true only span
        {"id": "r2", "source_id": "s1", "model": "llama", "temperature": 0.7, "labels": [{"text": "diarist", "start": 0, "end": 7, "label_type": "Subtle Baseless Info", "implicit_true": True, "due_to_null": False, "meta": ""}], "split": "train", "quality": "good", "response": "Diarist Anne Frank died."},
        # bad quality should be dropped by default
        {"id": "r3", "source_id": "s2", "model": "mistral", "temperature": 0.7, "labels": [], "split": "test", "quality": "truncated", "response": "Cut off..."},
        # data2txt valid response
        {"id": "r4", "source_id": "s3", "model": "gpt-4", "temperature": 0.0, "labels": [{"text": "5 stars", "start": 0, "end": 7, "label_type": "Evident Conflict", "implicit_true": False, "due_to_null": False, "meta": ""}], "split": "test", "quality": "good", "response": "5 stars cafe."},
    ]
    src_file.write_text("\n".join(json.dumps(x) for x in sources), encoding="utf-8")
    resp_file.write_text("\n".join(json.dumps(x) for x in responses), encoding="utf-8")

    strict_exs, strict_stats = load_ragtruth(
        src_file, resp_file, exclude_bad_quality=True, count_implicit_true_as_unsupported=True
    )
    assert strict_stats["dropped_bad_quality"] == 1
    assert strict_stats["implicit_true_only_count"] == 1
    by_id = {e.example_id: e for e in strict_exs}
    assert by_id["ragtruth:r1"].is_supported == 1
    assert by_id["ragtruth:r2"].is_supported == 0
    assert by_id["ragtruth:r4"].is_supported == 0
    assert by_id["ragtruth:r1"].group_id == by_id["ragtruth:r2"].group_id

    relaxed_exs, _ = load_ragtruth(
        src_file, resp_file, exclude_bad_quality=True, count_implicit_true_as_unsupported=False
    )
    by_id_rel = {e.example_id: e for e in relaxed_exs}
    assert by_id_rel["ragtruth:r2"].is_supported == 1
