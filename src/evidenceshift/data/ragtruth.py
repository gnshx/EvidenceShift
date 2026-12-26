"""Loader for ParticleMedia/RAGTruth JSONL files with explicit quality & implicit_true policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evidenceshift.schemas import Document, Example

REQUIRED_SOURCE_KEYS = {"source_id", "task_type", "source", "source_info", "prompt"}
REQUIRED_RESPONSE_KEYS = {
    "id",
    "source_id",
    "model",
    "temperature",
    "labels",
    "split",
    "quality",
    "response",
}


def _extract_question_and_docs(source_row: Dict[str, Any]) -> Tuple[str, List[Document]]:
    source_id = str(source_row["source_id"])
    task_type = str(source_row["task_type"])
    domain = f"{task_type}:{source_row.get('source', 'unknown')}"
    info = source_row["source_info"]

    if isinstance(info, str):
        # Summary task stores raw document string
        question = f"Summarize the following {task_type.lower()} source text accurately."
        docs = [
            Document(
                doc_id=f"ragtruth:{source_id}:d0",
                text=info.strip(),
                domain=domain,
                is_supporting=True,
                provenance="ragtruth_source",
            )
        ]
        return question, docs

    if isinstance(info, dict):
        question = str(info.get("question", "")).strip() or (
            f"Generate faithful text for task {task_type}."
        )
        # QA uses "passages"; Data2txt stores structured dict fields
        if "passages" in info and isinstance(info["passages"], str):
            raw_chunks = [
                c.strip() for c in info["passages"].split("\n\n") if c.strip()
            ]
            if not raw_chunks:
                raw_chunks = [info["passages"].strip()]
            docs = [
                Document(
                    doc_id=f"ragtruth:{source_id}:d{i}",
                    text=chunk,
                    domain=domain,
                    is_supporting=True,
                    provenance="ragtruth_source",
                )
                for i, chunk in enumerate(raw_chunks)
            ]
        elif "passages" in info and isinstance(info["passages"], list):
            docs = [
                Document(
                    doc_id=f"ragtruth:{source_id}:d{i}",
                    text=str(chunk).strip(),
                    domain=domain,
                    is_supporting=True,
                    provenance="ragtruth_source",
                )
                for i, chunk in enumerate(info["passages"])
                if str(chunk).strip()
            ]
        else:
            # Data2txt: serialize structured business record deterministically
            serialized = json.dumps(info, ensure_ascii=False, sort_keys=True)
            docs = [
                Document(
                    doc_id=f"ragtruth:{source_id}:d0",
                    text=serialized,
                    domain=domain,
                    is_supporting=True,
                    provenance="ragtruth_source",
                )
            ]
        return question, docs

    raise ValueError(
        f"Unsupported source_info type for source_id={source_id}: {type(info)}"
    )


def _label_response(
    labels: List[Dict[str, Any]],
    count_implicit_true_as_unsupported: bool,
) -> Tuple[int, List[str]]:
    effective = []
    label_types = []
    for span in labels:
        is_implicit_true = bool(span.get("implicit_true", False))
        if is_implicit_true and not count_implicit_true_as_unsupported:
            continue
        effective.append(span)
        label_types.append(str(span.get("label_type", "unknown")))
    is_supported = 1 if len(effective) == 0 else 0
    return is_supported, label_types


def load_ragtruth(
    source_info_path: str | Path,
    response_path: str | Path,
    task_types: Optional[List[str]] = None,
    split_filter: Optional[str] = None,
    exclude_bad_quality: bool = True,
    count_implicit_true_as_unsupported: bool = True,
) -> Tuple[List[Example], Dict[str, int]]:
    """Load RAGTruth source + response JSONL into canonical ``Example`` objects.

    Preserves ``group_id = f"ragtruth:{source_id}"`` so multiple LLM responses
    for the same passage never leak across train/cal/test splits.
    """
    src_path = Path(source_info_path)
    resp_path = Path(response_path)
    if not src_path.exists():
        raise FileNotFoundError(f"RAGTruth source_info not found: {src_path}")
    if not resp_path.exists():
        raise FileNotFoundError(f"RAGTruth response not found: {resp_path}")

    sources: Dict[str, Dict[str, Any]] = {}
    with src_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = REQUIRED_SOURCE_KEYS - set(row.keys())
            if missing:
                raise ValueError(
                    f"{src_path}:{line_no} missing keys: {sorted(missing)}"
                )
            sources[str(row["source_id"])] = row

    allowed_tasks = set(task_types) if task_types is not None else None
    stats: Dict[str, int] = {
        "sources_loaded": len(sources),
        "responses_seen": 0,
        "dropped_missing_source": 0,
        "dropped_task_filter": 0,
        "dropped_split_filter": 0,
        "dropped_bad_quality": 0,
        "dropped_empty_response": 0,
        "implicit_true_only_count": 0,
        "kept_examples": 0,
    }

    examples: List[Example] = []
    with resp_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = REQUIRED_RESPONSE_KEYS - set(row.keys())
            if missing:
                raise ValueError(
                    f"{resp_path}:{line_no} missing keys: {sorted(missing)}"
                )
            stats["responses_seen"] += 1

            sid = str(row["source_id"])
            if sid not in sources:
                stats["dropped_missing_source"] += 1
                continue
            src = sources[sid]

            if allowed_tasks is not None and src["task_type"] not in allowed_tasks:
                stats["dropped_task_filter"] += 1
                continue

            if split_filter is not None and row["split"] != split_filter:
                stats["dropped_split_filter"] += 1
                continue

            quality = str(row.get("quality", "")).strip()
            if exclude_bad_quality and quality != "good":
                stats["dropped_bad_quality"] += 1
                continue

            response_text = str(row.get("response", "")).strip()
            if not response_text:
                stats["dropped_empty_response"] += 1
                continue

            raw_labels = row.get("labels") or []
            implicit_true_only = bool(
                raw_labels and all(bool(s.get("implicit_true", False)) for s in raw_labels)
            )
            if implicit_true_only:
                stats["implicit_true_only_count"] += 1

            is_supported, label_types = _label_response(
                raw_labels,
                count_implicit_true_as_unsupported=count_implicit_true_as_unsupported,
            )
            n_non_implicit = sum(
                1 for s in raw_labels if not bool(s.get("implicit_true", False))
            )
            question, docs = _extract_question_and_docs(src)
            domain = str(src["task_type"])

            examples.append(
                Example(
                    example_id=f"ragtruth:{row['id']}",
                    group_id=f"ragtruth:{sid}",
                    dataset="ragtruth",
                    domain=domain,
                    question=question,
                    documents=docs,
                    condition="normal",
                    candidate_answer=response_text,
                    is_supported=is_supported,
                    should_abstain=None,  # span faithfulness, not retrieval insufficiency
                    label_type="faithfulness",
                    provenance="natural",
                    metadata={
                        "source_id": sid,
                        "task_type": src["task_type"],
                        "source": src.get("source", ""),
                        "model": row["model"],
                        "temperature": row["temperature"],
                        "official_split": row["split"],
                        "quality": quality,
                        "n_spans": len(raw_labels),
                        "n_non_implicit_spans": n_non_implicit,
                        "implicit_true_only": implicit_true_only,
                        "label_types": sorted(set(label_types)),
                        "count_implicit_true_as_unsupported": count_implicit_true_as_unsupported,
                    },
                )
            )

    stats["kept_examples"] = len(examples)
    return examples, stats
