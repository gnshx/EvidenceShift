"""Loader for AllenAI SciFact (real scientific abstracts with SUPPORT / CONTRADICT / NOINFO)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

from evidenceshift.schemas import Document, Example


def _derive_scifact_label(evidence: Dict[str, List[Dict[str, object]]]) -> str:
    """Collapse per-document rationales into exact 3-way scientific label."""
    labels = {
        str(entry.get("label", "")).upper()
        for entries in (evidence or {}).values()
        for entry in entries
    }
    if "CONTRADICT" in labels:
        return "CONTRADICT"
    if "SUPPORT" in labels:
        return "SUPPORT"
    return "NOINFO"


def load_scifact_corpus(corpus_path: str | Path) -> Dict[str, Document]:
    """Load ``corpus.jsonl`` into ``{doc_id: Document}``."""
    p = Path(corpus_path)
    if not p.exists():
        raise FileNotFoundError(f"SciFact corpus not found: {p}")
    docs: Dict[str, Document] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            did = str(row["doc_id"])
            title = str(row.get("title", "")).strip()
            abs_sents = row.get("abstract") or []
            body = " ".join(str(s).strip() for s in abs_sents if str(s).strip())
            full_text = f"{title}. {body}".strip() if title else body
            docs[did] = Document(
                doc_id=f"scifact:{did}",
                text=full_text,
                title=title,
                domain="scifact",
                is_supporting=None,
                provenance="scifact_corpus",
            )
    return docs


def load_scifact_claims(
    claims_path: str | Path,
    split_name: str,
) -> Tuple[List[Example], Dict[str, int]]:
    """Load SciFact labeled claims (``claims_train.jsonl`` or ``claims_dev.jsonl``).

    ``is_supported = 1`` iff ``SUPPORT`` (and not ``CONTRADICT``);
    ``should_abstain = 1`` iff ``NOINFO`` or ``CONTRADICT``.
    """
    p = Path(claims_path)
    if not p.exists():
        raise FileNotFoundError(f"SciFact claims not found: {p}")
    examples: List[Example] = []
    counts = {"SUPPORT": 0, "CONTRADICT": 0, "NOINFO": 0}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            claim = str(row["claim"]).strip()
            evidence = row.get("evidence") or {}
            label_3way = _derive_scifact_label(evidence)
            counts[label_3way] += 1
            cid = str(row["id"])
            gold_doc_ids = sorted(f"scifact:{k}" for k in evidence.keys())
            examples.append(
                Example(
                    example_id=f"scifact:{split_name}:{cid}",
                    group_id=f"scifact:{split_name}:{cid}",
                    dataset="scifact",
                    domain="scifact",
                    question=f"Is the following scientific claim supported by the literature? {claim}",
                    documents=[],  # Populated via open-corpus BM25 over all 5,183 abstracts
                    condition="normal",
                    candidate_answer=claim,
                    is_supported=1 if label_3way == "SUPPORT" else 0,
                    should_abstain=0 if label_3way == "SUPPORT" else 1,
                    label_type="sufficiency",
                    provenance="scifact_expert",
                    metadata={
                        "scifact_split": split_name,
                        "scifact_label": label_3way,
                        "gold_doc_ids": gold_doc_ids,
                        "cited_doc_ids": [f"scifact:{x}" for x in row.get("cited_doc_ids") or []],
                    },
                )
            )
    return examples, {"total": len(examples), **counts}
