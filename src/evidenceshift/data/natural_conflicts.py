"""Loaders for naturally occurring and entity-substituted multi-document conflicts.

Covers:
  - IBM Research WikiContradict (`ibm-research/Wikipedia_contradict_benchmark`):
    human-annotated real Wikipedia contradictions split into distinct-passage
    (cross-document) vs same-passage (intra-document) subsets.
  - Salesforce FaithEval-inconsistent (`Salesforce/FaithEval-inconsistent-v1.0`):
    10-domain multi-document entity-substitution conflicts delimited by
    inline ``Document: `` markers.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_FE_DOC_SPLIT_RE = re.compile(r"(?:^|\s)Document:\s*")


@dataclass(frozen=True)
class ConflictPair:
    pair_id: str
    dataset: str
    subset: str
    contradict_type: str
    group_key: str
    question: str
    doc1: str
    doc2: str
    answer1: str = ""
    answer2: str = ""
    is_same_passage: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


def split_faitheval_documents(context: str) -> List[str]:
    """Split FaithEval ``Document: ... Document: ...`` context into passage texts."""
    parts = [p.strip() for p in _FE_DOC_SPLIT_RE.split((context or "").strip()) if p.strip()]
    return parts


def load_wikicontradict(csv_path: str | Path) -> Tuple[List[ConflictPair], Dict[str, int]]:
    """Load WikiContradict CSV into distinct-passage and same-passage conflict records."""
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"WikiContradict CSV not found: {p}")

    pairs: List[ConflictPair] = []
    counts = {
        "total": 0,
        "diff_passage": 0,
        "same_passage": 0,
        "explicit": 0,
        "implicit": 0,
    }
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            c1 = str(row.get("context1") or "").strip()
            c2 = str(row.get("context2") or "").strip()
            if not c1 or not c2:
                continue
            ctype_raw = str(row.get("contradictType") or "").strip()
            is_implicit = "implicit" in ctype_raw.lower()
            ctype = "implicit" if is_implicit else "explicit"
            # Treat literally identical strings as same-passage so NLI never compares text to itself
            same_text = (c1 == c2)
            same_flag = str(row.get("samepassage") or "").strip().lower() == "same"
            is_same = same_text or same_flag
            title = str(row.get("WikipediaArticleTitle") or "").strip()
            qid = str(row.get("question_ID") or counts["total"] + 1).strip()

            counts["total"] += 1
            counts["same_passage" if is_same else "diff_passage"] += 1
            counts[ctype] += 1

            pairs.append(
                ConflictPair(
                    pair_id=f"wikicontradict:{qid}",
                    dataset="wikicontradict",
                    subset="same_passage" if is_same else "diff_passage",
                    contradict_type=ctype,
                    group_key=title.lower() or f"wc_q_{qid}",
                    question=str(row.get("question") or "").strip(),
                    doc1=c1,
                    doc2=c2,
                    answer1=str(row.get("answer1") or "").strip(),
                    answer2=str(row.get("answer2") or "").strip(),
                    is_same_passage=is_same,
                    metadata={
                        "article_title": title,
                        "samepassage_raw": str(row.get("samepassage") or ""),
                        "contradict_type_raw": ctype_raw,
                        "literal_identical": same_text,
                    },
                )
            )
    return pairs, counts


def load_faitheval_inconsistent(
    parquet_path: str | Path,
    max_per_subset: Optional[int] = None,
) -> Tuple[List[ConflictPair], Dict[str, int]]:
    """Load FaithEval-inconsistent parquet rows with >=2 split ``Document:`` passages."""
    import pandas as pd

    p = Path(parquet_path)
    if not p.exists():
        raise FileNotFoundError(f"FaithEval-inconsistent parquet not found: {p}")

    df = pd.read_parquet(p)
    pairs: List[ConflictPair] = []
    per_subset: Dict[str, int] = {}
    skipped_lt2 = 0
    for r in df.itertuples(index=False):
        subset = str(r.subset).strip()
        if max_per_subset is not None and per_subset.get(subset, 0) >= max_per_subset:
            continue
        docs = split_faitheval_documents(str(r.context))
        if len(docs) < 2:
            skipped_lt2 += 1
            continue
        qid = str(r.qid).strip()
        per_subset[subset] = per_subset.get(subset, 0) + 1
        pairs.append(
            ConflictPair(
                pair_id=f"faitheval_inc:{subset}:{qid}",
                dataset="faitheval_inconsistent",
                subset=subset,
                contradict_type="entity_swap",
                group_key=f"fe:{subset}:{qid}",
                question=str(r.question).strip(),
                doc1=docs[0],
                doc2=docs[1],
                metadata={"n_docs_split": len(docs)},
            )
        )
    return pairs, {"total": len(pairs), "skipped_lt2_docs": skipped_lt2, **dict(sorted(per_subset.items()))}
