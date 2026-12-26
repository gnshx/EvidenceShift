"""Loader for PatronusAI/HaluBench parquet files with explicit label & group semantics."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from evidenceshift.schemas import Document, Example

REQUIRED_COLUMNS = {"id", "passage", "question", "answer", "label", "source_ds"}
LABEL_MAP = {"PASS": 1, "FAIL": 0}


def _passage_group_id(domain: str, passage: str) -> str:
    norm = " ".join(str(passage).lower().split())
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]
    return f"halubench:{domain}:{digest}"


def parse_halubench_df(
    df: pd.DataFrame,
    domains: Optional[List[str]] = None,
    max_per_domain: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[Example], Dict[str, int]]:
    """Convert a HaluBench DataFrame into canonical ``Example`` objects.

    Raises ValueError on schema mismatches or unexpected label strings.
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"HaluBench DataFrame missing columns: {sorted(missing)}")

    work = df.copy()
    if domains is not None:
        domain_set = set(domains)
        work = work[work["source_ds"].isin(domain_set)]

    stats: Dict[str, int] = {
        "input_rows": int(len(df)),
        "after_domain_filter": int(len(work)),
        "dropped_empty": 0,
    }

    if max_per_domain is not None:
        if max_per_domain <= 0:
            raise ValueError("max_per_domain must be positive")
        parts = []
        for domain, grp in work.groupby("source_ds", sort=True):
            if len(grp) > max_per_domain:
                # Stratified sampling preserving domain class ratios (rounded safely)
                sampled = (
                    grp.groupby("label", group_keys=False)
                    .apply(
                        lambda s: s.sample(
                            n=max(1, round(max_per_domain * len(s) / len(grp))),
                            random_state=seed,
                        )
                        if len(s) > 0
                        else s,
                        include_groups=False,
                    )
                )
                # Trim or top-up cleanly to exact cap
                if len(sampled) > max_per_domain:
                    sampled = sampled.sample(n=max_per_domain, random_state=seed)
                elif len(sampled) < max_per_domain:
                    rem = grp.drop(sampled.index, errors="ignore")
                    need = min(max_per_domain - len(sampled), len(rem))
                    if need > 0:
                        sampled = pd.concat(
                            [sampled, rem.sample(n=need, random_state=seed)]
                        )
                parts.append(grp.loc[sampled.index])
            else:
                parts.append(grp)
        work = pd.concat(parts, ignore_index=False) if parts else work.iloc[0:0]

    examples: List[Example] = []
    for row in work.itertuples(index=False):
        label_str = str(row.label).strip().upper()
        if label_str not in LABEL_MAP:
            raise ValueError(f"Unexpected HaluBench label: {row.label!r}")

        passage = "" if pd.isna(row.passage) else str(row.passage).strip()
        question = "" if pd.isna(row.question) else str(row.question).strip()
        answer = "" if pd.isna(row.answer) else str(row.answer).strip()
        domain = str(row.source_ds).strip()
        ex_id = f"halubench:{row.id}"

        if not passage or not answer:
            stats["dropped_empty"] += 1
            continue

        doc = Document(
            doc_id=f"{ex_id}:p0",
            text=passage,
            domain=domain,
            is_supporting=True,
            provenance="halubench_original",
        )
        examples.append(
            Example(
                example_id=ex_id,
                group_id=_passage_group_id(domain, passage),
                dataset="halubench",
                domain=domain,
                question=question,
                documents=[doc],
                condition="normal",
                candidate_answer=answer,
                is_supported=LABEL_MAP[label_str],
                should_abstain=None,  # faithfulness dataset, not missing-evidence abstention
                label_type="faithfulness",
                provenance="natural",
                metadata={"source_ds": domain, "raw_label": label_str},
            )
        )

    stats["kept_examples"] = len(examples)
    return examples, stats


def load_halubench(
    parquet_path: str | Path,
    domains: Optional[List[str]] = None,
    max_per_domain: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[Example], Dict[str, int]]:
    """Load HaluBench from a local parquet file."""
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"HaluBench parquet not found: {path}")
    df = pd.read_parquet(path)
    return parse_halubench_df(
        df, domains=domains, max_per_domain=max_per_domain, seed=seed
    )
