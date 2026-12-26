"""Leakage-free group-aware 3-way splits and Leave-One-Domain-Out (LODO) builders."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from evidenceshift.schemas import SplitManifest


def _manifest_hash(train_ids: Sequence[str], cal_ids: Sequence[str], test_ids: Sequence[str]) -> str:
    payload = json.dumps(
        {
            "train": sorted(train_ids),
            "cal": sorted(cal_ids),
            "test": sorted(test_ids),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assert_no_group_leakage(
    records: Sequence[object],
    train_ids: Sequence[str],
    cal_ids: Sequence[str],
    test_ids: Sequence[str],
) -> Tuple[int, int, int]:
    """Assert zero ``example_id`` and zero ``group_id`` overlap across splits."""
    train_set, cal_set, test_set = set(train_ids), set(cal_ids), set(test_ids)
    if (train_set & cal_set) or (train_set & test_set) or (cal_set & test_set):
        raise AssertionError("Example ID leakage detected across train/cal/test splits")

    by_id = {getattr(r, "example_id"): getattr(r, "group_id") for r in records}
    g_train = {by_id[eid] for eid in train_set}
    g_cal = {by_id[eid] for eid in cal_set}
    g_test = {by_id[eid] for eid in test_set}

    if g_train & g_cal:
        raise AssertionError(f"Group leakage between train and cal: {len(g_train & g_cal)} groups")
    if g_train & g_test:
        raise AssertionError(f"Group leakage between train and test: {len(g_train & g_test)} groups")
    if g_cal & g_test:
        raise AssertionError(f"Group leakage between cal and test: {len(g_cal & g_test)} groups")

    return len(g_train), len(g_cal), len(g_test)


def _split_groups(
    group_ids: Sequence[str],
    frac_a: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    unique = sorted(set(group_ids))
    if len(unique) < 2:
        raise ValueError(f"Need at least 2 distinct groups to split, got {len(unique)}")
    rng = random.Random(seed)
    rng.shuffle(unique)
    n_a = max(1, min(len(unique) - 1, round(len(unique) * frac_a)))
    return sorted(unique[:n_a]), sorted(unique[n_a:])


def make_group_three_way_split(
    records: Sequence[object],
    cal_fraction: float = 0.20,
    test_fraction: float = 0.20,
    seed: int = 42,
) -> SplitManifest:
    """Create a deterministic, group-disjoint ``train / cal / test`` split."""
    if cal_fraction <= 0 or test_fraction <= 0 or (cal_fraction + test_fraction) >= 1.0:
        raise ValueError("cal_fraction and test_fraction must be > 0 and sum to < 1")

    by_group: Dict[str, List[str]] = defaultdict(list)
    for r in records:
        by_group[getattr(r, "group_id")].append(getattr(r, "example_id"))

    all_groups = sorted(by_group.keys())
    if len(all_groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct groups for train/cal/test, got {len(all_groups)}"
        )

    rng = random.Random(seed)
    rng.shuffle(all_groups)
    n_test = max(1, round(len(all_groups) * test_fraction))
    n_cal = max(1, round(len(all_groups) * cal_fraction))
    if n_test + n_cal >= len(all_groups):
        n_test = max(1, len(all_groups) // 3)
        n_cal = max(1, (len(all_groups) - n_test) // 2)

    test_groups = set(all_groups[:n_test])
    cal_groups = set(all_groups[n_test : n_test + n_cal])
    train_groups = set(all_groups[n_test + n_cal :])

    train_ids = sorted(eid for g in train_groups for eid in by_group[g])
    cal_ids = sorted(eid for g in cal_groups for eid in by_group[g])
    test_ids = sorted(eid for g in test_groups for eid in by_group[g])

    gt, gc, gs = assert_no_group_leakage(records, train_ids, cal_ids, test_ids)
    return SplitManifest(
        split_mode="group_three_way",
        seed=seed,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
        train_groups=gt,
        cal_groups=gc,
        test_groups=gs,
        manifest_sha256=_manifest_hash(train_ids, cal_ids, test_ids),
    )


def make_lodo_splits(
    records: Sequence[object],
    cal_fraction_from_source: float = 0.25,
    seed: int = 42,
    exclude_test_domains: Optional[Sequence[str]] = None,
) -> List[SplitManifest]:
    """Create Leave-One-Domain-Out splits.

    For each held-out target domain ``d``:
      - ``test`` = all records in domain ``d`` (locked, never used for training or threshold tuning).
      - ``train`` and ``cal`` = group-disjoint split of all *other* domains.
    """
    if not (0.0 < cal_fraction_from_source < 1.0):
        raise ValueError("cal_fraction_from_source must be in (0, 1)")

    domains = sorted({getattr(r, "domain") for r in records})
    if len(domains) < 2:
        raise ValueError(f"LODO requires at least 2 domains, got {domains}")

    skip = set(exclude_test_domains or [])
    manifests: List[SplitManifest] = []

    for test_domain in domains:
        if test_domain in skip:
            continue
        test_recs = [r for r in records if getattr(r, "domain") == test_domain]
        src_recs = [r for r in records if getattr(r, "domain") != test_domain]

        src_groups = sorted({getattr(r, "group_id") for r in src_recs})
        test_groups = {getattr(r, "group_id") for r in test_recs}
        # Guard against rare cross-domain identical passages (e.g., HaluBench/RAGTruth overlap)
        clean_src_recs = [r for r in src_recs if getattr(r, "group_id") not in test_groups]
        clean_src_groups = sorted({getattr(r, "group_id") for r in clean_src_recs})
        if len(clean_src_groups) < 2:
            raise ValueError(
                f"Not enough source groups remaining for held-out domain {test_domain!r}"
            )

        cal_groups, train_groups = _split_groups(
            clean_src_groups,
            frac_a=cal_fraction_from_source,
            seed=seed,
        )
        cal_gset, train_gset = set(cal_groups), set(train_groups)

        train_ids = sorted(
            getattr(r, "example_id")
            for r in clean_src_recs
            if getattr(r, "group_id") in train_gset
        )
        cal_ids = sorted(
            getattr(r, "example_id")
            for r in clean_src_recs
            if getattr(r, "group_id") in cal_gset
        )
        test_ids = sorted(getattr(r, "example_id") for r in test_recs)

        gt, gc, gs = assert_no_group_leakage(records, train_ids, cal_ids, test_ids)
        manifests.append(
            SplitManifest(
                split_mode="lodo",
                seed=seed,
                train_ids=train_ids,
                cal_ids=cal_ids,
                test_ids=test_ids,
                train_groups=gt,
                cal_groups=gc,
                test_groups=gs,
                test_domain=test_domain,
                manifest_sha256=_manifest_hash(train_ids, cal_ids, test_ids),
            )
        )

    return manifests
