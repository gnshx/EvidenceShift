"""Tests for leakage-free group-aware 3-way splits and LODO builders."""

from dataclasses import dataclass

import pytest

from evidenceshift.data.splits import (
    assert_no_group_leakage,
    make_group_three_way_split,
    make_lodo_splits,
)


@dataclass
class _DummyRec:
    example_id: str
    group_id: str
    domain: str


def test_group_three_way_split_has_zero_overlap_and_is_deterministic() -> None:
    recs = [
        _DummyRec(f"e{g}_{i}", f"g{g}", "domA")
        for g in range(20)
        for i in range(3)
    ]
    m1 = make_group_three_way_split(recs, cal_fraction=0.2, test_fraction=0.2, seed=42)
    m2 = make_group_three_way_split(recs, cal_fraction=0.2, test_fraction=0.2, seed=42)

    assert m1.manifest_sha256 == m2.manifest_sha256
    assert m1.train_groups + m1.cal_groups + m1.test_groups == 20
    assert len(m1.train_ids) + len(m1.cal_ids) + len(m1.test_ids) == 60
    assert_no_group_leakage(recs, m1.train_ids, m1.cal_ids, m1.test_ids)


def test_assert_no_group_leakage_catches_shared_group() -> None:
    recs = [
        _DummyRec("e1", "shared_g", "a"),
        _DummyRec("e2", "shared_g", "a"),
        _DummyRec("e3", "g2", "a"),
    ]
    with pytest.raises(AssertionError, match="Group leakage"):
        assert_no_group_leakage(recs, ["e1"], ["e2"], ["e3"])


def test_lodo_splits_isolate_target_domain_and_scrub_cross_domain_group() -> None:
    recs = [
        _DummyRec("a1", "ga1", "fin"),
        _DummyRec("a2", "ga2", "fin"),
        _DummyRec("a3", "ga3", "fin"),
        _DummyRec("b1", "gb1", "med"),
        _DummyRec("b2", "gb2", "med"),
        # Duplicate passage appearing in both med and qa (simulates HaluBench/RAGTruth overlap)
        _DummyRec("b_dup", "overlap_g", "med"),
        _DummyRec("c1", "overlap_g", "qa"),
        _DummyRec("c2", "gc2", "qa"),
    ]
    manifests = make_lodo_splits(recs, cal_fraction_from_source=0.33, seed=7)
    by_dom = {m.test_domain: m for m in manifests}
    assert set(by_dom.keys()) == {"fin", "med", "qa"}

    qa_m = by_dom["qa"]
    assert "c1" in qa_m.test_ids
    # b_dup shares group_id="overlap_g" with test example c1, so it must be scrubbed from src
    assert "b_dup" not in qa_m.train_ids
    assert "b_dup" not in qa_m.cal_ids
    assert_no_group_leakage(recs, qa_m.train_ids, qa_m.cal_ids, qa_m.test_ids)
