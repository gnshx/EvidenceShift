"""Dataset loaders, controlled corruptions, and leakage-free split builders."""

from evidenceshift.data.halubench import load_halubench
from evidenceshift.data.ragtruth import load_ragtruth
from evidenceshift.data.corruptions import apply_corruptions, build_corruption_suite
from evidenceshift.data.splits import (
    make_group_three_way_split,
    make_lodo_splits,
    assert_no_group_leakage,
)

__all__ = [
    "load_halubench",
    "load_ragtruth",
    "apply_corruptions",
    "build_corruption_suite",
    "make_group_three_way_split",
    "make_lodo_splits",
    "assert_no_group_leakage",
]
