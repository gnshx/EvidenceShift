"""Claim extraction, NLI verification, and 5-block evidence feature aggregation."""

from evidenceshift.verification.base import NLIVerifier
from evidenceshift.verification.claims import split_claims
from evidenceshift.verification.features import (
    FEATURE_BLOCKS,
    SURERAG_FEATURES,
    ALL_FEATURES,
    extract_evidence_features,
)

__all__ = [
    "NLIVerifier",
    "split_claims",
    "FEATURE_BLOCKS",
    "SURERAG_FEATURES",
    "ALL_FEATURES",
    "extract_evidence_features",
]
