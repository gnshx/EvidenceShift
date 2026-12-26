"""Deterministic answer grading helpers for end-to-end RAG evaluation."""

from __future__ import annotations

import ast
import re
from collections import Counter
from typing import Dict, List, Optional

_PUNCT_RE = re.compile(r"[^a-z0-9.\-%$ ]+")
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Normalize text for EM/F1 comparison while preserving numbers and % signs."""
    t = (text or "").strip().lower()
    t = _ARTICLES_RE.sub(" ", t)
    t = _PUNCT_RE.sub(" ", t)
    return " ".join(t.split())


def unwrap_reference_answer(ref: str) -> str:
    """Handle dataset quirks such as numpy/list string representations in DROP."""
    raw = (ref or "").strip()
    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, (list, tuple)) and parsed:
                return str(parsed[0]).strip()
        except Exception:
            # Fallback for space-delimited numpy repr: ['1' '2' '1']
            quoted = re.findall(r"['\"]([^'\"]+)['\"]", raw)
            if quoted:
                return quoted[0].strip()
    return raw


def extract_numbers(text: str) -> List[float]:
    """Parse numeric literals (stripping commas and optional trailing %)."""
    nums: List[float] = []
    for m in _NUM_RE.findall(text or ""):
        cleaned = m.replace(",", "").rstrip("%")
        try:
            nums.append(float(cleaned))
        except ValueError:
            continue
    return nums


def token_f1(prediction: str, reference: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    ref_toks = normalize_answer(reference).split()
    if not pred_toks or not ref_toks:
        return 1.0 if pred_toks == ref_toks else 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec = n_same / len(pred_toks)
    rec = n_same / len(ref_toks)
    return float(2.0 * prec * rec / (prec + rec))


def numeric_match(prediction: str, reference: str, rel_tol: float = 0.01) -> Optional[bool]:
    """Return True/False when reference is numeric (e.g., '$12.50', '3.9%', '10'), else None."""
    ref_clean = unwrap_reference_answer(reference)
    # Only treat as numeric grading when the reference itself is short and numeric
    if len(ref_clean.split()) > 3:
        return None
    ref_nums = extract_numbers(ref_clean)
    if len(ref_nums) != 1:
        return None
    pred_nums = extract_numbers(prediction)
    if not pred_nums:
        return False
    target = ref_nums[0]
    for cand in pred_nums:
        if abs(target) < 1e-9:
            if abs(cand) <= 1e-6:
                return True
        elif abs(cand - target) / abs(target) <= rel_tol:
            return True
    return False


def grade_candidate_answer(
    prediction: str,
    reference: str,
    has_refusal_cue: bool,
    f1_threshold: float = 0.5,
) -> Dict[str, object]:
    """Grade a generated answer against a reference answer without conflating refusals."""
    ref_clean = unwrap_reference_answer(reference)
    if has_refusal_cue:
        return {
            "exact_match": 0,
            "token_f1": 0.0,
            "numeric_match": None,
            "is_correct": 0,
            "is_refusal": True,
        }

    p_norm = normalize_answer(prediction)
    r_norm = normalize_answer(ref_clean)
    em = int(p_norm == r_norm)
    f1 = token_f1(prediction, ref_clean)
    num_ok = numeric_match(prediction, ref_clean)
    # Accept exact normalized substring for terse 1-2 word ground truths in prose answers
    substr_ok = bool(r_norm and len(r_norm.split()) <= 3 and re.search(rf"\b{re.escape(r_norm)}\b", p_norm))
    if num_ok is not None:
        is_correct = int(num_ok or em == 1)
    else:
        is_correct = int(em == 1 or f1 >= f1_threshold or substr_ok)
    return {
        "exact_match": em,
        "token_f1": round(f1, 4),
        "numeric_match": num_ok,
        "is_correct": is_correct,
        "is_refusal": False,
    }
