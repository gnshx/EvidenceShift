"""Five-block interpretable feature extraction for evidence sufficiency & abstention."""

from __future__ import annotations

import itertools
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from evidenceshift.schemas import ModelConfidence, NLIProbs, PairVerification, RetrievedDoc
from evidenceshift.verification.base import NLIVerifier
from evidenceshift.verification.claims import split_claims

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "of", "for", "to", "from", "by", "with", "as",
        "and", "or", "but", "if", "that", "this", "it", "its", "what",
        "which", "who", "when", "where", "how", "why", "did", "do", "does",
    }
)

FEATURE_BLOCKS: Dict[str, Tuple[str, ...]] = {
    "retrieval": (
        "ret_top1",
        "ret_mean",
        "ret_gap",
        "ret_empty",
        "ret_n_docs",
    ),
    "agreement": (
        "claim_entail_mean",
        "claim_entail_min",
        "claim_entail_frac_05",
        "claim_margin_mean",
    ),
    "contradiction": (
        "claim_contra_max",
        "claim_contra_mean",
        "claim_contra_frac_05",
        "cross_doc_contra_max",
        "cross_doc_contra_mean",
    ),
    "missing_evidence": (
        "claim_neutral_mean",
        "claim_neutral_max",
        "claim_nli_entropy_mean",
        "lexical_overlap_q_docs",
        "lexical_overlap_ans_docs",
        "n_claims",
    ),
    "model_confidence": (
        "gen_mean_logprob",
        "gen_min_logprob",
        "gen_std_logprob",
        "gen_mean_entropy",
        "gen_max_entropy",
        "gen_has_refusal_cue",
    ),
}

# SURE-RAG-inspired interpretable set-level baseline (coverage, relation strength,
# verifier uncertainty, retrieval — NO generator confidence, NO cross-doc conflict ablation extras)
SURERAG_FEATURES: Tuple[str, ...] = (
    "ret_top1",
    "ret_mean",
    "ret_gap",
    "claim_entail_mean",
    "claim_entail_min",
    "claim_entail_frac_05",
    "claim_contra_max",
    "claim_neutral_mean",
    "claim_nli_entropy_mean",
    "lexical_overlap_ans_docs",
)

ALL_FEATURES: Tuple[str, ...] = tuple(
    feat for block in FEATURE_BLOCKS.values() for feat in block
)


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall((text or "").lower()) if t not in _STOPWORDS}


def _jaccard_recall(query_text: str, docs_text: str) -> float:
    q = _content_tokens(query_text)
    if not q:
        return 0.0
    d = _content_tokens(docs_text)
    return float(len(q & d) / len(q))


def _retrieval_block(retrieved: Sequence[RetrievedDoc]) -> Dict[str, float]:
    if not retrieved:
        return {
            "ret_top1": 0.0,
            "ret_mean": 0.0,
            "ret_gap": 0.0,
            "ret_empty": 1.0,
            "ret_n_docs": 0.0,
        }
    scores = sorted((float(r.score) for r in retrieved), reverse=True)
    top1 = scores[0]
    gap = scores[0] - scores[1] if len(scores) >= 2 else scores[0]
    return {
        "ret_top1": top1,
        "ret_mean": sum(scores) / len(scores),
        "ret_gap": gap,
        "ret_empty": 0.0,
        "ret_n_docs": float(len(scores)),
    }


def _cross_doc_contradiction(
    verifier: NLIVerifier,
    retrieved: Sequence[RetrievedDoc],
    max_pairs: int = 10,
) -> Tuple[float, float]:
    """Check pairwise NLI contradiction directly among retrieved documents."""
    if len(retrieved) < 2:
        return 0.0, 0.0
    # Pair highest-ranked docs symmetrically; keep bounded compute on large k.
    # Bidirectional (a->b and b->a) catches asymmetric NLI entail/contradict behavior.
    idxs = list(itertools.combinations(range(len(retrieved)), 2))[: max_pairs // 2 or 1]
    pairs: List[Tuple[str, str]] = []
    for i, j in idxs:
        ti, tj = retrieved[i].doc.text, retrieved[j].doc.text
        pairs.append((ti, tj))
        pairs.append((tj, ti))
    probs = verifier.predict_batch(pairs)
    contras = [p.contradiction for p in probs]
    return float(max(contras)), float(sum(contras) / len(contras))


def _format_confidence_block(conf: Optional[ModelConfidence]) -> Dict[str, float]:
    if conf is None or conf.mean_logprob is None:
        return {
            "gen_mean_logprob": 0.0,
            "gen_min_logprob": 0.0,
            "gen_std_logprob": 0.0,
            "gen_mean_entropy": 0.0,
            "gen_max_entropy": 0.0,
            "gen_has_refusal_cue": float(conf.has_refusal_cue) if conf else 0.0,
            "has_gen_confidence": 0.0,
        }
    return {
        "gen_mean_logprob": float(conf.mean_logprob),
        "gen_min_logprob": float(conf.min_logprob if conf.min_logprob is not None else conf.mean_logprob),
        "gen_std_logprob": float(conf.std_logprob or 0.0),
        "gen_mean_entropy": float(conf.mean_entropy or 0.0),
        "gen_max_entropy": float(conf.max_entropy or 0.0),
        "gen_has_refusal_cue": float(conf.has_refusal_cue),
        "has_gen_confidence": 1.0,
    }


def should_use_qa_hypothesis(question: str, claim: str) -> bool:
    """Target-label-free, domain-agnostic heuristic for question-conditioned NLI.

    Terse factual answers (e.g., '3.9%', 'Paris', 'yes') lack subject/predicate
    context without the question; long self-contained paragraphs and raw array
    reprs (e.g., DROP numpy lists) degrade when prefixed with question prose.
    """
    q = (question or "").strip()
    c = (claim or "").strip()
    if not q or not c:
        return False
    if c.startswith("[") and c.endswith("]"):
        return False
    n_words = len(c.split())
    return n_words <= 10


def format_claim_hypothesis(
    question: str,
    claim: str,
    question_conditioned: bool = False,
    hypothesis_mode: str = "auto",
) -> str:
    """Format an NLI hypothesis using fixed bare/QA mode or adaptive length-based routing."""
    q = (question or "").strip()
    c = (claim or "").strip()
    if hypothesis_mode == "adaptive":
        return f"Question: {q}\nAnswer: {c}" if should_use_qa_hypothesis(q, c) else c
    if hypothesis_mode == "qa" or (hypothesis_mode == "auto" and question_conditioned):
        return f"Question: {q}\nAnswer: {c}" if q else c
    return c


def extract_evidence_features(
    question: str,
    answer: str,
    retrieved: Sequence[RetrievedDoc],
    verifier: NLIVerifier,
    model_confidence: Optional[ModelConfidence] = None,
    max_claims: int = 12,
    check_cross_doc: bool = True,
    question_conditioned_hypothesis: bool = False,
    hypothesis_mode: str = "auto",
) -> Tuple[Dict[str, float], List[PairVerification]]:
    """Compute all 5 evidence-reliability feature blocks plus raw pair traces."""
    ret_feats = _retrieval_block(retrieved)
    conf_feats = _format_confidence_block(model_confidence)
    claims = split_claims(answer, max_claims=max_claims)
    docs_concat = " ".join(r.doc.text for r in retrieved)
    lex_q = _jaccard_recall(question, docs_concat) if retrieved else 0.0
    lex_a = _jaccard_recall(answer, docs_concat) if retrieved else 0.0

    # Degenerate case: no retrieved docs or no claims extracted
    if not retrieved or not claims:
        feats = {
            **ret_feats,
            "claim_entail_mean": 0.0,
            "claim_entail_min": 0.0,
            "claim_entail_frac_05": 0.0,
            "claim_margin_mean": -1.0,
            "claim_contra_max": 0.0,
            "claim_contra_mean": 0.0,
            "claim_contra_frac_05": 0.0,
            "cross_doc_contra_max": 0.0,
            "cross_doc_contra_mean": 0.0,
            "claim_neutral_mean": 1.0 if not retrieved else 0.0,
            "claim_neutral_max": 1.0 if not retrieved else 0.0,
            "claim_nli_entropy_mean": math.log(3.0),
            "lexical_overlap_q_docs": lex_q,
            "lexical_overlap_ans_docs": lex_a,
            "n_claims": float(len(claims)),
            **conf_feats,
        }
        return feats, []

    # Score every (document, claim) pair with shared NLI verifier
    pairs: List[Tuple[str, str]] = []
    meta: List[Tuple[int, str, str]] = []
    for c_idx, claim in enumerate(claims):
        hyp = format_claim_hypothesis(
            question,
            claim,
            question_conditioned=question_conditioned_hypothesis,
            hypothesis_mode=hypothesis_mode,
        )
        for r in retrieved:
            pairs.append((r.doc.text, hyp))
            meta.append((c_idx, claim, r.doc.doc_id))

    all_probs = verifier.predict_batch(pairs)
    traces: List[PairVerification] = [
        PairVerification(claim_idx=c_idx, claim=claim, doc_id=doc_id, probs=probs)
        for (c_idx, claim, doc_id), probs in zip(meta, all_probs)
    ]

    # Set-level aggregation per claim (max entailment across passages; max contradiction across passages)
    per_claim: Dict[int, List[NLIProbs]] = {i: [] for i in range(len(claims))}
    for tv in traces:
        per_claim[tv.claim_idx].append(tv.probs)

    best_entails: List[float] = []
    max_contras: List[float] = []
    min_neutrals: List[float] = []
    best_entropies: List[float] = []
    margins: List[float] = []

    for c_idx in range(len(claims)):
        dist_list = per_claim[c_idx]
        best_p = max(dist_list, key=lambda p: p.entailment)
        worst_c = max(p.contradiction for p in dist_list)
        min_n = min(p.neutral for p in dist_list)
        best_entails.append(best_p.entailment)
        max_contras.append(worst_c)
        min_neutrals.append(min_n)
        best_entropies.append(best_p.entropy())
        margins.append(best_p.entailment - worst_c)

    if check_cross_doc:
        xd_max, xd_mean = _cross_doc_contradiction(verifier, retrieved)
    else:
        xd_max, xd_mean = 0.0, 0.0

    n_c = float(len(claims))
    feats = {
        **ret_feats,
        "claim_entail_mean": float(sum(best_entails) / n_c),
        "claim_entail_min": float(min(best_entails)),
        "claim_entail_frac_05": float(sum(1 for x in best_entails if x >= 0.5) / n_c),
        "claim_margin_mean": float(sum(margins) / n_c),
        "claim_contra_max": float(max(max_contras)),
        "claim_contra_mean": float(sum(max_contras) / n_c),
        "claim_contra_frac_05": float(sum(1 for x in max_contras if x >= 0.5) / n_c),
        "cross_doc_contra_max": xd_max,
        "cross_doc_contra_mean": xd_mean,
        "claim_neutral_mean": float(sum(min_neutrals) / n_c),
        "claim_neutral_max": float(max(min_neutrals)),
        "claim_nli_entropy_mean": float(sum(best_entropies) / n_c),
        "lexical_overlap_q_docs": lex_q,
        "lexical_overlap_ans_docs": lex_a,
        "n_claims": n_c,
        **conf_feats,
    }
    return feats, traces
