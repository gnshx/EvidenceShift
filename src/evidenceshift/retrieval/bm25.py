"""Zero-dependency Okapi BM25 retriever (Lucene non-negative IDF variant)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

from evidenceshift.schemas import Document, RetrievedDoc

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Lightweight Okapi BM25 index returning exact scores and ranks."""

    def __init__(self, documents: Sequence[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.documents: List[Document] = list(documents)
        self._doc_tokens: List[List[str]] = [tokenize(d.text) for d in self.documents]
        self._doc_lens: List[int] = [len(t) for t in self._doc_tokens]
        self._tfs: List[Counter[str]] = [Counter(t) for t in self._doc_tokens]
        self._avgdl: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 0.0
        )

        df: Dict[str, int] = {}
        for tf in self._tfs:
            for term in tf.keys():
                df[term] = df.get(term, 0) + 1
        n_docs = len(self.documents)
        # Non-negative Lucene-style BM25 IDF prevents sign flips on tiny corpora (N<=2)
        self._idf: Dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_query(self, query: str) -> List[float]:
        if not self.documents:
            return []
        q_terms = tokenize(query)
        if not q_terms:
            return [0.0] * len(self.documents)
        scores: List[float] = []
        avgdl = max(self._avgdl, 1e-9)
        for tf, doc_len in zip(self._tfs, self._doc_lens):
            s = 0.0
            denom_norm = self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
            for term in q_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                s += idf * (freq * (self.k1 + 1.0)) / (freq + denom_norm)
            scores.append(s)
        return scores

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedDoc]:
        if top_k <= 0 or not self.documents:
            return []
        scores = self.score_query(query)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:top_k]
        return [
            RetrievedDoc(doc=self.documents[idx], rank=rank, score=float(scores[idx]))
            for rank, idx in enumerate(order)
        ]


def score_given_documents(
    query: str,
    documents: Sequence[Document],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[RetrievedDoc]:
    """Rank an example's provided context passages using BM25 over that local set."""
    if not documents:
        return []
    retriever = BM25Retriever(documents, k1=k1, b=b)
    return retriever.retrieve(query, top_k=len(documents))
