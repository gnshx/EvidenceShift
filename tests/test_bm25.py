"""Tests for zero-dependency Okapi BM25 retriever."""

from evidenceshift.retrieval.bm25 import BM25Retriever
from evidenceshift.schemas import Document


def test_bm25_ranks_relevant_doc_first() -> None:
    docs = [
        Document(doc_id="d1", text="Bananas grow in tropical climates.", domain="gen"),
        Document(doc_id="d2", text="Insulin lowers blood glucose levels in diabetes.", domain="med"),
        Document(doc_id="d3", text="Quarterly revenue increased by twelve percent.", domain="fin"),
    ]
    ret = BM25Retriever(docs)
    hits = ret.retrieve("How does insulin affect blood glucose?", top_k=2)
    assert len(hits) == 2
    assert hits[0].doc.doc_id == "d2"
    assert hits[0].score > hits[1].score


def test_bm25_single_doc_positive_idf_and_empty_safety() -> None:
    single = BM25Retriever([Document(doc_id="only", text="Alpha beta gamma.", domain="gen")])
    hits = single.retrieve("beta", top_k=3)
    assert len(hits) == 1
    assert hits[0].score > 0.0

    empty = BM25Retriever([])
    assert empty.retrieve("anything", top_k=5) == []
    assert single.retrieve("", top_k=2)[0].score == 0.0
