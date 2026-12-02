import numpy as np
import pytest

from src.llm_extract import find_span, parse_items, verify_items
from src.precedents import (Index, find_precedents, guideline_support, knn_outcome,
                            neighbor_weights)
from src.rag_index import chunk_text

FACTS = ("The Applicant owes about $38,000 in delinquent credit card debt. He did not contact "
         "creditors for two years. He answered \"No\" on his application about delinquent debts.")


def test_chunk_text_respects_limit_and_keeps_all_text():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, max_chars=300)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    assert " ".join(chunks) == text


def test_chunk_text_empty():
    assert chunk_text("   ") == []


def test_find_span_exact_and_folded():
    span = find_span(FACTS, "did not contact creditors for two years")
    assert span is not None
    assert FACTS[span[0]:span[1]].lower() == "did not contact creditors for two years"
    assert find_span(FACTS, "DID NOT CONTACT  creditors for two years") is not None


def test_find_span_curly_quotes_and_short_or_missing():
    assert find_span(FACTS, "answered \u201cNo\u201d on his application about delinquent debts") is not None
    assert find_span(FACTS, "owes") is None                       # too short
    assert find_span(FACTS, "He paid every debt in full last year") is None


def test_parse_items_handles_fences_and_bad_entries():
    raw = ('Sure!\n```json\n{"items":[{"type":"Disqualifier","guideline":"f","ag_paragraph":"AG 19(a)",'
           '"quote":"x","explanation":"e"},{"type":"other"},"junk"]}\n```')
    items = parse_items(raw)
    assert len(items) == 1 and items[0]["type"] == "disqualifier" and items[0]["guideline"] == "F"
    with pytest.raises(ValueError):
        parse_items("no json here")


def test_verify_items_flags_fabricated_quotes():
    items = [
        {"type": "disqualifier", "guideline": "F", "ag_paragraph": "AG 19(a)",
         "quote": "did not contact creditors for two years", "explanation": ""},
        {"type": "mitigator", "guideline": "F", "ag_paragraph": "unknown",
         "quote": "He completed financial counseling in 2022", "explanation": ""},
        {"type": "disqualifier", "guideline": "Z", "ag_paragraph": "AG 19(c)",
         "quote": "owes about $38,000 in delinquent credit card debt", "explanation": ""},
    ]
    out = verify_items(items, FACTS)
    assert [o["verified"] for o in out] == [True, False, True]
    assert out[0]["ag_format_ok"] and not out[1]["ag_format_ok"]
    assert out[2]["guideline_valid"] is False


def _prec(score, outcome, letters):
    return {"score": score, "outcome": outcome, "guidelines": letters}


def test_weights_sum_to_one_and_favor_closest():
    precs = [_prec(0.9, "DENIED", ["F"]), _prec(0.6, "GRANTED", ["F"])]
    w = neighbor_weights(precs)
    assert abs(sum(w) - 1) < 1e-9 and w[0] > w[1]
    assert neighbor_weights([]) == []


def test_knn_outcome_and_guideline_support():
    precs = [_prec(0.90, "DENIED", ["E", "F"]), _prec(0.89, "DENIED", ["F"]),
             _prec(0.50, "GRANTED", []), ]
    vote = knn_outcome(precs)
    assert vote["DENIED"] > 0.95 and abs(sum(vote.values()) - 1) < 1e-9
    support = guideline_support(precs)
    assert support["F"] == pytest.approx(1.0) and 0 < support["E"] < 1
    assert guideline_support([_prec(0.5, "DENIED", [])]) == {}


class FakeModel:
    """Keyword-based unit vectors so retrieval is deterministic."""

    def encode(self, texts, normalize_embeddings=True):
        vecs = []
        for t in texts:
            v = np.array([("debt" in t), ("lying" in t), ("drug" in t)], dtype="float32")
            vecs.append(v / (np.linalg.norm(v) or 1.0))
        return np.array(vecs, dtype="float32")


def test_find_precedents_ranks_matching_case_first():
    chunks = [
        {"case_id": 1, "chunk": 0, "text": "debt facts"},
        {"case_id": 1, "chunk": 1, "text": "lying facts"},
        {"case_id": 2, "chunk": 0, "text": "drug facts"},
    ]
    emb = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype="float32")
    idx = Index(
        emb=emb, chunks=chunks, chunk_case=np.array([1, 1, 2]),
        by_case={1: np.array([0, 1]), 2: np.array([2])},
        meta={1: {"case_number": "20-0001", "outcome": "DENIED", "year": "2020", "guidelines": ["F", "E"]},
              2: {"case_number": "20-0002", "outcome": "GRANTED", "year": "2020", "guidelines": ["H"]}},
        model=FakeModel(),
    )
    results = find_precedents("debt facts. lying facts.", k=2, index=idx)
    assert [r["case_number"] for r in results] == ["20-0001", "20-0002"]
    assert results[0]["score"] == pytest.approx(2 ** -0.5, abs=1e-4)
    assert results[0]["their_passage"] in ("debt facts", "lying facts")
    assert results[1]["score"] == pytest.approx(0.0)
