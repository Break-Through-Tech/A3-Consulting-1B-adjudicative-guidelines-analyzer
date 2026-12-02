"""Precedent retrieval over the Findings-of-Fact index, plus neighbor voting."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from src.rag_index import EMBED_MODEL, RAG_DIR, chunk_text

OUTCOMES = ("DENIED", "GRANTED")


@dataclass
class Index:
    emb: np.ndarray            # (n_chunks, dim), L2-normalised
    chunks: list[dict]         # {"case_id", "chunk", "text"}
    chunk_case: np.ndarray     # case_id per chunk row
    by_case: dict[int, np.ndarray]
    meta: dict[int, dict]
    model: Any                 # anything with .encode(list[str], normalize_embeddings=True)


@lru_cache(maxsize=1)
def load_index() -> Index:
    import pandas as pd
    from sentence_transformers import SentenceTransformer

    if not (RAG_DIR / "embs.npy").exists():
        raise FileNotFoundError(
            f"No precedent index in {RAG_DIR}. Build it with: python -m src.rag_index")
    emb = np.load(RAG_DIR / "embs.npy")
    chunks = json.loads((RAG_DIR / "chunks.json").read_text())
    chunk_case = np.array([c["case_id"] for c in chunks])
    grouped: dict[int, list[int]] = defaultdict(list)
    for i, cid in enumerate(chunk_case):
        grouped[int(cid)].append(i)
    by_case = {cid: np.array(rows) for cid, rows in grouped.items()}
    table = pd.read_parquet(RAG_DIR / "cases_meta.parquet")
    table = table[table.row_id.isin(by_case.keys())]
    meta = {
        int(r.row_id): {
            "case_number": str(r.case_number), "outcome": str(r.outcome),
            "year": str(r.year),
            "guidelines": [g for g in str(r.labels).split(",") if g],
        }
        for r in table.itertuples()
    }
    return Index(emb, chunks, chunk_case, by_case, meta, SentenceTransformer(EMBED_MODEL))


def find_precedents(facts: str, k: int = 8, per_chunk: int = 25,
                    index: Index | None = None) -> list[dict]:
    """Return the k most similar cases with the best matching passage pair.

    A case's score is the mean, over the query's chunks, of its best-matching
    chunk similarity, so a precedent must resemble *several* parts of the
    query to rank high, not just one.
    """
    idx = index or load_index()
    query_chunks = chunk_text(facts)
    if not query_chunks:
        return []
    q = np.asarray(idx.model.encode(query_chunks, normalize_embeddings=True))
    sims = idx.emb @ q.T                                   # (n_chunks, n_query_chunks)
    per_chunk = max(1, min(per_chunk, sims.shape[0]))

    candidates: set[int] = set()
    for j in range(sims.shape[1]):
        top = np.argpartition(-sims[:, j], per_chunk - 1)[:per_chunk]
        candidates.update(int(c) for c in idx.chunk_case[top])

    results = []
    for cid in candidates:
        rows = idx.by_case[cid]
        sub = sims[rows]                                   # (chunks_in_case, n_query_chunks)
        best_per_query = sub.max(axis=0)
        j = int(best_per_query.argmax())
        best_row = int(rows[sub[:, j].argmax()])
        meta = idx.meta.get(cid, {})
        results.append({
            "case_id": cid,
            "case_number": meta.get("case_number", str(cid)),
            "outcome": meta.get("outcome", ""),
            "year": meta.get("year", ""),
            "guidelines": meta.get("guidelines", []),
            "score": float(best_per_query.mean()),
            "passage_sim": float(best_per_query[j]),
            "your_passage": query_chunks[j],
            "their_passage": idx.chunks[best_row]["text"],
        })
    results.sort(key=lambda r: -r["score"])
    return results[:k]


def neighbor_weights(precedents: list[dict], temperature: float = 0.05) -> list[float]:
    """Softmax over similarity scores; lower temperature favors the closest cases."""
    if not precedents:
        return []
    top = max(p["score"] for p in precedents)
    raw = [math.exp((p["score"] - top) / temperature) for p in precedents]
    total = sum(raw)
    return [x / total for x in raw]


def knn_outcome(precedents: list[dict], temperature: float = 0.05) -> dict[str, float]:
    """Similarity-weighted share of each historical outcome among neighbors."""
    vote = {label: 0.0 for label in OUTCOMES}
    for p, w in zip(precedents, neighbor_weights(precedents, temperature)):
        if p["outcome"] in vote:
            vote[p["outcome"]] += w
    total = sum(vote.values())
    return {k: (v / total if total else 0.0) for k, v in vote.items()}


def guideline_support(precedents: list[dict], temperature: float = 0.05) -> dict[str, float]:
    """Weighted share of neighbors (with recorded labels) citing each guideline letter."""
    weights = neighbor_weights(precedents, temperature)
    labeled = [(p, w) for p, w in zip(precedents, weights) if p["guidelines"]]
    total = sum(w for _, w in labeled)
    if not total:
        return {}
    support: dict[str, float] = defaultdict(float)
    for p, w in labeled:
        for letter in p["guidelines"]:
            support[letter] += w / total
    return dict(sorted(support.items()))
