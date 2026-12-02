"""Build the precedent index: embeddings of Findings-of-Fact chunks.

The case table reuses the outcome classifier's leakage-controlled pipeline
(`prepare_cases` + `split_cases`, seed 42), so:

* only hearing decisions with a clean Findings-of-Fact section are indexed;
* only TRAIN and VALIDATION groups go into the index;
* TEST cases are kept out and used by `src.eval_retrieval`.

Recorded guideline letters come from the Formal Findings via
`src.guideline_data.formal_guidelines` (same parser as the guideline model).

Usage:
    python -m src.rag_index --n-cases 6000
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = PROJECT_ROOT / "data" / "processed" / "rag"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_CHARS = 900
META_COLS = ["row_id", "case_number", "outcome", "year", "labels", "split"]


def chunk_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Pack whole sentences into chunks of roughly `max_chars` characters.

    `clean_factual_text` collapses all whitespace, so paragraph breaks are gone;
    sentence packing is the reliable boundary.
    """
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(str(text).split())) if s]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def build_case_table() -> pd.DataFrame:
    """Hearing cases with facts, outcome, recorded guideline letters and split."""
    from src.data_loader import load_cases
    from src.guideline_data import formal_guidelines
    from src.outcome_data import prepare_cases, split_cases

    raw = load_cases()
    candidates, _audit = prepare_cases(raw)
    cases = split_cases(candidates, seed=42)
    full = raw.set_index("row_id")
    cases["labels"] = [
        ",".join(formal_guidelines(full.at[row_id, "full_text"], int(end)))
        for row_id, end in zip(cases.row_id, cases.facts_end)
    ]
    if "year" in full.columns:
        cases["year"] = cases.row_id.map(full["year"]).fillna("").astype(str)
    else:
        cases["year"] = ""
    return cases


def build_index(n_cases: int, seed: int = 42) -> None:
    from sentence_transformers import SentenceTransformer

    cases = build_case_table()
    pool = cases[cases["split"].isin(["train", "validation"])]
    sample = pool.sample(n=min(n_cases, len(pool)), random_state=seed)

    chunk_rows, texts = [], []
    for row in sample.itertuples():
        for i, piece in enumerate(chunk_text(row.model_text)):
            chunk_rows.append({"case_id": int(row.row_id), "chunk": i, "text": piece})
            texts.append(piece)
    print(f"[rag_index] embedding {len(texts):,} chunks from {len(sample):,} cases...")

    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True,
                       show_progress_bar=True).astype("float32")

    RAG_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RAG_DIR / "embs.npy", emb)
    (RAG_DIR / "chunks.json").write_text(json.dumps(chunk_rows))
    cases[META_COLS].to_parquet(RAG_DIR / "cases_meta.parquet", index=False)
    cases[cases["split"] == "test"][META_COLS + ["model_text"]].to_parquet(
        RAG_DIR / "test_cases.parquet", index=False)
    (RAG_DIR / "index_info.json").write_text(json.dumps({
        "embed_model": EMBED_MODEL, "n_cases_indexed": len(sample),
        "n_chunks": len(texts), "max_chars": MAX_CHARS, "seed": seed,
        "split_counts": cases["split"].value_counts().to_dict(),
    }, indent=2))
    print(f"[rag_index] wrote index to {RAG_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-cases", type=int, default=6000,
                        help="Train/validation cases to index (more = slower build)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_index(args.n_cases, args.seed)


if __name__ == "__main__":
    main()
