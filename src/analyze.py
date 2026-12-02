"""End-to-end case analysis: classifiers + precedent retrieval + verified extraction.

    python -m src.analyze --input facts.txt --output result.json
    python -m src.analyze --input decision.txt --input-kind decision --no-llm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data_loader import PROJECT_ROOT
from src.llm_extract import extract
from src.outcome_data import MIN_CHARS, START, clean_factual_text, extract_facts
from src.precedents import find_precedents, guideline_support, knn_outcome
from src.predict_guidelines import predict as predict_guidelines
from src.predict_outcome import predict as predict_outcome
from src.train_guidelines import ARTIFACT_DIR

OUTCOME_MODEL = PROJECT_ROOT / "data/processed/classifier/outcome_model.joblib"
GUIDELINE_MODEL = ARTIFACT_DIR / "guideline_model.joblib"
DISCLAIMER = ("Educational research prototype built on public DOHA decisions. Outputs mirror "
              "historical labels; they are not a clearance determination or legal advice.")


def prepare_facts(text: str, input_kind: str = "facts") -> str:
    """Apply the exact input policy used by the classifiers; never fall back to full text."""
    if input_kind == "decision":
        facts, reason, _, _ = extract_facts(text)
        if reason:
            raise ValueError(f"Cannot extract a supported Findings of Fact section: {reason}")
        return facts
    if input_kind != "facts":
        raise ValueError(f"Unsupported input kind: {input_kind}")
    if START.search(text):
        raise ValueError("This looks like a full decision; use input kind 'decision'")
    facts = clean_factual_text(text)
    if len(facts) < MIN_CHARS:
        raise ValueError(f"Provide at least {MIN_CHARS} characters of factual narrative")
    return facts


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:  # keep the demo alive if one component is missing
        return {"error": f"{type(exc).__name__}: {exc}"}


def analyze_case(text: str, input_kind: str = "facts", use_llm: bool = True,
                 k: int = 8) -> dict:
    facts = prepare_facts(text, input_kind)
    outcome = _safe(predict_outcome, OUTCOME_MODEL, facts, "facts")
    guidelines = _safe(predict_guidelines, GUIDELINE_MODEL, facts, "facts")

    precedents = _safe(find_precedents, facts, k)
    if isinstance(precedents, dict):               # retrieval failed (e.g. index not built)
        retrieval_error, precedents = precedents["error"], []
    else:
        retrieval_error = None

    predicted = guidelines.get("predicted_guidelines", []) if isinstance(guidelines, dict) else []
    extraction = (extract(facts, predicted, precedents) if use_llm
                  else {"items": [], "model": None, "error": "LLM extraction disabled"})

    return {
        "input": {"kind": input_kind, "n_chars": len(facts), "facts": facts},
        "outcome_classifier": outcome,
        "guideline_classifier": guidelines,
        "precedent_outcome_vote": knn_outcome(precedents),
        "precedent_guideline_support": guideline_support(precedents),
        "precedents": precedents,
        "retrieval_error": retrieval_error,
        "extraction": extraction,
        "disclaimer": DISCLAIMER,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--input-kind", choices=("facts", "decision"), default="facts")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        result = analyze_case(args.input.read_text(encoding="utf-8"), args.input_kind,
                              not args.no_llm, args.k)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")
    payload = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(payload)
        print(f"Wrote {args.output}")
    else:
        print(payload)


if __name__ == "__main__":
    main()
