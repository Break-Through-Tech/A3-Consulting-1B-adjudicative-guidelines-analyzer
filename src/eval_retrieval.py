"""Evaluate precedent retrieval on held-out TEST cases (never indexed).

Compares, on the same cases:
  * the similarity-weighted kNN outcome vote over retrieved precedents,
  * the TF-IDF + Logistic Regression outcome classifier,
and reports how well neighbors' recorded guideline letters match the case's own.

    python -m src.eval_retrieval --n 300 --k 8
"""
from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.data_loader import PROJECT_ROOT
from src.precedents import find_precedents, guideline_support, knn_outcome
from src.rag_index import RAG_DIR

OUT_DIR = PROJECT_ROOT / "outputs" / "rag"
OUTCOME_MODEL = PROJECT_ROOT / "data/processed/classifier/outcome_model.joblib"
MANIFEST = PROJECT_ROOT / "data/processed/classifier/split_manifest.csv"


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def check_split_alignment(test: pd.DataFrame) -> str:
    """Warn if the outcome classifier's test rows differ from ours (would be leakage)."""
    try:
        manifest = pd.read_csv(MANIFEST)
        if not {"row_id", "split"} <= set(manifest.columns):
            return "Could not verify split alignment (unexpected manifest columns)."
        theirs = set(manifest.loc[manifest["split"] == "test", "row_id"])
        ours = set(test["row_id"])
        extra = len(ours - theirs)
        if extra:
            return (f"WARNING: {extra} of {len(ours)} evaluated cases are not in the outcome "
                    "classifier's test set; the classifier comparison may be contaminated.")
        return "Verified: all evaluated cases are in the outcome classifier's test set."
    except Exception:
        return "Could not verify split alignment (manifest missing or unreadable)."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    test = pd.read_parquet(RAG_DIR / "test_cases.parquet")
    sample = test.sample(n=min(args.n, len(test)), random_state=args.seed)
    alignment = check_split_alignment(sample)
    print(alignment)
    pipeline = joblib.load(OUTCOME_MODEL)["pipeline"]  # trusted local artifact

    rows = []
    for i, row in enumerate(sample.itertuples(), 1):
        precedents = find_precedents(row.model_text, k=args.k)
        vote = knn_outcome(precedents)
        support = guideline_support(precedents)
        true_letters = {g for g in str(row.labels).split(",") if g}
        pred_letters = {g for g, s in support.items() if s >= 0.5}
        rows.append({
            "true": row.outcome,
            "knn": max(vote, key=vote.get),
            "clf": str(pipeline.predict([row.model_text])[0]),
            "nbr_match": (sum(p["outcome"] == row.outcome for p in precedents) / len(precedents)
                          if precedents else 0.0),
            "has_labels": bool(true_letters),
            "true_letters": true_letters, "pred_letters": pred_letters,
        })
        if i % 25 == 0:
            print(f"  {i}/{len(sample)}")
    df = pd.DataFrame(rows)

    majority = df["true"].value_counts(normalize=True).max()
    metrics = {
        "n_cases": len(df), "k": args.k, "split_alignment": alignment,
        "majority_baseline_accuracy": float(majority),
        "knn_accuracy": float(accuracy_score(df["true"], df["knn"])),
        "knn_macro_f1": float(f1_score(df["true"], df["knn"], average="macro")),
        "classifier_accuracy": float(accuracy_score(df["true"], df["clf"])),
        "classifier_macro_f1": float(f1_score(df["true"], df["clf"], average="macro")),
        "knn_classifier_agreement": float((df["knn"] == df["clf"]).mean()),
        "mean_fraction_of_neighbors_with_true_outcome": float(df["nbr_match"].mean()),
    }
    lab = df[df["has_labels"]]
    if len(lab):
        tp = sum(len(a & b) for a, b in zip(lab.true_letters, lab.pred_letters))
        fp = sum(len(b - a) for a, b in zip(lab.true_letters, lab.pred_letters))
        fn = sum(len(a - b) for a, b in zip(lab.true_letters, lab.pred_letters))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        metrics.update({
            "guideline_cases_evaluated": len(lab),
            "neighbor_guideline_mean_jaccard": float(
                sum(jaccard(a, b) for a, b in zip(lab.true_letters, lab.pred_letters)) / len(lab)),
            "neighbor_guideline_micro_precision": precision,
            "neighbor_guideline_micro_recall": recall,
            "neighbor_guideline_micro_f1": (2 * precision * recall / (precision + recall)
                                            if precision + recall else 0.0),
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT_DIR / "retrieval_report.md").write_text(render_report(metrics))
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {OUT_DIR}/retrieval_report.md")


def render_report(m: dict) -> str:
    lines = ["# Precedent retrieval evaluation", "",
             f"Held-out test hearings evaluated: **{m['n_cases']}** (k = {m['k']}). "
             f"{m['split_alignment']}", "",
             "| Outcome predictor | Accuracy | Macro F1 |", "|---|---|---|",
             f"| Majority baseline | {m['majority_baseline_accuracy']:.3f} | n/a |",
             f"| TF-IDF + Logistic Regression | {m['classifier_accuracy']:.3f} | {m['classifier_macro_f1']:.3f} |",
             f"| Precedent kNN vote | {m['knn_accuracy']:.3f} | {m['knn_macro_f1']:.3f} |", "",
             f"kNN and classifier agree on {m['knn_classifier_agreement']:.1%} of cases. "
             f"On average {m['mean_fraction_of_neighbors_with_true_outcome']:.1%} of retrieved "
             "precedents share the case's recorded outcome.", ""]
    if "neighbor_guideline_micro_f1" in m:
        lines += [f"Guideline letters inferred from neighbors (support >= 0.5) on "
                  f"{m['guideline_cases_evaluated']} cases with recorded labels: "
                  f"micro precision {m['neighbor_guideline_micro_precision']:.3f}, "
                  f"recall {m['neighbor_guideline_micro_recall']:.3f}, "
                  f"F1 {m['neighbor_guideline_micro_f1']:.3f}, "
                  f"mean Jaccard {m['neighbor_guideline_mean_jaccard']:.3f}.", ""]
    lines += ["## Caveats", "",
              "- Targets are stored historical labels, not true clearance eligibility.",
              "- Facts are written after adjudication and may carry retrospective signals.",
              "- Only train/validation groups are indexed; test cases are never retrievable, "
              "but near-duplicates not caught by the grouping rules could still inflate scores.",
              "- The guideline model uses a different split, so neighbor guideline metrics are "
              "reported standalone and not compared with it.",
              "- Sample sizes this small give wide confidence intervals; do not over-read "
              "differences of a few points."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
