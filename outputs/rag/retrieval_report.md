# Precedent retrieval evaluation

Held-out test hearings evaluated: **300** (k = 8). Verified: all evaluated cases are in the outcome classifier's test set.

| Outcome predictor | Accuracy | Macro F1 |
|---|---|---|
| Majority baseline | 0.637 | n/a |
| TF-IDF + Logistic Regression | 0.813 | 0.806 |
| Precedent kNN vote | 0.727 | 0.673 |

kNN and classifier agree on 71.3% of cases. On average 63.4% of retrieved precedents share the case's recorded outcome.

Guideline letters inferred from neighbors (support >= 0.5) on 238 cases with recorded labels: micro precision 0.876, recall 0.839, F1 0.857, mean Jaccard 0.825.

## Caveats

- Targets are stored historical labels, not true clearance eligibility.
- Facts are written after adjudication and may carry retrospective signals.
- Only train/validation groups are indexed; test cases are never retrievable, but near-duplicates not caught by the grouping rules could still inflate scores.
- The guideline model uses a different split, so neighbor guideline metrics are reported standalone and not compared with it.
- Sample sizes this small give wide confidence intervals; do not over-read differences of a few points.
