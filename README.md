# Fraud Detection System

IEEE-CIS fraud classifier with a time-based validation split, cost-based threshold selection, SHAP explainability, and a containerized serving API.

<p>
  <a href="https://syeda-duaa.github.io/work/fraud-detection/"><img alt="Case study" src="https://img.shields.io/badge/case%20study-read%20it-0f766e?style=flat-square"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-02569B?style=flat-square">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white">
  <img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white">
  <a href="https://github.com/syeda-duaa/fraud-detection/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green?style=flat-square"></a>
</p>

## Results

**Model**: LightGBM, time-based train/validation split (random splits leak future information into validation on this dataset)

| Metric | Score |
|---|---|
| AUC-PR (validation) | **0.5216** |
| AUC-ROC (validation) | 0.9079 |
| Features | 439 |
| Best iteration | 288 |

AUC-PR is the primary metric here, not AUC-ROC, since fraud is ~3.5% of transactions and ROC-AUC is flattered by the large number of easy true negatives.

## Pipeline

```mermaid
flowchart TD
  A[IEEE-CIS raw<br/>590k rows x 434 cols] --> B[Feature engineering<br/>joins and card-level aggregates]
  B --> C[Time-based split<br/>sorted by TransactionDT]
  C --> D[LightGBM training<br/>metric=auc]
  D --> E[Best iteration<br/>round 288]
  E --> F[SHAP explainability]
  F --> G[Cost sensitivity<br/>5 FN:FP scenarios]
  G --> H[FastAPI serving<br/>Docker]

  subgraph bug["The trap: round 1"]
    direction TB
    X[eval_metric=auc set<br/>but metric= not in params] --> Y[Early stopping watched logloss]
    Y --> Z[AUC-PR frozen at 0.2538]
  end

  Z -.->|one-line fix| D

  style D fill:#0f766e,color:#fff
  classDef bad fill:#9a3412,color:#fff
  class Z bad
```

## A metric mismatch that quietly hid the model's real performance

Early runs used `eval_metric="auc"` in `.fit()` but didn't set `metric` in the LightGBM params themselves. LightGBM tracked both AUC and logloss under the hood, and early stopping picked the best iteration by logloss, not AUC. The result: training stopped at round 1 every time, with logloss looking great but the model barely trained. AUC-PR sat at 0.2538.

Explicitly setting `metric="auc"` in the params fixed it, best iteration moved to round 288, and AUC-PR jumped to 0.5216 — more than double. Full details in [`src/models/train.py`](src/models/train.py).

## Cost sensitivity: the "right" threshold depends on the business

```mermaid
flowchart LR
  A[Decision threshold] --> B[Cost model]
  B --> C[Missed fraud x FN cost]
  B --> D[False alarm x FP cost]
  C --> E[Total expected cost]
  D --> E
  E --> F[argmin over 0.01 to 0.99]
  F --> A

  style F fill:#0f766e,color:#fff
```

Using [`src/models/cost_sensitivity.py`](src/models/cost_sensitivity.py), the cost-minimizing decision threshold was computed under five different assumptions about the relative cost of a missed fraud vs. a false alarm:

| Scenario | Cost ratio (FN:FP) | Best threshold | Precision | Recall |
|---|---|---|---|---|
| High-value fraud (e.g. wire transfers) | 200:1 | 0.10 | 0.057 | 0.965 |
| Baseline | 100:1 | 0.20 | 0.090 | 0.913 |
| Higher friction cost | 25:1 | 0.35 | 0.149 | 0.836 |
| Lower-value fraud / strict CX | 10:1 | 0.65 | 0.329 | 0.636 |

The optimal threshold ranges from 0.10 to 0.65 depending entirely on how costly a missed fraud is assumed to be relative to a false alarm. Notably, the two scenarios with the same 10:1 ratio (`200,20` and `500,50`) landed on the identical threshold, confirming the optimizer responds to the *ratio* of costs, not their absolute values. Full table: [`cost_sensitivity_results.csv`](cost_sensitivity_results.csv).

## What actually drives the model (SHAP)

![SHAP summary](models/explainability/shap_summary.png)

The single most important feature in the entire 439-column model is `card1_amt_mean`, a custom aggregate (average transaction amount per card) that I engineered — it outranks every one of Vesta's own engineered features. That is the useful finding: the raw vendor features were not the ceiling.

| Plot | File |
|---|---|
| Summary | [`models/explainability/shap_summary.png`](models/explainability/shap_summary.png) |
| Importance bar | [`models/explainability/shap_importance_bar.png`](models/explainability/shap_importance_bar.png) |
| Single transaction | [`models/explainability/shap_single_transaction.png`](models/explainability/shap_single_transaction.png) |

## Serving: how a partial request becomes a 439-value row

```mermaid
sequenceDiagram
  participant Req as API request
  participant Ref as card_reference.parquet
  participant Bld as Row builder
  participant LGB as LightGBM

  Req->>Bld: partial transaction, 3-4 fields
  Bld->>Ref: lookup card1 aggregates
  Ref-->>Bld: card1_amt_mean, counts
  Note over Bld: missing fields become NaN<br/>LightGBM handles NaN natively
  Bld->>LGB: 439-value feature vector
  LGB-->>Req: fraud probability

  Note over Req,LGB: schema from feature_schema.json<br/>so shape never mismatches
```

Test it:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"TransactionAmt": 150.0, "TransactionDT": 86400, "card1": 13926}'
```

The API loads a saved card-level reference table (`models/card_reference.parquet`) and the exact training feature schema (`models/feature_schema.json`) at startup, so it can build a full model-compatible row from a partial incoming request. Missing fields become `NaN`, which LightGBM handles natively, rather than crashing on a shape mismatch against the 439 features the model was trained on.

## Run it

```bash
git clone https://github.com/syeda-duaa/fraud-detection.git
cd fraud-detection
pip install -r requirements.txt

python -m src.models.train          # train, save model + schema
python -m src.models.evaluate       # metrics
python -m src.models.cost_sensitivity
python -m src.models.explain        # SHAP plots

docker build -t fraud-api .
docker run -p 8000:8000 fraud-api   # FastAPI at /predict
```

## Known limitation, documented rather than hidden

Prediction quality depends heavily on how complete the incoming transaction record is. A request with only 3–4 fields will have ~430+ features as `NaN`. A real production deployment would receive the full transaction payload from a payment processor — this API's schema-matching logic handles that gracefully, but was only tested here with partial requests for demonstration.

## Project structure

- `src/data/` — loading and merging raw tables
- `src/features/` — feature engineering, shared between training and serving
- `src/models/` — training, evaluation, cost sensitivity, and SHAP explainability
- `src/api/` — FastAPI serving layer
- `notebooks/` — exploratory work only, nothing here should be load-bearing
- `tests/` — unit tests for feature functions and threshold/cost logic

## Stack

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-02569B?style=flat-square">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white">
  <img alt="SHAP" src="https://img.shields.io/badge/SHAP-8A2BE2?style=flat-square">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white">
</p>

---

**[Read the case study →](https://syeda-duaa.github.io/work/fraud-detection/)** — the full write-up of the metric mismatch, the cost-sensitivity table, and what SHAP found. Nothing there is claimed without a file here behind it.

[Portfolio](https://syeda-duaa.github.io) · [Syeda Dua Bukhari](https://github.com/syeda-duaa)
