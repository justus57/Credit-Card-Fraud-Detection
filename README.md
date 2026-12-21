# Credit Card Fraud Detection

This project detects fraudulent card transactions in the
[ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions,
0.17% of them fraud. It has four parts:

- **Training pipeline.** Produces a versioned, checksummed model artifact and blocks the release if quality is too low.
- **REST scoring API.** FastAPI, with input validation, an optional API key, health probes and JSON logs.
- **Analyst dashboard.** Streamlit, for exploring the data, comparing models and scoring transactions.
- **Research benchmark.** Compares 6 models under 3 class-balancing strategies.

## Architecture

```mermaid
flowchart LR
    subgraph Data
        CSV[(creditcard.csv<br/>Git LFS)]
        OML[(OpenML #1597<br/>fallback download)]
    end

    subgraph pkg["fraud/ (shared Python package)"]
        direction TB
        DATA[data.py<br/>load · validate schema<br/>fingerprint · split]
        MOD[modeling.py<br/>pipelines · class balancing<br/>leak-free CV · cost threshold · metrics]
        REG[registry.py<br/>save / load artifact<br/>SHA-256 integrity check]
        CFG[config.py · logging_utils.py<br/>env settings · JSON logs]
    end

    subgraph Offline["Offline: batch jobs"]
        TRAIN[fraud.train<br/>train → threshold on validation<br/>→ test report → quality gate]
        BENCH[fraud_detection.py<br/>EDA + benchmark of 6 models<br/>× 3 balancing strategies]
    end

    ART[(artifacts/<br/>model.joblib<br/>metadata.json)]
    OUT[(outputs/<br/>plots · model_comparison.csv)]

    subgraph Online["Online: services"]
        API[fraud.api<br/>FastAPI :8000]
        UI[app.py<br/>Streamlit :8501]
    end

    CLIENT([Payment system /<br/>client apps])
    ANALYST([Fraud analyst])

    CSV --> DATA
    OML -. if CSV missing .-> DATA
    DATA --> TRAIN & BENCH & UI
    MOD --> TRAIN & BENCH & UI
    TRAIN -->|passes gate| REG --> ART
    BENCH --> OUT
    ART -->|load + verify| API & UI
    CLIENT -->|POST /v1/predict| API
    ANALYST --> UI
```

### Training flow (`python -m fraud.train`)

```mermaid
flowchart TD
    A[Load CSV] --> B{Schema valid?<br/>columns · types · nulls · labels}
    B -- no --> X1[Fail: SchemaError]
    B -- yes --> C[Stratified split<br/>60% train · 20% validation · 20% test]
    C --> D[Fit pipeline on train<br/>RobustScaler → GradientBoosting<br/>class weights for imbalance]
    D --> E[Choose threshold on validation<br/>min Σ missed-fraud amount + $5 × false alarms]
    E --> F[Score held-out test set<br/>PR-AUC · precision · recall · cost]
    F --> G{test PR-AUC ≥ --min-pr-auc?}
    G -- no --> X2[Exit 2, nothing saved]
    G -- yes --> H[Save model.joblib + metadata.json<br/>version · data SHA-256 · metrics<br/>git commit · library versions · artifact SHA-256]
```

### Scoring request flow (`POST /v1/predict`)

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant M as ModelBundle
    C->>A: POST /v1/predict {transactions: [...]}<br/>X-API-Key, X-Request-ID
    A->>A: Check API key (if FRAUD_API_KEY set) → 401
    A->>A: Validate payload (pydantic): types, Amount ≥ 0,<br/>no NaN/inf, no unknown fields → 422
    A->>A: Check batch size ≤ FRAUD_MAX_BATCH → 413
    A->>M: predict(DataFrame)
    M-->>A: probabilities, flags (p ≥ threshold)
    A-->>C: {model_version, threshold, predictions[]}<br/>+ X-Request-ID header
    A->>A: JSON access log (request id, status, latency)
```

### Design decisions

| Decision | Why |
|---|---|
| **One shared package** (`fraud/`) used by the CLI, API, dashboard and benchmark | One implementation of preprocessing and scoring, so training and serving can't drift apart. |
| **Preprocessing inside the sklearn `Pipeline`** | The scaler is fitted on training data only and travels with the model, so serving applies exactly the training transforms. |
| **Class weights by default; resampling only inside CV folds** | Oversampling before cross-validation copies fraud rows into validation folds and inflates scores. |
| **Models ranked by PR-AUC, not accuracy or ROC-AUC** | At a 0.17% fraud rate, accuracy and ROC-AUC look excellent for almost any model. |
| **Threshold chosen on validation by business cost** | Each missed fraud costs its amount and each false alarm costs a review (`FRAUD_REVIEW_COST`). The test set is never used for tuning. |
| **Versioned artifact with metadata and SHA-256** | Gives lineage (which data, code and library versions produced a model) and refuses corrupted or swapped files. |
| **Quality gate in the train CLI** (exit code 2) | CI/CD can block a release whose test PR-AUC drops below the floor. |
| **`Time` optional** | The OpenML copy of the dataset has no `Time` column. The model records which features it was trained on, and the API enforces them. |

## Project layout

```
fraud/                  shared package
  config.py             settings from environment variables
  data.py               loading, schema validation, fingerprint, split
  modeling.py           pipelines, balancing, CV, cost threshold, metrics
  registry.py           model artifact save/load + integrity check
  train.py              training CLI with quality gate
  api.py                FastAPI scoring service
  logging_utils.py      text / JSON logging
app.py                  Streamlit dashboard
fraud_detection.py      research benchmark + EDA plots (→ outputs/)
tests/                  pytest suite (synthetic data, no CSV needed)
Dockerfile              one image for train / api / dashboard
docker-compose.yml      train → api + dashboard
.github/workflows/ci.yml  lint, test, docker build
```

## Quick start

```bash
git lfs pull                                   # fetch creditcard.csv
pip install -r requirements-dev.txt

python -m fraud.train --min-pr-auc 0.7         # → artifacts/model.joblib + metadata.json
uvicorn fraud.api:app --port 8000              # API, docs at http://localhost:8000/docs
streamlit run app.py                           # dashboard at http://localhost:8501
python fraud_detection.py                      # full benchmark + plots (~15 min)
pytest && ruff check .                         # tests + lint
```

With Docker:

```bash
docker compose up --build      # trains, then starts api (:8000) and dashboard (:8501)
```

### Example request

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"transactions": [{"transaction_id": "tx-1", "Amount": 149.62,
        "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38, "V5": -0.34, "V6": 0.46, "V7": 0.24,
        "V8": 0.10, "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62, "V13": -0.99,
        "V14": -0.31, "V15": 1.47, "V16": -0.47, "V17": 0.21, "V18": 0.03, "V19": 0.40,
        "V20": 0.25, "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07, "V25": 0.13,
        "V26": -0.19, "V27": 0.13, "V28": -0.02}]}'
```

```json
{"model_version": "20261221093252", "threshold": 0.7565,
 "predictions": [{"transaction_id": "tx-1", "fraud_probability": 0.0267, "is_fraud": false}]}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness probe (always open) |
| `GET /ready` | Readiness: 503 until a model is loaded |
| `GET /v1/model` | Version, training date, metrics and data lineage of the loaded model |
| `POST /v1/predict` | Score 1 to `FRAUD_MAX_BATCH` transactions |

## Configuration

All settings come from environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `FRAUD_DATA_PATH` | `creditcard.csv` | Training data (downloaded from OpenML if missing) |
| `FRAUD_MODEL_DIR` | `artifacts` | Where the model artifact is written and read |
| `FRAUD_REVIEW_COST` | `5` | Cost of one false alarm, used to pick the threshold |
| `FRAUD_API_KEY` | *(unset)* | If set, `/v1/*` requires `X-API-Key` |
| `FRAUD_MAX_BATCH` | `1000` | Max transactions per request |
| `FRAUD_LOG_LEVEL` / `FRAUD_LOG_JSON` | `INFO` / `false` | Logging (JSON is on in Docker) |
| `FRAUD_SEED` | `42` | Random seed for splits and models |

## Model results

Test set: 20% of the data held out, 98 frauds, real fraud rate. Each threshold was chosen on the validation set.
From `python fraud_detection.py`:

| Model | Balancing | PR-AUC | Precision | Recall | Cost |
|---|---|---|---|---|---|
| Gradient Boosting | oversampling | **0.870** | 0.28 | **0.90** | $2,443 |
| Random Forest | oversampling | 0.861 | **0.95** | 0.76 | $4,404 |
| Random Forest | class weights | 0.857 | **0.95** | 0.74 | $4,405 |
| Gradient Boosting (tuned) | class weights | 0.811 | 0.63 | 0.86 | $2,092 |
| Gradient Boosting (**production default**) | class weights | 0.735 | 0.58 | 0.87 | $2,149 |
| Logistic Regression | class weights | 0.719 | 0.62 | 0.85 | **$2,088** |
| SVM | undersampling | 0.630 | 0.55 | 0.70 | $3,024 |
| K-Means (baseline) | undersampling | 0.260 | 0.77 | 0.34 | $7,454 |

Cost is the fraud amount missed plus $5 for each false alarm. With only 98 test frauds, differences of a few points
are within noise. The highest PR-AUC isn't always the cheapest model, because the cost-based threshold trades
precision for recall. Choose the production model with `--model` and `--sampling`.

## Security notes

- **Model files are pickles.** Load only artifacts produced by your own pipeline. The SHA-256 check catches
  corruption and swapped files, but it does not replace access control on the model store.
- **The API key is a shared secret.** In production, put the API behind a gateway with TLS and per-client credentials.
- **The container runs as a non-root user** (uid 10001).

## Deploying the dashboard on Streamlit Community Cloud

On [share.streamlit.io](https://share.streamlit.io), choose **Create app**, then this repo, then `app.py`. Without a
trained artifact, the dashboard still trains models in the browser session. Oversampling may exceed the free tier's
memory.
