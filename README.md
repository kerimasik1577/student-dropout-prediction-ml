# Student Dropout & Graduation Classification

An end-to-end ML project that takes a historical higher-education dataset from a research notebook through reproducible training, model registration, a prediction API, and input drift monitoring. LightGBM classifies first-year records as **Dropout** or **Graduate**.

[Quickstart](#quickstart) · [Model results](#model-results) · [Architecture](#architecture) · [Train and track](#train-and-track-experiments) · [API and monitoring](#api-and-monitoring)

> **Scope:** This is a research demo. It uses end-of-second-semester data, so it does not predict risk at enrollment. Use public or synthetic records.

| Fixed holdout | Accuracy | Dropout recall | ROC-AUC |
|---|---:|---:|---:|
| **726 rows** | **91.18%** | **85.56%** | **0.9529** |

The refit reproduced the original model's probabilities on all 726 rows. The API serves the preserved model by default.

## Quickstart

With Docker and the Compose plugin installed, run this from the repository root. The bundled model is ready to score without retraining.

```bash
make docker-up
```

Open Streamlit, submit the preset example values, and view the signed feature contributions. The values are independent defaults, not a real student profile.

| Service | Local URL |
|---|---|
| FastAPI / Swagger | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| Streamlit | [http://127.0.0.1:8501](http://127.0.0.1:8501) |
| MLflow UI | [http://127.0.0.1:5000](http://127.0.0.1:5000) |

Run `make docker-down` to stop the stack. Services bind to loopback; the serving images do not include the training CSV. For registry-backed serving and a Python-only setup, see [Train and track experiments](#train-and-track-experiments).

## Model results

The 80/20 stratified split uses seed 42 (2,904 training / 726 holdout rows). The original artifact and clean refit returned **identical Graduate probabilities on all 726 holdout rows in the verified Python 3.12 environment**, with the following scores at the 0.65 cutoff:

| Artifact | Accuracy | Dropout precision | Dropout recall | Dropout F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Original and refitted LightGBM | 91.18% | 91.35% | 85.56% | 88.36% | 0.9529 |

Confusion matrix (rows actual, columns predicted; order Dropout, Graduate): `[[243, 41], [23, 419]]`. This matches the notebook's thresholded LightGBM holdout results, not external validation.

<details>
<summary>Historical notebook benchmarks</summary>

At the original default decision rule the notebook reports **91.46%** LightGBM holdout accuracy (ROC-AUC 0.9529). Its default-rule exploratory holdout accuracy for the other candidates was 92.01% for PyTorch MLP, 91.87% for SVM, 91.74% for logistic regression, and 91.46% for Random Forest.

The original notebook's 10-fold comparison uses a different fold-local feature selection recipe (no 98% pruning before row statistics). These are **historical experiment results**, not performance claims about the deployed artifact:

| Notebook CV (mean ± SD, 0.65 cutoff) | Accuracy | Dropout recall | ROC-AUC |
|---|---:|---:|---:|
| LightGBM | 91.52% ± 1.01 | 87.62% ± 1.90 | 0.9550 |
| SVM | 90.85% ± 0.91 | 86.99% ± 2.67 | 0.9500 |
| Random Forest | 90.50% ± 1.46 | 89.02% ± 1.86 | 0.9539 |
| Logistic regression | 90.14% ± 0.89 | 88.18% ± 2.07 | 0.9519 |

</details>

## Architecture

```mermaid
flowchart LR
  D["UCI CSV · offline only"] --> V["Versioned data contract"]
  V --> T["Train + holdout evaluation"]
  T --> R["MLflow runs and model registry"]
  T --> B["Training-only reference histograms"]
  R -. "Opt-in latest ready version" .-> A["FastAPI · LightGBM + TreeSHAP"]
  L["Preserved local artifact"] --> A
  U["Streamlit"] <-->|"HTTP scoring"| A
  A -->|"Accepted inputs · aggregates only"| M["Bounded PSI monitoring"]
  B --> M
  M --> O["GET /monitor"]
```

### Repository map

| Component | Responsibility |
|---|---|
| `config/config.yaml`, `config/data_contract.json` | Model settings and validation rules for the 36 UCI fields |
| `src/data_ingestion.py`, `src/validation.py` | Semicolon CSV, schema, null, type, range and category validation |
| `src/preprocessing.py`, `src/train.py` | Notebook feature logic, train-only selection and unified artifact |
| `src/evaluate.py`, `src/tracking.py` | Holdout reports, tracked experiment runs, versioned registry |
| `src/predict.py`, `api/main.py` | Single/batch serving and individual native feature contributions |
| `src/monitoring.py`, `models/reference_stats.json` | Reference and recent input distribution summaries |
| `app/streamlit_app.py` | API-backed single-record and CSV demo |
| `Dockerfile.api`, `Dockerfile.ui`, `docker-compose.yml` | Non-root runtime images and three-service orchestration |
| `tests/`, `.github/workflows/ci.yml` | Tests, Ruff checks and container build verification |

## Dataset and model

The [UCI Predict Students’ Dropout and Academic Success dataset](https://doi.org/10.24432/C5MC89) contains 4,424 records and 36 input fields from a Portuguese higher-education institution. Inputs cover enrollment, financial and demographic variables, and academic performance for the first two semesters (units enrolled, evaluated and approved, and grades). The checked-in semicolon-separated source is `data/data.csv`.

The notebook models two historical outcomes: 1,421 Dropout and 2,209 Graduate records. It excludes 794 Enrolled records. This is **not an enrollment-time prediction**: several key fields are only known at the end of the second semester. The binary scores should not be read as calibrated risk for students who are still enrolled.

### Feature engineering and model

1. Validate the exact raw schema and convert the numeric fields to consistent types. Do not use outcomes as inputs. Category codes are already numeric; there is no categorical encoder or train-time missing-value imputer in the preserved model.
2. Derive eight features: semester evaluation efficiency (two), total approved and enrolled units, overall success rate, financial risk score, mean first-year grade, and grade trend. A rate with a nonpositive denominator is zero, as in the notebook.
3. Fit a Random Forest feature selector on the training split only. Retain features up to the 98% cumulative importance cutoff, including the feature that reaches it. For the shipped model this gives 34 base inputs. The five highest-ranked features give 20 pairwise product/ratio terms (ratio epsilon: `1e-5`). The base-only row mean, sample standard deviation, and median bring the total to **57**.
4. Fit LightGBM on unscaled features (GBDT, 100 trees, 31 leaves, learning rate 0.1, random seed 42; the other learning parameters use LightGBM 4.6.0 defaults). The original scaler was used for other notebook experiments, not LightGBM. Predict Graduate when its model score is at least **0.65**; otherwise predict Dropout.

The predictor restores the fitted column order and uses the same transforms for single rows, batches, and evaluation. A refit saves the model, ordered preprocessing schema, input schema, and threshold as one versioned artifact. The original classifier and its metadata are checksum-verified and left untouched. The [research notebook](notebooks/Untitled.ipynb) remains unchanged for reference, including exploratory plots, SHAP and the PyTorch experiment.

## Train and track experiments

Use Python 3.12 from the repository root. Notebook-only dependencies such as PyTorch and SHAP are not needed.

```bash
make setup
source .venv/bin/activate
make lint
make test
make train
python -m src.evaluate
```

Training creates `models/generated/predictor.joblib`, a training-only reference, and metrics plus confusion matrix, ROC, and feature-gain plots under `reports/generated/training/`. The eval CLI defaults to the original artifact and writes under `reports/generated/evaluation/`. It accepts `--artifact models/generated/predictor.joblib`; both CLIs accept `--no-tracking`.

### Switch model sources

By default experiments use a local SQLite-backed registry under `mlruns/`. Training logs parameters, metrics and reports and registers the full inference pipeline. Evaluation logs reports without registering a new version. No student rows are logged. Set `MLFLOW_TRACKING_URI` to use a trusted server instead; the Compose server keeps its own backend and artifacts under `mlruns/compose`.

```bash
# Default original model, with no registry connection:
uvicorn api.main:app

# Pick one alternative if needed:
MODEL_BUNDLE=models/generated/predictor.joblib uvicorn api.main:app
MODEL_SOURCE=mlflow uvicorn api.main:app

# In another terminal, against the HTTP API:
streamlit run app/streamlit_app.py
```

An explicit bundle has priority. Registry selection is opt-in and loads the newest ready, compatible version at startup, falling back to the original artifact if unavailable. There is no hot reload. For the Compose registry, run `MLFLOW_TRACKING_URI=http://127.0.0.1:5000 make train` while MLflow is running, then recreate the API with `MODEL_SOURCE=mlflow docker compose up -d api`. In a governed deployment, pin an approved version, isolate model writers, and never deserialize joblib or MLflow models from untrusted sources.

## API and monitoring

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | None | Model readiness |
| `POST /predict` | Flat JSON with 36 numeric features | Label, scores, signed feature contributions |
| `POST /predict-batch` | `{"students":[...]}`, up to 1,000 rows | Ordered predictions, without explanations |
| `GET /monitor` | None | Reference-vs-recent input drift and per-feature PSI when enough observations exist |

The input contract uses observed UCI min/max and allowed category codes. These are this demo's support boundaries, not universal facts. It requires exactly the original data fields, including the trailing tab in `Daytime/evening attendance\t`, and rejects missing values. Omit `Target` from JSON. Invalid payloads return HTTP 400 without echoing values; bodies above 4 MiB return 413.

```bash
python - <<'PY' > /tmp/dropout-example.json
import json
import pandas as pd
rows = pd.read_csv("data/data.csv", sep=";", nrows=1).drop(columns="Target")
print(json.dumps(rows.to_dict(orient="records")[0]))
PY
curl --fail-with-body -sS -H 'Content-Type: application/json' --data-binary @/tmp/dropout-example.json http://127.0.0.1:8000/predict
```

### Explain an individual result

The individual explanation uses LightGBM's native TreeSHAP. Positive contributions favor Graduate; negative contributions favor Dropout. The full contribution vector plus its baseline reconstructs model log-odds. The API shows only top drivers, so the displayed subset need not sum to the full score. These contributions are neither probability-point changes nor causal explanations.

### Monitor input drift

Training rows alone define the drift reference histograms. The service computes Population Stability Index (PSI), a heuristic for changes in marginal input distributions. It writes only sealed aggregate histograms to `logs/predictions.jsonl`: no individual student rows, scores, labels or identifiers. By default the monitor requires 50 accepted rows across eligible completed windows with at least 20 rows per five-minute window, and retains at most 100 windows. Small windows are discarded. Default per-feature PSI cutoffs are 0.10 (watch) and 0.25 (high). Contract-rejected requests do not enter this sample. Input drift is not concept drift, model accuracy or fairness.

For a different training population, publish the matching reference and start a fresh monitoring window. Set `MONITORING_REFERENCE` to use that reference in a custom API launch.

### Deployment boundaries

Before a controlled deployment, add TLS, authentication, rate limits, durable storage, separate registry access controls, backup/retention, and metrics/log monitoring. The local file-based drift monitor is intended for one serving worker. CI checks Ruff lint/format, pytest and both image builds; it does not deploy or promote models.

## Responsible use

This is a technical and research demo, not a student decision system. It uses demographic and socioeconomic information, was tested on one historical population, and has not established subgroup fairness, calibration, or generalizability. Use public or synthetic records; do not upload identifiable student data. Do not use scores for admissions, grading, discipline, eligibility, or other individual-level decisions.

**Dataset citation:** Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository, [doi:10.24432/C5MC89](https://doi.org/10.24432/C5MC89).
