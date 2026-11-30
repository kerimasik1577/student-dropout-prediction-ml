# Student Dropout & Graduation Classification

A reproducible LightGBM application for classifying historical first-year student records as **Dropout** or **Graduate**. The repository turns the original notebook experiment into a shared training and inference pipeline with a FastAPI service, Streamlit demo, tests, and container images. By default, serving uses the original checked-in model, not an automatically promoted retrain.

## Problem and dataset

The [UCI Predict Students’ Dropout and Academic Success dataset](https://doi.org/10.24432/C5MC89) contains 4,424 records and 36 input fields from a Portuguese higher-education institution. Inputs cover enrollment, financial and demographic variables, and academic performance for the first two semesters (units enrolled, evaluated and approved, and grades). The checked-in semicolon-separated source is `data/data.csv`.

The notebook models two historical outcomes: 1,421 Dropout and 2,209 Graduate records. It excludes 794 Enrolled records. This is **not an enrollment-time prediction**: several key fields are only known at the end of the second semester. The binary scores should not be read as calibrated risk for students who are still enrolled.

### Feature engineering and model

1. Validate the exact raw schema and convert the numeric fields to consistent types. Do not use outcomes as inputs. Category codes are already numeric; there is no categorical encoder or train-time missing-value imputer in the preserved model.
2. Derive eight features: semester evaluation efficiency (two), total approved and enrolled units, overall success rate, financial risk score, mean first-year grade, and grade trend. A rate with a nonpositive denominator is zero, as in the notebook.
3. Fit a Random Forest feature selector on the training split only. Retain features up to the 98% cumulative importance cutoff, including the feature that reaches it. For the shipped model this gives 34 base inputs. The five highest-ranked features give 20 pairwise product/ratio terms (ratio epsilon: `1e-5`). The base-only row mean, sample standard deviation, and median bring the total to **57**.
4. Fit LightGBM on unscaled features (GBDT, 100 trees, 31 leaves, learning rate 0.1, random seed 42; the other learning parameters use LightGBM 4.6.0 defaults). The original scaler was used for other notebook experiments, not LightGBM. Predict Graduate when its model score is at least **0.65**; otherwise predict Dropout.

The predictor restores the fitted column order and uses the same transforms for single rows, batches, and evaluation. A refit saves the model, ordered preprocessing schema, input schema, and threshold as one versioned artifact. The original classifier and its metadata are checksum-verified and left untouched. The [research notebook](notebooks/Untitled.ipynb) remains unchanged for reference, including exploratory plots, SHAP and the PyTorch experiment.

## Evaluation

The 80/20 stratified split uses seed 42 (2,904 training / 726 holdout rows). The original artifact and clean refit returned **identical Graduate probabilities on all 726 holdout rows in the verified Python 3.12 environment**, with the following scores at the 0.65 cutoff:

| Artifact | Accuracy | Dropout precision | Dropout recall | Dropout F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Original and refitted LightGBM | 91.18% | 91.35% | 85.56% | 88.36% | 0.9529 |

Confusion matrix (rows actual, columns predicted; order Dropout, Graduate): `[[243, 41], [23, 419]]`. This matches the notebook's thresholded LightGBM holdout results, not external validation. At the original default decision rule the notebook reports **91.46%** LightGBM holdout accuracy (ROC-AUC 0.9529). Its default-rule exploratory holdout accuracy for the other candidates was 92.01% for PyTorch MLP, 91.87% for SVM, 91.74% for logistic regression, and 91.46% for Random Forest.

The original notebook's 10-fold comparison uses a different fold-local feature selection recipe (no 98% pruning before row statistics). These are **historical experiment results**, not performance claims about the deployed artifact:

| Notebook CV (mean ± SD, 0.65 cutoff) | Accuracy | Dropout recall | ROC-AUC |
|---|---:|---:|---:|
| LightGBM | 91.52% ± 1.01 | 87.62% ± 1.90 | 0.9550 |
| SVM | 90.85% ± 0.91 | 86.99% ± 2.67 | 0.9500 |
| Random Forest | 90.50% ± 1.46 | 89.02% ± 1.86 | 0.9539 |
| Logistic regression | 90.14% ± 0.89 | 88.18% ± 2.07 | 0.9519 |

## Project structure

```text
config/config.yaml       Dataset fields, paths, split and model parameters
data/data.csv            Original UCI source
models/                  Original model and metadata; generated/ for local refits
notebooks/Untitled.ipynb Original research and benchmark evidence
src/
  settings.py            Shared config
  data_ingestion.py      Schema and target validation
  preprocessing.py       Feature engineering and train-only selection
  train.py               Fit, evaluate and export the unified artifact
  evaluate.py            Holdout metrics and plots
  predict.py             Single/batch inference
  inference.py           Compatibility adapter for the original Python interface
api/main.py              FastAPI service
app/streamlit_app.py     Single and CSV batch demo
tests/                   Data, model, and HTTP regression checks
Dockerfile               Slim non-root API and UI images
docker-compose.yml       Local API + UI stack
```

## Quickstart

Use Python 3.12 from the repository root. The requirements omit notebook-only experiment packages such as PyTorch and SHAP.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.evaluate          # original artifact; metrics and PNGs in reports/generated/evaluation/
python -m src.train             # models/generated/predictor.joblib + reports/generated/training/
python -m src.evaluate --artifact models/generated/predictor.joblib
python -m pytest -q
```

Run the API (original model by default) and, in a second terminal, the UI:

```bash
uvicorn api.main:app
# Separate terminal, with the same environment active
streamlit run app/streamlit_app.py
```

Open [Swagger UI](http://127.0.0.1:8000/docs) for all fields and types, or the [Streamlit demo](http://127.0.0.1:8501). When intentionally testing a trusted refit, start the API with `MODEL_BUNDLE=models/generated/predictor.joblib uvicorn api.main:app`. Never load untrusted joblib/pickle files. `API_BASE_URL` configures the demo's API endpoint.

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | None | `{"status":"ok","model_ready":true}` |
| `POST /predict` | One flat JSON object with all 36 numeric fields | Label and both class probabilities |
| `POST /predict-batch` | `{"students":[...]}`, up to 1,000 rows | `{"predictions":[...]}`, in input order |

JSON keys follow the checked-in header exactly (including the trailing tab in `Daytime/evening attendance\t`), except `Target` must be omitted. Invalid input returns HTTP 400 and bodies exceeding 4 MiB return HTTP 413; unexpected prediction failures return HTTP 500 without request values. Model loading occurs once per API worker. The UI also accepts the source CSV and excludes the optional target column before submitting predictions.

```bash
python - <<'PY' > /tmp/dropout-example.json
import json
import pandas as pd
rows = pd.read_csv("data/data.csv", sep=";", nrows=1).drop(columns="Target")
print(json.dumps(rows.to_dict(orient="records")[0]))
PY
curl --fail-with-body -sS -H 'Content-Type: application/json' \
  --data-binary @/tmp/dropout-example.json http://127.0.0.1:8000/predict
```

### Containers

```bash
docker build --target api -t student-dropout-api .
docker run --rm -p 127.0.0.1:8000:8000 student-dropout-api
# Or start both services:
docker compose up --build
```

The runtime images do not package the training CSV. Compose binds the exposed ports to localhost. Keep the service private: before any network deployment, add authenticated access, TLS, request and rate limits, monitoring, and a retention policy. Review input code mappings and distributions against the UCI source before scoring any new population.

## Responsible use

This repository is a technical portfolio and research demo, not a student decision system. It uses demographic and socioeconomic information, was tested on one historical population, and has not established subgroup fairness, score calibration, or generalizability. Use public or synthetic records in the demo; do not paste identifiable student data into it. Do not use the scores for admissions, grading, discipline, eligibility, or other decisions about individual students.

**Dataset citation:** Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository, [doi:10.24432/C5MC89](https://doi.org/10.24432/C5MC89).
