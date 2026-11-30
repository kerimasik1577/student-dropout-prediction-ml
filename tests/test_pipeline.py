"""Regression checks for the preserved model and the new end-to-end workflow."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.data_ingestion import validate_features
from src.evaluate import evaluate, holdout
from src.predict import Predictor
from src.preprocessing import first_stage
from src.settings import load_config
from src.train import train


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    """Exercise the original checked-in model, not a fake estimator."""
    return Predictor.load()


@pytest.fixture(scope="module")
def test_set() -> tuple[pd.DataFrame, pd.Series]:
    """Use the historical notebook's held-out records."""
    _, frame, _, labels = holdout(load_config())
    return frame, labels


def test_preprocess_shape_and_order(predictor: Predictor, test_set: tuple) -> None:
    frame, _ = test_set
    engineered = predictor.preprocessor.transform(frame.head(5))
    assert engineered.shape == (5, 57)
    assert engineered.columns.tolist() == predictor.preprocessor.final_features
    assert all(pd.api.types.is_numeric_dtype(t) for t in engineered.dtypes)
    assert np.isfinite(engineered.to_numpy()).all()
    base = first_stage(frame.head(5))[predictor.preprocessor.base_features]
    np.testing.assert_allclose(engineered["row_median"], np.median(base, axis=1))
    np.testing.assert_allclose(engineered["row_std"], np.std(base, axis=1, ddof=1))


def test_zero_division_and_schema(predictor: Predictor, test_set: tuple) -> None:
    frame = test_set[0].head(1).copy()
    for sem in ("1st", "2nd"):
        for kind in ("evaluations", "enrolled", "approved"):
            frame[f"Curricular units {sem} sem ({kind})"] = 0
    derived = first_stage(frame).iloc[0]
    assert (
        derived[["overall_success_rate", "sem1_eval_efficiency", "sem2_eval_efficiency"]]
        .eq(0)
        .all()
    )
    assert np.isfinite(predictor.probabilities(frame)).all()
    with pytest.raises(ValueError, match="extra"):
        validate_features(frame.assign(Target="Graduate"), predictor.data)
    bad = frame.copy()
    bad["GDP"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        predictor.probabilities(bad)


def test_model_labels_and_order(predictor: Predictor, test_set: tuple) -> None:
    frame, _ = test_set
    rows = frame.head(5).to_dict(orient="records")
    forward = predictor.predict(rows)
    assert len(forward) == 5
    assert forward == list(reversed(predictor.predict(list(reversed(rows)))))
    for result in forward:
        p = result["graduate_probability"]
        assert p + result["dropout_probability"] == pytest.approx(1)
        assert result["prediction"] == ("Graduate" if p >= 0.65 else "Dropout")


def test_original_holdout_is_unchanged(
    predictor: Predictor, test_set: tuple, tmp_path: Path
) -> None:
    frame, labels = test_set
    metrics = evaluate(predictor, frame, labels, tmp_path, "original artifact")
    assert metrics["confusion_matrix"] == [[243, 41], [23, 419]]
    assert metrics["graduate_roc_auc"] == pytest.approx(0.9528631062392454)
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    assert all(
        (tmp_path / file).stat().st_size > 0
        for file in ("confusion_matrix.png", "roc_curve.png", "feature_importance.png")
    )


def test_retraining_preserves_holdout_predictions(
    predictor: Predictor, test_set: tuple, tmp_path: Path
) -> None:
    target = train(output=tmp_path / "unified.joblib", report_dir=tmp_path / "reports", track=False)
    refit = Predictor.load(target)
    frame, _ = test_set
    np.testing.assert_allclose(
        refit.probabilities(frame), predictor.probabilities(frame), rtol=0, atol=1e-12
    )


def test_api_with_original_artifact(predictor: Predictor, test_set: tuple) -> None:
    rows = test_set[0].head(5).to_dict(orient="records")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["model_ready"]
        batch = client.post("/predict-batch", json={"students": rows})
        single = client.post("/predict", json=rows[0])
        assert batch.status_code == single.status_code == 200
        assert batch.json()["predictions"] == predictor.predict(rows)
        result = single.json()
        explanation = result.pop("explanation")
        assert result == batch.json()["predictions"][0]
        logged_odds = explanation["graduate_log_odds"]
        assert 1 / (1 + np.exp(-logged_odds)) == pytest.approx(result["graduate_probability"])
        assert 1 <= len(explanation["contributions"]) <= 8
        assert all(
            x["feature"] in predictor.preprocessor.final_features
            for x in explanation["contributions"]
        )


def test_registry_is_opt_in(monkeypatch: pytest.MonkeyPatch, predictor: Predictor) -> None:
    """Use the registry when selected and preserve a working offline fallback."""
    from src import tracking

    calls = []

    def fail(config: dict) -> dict:
        calls.append(config)
        raise RuntimeError("Unavailable")

    monkeypatch.delenv("MODEL_BUNDLE", raising=False)
    monkeypatch.delenv("MODEL_SOURCE", raising=False)
    monkeypatch.setattr(tracking, "load_latest_bundle", fail)
    Predictor.load()
    assert not calls
    monkeypatch.setenv("MODEL_SOURCE", "mlflow")
    fallback = Predictor.load()
    assert calls and fallback.preprocessor == predictor.preprocessor
