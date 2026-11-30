"""Test native registry upload, model parity, and clean opt-in fallback behavior."""

from pathlib import Path

import joblib
import mlflow.pyfunc
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.data_ingestion import load_dataset
from src.predict import Predictor
from src.settings import ROOT, load_config
from src.tracking import load_latest_bundle, log_experiment


@pytest.fixture
def local_tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Isolate each MLflow-backed test from the real project registry."""
    uri = f"sqlite:///{tmp_path / 'isolated' / 'mlflow.db'}"
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    return uri


def test_evaluation_logs_only_allowlisted_artifacts(tmp_path: Path, local_tracking: str) -> None:
    """Store scalar metrics, training params and approved reports but not raw rows."""
    metrics = {"accuracy": 0.90, "auc": 0.94, "confusion": [[1, 0], [0, 1]], "bad": float("nan")}
    for name in ("metrics.json", "confusion_matrix.png", "private.csv"):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    config = load_config()
    config.setdefault("mlflow", {})["tracking_uri"] = local_tracking
    run_id = log_experiment(config, metrics, tmp_path, run_name="evaluation")
    client = MlflowClient(tracking_uri=local_tracking, registry_uri=local_tracking)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.metrics == {"accuracy": 0.9, "auc": 0.94}
    assert run.data.params["seed"] == str(config["training"]["seed"])
    assert run.data.params["lightgbm.num_leaves"] == str(
        config["training"]["lightgbm"]["num_leaves"]
    )
    assert {artifact.path for artifact in client.list_artifacts(run_id, "evaluation")} == {
        "evaluation/metrics.json",
        "evaluation/confusion_matrix.png",
    }
    with pytest.raises(LookupError, match="No compatible READY"):
        load_latest_bundle(config)


def test_native_model_registration_loading_and_checksum(
    tmp_path: Path,
    local_tracking: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native pyfunc and downloaded bundle reproduce the shipped score exactly."""
    config = load_config()
    config.setdefault("mlflow", {})["tracking_uri"] = local_tracking
    legacy = Predictor.from_legacy(config)
    target = tmp_path / "model.joblib"
    joblib.dump(
        {
            "version": 1,
            "model": legacy.model,
            "preprocessor": legacy.preprocessor,
            "data": legacy.data,
            "threshold": legacy.threshold,
        },
        target,
    )
    run_id = log_experiment(
        config, {"accuracy": 1.0}, tmp_path, run_name="training", bundle_path=target
    )
    client = MlflowClient(tracking_uri=local_tracking, registry_uri=local_tracking)
    [registered] = client.search_model_versions()
    assert registered.run_id == run_id
    assert registered.status == "READY"
    [logged] = client.search_logged_models([client.get_run(run_id).info.experiment_id])
    assert logged.source_run_id == run_id

    X, _ = load_dataset(ROOT / config["data"]["path"], config["data"])
    X = X.head(3)
    expected = pd.DataFrame(legacy.predict(X.to_dict(orient="records")), index=X.index)

    info = load_latest_bundle(config)
    predictor = Predictor(info["model"], info["preprocessor"], info["data"], info["threshold"])
    actual = pd.DataFrame(predictor.predict(X.to_dict(orient="records")), index=X.index)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    with monkeypatch.context() as environment:
        environment.setenv("MLFLOW_TRACKING_URI", local_tracking)
        environment.setenv("MLFLOW_REGISTRY_URI", local_tracking)
        native = mlflow.pyfunc.load_model(f"models:/{registered.name}/{registered.version}")
    pd.testing.assert_frame_equal(native.predict(X), expected, check_exact=True)
    client.set_model_version_tag(
        registered.name, registered.version, "student_pipeline_bundle_sha256", "0" * 64
    )
    with pytest.raises(ValueError, match="integrity metadata"):
        load_latest_bundle(config)
