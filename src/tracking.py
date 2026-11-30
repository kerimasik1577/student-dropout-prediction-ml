"""MLflow experiment tracking and opt-in loading from a trusted model registry."""

import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
from importlib.metadata import version
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import joblib
import pandas as pd
import yaml

from .settings import ROOT

if TYPE_CHECKING:
    from mlflow import MlflowClient

    from .predict import Predictor

LOGGER = logging.getLogger(__name__)
_REPORT_FILES = (
    "metrics.json",
    "confusion_matrix.png",
    "roc_curve.png",
    "feature_importance.png",
    "feature_importances.png",
    "reference_stats.json",
)
_BUNDLE = "student-pipeline.joblib"
_BUNDLE_METADATA = "student_pipeline_bundle_sha256"
_FORMAT_TAG = "student_pipeline_format"
_FORMAT_VERSION = "1"


def _settings(config: dict[str, Any]) -> tuple[str, str, str, str]:
    """Resolve a SQLite registry by default, or use a configured tracking server."""
    options = config.get("mlflow", {})
    uri = (
        os.getenv("MLFLOW_TRACKING_URI")
        or options.get("tracking_uri")
        or (f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
    )
    registry_uri = os.getenv("MLFLOW_REGISTRY_URI") or uri
    experiment = options.get("experiment", "student-dropout")
    name = options.get("model_name", "student-dropout-lightgbm")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(
            "The MLflow model name may contain only ASCII letters, digits, ., _, and -"
        )
    return uri, registry_uri, experiment, name


def _local_artifacts(uri: str) -> str | None:
    """Create the SQLite parent and keep local artifacts beside the database."""
    if not uri.startswith("sqlite:///"):
        return None
    from sqlalchemy.engine import make_url

    database = make_url(uri).database
    if not database or database == ":memory:":
        raise ValueError("Configure a persistent SQLite database for MLflow")
    root = Path(database).resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    return (root / "artifacts").as_uri()


def _flatten_params(values: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten just the training settings into MLflow-safe scalar parameters."""
    params = {}
    for key, value in sorted(values.items()):
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            params.update(_flatten_params(value, path))
        elif isinstance(value, (str, int, float, bool)) or value is None:
            params[path] = str(value)
        else:
            raise ValueError(f"Unsupported MLflow training parameter type: {path}")
    return params


def _experiment_id(client: "MlflowClient", name: str, uri: str) -> str:
    """Get or create an experiment safely across concurrent CLI invocations."""
    from mlflow.exceptions import MlflowException

    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        return str(experiment.experiment_id)
    try:
        location = _local_artifacts(uri)
        if location:
            location = location.rstrip("/") + "/" + hashlib.sha256(name.encode()).hexdigest()[:16]
        return client.create_experiment(name, artifact_location=location)
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
        experiment = client.get_experiment_by_name(name)
        if experiment is None:
            raise
        return str(experiment.experiment_id)


class _PyfuncPipeline:
    """Run the same Predictor for portable native MLflow scoring."""

    def __init__(self, predictor: "Predictor") -> None:
        self.predictor = predictor

    def predict(self, model_input: pd.DataFrame) -> pd.DataFrame:
        """Return binary labels and both probabilities with MLflow's tabular interface."""
        rows = model_input.to_dict(orient="records")
        return pd.DataFrame(self.predictor.predict(rows), index=model_input.index)


def _load_pyfunc(data_path: str) -> _PyfuncPipeline:
    """MLflow native Python flavor loader; use only with trusted model artifacts."""
    from .predict import Predictor

    return _PyfuncPipeline(Predictor.load(Path(data_path)))


def _write_model(path: Path, bundle_path: Path, config: dict[str, Any]) -> str:
    """Stage only source/contract and the trained bundle, never example input rows."""
    from mlflow.models import ModelSignature
    from mlflow.pyfunc import save_model
    from mlflow.types import ColSpec, DataType, Schema

    data = config["data"]
    integers = set(data["integer_features"])
    signature = ModelSignature(
        inputs=Schema(
            [
                ColSpec(DataType.long if name in integers else DataType.double, name)
                for name in data["features"]
            ]
        ),
        outputs=Schema(
            [
                ColSpec(DataType.string, "prediction"),
                ColSpec(DataType.double, "dropout_probability"),
                ColSpec(DataType.double, "graduate_probability"),
            ]
        ),
    )

    with TemporaryDirectory() as scratch:
        staging = Path(scratch)
        staged_bundle = staging / _BUNDLE
        shutil.copyfile(bundle_path, staged_bundle)
        with staged_bundle.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()

        source = staging / "src"
        source.mkdir()
        for name in (
            "__init__",
            "data_ingestion",
            "predict",
            "preprocessing",
            "settings",
            "tracking",
            "validation",
        ):
            original = ROOT / "src" / f"{name}.py"
            if original.is_file():
                shutil.copyfile(original, source / original.name)
        config_dir = staging / "config"
        config_dir.mkdir()
        safe_schema = {
            key: data[key]
            for key in ("features", "integer_features", "graduate_label", "dropout_label")
        }
        if data.get("contract_path"):
            from .validation import check_schema, load_contract

            contract = load_contract(data["contract_path"])
            check_schema(contract, data)
            safe_schema["contract_path"] = "config/data_contract.json"
            (config_dir / "data_contract.json").write_text(
                json.dumps(contract, allow_nan=False), encoding="utf-8"
            )
        safe_config = {
            "data": safe_schema,
            "explainability": {
                "top_features": config.get("explainability", {}).get("top_features", 8)
            },
        }
        (config_dir / "config.yaml").write_text(yaml.safe_dump(safe_config), encoding="utf-8")

        packages = (
            "mlflow",
            "joblib",
            "lightgbm",
            "numpy",
            "pandas",
            "PyYAML",
            "scikit-learn",
            "scipy",
        )
        save_model(
            path=str(path),
            loader_module="src.tracking",
            data_path=str(staged_bundle),
            code_paths=[str(source), str(config_dir)],
            signature=signature,
            metadata={_BUNDLE_METADATA: digest, _FORMAT_TAG: _FORMAT_VERSION},
            pip_requirements=[f"{package}=={version(package)}" for package in packages],
        )
        return digest


def log_experiment(
    config: dict[str, Any],
    metrics: dict[str, Any],
    report_dir: Path,
    *,
    run_name: str,
    bundle_path: Path | None = None,
) -> str:
    """Track a run and optionally register its native MLflow Python model.

    Only aggregate metrics, known plot/report files, and a fitted model are uploaded.
    """
    from mlflow import MlflowClient
    from mlflow.entities import LoggedModelStatus, Metric, Param
    from mlflow.exceptions import MlflowException

    uri, registry_uri, experiment, name = _settings(config)
    _local_artifacts(uri)
    if registry_uri != uri:
        _local_artifacts(registry_uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=registry_uri)
    experiment_id = _experiment_id(client, experiment, uri)
    run = client.create_run(
        experiment_id, run_name=run_name, tags={"application": "student-dropout"}
    )
    run_id = run.info.run_id
    try:
        params = _flatten_params(config["training"])
        values = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        }
        timestamp = int(run.info.start_time or 0)
        client.log_batch(
            run_id,
            params=[Param(key, value) for key, value in params.items()],
            metrics=[Metric(key, value, timestamp, 0) for key, value in values.items()],
        )
        for filename in _REPORT_FILES:
            artifact = report_dir / filename
            if artifact.is_file():
                client.log_artifact(run_id, str(artifact), artifact_path="evaluation")

        if bundle_path is not None:
            with TemporaryDirectory() as scratch:
                model_dir = Path(scratch) / "model"
                digest = _write_model(model_dir, bundle_path, config)
                logged = client.create_logged_model(
                    experiment_id,
                    name="student-pipeline",
                    source_run_id=run_id,
                    params=params,
                    model_type="lightgbm-tabular",
                )
                try:
                    client.log_model_artifacts(logged.model_id, str(model_dir))
                    client.finalize_logged_model(logged.model_id, LoggedModelStatus.READY)
                except Exception:
                    client.finalize_logged_model(logged.model_id, LoggedModelStatus.FAILED)
                    raise
                try:
                    client.create_registered_model(name)
                except MlflowException as error:
                    if error.error_code != "RESOURCE_ALREADY_EXISTS":
                        raise
                registered = client.create_model_version(
                    name,
                    logged.artifact_location,
                    run_id=run_id,
                    model_id=logged.model_id,
                    tags={_FORMAT_TAG: _FORMAT_VERSION, _BUNDLE_METADATA: digest},
                    await_creation_for=30,
                )
                LOGGER.info("Registered MLflow model %s version %s", name, registered.version)
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    LOGGER.info("Recorded MLflow run %s", run_id)
    return run_id


def load_latest_bundle(config: dict[str, Any]) -> dict[str, Any]:
    """Read the latest READY compatible model from a trusted, explicitly enabled registry."""
    from mlflow import MlflowClient
    from mlflow.artifacts import download_artifacts

    uri, registry_uri, _, name = _settings(config)
    _local_artifacts(uri)
    if registry_uri != uri:
        _local_artifacts(registry_uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=registry_uri)
    page_token = None
    selected = None
    while True:
        models = client.search_model_versions(
            f"name = '{name}'", max_results=100, page_token=page_token
        )
        for candidate in models:
            if (
                candidate.status == "READY"
                and candidate.tags.get(_FORMAT_TAG) == _FORMAT_VERSION
                and (selected is None or int(candidate.version) > int(selected.version))
            ):
                selected = candidate
        page_token = models.token
        if not page_token:
            break
    if selected is None:
        raise LookupError(f"No compatible READY versions in the MLflow registry for {name}")

    # MLflow 3.18 can ignore explicit URI arguments while resolving models:/.
    # Resolve the artifact location through the already configured registry client.
    model_uri = client.get_model_version_download_uri(name, selected.version).rstrip("/")
    with TemporaryDirectory() as scratch:
        options = {"tracking_uri": uri, "registry_uri": registry_uri, "dst_path": scratch}
        descriptor = Path(download_artifacts(artifact_uri=f"{model_uri}/MLmodel", **options))
        with descriptor.open(encoding="utf-8") as file:
            manifest = yaml.safe_load(file)
        expected = selected.tags.get(_BUNDLE_METADATA, "")
        flavor = manifest.get("flavors", {}).get("python_function", {})
        data_path = flavor.get("data")
        if (
            flavor.get("loader_module") != "src.tracking"
            or data_path != f"data/{_BUNDLE}"
            or not re.fullmatch(r"[0-9a-f]{64}", expected)
            or manifest.get("metadata", {}).get(_BUNDLE_METADATA) != expected
        ):
            raise ValueError("Unrecognized MLflow model artifact or integrity metadata")
        artifact = Path(download_artifacts(artifact_uri=f"{model_uri}/{data_path}", **options))
        payload = artifact.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("MLflow model bundle checksum mismatch")
        loaded = joblib.load(io.BytesIO(payload))
    if not isinstance(loaded, dict) or loaded.get("version") != 1:
        raise ValueError("Unrecognized model bundle version")
    LOGGER.info("Loaded MLflow registry version %s for %s", selected.version, name)
    return loaded
