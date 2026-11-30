"""Load the original classifier or a versioned, unified training artifact."""

import hashlib
import io
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data_ingestion import validate_features
from .preprocessing import Preprocessor
from .settings import ROOT, load_config

LOGGER = logging.getLogger(__name__)


class Predictor:
    """Single and batch inference using identical ordered preprocessing."""

    def __init__(
        self,
        model: Any,
        preprocessor: Preprocessor,
        data: dict[str, Any],
        threshold: float,
        explanation_size: int = 8,
    ):
        self.model, self.preprocessor, self.data, self.threshold = (
            model,
            preprocessor,
            data,
            threshold,
        )
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid decision threshold")
        if model.n_features_in_ != len(preprocessor.final_features):
            raise ValueError("Model and input feature counts do not match")
        if list(model.feature_name_) != [
            field.replace(" ", "_") for field in preprocessor.final_features
        ]:
            raise ValueError("Model input names and preprocessing do not match")
        if set(model.classes_) != {data["dropout_label"], data["graduate_label"]}:
            raise ValueError("Model is not the expected binary classifier")
        self.explanation_size = max(1, min(explanation_size, len(preprocessor.final_features)))
        self.graduate_index = list(model.classes_).index(data["graduate_label"])

    @classmethod
    def load(cls, artifact_path: str | Path | None = None) -> "Predictor":
        """Load a trusted opt-in bundle; otherwise serve the checked-in model."""
        config = load_config()
        path = artifact_path or os.environ.get("MODEL_BUNDLE")
        if path:
            return cls.from_bundle(joblib.load(path), config)
        source = os.environ.get("MODEL_SOURCE", "local")
        if source == "mlflow":
            try:
                from .tracking import load_latest_bundle

                return cls.from_bundle(load_latest_bundle(config), config)
            except Exception as error:
                LOGGER.warning(
                    "MLflow model unavailable (%s); using preserved local artifact.",
                    type(error).__name__,
                )
        elif source != "local":
            raise ValueError("MODEL_SOURCE must be local or mlflow")
        return cls.from_legacy(config)

    @classmethod
    def from_bundle(cls, bundle: dict[str, Any], config: dict[str, Any]) -> "Predictor":
        """Validate bundle metadata and apply the configured explanation size."""
        if bundle["version"] != 1:
            raise ValueError("Unsupported model bundle version")
        expected = config["data"]
        if any(
            bundle["data"][k] != expected[k]
            for k in ("features", "integer_features", "graduate_label", "dropout_label")
        ):
            raise ValueError("Model bundle and serving schemas do not match")
        data = {
            **bundle["data"],
            "contract_path": expected.get("contract_path", bundle["data"].get("contract_path")),
        }
        return cls(
            bundle["model"],
            bundle["preprocessor"],
            data,
            bundle["threshold"],
            config.get("explainability", {}).get("top_features", 8),
        )

    @classmethod
    def from_legacy(cls, config: dict[str, Any]) -> "Predictor":
        """Rebuild the frozen preprocessing schema around the unmodified model."""

        def checked_load(key: str) -> Any:
            payload = (ROOT / config["paths"][key]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != config["legacy_sha256"][key]:
                raise ValueError(f"Artifact checksum mismatch: {key}")
            return joblib.load(io.BytesIO(payload))

        model = checked_load("legacy_model")
        top = checked_load("legacy_top")
        final = checked_load("legacy_features")
        derived_count = len(top) * (len(top) - 1) + 3
        prep = Preprocessor(final[:-derived_count], top, final, config["training"]["ratio_epsilon"])
        return cls(
            model,
            prep,
            config["data"],
            config["training"]["graduate_threshold"],
            config.get("explainability", {}).get("top_features", 8),
        )

    def probabilities(self, frame: pd.DataFrame) -> np.ndarray:
        """Return Graduate probabilities in the order of the input records."""
        clean = validate_features(frame, self.data)
        return self.model.predict_proba(self.preprocessor.transform(clean))[:, self.graduate_index]

    def predict(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return one prediction and both class probabilities per raw record."""
        if any(set(row) != set(self.data["features"]) for row in rows):
            raise ValueError("Each record must have the exact feature schema")
        frame = pd.DataFrame.from_records(rows)
        probabilities = self.probabilities(frame)
        graduate, dropout = self.data["graduate_label"], self.data["dropout_label"]
        return [
            dict(
                prediction=graduate if p >= self.threshold else dropout,
                dropout_probability=float(1 - p),
                graduate_probability=float(p),
            )
            for p in probabilities
        ]

    def explain(self, row: dict[str, Any]) -> dict[str, Any]:
        """Explain graduate log-odds with native additive TreeSHAP values."""
        clean = validate_features(pd.DataFrame.from_records([row]), self.data)
        engineered = self.preprocessor.transform(clean)
        values = np.asarray(
            self.model.booster_.predict(engineered, pred_contrib=True, num_threads=1)
        )[0]
        if self.graduate_index == 0:
            values = -values
        signed = values[:-1]
        # Prefer the strongest contributors in both directions if both are present.
        positive = sorted((i for i, v in enumerate(signed) if v > 0), key=lambda i: -signed[i])
        negative = sorted((i for i, v in enumerate(signed) if v < 0), key=lambda i: signed[i])
        limit = self.explanation_size
        chosen = positive[: (limit + 1) // 2] + negative[: limit // 2]
        included = set(chosen)
        others = sorted(
            (i for i in positive + negative if i not in included), key=lambda i: -abs(signed[i])
        )
        chosen.extend(others[: limit - len(chosen)])
        chosen.sort(key=lambda i: -abs(signed[i]))
        return {
            "baseline_log_odds": float(values[-1]),
            "graduate_log_odds": float(values.sum()),
            "contributions": [
                {
                    "feature": self.preprocessor.final_features[i],
                    "contribution_log_odds": float(signed[i]),
                }
                for i in chosen
            ],
        }
