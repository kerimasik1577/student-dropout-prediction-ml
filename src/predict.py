"""Load the original classifier or a versioned, unified training artifact."""
import hashlib
import io
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data_ingestion import validate_features
from .preprocessing import Preprocessor
from .settings import ROOT, load_config


class Predictor:
    """Single and batch inference using identical ordered preprocessing."""

    def __init__(self, model: Any, preprocessor: Preprocessor, data: dict[str, Any], threshold: float):
        self.model, self.preprocessor, self.data, self.threshold = model, preprocessor, data, threshold
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid decision threshold")
        if model.n_features_in_ != len(preprocessor.final_features):
            raise ValueError("Model and input feature counts do not match")
        if list(model.feature_name_) != [field.replace(" ", "_") for field in preprocessor.final_features]:
            raise ValueError("Model input names and preprocessing do not match")
        if set(model.classes_) != {data["dropout_label"], data["graduate_label"]}:
            raise ValueError("Model is not the expected binary classifier")
        self.graduate_index = list(model.classes_).index(data["graduate_label"])

    @classmethod
    def load(cls, artifact_path: str | Path | None = None) -> "Predictor":
        """Load a trusted opt-in bundle; otherwise serve the checked-in model."""
        path = artifact_path or os.environ.get("MODEL_BUNDLE")
        if path:
            bundle = joblib.load(path)
            if bundle["version"] != 1:
                raise ValueError("Unsupported model bundle version")
            return cls(bundle["model"], bundle["preprocessor"], bundle["data"], bundle["threshold"])
        return cls.from_legacy(load_config())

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
        return cls(model, prep, config["data"], config["training"]["graduate_threshold"])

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
            dict(prediction=graduate if p >= self.threshold else dropout,
                 dropout_probability=float(1 - p), graduate_probability=float(p))
            for p in probabilities
        ]
