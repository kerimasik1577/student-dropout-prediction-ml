"""Compatibility adapter for applications using the original inference entry point."""

from pathlib import Path

import pandas as pd

from .predict import Predictor


def predict_student_risk(
    student_raw_df: pd.DataFrame,
    model_path: str = "models/lightgbm_model.pkl",
    threshold: float = 0.65,
) -> pd.DataFrame:
    """Return the original presentation columns for feature-only input rows.

    An alternate path must point to a trusted unified artifact from src.train.
    """
    predictor = Predictor.load(
        None if Path(model_path) == Path("models/lightgbm_model.pkl") else model_path
    )
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    probabilities = predictor.probabilities(student_raw_df)
    return pd.DataFrame(
        [
            {
                "Prediction": "Graduate (Mezun Olabilir)"
                if p >= threshold
                else "Dropout (Terke Yatkın)",
                "Risk Status": "DÜŞÜK RİSK" if p >= threshold else "YÜKSEK RİSK",
                "Dropout Risk Pct": f"%{(1 - p) * 100:.2f}",
                "Graduate Probability": f"%{p * 100:.2f}",
            }
            for p in probabilities
        ],
        index=student_raw_df.index,
    )
