"""Notebook-equivalent feature engineering, with selection fit on train only."""

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def first_stage(raw: pd.DataFrame) -> pd.DataFrame:
    """Derive the eight original semester and financial features, in order."""
    frame = raw.copy()
    first, second = "Curricular units 1st sem", "Curricular units 2nd sem"
    for kind in ("approved", "enrolled"):
        frame[f"total_units_{kind}"] = frame[f"{first} ({kind})"] + frame[f"{second} ({kind})"]
    enrolled = frame["total_units_enrolled"]
    frame["overall_success_rate"] = (
        frame["total_units_approved"].div(enrolled.where(enrolled > 0)).fillna(0)
    )
    frame["grade_trend"] = frame[f"{second} (grade)"] - frame[f"{first} (grade)"]
    for sem, prefix in ((2, second), (1, first)):
        evaluations = frame[f"{prefix} (evaluations)"]
        frame[f"sem{sem}_eval_efficiency"] = (
            frame[f"{prefix} (approved)"].div(evaluations.where(evaluations > 0)).fillna(0)
        )
    frame["financial_risk_score"] = (
        frame["Debtor"] + (1 - frame["Tuition fees up to date"]) + (1 - frame["Scholarship holder"])
    )
    frame["first_year_grade_avg"] = (frame[f"{first} (grade)"] + frame[f"{second} (grade)"]) / 2
    return frame


def interactions(base: pd.DataFrame, top: list[str], epsilon: float) -> pd.DataFrame:
    """Build pairwise products/ratios and aggregate only the selected inputs."""
    result = base.copy()
    for a, b in combinations(top, 2):
        result[f"{a}_x_{b}"] = base[a] * base[b]
        result[f"{a}_ratio_{b}"] = base[a] / (base[b] + epsilon)
    result["row_mean"] = base.mean(axis=1)
    result["row_std"] = base.std(axis=1)
    result["row_median"] = base.median(axis=1)
    return result


@dataclass(frozen=True)
class Preprocessor:
    """Frozen ordered feature selection; safe to reuse for unseen records."""

    base_features: list[str]
    top_features: list[str]
    final_features: list[str]
    epsilon: float

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Apply row-local transformations and restore the fitted feature order."""
        frame = interactions(first_stage(raw)[self.base_features], self.top_features, self.epsilon)
        frame = frame.loc[:, self.final_features]
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("Inputs yielded non-finite engineered features")
        return frame

    @classmethod
    def fit(cls, X: pd.DataFrame, y: pd.Series, config: dict[str, Any]) -> "Preprocessor":
        """Fit the notebook Random Forest feature selector on training rows."""
        frame = first_stage(X)
        selector = RandomForestClassifier(random_state=config["seed"], **config["selector"]).fit(
            frame, y
        )
        importance = pd.Series(selector.feature_importances_, index=frame.columns).sort_values(
            ascending=False
        )
        base = importance.index[
            importance.cumsum().shift(1, fill_value=0) < config["cumulative_importance"]
        ].tolist()
        top = importance.head(config["top_k"]).index.tolist()
        if not set(top) <= set(base):
            raise ValueError("Importance cutoff omitted required interaction features")
        epsilon = config["ratio_epsilon"]
        final = interactions(frame[base].iloc[:1], top, epsilon).columns.tolist()
        return cls(base, top, final, epsilon)
