"""Evaluate the preserved model on the notebook's holdout and write reports."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .data_ingestion import load_dataset
from .predict import Predictor
from .settings import DEFAULT_CONFIG, ROOT, load_config

LOGGER = logging.getLogger(__name__)


def holdout(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Reproduce the stratified, seeded notebook split."""
    X, y = load_dataset(ROOT / config["data"]["path"], config["data"])
    train = config["training"]
    return train_test_split(
        X, y, test_size=train["test_size"], random_state=train["seed"], stratify=y
    )


def evaluate(
    predictor: Predictor,
    X: pd.DataFrame,
    y: pd.Series,
    report_dir: Path,
    source: str,
) -> dict[str, Any]:
    """Report binary discrimination and thresholded decisions, without logging rows."""
    graduate, dropout = predictor.data["graduate_label"], predictor.data["dropout_label"]
    probs = predictor.probabilities(X)
    predictions = np.where(probs >= predictor.threshold, graduate, dropout)
    is_graduate = y.eq(graduate)
    labels = [dropout, graduate]
    cm = confusion_matrix(y, predictions, labels=labels)
    result = {
        "source": source,
        "split": "notebook stratified holdout protocol; not an external validation set",
        "rows": len(y),
        "feature_count": len(predictor.preprocessor.final_features),
        "graduate_threshold": predictor.threshold,
        "accuracy": accuracy_score(y, predictions),
        "dropout_precision": precision_score(y, predictions, pos_label=dropout, zero_division=0),
        "dropout_recall": recall_score(y, predictions, pos_label=dropout, zero_division=0),
        "dropout_f1": f1_score(y, predictions, pos_label=dropout, zero_division=0),
        "graduate_roc_auc": roc_auc_score(is_graduate, probs),
        "confusion_matrix_labels": labels,
        "confusion_matrix": cm.tolist(),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, colorbar=False)
    fig.savefig(report_dir / "confusion_matrix.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(is_graduate, probs, ax=ax, name="Graduate")
    fig.savefig(report_dir / "roc_curve.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    gains = predictor.model.booster_.feature_importance(importance_type="gain")
    strongest = np.argsort(gains)[-20:]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([predictor.preprocessor.final_features[i] for i in strongest], gains[strongest])
    ax.set(title="LightGBM feature importance", xlabel="Total split gain")
    fig.savefig(report_dir / "feature_importance.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info(
        "Evaluated %d rows. Accuracy %.4f, dropout recall %.4f",
        len(y),
        result["accuracy"],
        result["dropout_recall"],
    )
    return result


def main() -> None:
    """Run evaluation against the configured dataset and selected artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    _, X, _, y = holdout(config)
    predictor = (
        Predictor.from_bundle(joblib.load(args.artifact), config)
        if args.artifact
        else Predictor.from_legacy(config)
    )
    reports = args.output or ROOT / config["paths"]["reports"] / "evaluation"
    metrics = evaluate(
        predictor,
        X,
        y,
        reports,
        "custom artifact" if args.artifact else "preserved repository artifact",
    )
    if not args.no_tracking:
        from .tracking import log_experiment

        log_experiment(config, metrics, reports, run_name="evaluate")


if __name__ == "__main__":
    main()
