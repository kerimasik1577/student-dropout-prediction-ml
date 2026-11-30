"""Fit the original LightGBM recipe and export a unified inference artifact."""
import argparse
import logging
import tempfile
from pathlib import Path

import joblib
from lightgbm import LGBMClassifier

from .evaluate import evaluate, holdout
from .predict import Predictor
from .preprocessing import Preprocessor
from .settings import DEFAULT_CONFIG, ROOT, load_config

LOGGER = logging.getLogger(__name__)


def train(config_path: Path = DEFAULT_CONFIG, output: Path | None = None,
          report_dir: Path | None = None) -> Path:
    """Fit only on training rows, report held-out metrics, and save a bundle."""
    config = load_config(config_path)
    settings = config["training"]
    X_train, X_test, y_train, y_test = holdout(config)
    prep = Preprocessor.fit(X_train, y_train, settings)
    model = LGBMClassifier(random_state=settings["seed"], **settings["lightgbm"])
    model.fit(prep.transform(X_train), y_train)
    threshold = settings["graduate_threshold"]
    predictor = Predictor(model, prep, config["data"], threshold)
    evaluate(predictor, X_test, y_test, report_dir or ROOT / config["paths"]["reports"] / "training",
             "refitted LightGBM")
    destination = output or ROOT / config["paths"]["bundle"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "bundle.joblib"
        joblib.dump({"version": 1, "model": model, "preprocessor": prep,
                     "data": config["data"], "threshold": threshold}, temporary)
        temporary.replace(destination)
    LOGGER.info("Saved model and fitted preprocessing to %s", destination)
    return destination


def main() -> None:
    """Train from the command line without changing checked-in model files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reports", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train(args.config, args.output, args.reports)


if __name__ == "__main__":
    main()
