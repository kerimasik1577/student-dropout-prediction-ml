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


def train(
    config_path: Path = DEFAULT_CONFIG,
    output: Path | None = None,
    report_dir: Path | None = None,
    *,
    reference: Path | None = None,
    track: bool = True,
) -> Path:
    """Fit only on training rows, report held-out metrics, and save a bundle."""
    config = load_config(config_path)
    settings = config["training"]
    X_train, X_test, y_train, y_test = holdout(config)
    prep = Preprocessor.fit(X_train, y_train, settings)
    model = LGBMClassifier(random_state=settings["seed"], **settings["lightgbm"])
    model.fit(prep.transform(X_train), y_train)
    threshold = settings["graduate_threshold"]
    predictor = Predictor(model, prep, config["data"], threshold)
    reports = report_dir or ROOT / config["paths"]["reports"] / "training"
    metrics = evaluate(predictor, X_test, y_test, reports, "refitted LightGBM")
    destination = output or ROOT / config["paths"]["bundle"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "bundle.joblib"
        joblib.dump(
            {
                "version": 1,
                "model": model,
                "preprocessor": prep,
                "data": config["data"],
                "threshold": threshold,
            },
            temporary,
        )
        temporary.replace(destination)
    from .monitoring import write_reference
    from .validation import load_contract

    baseline = reference or (
        destination.with_name("reference_stats.json")
        if output
        else ROOT / config["monitoring"]["reference"]
    )
    write_reference(X_train, baseline, load_contract(ROOT / config["data"]["contract_path"]))
    if track:
        from shutil import copyfile

        from .tracking import log_experiment

        report_baseline = reports / "reference_stats.json"
        if baseline.resolve() != report_baseline.resolve():
            copyfile(baseline, report_baseline)
        log_experiment(config, metrics, reports, run_name="train", bundle_path=destination)
    LOGGER.info("Saved model and fitted preprocessing to %s", destination)
    return destination


def main() -> None:
    """Train from the command line without changing checked-in model files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train(
        args.config, args.output, args.reports, reference=args.reference, track=not args.no_tracking
    )


if __name__ == "__main__":
    main()
