"""Privacy-conscious input drift measurement with bounded, sealed windows."""

import argparse
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .settings import DEFAULT_CONFIG, ROOT, load_config
from .validation import load_contract, validate_domains

LOGGER = logging.getLogger(__name__)
DEFAULT_REFERENCE = ROOT / "models" / "reference_stats.json"
DEFAULT_LOG = ROOT / "logs" / "predictions.jsonl"
PSI_THRESHOLDS = {"watch": 0.1, "high": 0.25}


def _digest(value: Any) -> str:
    """Fingerprint only public schema and aggregate data, never a row."""
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _histogram(values: np.ndarray, spec: dict[str, Any]) -> list[int]:
    """Count rows on the fixed training-defined support plus overflow."""
    if spec["kind"] == "category":
        levels = np.asarray(spec["categories"])
        indices = np.searchsorted(levels, values)
        matches = (indices < len(levels)) & (values == levels[np.minimum(indices, len(levels) - 1)])
        indices = np.where(matches, indices, len(levels))
        size = len(levels) + 1
    else:
        edges = spec["edges"]
        indices = np.searchsorted(edges, values, side="right")
        size = len(edges) + 1
    return np.bincount(indices, minlength=size).tolist()


def _write_text(path: Path, content: str, *, mode: int = 0o600) -> None:
    """Atomically replace a file, restricting permission by default."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, filename = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    tmp = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as destination:
            destination.write(content)
            destination.flush()
            os.fsync(destination.fileno())
        tmp.chmod(mode)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_reference(X_train: pd.DataFrame, path: Path, schema: dict[str, Any]) -> dict[str, Any]:
    """Fit histogram definitions and distribution counts to training features only."""
    if X_train.empty or list(X_train.columns) != list(schema["fields"]):
        raise ValueError("Training reference requires nonempty canonical feature columns.")
    validate_domains(X_train, schema)
    features: dict[str, Any] = {}
    for name, field in schema["fields"].items():
        values = X_train[name].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Training reference contains invalid observations.")
        if "allowed" in field:
            spec = {"kind": "category", "categories": np.unique(values).astype(int).tolist()}
        else:
            low, high = values.min(), values.max()
            if low == high:
                # Separate exact constants from values in either tail.
                edges = [float(low), float(np.nextafter(high, np.inf))]
            else:
                edges = [
                    float(x)
                    for x in np.unique(np.quantile(values, np.arange(1, 10) / 10))
                    if low < x < high
                ]
                if not edges:
                    edges = [float((low + high) / 2)]
            spec = {"kind": "numeric", "edges": edges}
        spec["counts"] = _histogram(values, spec)
        features[name] = spec

    result = {
        "version": 1,
        "source": "Stratified notebook-protocol training split only (no labels stored)",
        "sample_count": len(X_train),
        "contract_sha256": _digest(schema),
        "features": features,
    }
    _write_text(path, json.dumps(result, indent=2, allow_nan=False) + "\n", mode=0o644)
    return result


@contextmanager
def _exclusive_file(path: Path) -> Iterator[None]:
    """Serialize cross-process readers and atomic replacements on POSIX and Windows."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)

            def unlock() -> None:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)

            def unlock() -> None:
                fcntl.flock(fd, fcntl.LOCK_UN)

        try:
            yield
        finally:
            unlock()
    finally:
        os.close(fd)


def _psi(reference: list[int], actual: list[int]) -> float:
    """Compare two normalized histograms using 0.5 pseudocount smoothing."""
    left, right = np.asarray(reference, dtype=float) + 0.5, np.asarray(actual, dtype=float) + 0.5
    p, q = left / left.sum(), right / right.sum()
    return float(np.sum((q - p) * np.log(q / p)))


class DriftMonitor:
    """Keep no individual rows or scores; store completed aggregate windows only."""

    def __init__(
        self,
        reference_path: Path,
        log_path: Path,
        schema: dict[str, Any],
        *,
        min_samples: int = 50,
        min_window_samples: int = 20,
        window_seconds: int = 300,
        max_windows: int = 100,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not (
            min_samples >= 20
            and min_window_samples >= 10
            and window_seconds >= 1
            and 1 <= max_windows <= 500
        ):
            raise ValueError(
                "Monitoring limits must enforce minimum cohorts and bounded retention."
            )
        self.reference = json.loads(reference_path.read_text(encoding="utf-8"))
        if self.reference.get("version") != 1 or self.reference.get("contract_sha256") != _digest(
            schema
        ):
            raise ValueError("Monitoring reference does not match the current contract.")
        self.fields = list(schema["fields"])
        if list(self.reference["features"]) != self.fields:
            raise ValueError("Monitoring reference field order does not match the contract.")
        self.counts = [self.reference["features"][name]["counts"] for name in self.fields]
        if not all(sum(counts) == self.reference["sample_count"] for counts in self.counts):
            raise ValueError("Monitoring reference histogram counts do not agree.")
        self.reference_id = _digest(self.reference)
        self.log = log_path
        self.lockfile = log_path.with_suffix(log_path.suffix + ".lock")
        self.min_samples = min_samples
        self.min_window_samples = min_window_samples
        self.window_seconds = window_seconds
        self.max_windows = max_windows
        self.clock = clock
        self.mutex = threading.Lock()
        self.pending_window: int | None = None
        self.pending_samples = 0
        self.pending_counts = self._empty_counts()

    def _empty_counts(self) -> list[np.ndarray]:
        return [np.zeros(len(counts), dtype=np.int64) for counts in self.counts]

    def _valid_window(self, item: Any) -> bool:
        if not isinstance(item, dict) or set(item) != {
            "version",
            "reference",
            "window",
            "samples",
            "histograms",
        }:
            return False
        if item["version"] != 1 or item["reference"] != self.reference_id:
            return False
        sample_count, histograms = item["samples"], item["histograms"]
        return (
            type(item["window"]) is int
            and type(sample_count) is int
            and sample_count >= self.min_window_samples
            and isinstance(histograms, list)
            and len(histograms) == len(self.counts)
            and all(
                isinstance(counts, list)
                and len(counts) == len(reference)
                and all(type(count) is int and count >= 0 for count in counts)
                and sum(counts) == sample_count
                for counts, reference in zip(histograms, self.counts, strict=True)
            )
        )

    def _read_windows(self, bucket: int) -> list[dict[str, Any]]:
        from collections import deque

        windows: deque[dict[str, Any]] = deque(maxlen=self.max_windows)
        try:
            with self.log.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        item = json.loads(line)
                    except (ValueError, RecursionError):
                        continue
                    if (
                        self._valid_window(item)
                        and bucket - self.window_seconds * self.max_windows
                        <= item["window"]
                        < bucket
                    ):
                        windows.append(item)
        except FileNotFoundError:
            pass
        return list(windows)

    def _bucket(self) -> int:
        return int(self.clock()) // self.window_seconds * self.window_seconds

    def _advance(self, bucket: int) -> None:
        """Seal the old window (if large enough) or discard it without writing."""
        if self.pending_window is None:
            self.pending_window = bucket
            return
        if bucket <= self.pending_window:
            return
        window, n, counts = self.pending_window, self.pending_samples, self.pending_counts
        self.pending_window, self.pending_samples, self.pending_counts = (
            bucket,
            0,
            self._empty_counts(),
        )
        if n < self.min_window_samples or window < bucket - self.window_seconds * self.max_windows:
            return
        event = {
            "version": 1,
            "reference": self.reference_id,
            "window": window,
            "samples": n,
            "histograms": [item.tolist() for item in counts],
        }
        with _exclusive_file(self.lockfile):
            windows = [*self._read_windows(bucket), event]
            windows = sorted(windows, key=lambda item: item["window"])[-self.max_windows :]
            _write_text(
                self.log,
                "".join(json.dumps(item, separators=(",", ":")) + "\n" for item in windows),
            )

    def record(self, records: list[dict[str, Any]]) -> None:
        """Aggregate one successful request into the in-memory fixed-bin window."""
        histograms = [
            _histogram(np.asarray([row[name] for row in records]), self.reference["features"][name])
            for name in self.fields
        ]
        with self.mutex:
            self._advance(self._bucket())
            for current, delta in zip(self.pending_counts, histograms, strict=True):
                current += delta
            self.pending_samples += len(records)

    def report(self) -> dict[str, Any]:
        """Return aggregate drift signals only, with no counts below the cohort floor."""
        with self.mutex:
            bucket = self._bucket()
            self._advance(bucket)
            with _exclusive_file(self.lockfile):
                windows = self._read_windows(bucket)
        n = sum(window["samples"] for window in windows)
        result = {
            "status": "ready" if n >= self.min_samples else "insufficient_data",
            "samples": n,
            "minimum_samples": self.min_samples,
            "sealed_windows": len(windows),
            "reference_samples": self.reference["sample_count"],
            "method": "Population Stability Index (PSI)",
            "thresholds": PSI_THRESHOLDS,
            "caveat": "Univariate input drift only; no labels are collected, so model performance is not measured.",
        }
        if n >= self.min_samples:
            totals = self._empty_counts()
            for window in windows:
                for total, delta in zip(totals, window["histograms"], strict=True):
                    total += delta
            values = [
                _psi(reference, observed)
                for reference, observed in zip(self.counts, totals, strict=True)
            ]
            result["features"] = [
                {
                    "feature": name,
                    "psi": round(value, 6),
                    "status": "high"
                    if value >= PSI_THRESHOLDS["high"]
                    else "watch"
                    if value >= PSI_THRESHOLDS["watch"]
                    else "stable",
                }
                for name, value in zip(self.fields, values, strict=True)
            ]
        return result


def load_monitor(config: dict[str, Any], schema: dict[str, Any]) -> DriftMonitor:
    """Build the monitor from optional serving configuration."""
    options = config.get("monitoring", {})
    reference = ROOT / (
        os.environ.get("MONITORING_REFERENCE") or options.get("reference", DEFAULT_REFERENCE)
    )
    log = ROOT / options.get("log", DEFAULT_LOG)
    limits = {
        key: options[key]
        for key in ("min_samples", "min_window_samples", "window_seconds", "max_windows")
        if key in options
    }
    return DriftMonitor(reference, log, schema, **limits)


def main() -> None:
    """Regenerate the baseline using only the training portion of the existing split."""
    from .evaluate import holdout

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    X_train, _, _, _ = holdout(config)
    schema = load_contract(config["data"].get("contract_path"))
    reference_path = args.output or ROOT / config.get("monitoring", {}).get(
        "reference", DEFAULT_REFERENCE
    )
    write_reference(X_train, reference_path, schema)


if __name__ == "__main__":
    main()
