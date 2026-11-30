"""Read and validate the UCI data without letting labels into model inputs."""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def validate_features(frame: pd.DataFrame, data: dict[str, Any]) -> pd.DataFrame:
    """Require the configured numeric fields and return them in training order."""
    fields = data["features"]
    if not frame.columns.is_unique or set(frame.columns) != set(fields):
        missing = sorted(set(fields) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(fields))
        raise ValueError(f"Invalid feature columns: missing={missing!r}; extra={extra!r}")
    if frame.empty:
        raise ValueError("At least one student row is required")
    dtypes = {}
    for field in fields:
        if not pd.api.types.is_numeric_dtype(frame[field]) or pd.api.types.is_bool_dtype(frame[field]):
            raise ValueError(f"Field must be numeric: {field!r}")
        values = frame[field].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Field must be finite: {field!r}")
        integer = field in data["integer_features"]
        if integer and ((values != np.trunc(values)) | (values < -(2**53-1)) | (values > 2**53-1)).any():
            raise ValueError(f"Field must contain safe integers: {field!r}")
        dtypes[field] = "int64" if integer else "float64"
    return frame.loc[:, fields].astype(dtypes)


def load_dataset(path: str | Path, data: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Return raw features and binary outcomes, excluding ongoing enrollment."""
    frame = pd.read_csv(path, sep=data["delimiter"], encoding="utf-8-sig")
    target = data["target"]
    if target not in frame:
        raise ValueError(f"Missing target column: {target!r}")
    allowed = {data[k] for k in ("excluded_label", "dropout_label", "graduate_label")}
    if not frame[target].isin(allowed).all():
        raise ValueError("Unexpected or missing outcome labels")
    frame = frame.loc[frame[target] != data["excluded_label"]]
    if frame[target].nunique() != 2:
        raise ValueError("Both modeled outcome classes are required")
    return validate_features(frame.drop(columns=target), data), frame[target]
