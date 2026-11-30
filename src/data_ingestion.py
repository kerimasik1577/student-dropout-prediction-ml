"""Read and validate the UCI data without letting labels into model inputs."""

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .validation import ContractViolation, check_schema, load_contract, validate_domains


def validate_features(
    frame: pd.DataFrame, data: dict[str, Any], *, enforce_domains: bool = True
) -> pd.DataFrame:
    """Require exact, finite numeric inputs and return them in training order."""
    fields = data["features"]
    if not frame.columns.is_unique or set(frame.columns) != set(fields):
        raise ContractViolation(
            "Feature columns do not match the contract (missing, extra, or duplicate fields)."
        )
    if frame.empty:
        raise ContractViolation("At least one student row is required.")
    dtypes = {}
    for field in fields:
        column = frame[field]
        if column.isna().any():
            raise ContractViolation(f"Feature {field!r} does not accept null values.")
        if (
            not pd.api.types.is_numeric_dtype(column)
            or pd.api.types.is_bool_dtype(column)
            or pd.api.types.is_complex_dtype(column)
        ):
            raise ContractViolation(f"Feature {field!r} must be a real number.")
        values = column.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ContractViolation(f"Feature {field!r} must be finite.")
        integer = field in data["integer_features"]
        if (
            integer
            and (
                (values != np.trunc(values)) | (values < -(2**53 - 1)) | (values > 2**53 - 1)
            ).any()
        ):
            raise ContractViolation(f"Feature {field!r} must contain safe integer values.")
        dtypes[field] = "int64" if integer else "float64"
    clean = frame.loc[:, fields].astype(dtypes)
    if enforce_domains and data.get("contract_path"):
        schema = load_contract(data["contract_path"])
        check_schema(schema, data)
        validate_domains(clean, schema)
    return clean


def read_csv(path: str | Path, data: dict[str, Any]) -> pd.DataFrame:
    """Read the labeled dataset without silently mangling duplicate header names."""
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as source:
            header = next(csv.reader(source, delimiter=data["delimiter"], strict=True), [])
            expected = {*data["features"], data["target"]}
            if len(header) != len(expected) or set(header) != expected:
                raise ContractViolation("CSV header does not match the labeled data contract.")
            # Verify all widths before pandas can infer an index or pad malformed records.
            source.seek(0)
            records = csv.reader(source, delimiter=data["delimiter"], strict=True)
            next(records)
            if any(record and len(record) != len(header) for record in records):
                raise ContractViolation("CSV contains a row with the wrong number of fields.")
            source.seek(0)
            return pd.read_csv(source, sep=data["delimiter"])
    except (UnicodeError, csv.Error, pd.errors.ParserError):
        raise ContractViolation("CSV could not be parsed using the configured format.") from None


def load_dataset(path: str | Path, data: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Return validated raw features and binary outcomes, excluding ongoing enrollment."""
    frame = read_csv(path, data)
    target = data["target"]
    allowed = {data[k] for k in ("excluded_label", "dropout_label", "graduate_label")}
    if not frame[target].isin(allowed).all():
        raise ContractViolation("Unexpected or missing outcome labels.")
    features = validate_features(frame.drop(columns=target), data)
    keep = frame[target] != data["excluded_label"]
    labels = frame.loc[keep, target]
    if labels.nunique() != 2:
        raise ContractViolation("Both modeled outcome classes are required.")
    return features.loc[keep], labels
