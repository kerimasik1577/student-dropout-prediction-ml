"""Frozen, versioned feature-domain rules for the bundled UCI data snapshot."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from .settings import DEFAULT_CONFIG, ROOT, load_config

DEFAULT_CONTRACT = ROOT / "config" / "data_contract.json"
CATEGORICAL_FIELDS = frozenset(
    {
        "Marital status",
        "Application mode",
        "Course",
        "Daytime/evening attendance\t",
        "Previous qualification",
        "Nacionality",
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "International",
    }
)


class ContractViolation(ValueError):
    """Input violates a declared dataset rule; never includes raw values."""


@lru_cache(maxsize=8)
def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        schema = json.load(source)
    if schema.get("version") != 1 or not isinstance(schema.get("fields"), dict):
        raise ValueError("Unsupported data contract")
    return schema


def load_contract(path: str | Path | None = None) -> dict[str, Any]:
    """Return the configured contract; treat the cached result as immutable."""
    source = Path(path) if path is not None else DEFAULT_CONTRACT
    return _load((ROOT / source).resolve())


def check_schema(schema: dict[str, Any], data: dict[str, Any]) -> None:
    """Refuse to serve with an incomplete or incompatible field contract."""
    fields = schema["fields"]
    if list(fields) != data["features"]:
        raise ValueError("Data contract and configured feature order do not agree")
    integers = set(data["integer_features"])
    for name, field in fields.items():
        if field.get("type") != ("integer" if name in integers else "number"):
            raise ValueError("Data contract and configured field types do not agree")
        if field.get("nullable") is not False:
            raise ValueError("Data contract unexpectedly permits null values")
        low, high = field["minimum"], field["maximum"]
        if not low <= field["default"] <= high:
            raise ValueError("Data contract default does not match its range")
        if "allowed" in field and (
            field["default"] not in field["allowed"]
            or not all(low <= value <= high for value in field["allowed"])
        ):
            raise ValueError("Data contract default or category is outside its declared domain")


def validate_domains(frame: pd.DataFrame, schema: dict[str, Any]) -> None:
    """Check declared bounds and category enumerations without exposing input rows."""
    for name, rule in schema["fields"].items():
        column = frame[name]
        if "allowed" in rule and not column.isin(rule["allowed"]).all():
            raise ContractViolation(f"Feature {name!r} contains an invalid category.")
        if ((column < rule["minimum"]) | (column > rule["maximum"])).any():
            raise ContractViolation(f"Feature {name!r} is outside the supported range.")


def generate_contract(frame: pd.DataFrame, data: dict[str, Any]) -> dict[str, Any]:
    """Profile limits and category vocabularies, not model-training statistics."""
    from .data_ingestion import validate_features

    clean = validate_features(frame, data, enforce_domains=False)
    identifiers = set(data["integer_features"])
    fields: dict[str, dict[str, Any]] = {}
    for name in data["features"]:
        values = clean[name]
        converter = int if name in identifiers else float
        rule = {
            "type": "integer" if name in identifiers else "number",
            "nullable": False,
            "minimum": converter(values.min()),
            "maximum": converter(values.max()),
            "default": converter(values.median()),
        }
        if name in CATEGORICAL_FIELDS:
            rule["allowed"] = sorted(map(int, values.unique()))
            rule["default"] = int(values.mode().iloc[0])
        fields[name] = rule
    result = {
        "version": 1,
        "source": "Bundled UCI dataset snapshot (all outcomes). Domains are not fit statistics.",
        "fields": fields,
    }
    check_schema(result, data)
    return result


def main() -> None:
    """Regenerate the contract from the versioned dataset with no model fitting."""
    from .data_ingestion import read_csv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_CONTRACT)
    args = parser.parse_args()
    data = load_config(args.config)["data"]
    frame = read_csv(ROOT / data["path"], data)
    result = generate_contract(frame.drop(columns=data["target"]), data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
