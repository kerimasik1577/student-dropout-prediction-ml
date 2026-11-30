"""Configuration shared by training, evaluation, and serving."""

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load project settings from YAML without executing arbitrary constructors."""
    with Path(path).open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)
