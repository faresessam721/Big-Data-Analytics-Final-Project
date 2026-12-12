"""Shared configuration, schema constants, and path helpers for Member 7's benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

MODULE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = MODULE_ROOT / "config.yaml"

STANDARD_OUTPUT_COLUMNS = [
    "pickup_weekday",
    "pickup_hour",
    "trip_count",
    "total_duration_seconds",
    "avg_duration_seconds",
]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from the given path or the module default."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data


def resolve_path(path_value: str | Path, base_dir: Path = MODULE_ROOT) -> Path:
    """Resolve a relative path against base_dir, preserving absolute paths."""
    path = Path(path_value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def fraction_to_label(fraction: float) -> str:
    """Format a sampling fraction (e.g., 0.10 -> '10pct') consistently."""
    pct = round(fraction * 100)
    if abs(fraction * 100 - pct) < 1e-6:
        return f"{pct}pct"
    return f"{fraction * 100:.2f}pct".replace(".", "_")


def subset_filename(fraction: float) -> str:
    """Return standardized benchmark CSV filename for a sampling fraction."""
    return f"nyc_taxi_{fraction_to_label(fraction)}.csv"
