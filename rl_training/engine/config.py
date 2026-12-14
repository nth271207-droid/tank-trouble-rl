"""Shared configuration loader for Tank Trouble Python engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "shared" / "config.json"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the single-source-of-truth configuration dictionary from JSON."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
