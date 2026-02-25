"""
Path configuration for MetaBench. Uses METABENCH_ROOT from environment;
falls back to repository root (parent of config/) when unset.
"""
import os
from pathlib import Path


def get_base_path() -> Path:
    """Return the project root. Prefer METABENCH_ROOT env var; else repo root."""
    root = os.environ.get("METABENCH_ROOT")
    if root:
        return Path(root).resolve()
    return Path(__file__).resolve().parents[1]
