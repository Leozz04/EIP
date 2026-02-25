"""Shared path and config for experiments. Uses METABENCH_ROOT env or repo root."""
import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("METABENCH_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = REPO_ROOT / "data"
RESPONSE_MATRIX = DATA_DIR / "response_matrix.jsonl"
RESPONSE_MATRIX_WITH_COPIES = DATA_DIR / "response_matrix_with_copies.jsonl"
MODEL_DIFFICULTY_JSON = DATA_DIR / "RankLLM_Model_difficulty.json"
