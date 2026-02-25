"""
Modify MAIN_0125.json to add copies of the 10 worst-performing models.
Each worst model gets 2 copies: {model}-copy1 and {model}-copy2
"""

import json
from pathlib import Path
from typing import Dict, List

def short_model_name(column: str) -> str:
    """Convert column name to short model name."""
    return column.replace("MetaBench_", "").replace("-5-shot-CoT", "")

def load_model_difficulty(path: Path) -> Dict[str, float]:
    """Load model performance scores."""
    weights: Dict[str, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            weights[str(obj["model_id"])] = float(obj["performance"])
    return weights

def find_worst_models(weights: Dict[str, float], num: int = 10) -> List[str]:
    """Find the N worst-performing models (lowest performance scores)."""
    sorted_models = sorted(weights.items(), key=lambda x: x[1])
    return [model for model, _ in sorted_models[:num]]

def find_model_column(columns: List[str], short_name: str) -> str:
    """Find the actual column name for a short model name."""
    for col in columns:
        if short_model_name(col) == short_name:
            return col
    return None

def modify_main0125(input_path: Path, output_path: Path, worst_models: List[str]):
    """Modify MAIN_0125.json to add copy models."""
    rows: List[Dict] = []
    
    # First pass: read all rows and identify model columns
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    
    if not rows:
        raise ValueError(f"No rows loaded from {input_path}")
    
    metadata_cols = {"metabench_id", "original_benchmark", "original_id"}
    all_model_cols = [c for c in rows[0].keys() if c not in metadata_cols]
    
    # Map short names to actual column names
    model_col_map: Dict[str, str] = {}
    for short_name in worst_models:
        col = find_model_column(all_model_cols, short_name)
        if col is None:
            print(f"Warning: Model {short_name} not found in dataset columns")
            continue
        model_col_map[short_name] = col
    
    print(f"Found {len(model_col_map)} worst models to copy:")
    for short_name, col in model_col_map.items():
        print(f"  {short_name} -> {col}")
    
    # Second pass: add copy columns to each row
    for row in rows:
        for short_name, original_col in model_col_map.items():
            copy1_col = f"{short_name}-copy1"
            copy2_col = f"{short_name}-copy2"
            
            # Copy the answer vector (0/1) from original model
            original_value = row.get(original_col, 0)
            if original_value in (None, "null"):
                original_value = 0
            row[copy1_col] = int(original_value)
            row[copy2_col] = int(original_value)
    
    # Write modified data
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    
    print(f"\nModified data written to {output_path}")
    print(f"Total rows: {len(rows)}")
    print(f"Original models: {len(all_model_cols)}")
    print(f"Added copy models: {len(model_col_map) * 2}")
    print(f"Total models: {len(all_model_cols) + len(model_col_map) * 2}")

def main():
    from experiments.common import DATA_DIR, RESPONSE_MATRIX, RESPONSE_MATRIX_WITH_COPIES, MODEL_DIFFICULTY_JSON
    model_difficulty_path = MODEL_DIFFICULTY_JSON
    input_path = RESPONSE_MATRIX
    output_path = RESPONSE_MATRIX_WITH_COPIES
    
    # Load model difficulties and find worst 10
    weights = load_model_difficulty(model_difficulty_path)
    worst_models = find_worst_models(weights, num=10)
    
    print("10 worst-performing models:")
    for i, model in enumerate(worst_models, 1):
        print(f"  {i}. {model}: {weights[model]:.4f}")
    
    # Modify MAIN_0125.json
    modify_main0125(input_path, output_path, worst_models)
    
    print("\nDone!")

if __name__ == "__main__":
    main()














