"""
Analyze contribution ratios for all questions.
For each question, calculate the sum of contribution ratios for top 20% and bottom 20%
of models that answered incorrectly.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import sys
from scipy import stats

# Import RankLLM functions
sys.path.insert(0, str(Path(__file__).parent))
from RankLLM_gpu import (
    compute_stationary_distributions_bipartite,
    filter_questions,
)

def short_model_name(column: str) -> str:
    """Convert column name to short model name."""
    return column.replace("MetaBench_", "").replace("-5-shot-CoT", "")

def load_metabench_matrix(path: Path):
    """Load MetaBench data and return matrix, question IDs, and model names."""
    rows: List[Dict] = []
    question_ids: List[int] = []
    
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            question_ids.append(int(obj["metabench_id"]))
            rows.append(obj)
    
    if not rows:
        raise ValueError(f"No rows loaded from {path}")
    
    metadata_cols = {"metabench_id", "original_benchmark", "original_id"}
    model_cols = [c for c in rows[0].keys() if c not in metadata_cols]
    
    matrix = np.zeros((len(rows), len(model_cols)), dtype=float)
    for row_idx, row in enumerate(rows):
        for col_idx, col in enumerate(model_cols):
            value = row.get(col, 0.0)
            if value in (None, "null"):
                value = 0.0
            matrix[row_idx, col_idx] = float(value)
    
    # Convert to 0/1 (treat >= 0.5 as correct)
    matrix = np.where(matrix >= 0.5, 1.0, 0.0)
    
    model_names = [short_model_name(col) for col in model_cols]
    
    return matrix, question_ids, model_names

def compute_question_difficulties_and_weights(
    matrix: np.ndarray, 
    model_names: List[str]
) -> Tuple[Dict[int, float], Dict[str, float]]:
    """Compute question difficulties and model weights using RankLLM."""
    all_correct, all_incorrect, filtered_data, _, _ = filter_questions(matrix)
    
    if filtered_data.shape[0] == 0:
        raise ValueError("No valid questions after filtering")
    
    pi_Q, pi_M, _ = compute_stationary_distributions_bipartite(filtered_data)
    
    # Map back to original question indices
    remaining_indices = np.setdiff1d(
        np.arange(matrix.shape[0]),
        np.concatenate((all_correct, all_incorrect))
    )
    
    question_difficulties = {}
    for idx, q_idx in enumerate(remaining_indices):
        question_difficulties[q_idx] = float(pi_Q[idx])
    
    # Assign fixed scores to all-correct and all-incorrect questions
    max_score = 120.0
    min_score = -20.0
    for q_idx in all_correct:
        question_difficulties[q_idx] = min_score
    for q_idx in all_incorrect:
        question_difficulties[q_idx] = max_score
    
    # Map model weights
    model_weights = {}
    for idx, name in enumerate(model_names):
        model_weights[name] = float(pi_M[idx])
    
    return question_difficulties, model_weights

def compute_contribution_ratios_for_question(
    q_idx: int,
    question_score: float,
    matrix: np.ndarray,
    model_names: List[str],
    model_weights: Dict[str, float],
    tolerance: float = 1e-9,
) -> List[Tuple[str, float]]:
    """Compute contribution ratios for models that answered incorrectly.
    
    Returns list of (model_name, contribution_ratio) tuples sorted by ratio descending.
    """
    answers = matrix[q_idx]
    incorrect_mask = answers < 0.5
    if not np.any(incorrect_mask):
        return []
    
    wrong_indices = np.where(incorrect_mask)[0]
    wrong_model_names = [model_names[i] for i in wrong_indices]
    
    # Calculate wrong counts for each model
    wrong_counts = np.sum(matrix == 0.0, axis=0)[wrong_indices]
    
    # Get weights for wrong models
    weights = np.array(
        [model_weights.get(name, np.nan) for name in wrong_model_names], dtype=float
    )
    if np.isnan(weights).any():
        missing = [wrong_model_names[i] for i in np.where(np.isnan(weights))[0]]
        raise KeyError(
            f"Missing RankLLM performance weights for models: {', '.join(missing)}"
        )
    
    # Calculate contribution ratio: (weight / wrong_count) / sum(weight / wrong_count)
    effective_counts = np.maximum(wrong_counts, 1)
    base = weights / effective_counts
    total = base.sum()
    if total < tolerance:
        return []
    
    contribution_ratios = base / total
    
    result: List[Tuple[str, float]] = []
    for name, ratio in sorted(
        zip(wrong_model_names, contribution_ratios),
        key=lambda x: -x[1],  # Sort by ratio descending
    ):
        result.append((name, float(ratio)))
    return result

def analyze_all_questions(
    matrix: np.ndarray,
    question_ids: List[int],
    question_difficulties: Dict[int, float],
    model_names: List[str],
    model_weights: Dict[str, float],
    percentile: float = 20.0,
) -> Tuple[List[float], List[float]]:
    """Analyze all questions and return top and bottom contribution ratio sums.
    
    Args:
        percentile: Percentage for top and bottom (default 20%)
    
    Returns:
        (top_sums, bottom_sums) - lists of sum of top/bottom contribution ratios
    """
    top_sums = []
    bottom_sums = []
    
    for q_idx, qid in enumerate(question_ids):
        if qid not in question_difficulties:
            continue
        
        question_score = question_difficulties[qid]
        ratios = compute_contribution_ratios_for_question(
            q_idx=q_idx,
            question_score=question_score,
            matrix=matrix,
            model_names=model_names,
            model_weights=model_weights,
        )
        
        if len(ratios) == 0:
            continue
        
        # Calculate number of models in top 20% and bottom 20%
        num_wrong = len(ratios)
        num_top = max(1, int(np.round(num_wrong * percentile / 100.0)))
        num_bottom = max(1, int(np.round(num_wrong * percentile / 100.0)))
        
        # Get top and bottom ratios
        top_ratios = [r[1] for r in ratios[:num_top]]
        bottom_ratios = [r[1] for r in ratios[-num_bottom:]]
        
        top_sum = sum(top_ratios)
        bottom_sum = sum(bottom_ratios)
        
        top_sums.append(top_sum)
        bottom_sums.append(bottom_sum)
    
    return top_sums, bottom_sums

def print_statistics(data: List[float], label: str):
    """Print statistics for a distribution."""
    if not data:
        print(f"{label}: No data")
        return
    
    data_arr = np.array(data)
    print(f"\n{label}:")
    print(f"  Count: {len(data)}")
    print(f"  Mean: {np.mean(data_arr):.6f}")
    print(f"  Median: {np.median(data_arr):.6f}")
    print(f"  Std: {np.std(data_arr):.6f}")
    print(f"  Min: {np.min(data_arr):.6f}")
    print(f"  Max: {np.max(data_arr):.6f}")
    print(f"  25th percentile: {np.percentile(data_arr, 25):.6f}")
    print(f"  75th percentile: {np.percentile(data_arr, 75):.6f}")

def main():
    base_dir = Path(__file__).parent
    modified_path = base_dir / "MAIN_0125_with_copies.json"
    
    print("=" * 80)
    print("Loading data and computing RankLLM difficulties and weights")
    print("=" * 80)
    
    matrix, question_ids, model_names = load_metabench_matrix(modified_path)
    print(f"Loaded {len(question_ids)} questions, {len(model_names)} models")
    
    question_difficulties, model_weights = compute_question_difficulties_and_weights(
        matrix, model_names
    )
    print(f"Computed difficulties for {len(question_difficulties)} questions")
    
    print("\n" + "=" * 80)
    print("Analyzing contribution ratios for all questions")
    print("=" * 80)
    print("For each question with incorrect answers:")
    print("  - Calculate contribution ratios for all incorrectly answered models")
    print("  - Take top 20% and bottom 20% (rounded)")
    print("  - Sum their contribution ratios separately")
    
    top_sums, bottom_sums = analyze_all_questions(
        matrix=matrix,
        question_ids=question_ids,
        question_difficulties=question_difficulties,
        model_names=model_names,
        model_weights=model_weights,
        percentile=20.0,
    )
    
    print(f"\nAnalyzed {len(top_sums)} questions")
    
    print("\n" + "=" * 80)
    print("Statistics for Top 20% Contribution Ratio Sums")
    print("=" * 80)
    print_statistics(top_sums, "Top 20% Contribution Ratio Sums")
    
    print("\n" + "=" * 80)
    print("Statistics for Bottom 20% Contribution Ratio Sums")
    print("=" * 80)
    print_statistics(bottom_sums, "Bottom 20% Contribution Ratio Sums")
    
    # Save results to JSON
    output_path = base_dir / "contribution_ratio_analysis.json"
    results = {
        "top_20_percent_sums": top_sums,
        "bottom_20_percent_sums": bottom_sums,
        "statistics": {
            "top_20_percent": {
                "count": len(top_sums),
                "mean": float(np.mean(top_sums)) if top_sums else None,
                "median": float(np.median(top_sums)) if top_sums else None,
                "std": float(np.std(top_sums)) if top_sums else None,
                "min": float(np.min(top_sums)) if top_sums else None,
                "max": float(np.max(top_sums)) if top_sums else None,
                "p25": float(np.percentile(top_sums, 25)) if top_sums else None,
                "p75": float(np.percentile(top_sums, 75)) if top_sums else None,
            },
            "bottom_20_percent": {
                "count": len(bottom_sums),
                "mean": float(np.mean(bottom_sums)) if bottom_sums else None,
                "median": float(np.median(bottom_sums)) if bottom_sums else None,
                "std": float(np.std(bottom_sums)) if bottom_sums else None,
                "min": float(np.min(bottom_sums)) if bottom_sums else None,
                "max": float(np.max(bottom_sums)) if bottom_sums else None,
                "p25": float(np.percentile(bottom_sums, 25)) if bottom_sums else None,
                "p75": float(np.percentile(bottom_sums, 75)) if bottom_sums else None,
            },
        }
    }
    
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    main()














