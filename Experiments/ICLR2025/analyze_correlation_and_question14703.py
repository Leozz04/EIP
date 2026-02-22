"""
Analyze correlation between old and new question difficulties after adding copy models.
Also extract question 14703 and print contribution weights for incorrectly answered models.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from scipy.stats import pearsonr, spearmanr
import sys

# Import RankLLM functions from RankLLM_gpu.py
sys.path.insert(0, str(Path(__file__).parent))
from RankLLM_gpu import (
    compute_stationary_distributions_bipartite,
    filter_questions,
    import_metabench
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

def compute_question_difficulties(
    matrix: np.ndarray, 
    model_names: List[str] = None
) -> Tuple[np.ndarray, Dict[int, float], np.ndarray, Dict[str, float]]:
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
    if model_names is not None:
        for idx, name in enumerate(model_names):
            model_weights[name] = float(pi_M[idx])
    
    return pi_Q, question_difficulties, pi_M, model_weights

def load_model_weights(path: Path) -> Dict[str, float]:
    """Load model performance weights."""
    weights: Dict[str, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            weights[str(obj["model_id"])] = float(obj["performance"])
    return weights

def compute_contributions_for_question(
    qid: int,
    question_score: float,
    matrix: np.ndarray,
    question_ids: List[int],
    model_names: List[str],
    model_weights: Dict[str, float],
    tolerance: float = 1e-9,
) -> List[Tuple[str, float, int, float, float]]:
    """Compute contribution weights for models that answered incorrectly."""
    # Find question index
    try:
        q_idx = question_ids.index(qid)
    except ValueError:
        raise KeyError(f"Question {qid} not found in dataset")
    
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
    
    # Calculate contribution: weight / wrong_count
    effective_counts = np.maximum(wrong_counts, 1)
    base = weights / effective_counts
    total = base.sum()
    if total < tolerance:
        return []
    
    normalized_share = base / total
    contributions = normalized_share * question_score
    
    result: List[Tuple[str, float, int, float, float]] = []
    for name, weight, mistakes, share, contrib in sorted(
        zip(wrong_model_names, weights, wrong_counts, normalized_share, contributions),
        key=lambda x: -x[4],  # Sort by contribution descending
    ):
        result.append((name, float(weight), int(mistakes), float(share), float(contrib)))
    return result

def main():
    base_dir = Path(__file__).parent
    
    # File paths
    original_path = base_dir / "MAIN_0125.json"
    modified_path = base_dir / "MAIN_0125_with_copies.json"
    model_difficulty_path = base_dir / "RankLLM_Model_difficulty.json"
    
    print("=" * 80)
    print("Step 1: Computing old question difficulties (original data)")
    print("=" * 80)
    matrix_old, question_ids_old, model_names_old = load_metabench_matrix(original_path)
    _, old_difficulties, _, old_model_weights = compute_question_difficulties(matrix_old, model_names_old)
    print(f"Computed difficulties for {len(old_difficulties)} questions")
    
    print("\n" + "=" * 80)
    print("Step 2: Computing new question difficulties (with copy models)")
    print("=" * 80)
    matrix_new, question_ids_new, model_names_new = load_metabench_matrix(modified_path)
    _, new_difficulties, _, new_model_weights = compute_question_difficulties(matrix_new, model_names_new)
    print(f"Computed difficulties for {len(new_difficulties)} questions")
    
    # Calculate correlation for ALL questions
    print("\n" + "=" * 80)
    print("Step 3: Calculating correlation coefficient for ALL questions")
    print("=" * 80)
    print("Comparing question difficulties:")
    print("  - Before: Original data (30 models)")
    print("  - After: With copy models (50 models)")
    
    # Get common question IDs
    common_qids = sorted(set(old_difficulties.keys()) & set(new_difficulties.keys()))
    old_scores = np.array([old_difficulties[qid] for qid in common_qids])
    new_scores = np.array([new_difficulties[qid] for qid in common_qids])
    
    correlation, p_value = pearsonr(old_scores, new_scores)
    
    print(f"\nResults for ALL {len(common_qids)} questions:")
    print(f"  Pearson correlation coefficient: {correlation:.6f}")
    print(f"  P-value: {p_value:.6e}")
    print(f"  R-squared: {correlation**2:.6f}")
    
    # Additional statistics
    print(f"\nDifficulty distribution statistics:")
    print(f"  Old difficulties:")
    print(f"    Mean: {np.mean(old_scores):.6f}")
    print(f"    Std:  {np.std(old_scores):.6f}")
    print(f"    Min:  {np.min(old_scores):.6f}")
    print(f"    Max:  {np.max(old_scores):.6f}")
    print(f"  New difficulties:")
    print(f"    Mean: {np.mean(new_scores):.6f}")
    print(f"    Std:  {np.std(new_scores):.6f}")
    print(f"    Min:  {np.min(new_scores):.6f}")
    print(f"    Max:  {np.max(new_scores):.6f}")
    
    # Calculate mean absolute difference
    mean_abs_diff = np.mean(np.abs(new_scores - old_scores))
    print(f"\n  Mean absolute difference: {mean_abs_diff:.6f}")
    print(f"  Max absolute difference: {np.max(np.abs(new_scores - old_scores)):.6f}")
    
    print(f"\n✓ Correlation analysis complete: All {len(common_qids)} questions show")
    print(f"  {'very high' if correlation > 0.99 else 'high' if correlation > 0.9 else 'moderate'} correlation "
          f"({correlation:.4f}) between old and new difficulty scores.")
    
    # Calculate model ranking correlation (excluding copy models)
    print("\n" + "=" * 80)
    print("Step 3.5: Calculating model ranking correlation (excluding copy models)")
    print("=" * 80)
    
    # Filter out copy models from new model names and weights
    original_model_names_new = [name for name in model_names_new 
                                if not (name.endswith("-copy1") or name.endswith("-copy2"))]
    
    # Get weights for original models only (excluding copies)
    old_weights_original = {name: old_model_weights.get(name, np.nan) 
                            for name in original_model_names_new if name in old_model_weights}
    new_weights_original = {name: new_model_weights.get(name, np.nan) 
                           for name in original_model_names_new if name in new_model_weights}
    
    # Find common models
    common_models = sorted(set(old_weights_original.keys()) & set(new_weights_original.keys()))
    
    if len(common_models) != len(model_names_old):
        print(f"Warning: Model count mismatch. Old: {len(model_names_old)}, Common: {len(common_models)}")
    
    old_weights_list = [old_weights_original[m] for m in common_models]
    new_weights_list = [new_weights_original[m] for m in common_models]
    
    # Calculate ranking correlation (Spearman)
    rank_correlation, rank_p_value = spearmanr(old_weights_list, new_weights_list)
    
    print(f"\nModel ranking correlation (excluding copy models):")
    print(f"  Number of models compared: {len(common_models)}")
    print(f"  Spearman rank correlation: {rank_correlation:.6f}")
    print(f"  P-value: {rank_p_value:.6e}")
    
    # Also show Pearson correlation for weights
    weight_correlation, weight_p_value = pearsonr(old_weights_list, new_weights_list)
    print(f"  Pearson correlation (weights): {weight_correlation:.6f}")
    print(f"  P-value: {weight_p_value:.6e}")
    
    # Show complete ranking changes for all models
    old_sorted = sorted(zip(common_models, old_weights_list), key=lambda x: -x[1])
    new_sorted = sorted(zip(common_models, new_weights_list), key=lambda x: -x[1])
    
    # Create ranking maps
    old_rank_map = {name: i + 1 for i, (name, _) in enumerate(old_sorted)}
    new_rank_map = {name: i + 1 for i, (name, _) in enumerate(new_sorted)}
    
    print(f"\n  Complete ranking changes for all {len(common_models)} models:")
    print(f"  {'Model':<40} {'Old Rank':>10} {'Old Weight':>12} {'New Rank':>10} {'New Weight':>12} {'Rank Change':>12}")
    print("  " + "-" * 98)
    
    # Sort by old rank for display
    for i, (old_name, old_w) in enumerate(old_sorted):
        old_rank = i + 1
        new_rank = new_rank_map[old_name]
        new_w = new_weights_original[old_name]
        rank_change = old_rank - new_rank
        
        # Determine change symbol
        if rank_change > 0:
            change_str = f"↑ {rank_change}"
        elif rank_change < 0:
            change_str = f"↓ {abs(rank_change)}"
        else:
            change_str = "="
        
        print(f"  {old_name:<40} {old_rank:>10d} {old_w:>12.4f} {new_rank:>10d} {new_w:>12.4f} {change_str:>12}")
    
    # Summary statistics
    rank_changes = [old_rank_map[m] - new_rank_map[m] for m in common_models]
    unchanged = sum(1 for rc in rank_changes if rc == 0)
    improved = sum(1 for rc in rank_changes if rc > 0)
    declined = sum(1 for rc in rank_changes if rc < 0)
    
    print(f"\n  Ranking change summary:")
    print(f"    Unchanged: {unchanged} models")
    print(f"    Improved: {improved} models")
    print(f"    Declined: {declined} models")
    print(f"    Mean absolute rank change: {np.mean([abs(rc) for rc in rank_changes]):.2f}")
    print(f"    Max rank change: {max(abs(rc) for rc in rank_changes)}")
    
    # Analyze question 14703
    print("\n" + "=" * 80)
    print("Step 4: Analyzing question 14703")
    print("=" * 80)
    
    target_qid = 14703
    
    if target_qid not in new_difficulties:
        print(f"Question {target_qid} not found in new difficulties")
        return
    
    new_score = new_difficulties[target_qid]
    old_score = old_difficulties.get(target_qid, None)
    
    print(f"Question {target_qid}:")
    print(f"  Old difficulty: {old_score:.6f}" if old_score is not None else "  Old difficulty: N/A")
    print(f"  New difficulty: {new_score:.6f}")
    
    # Use computed model weights from new data
    contributions = compute_contributions_for_question(
        qid=target_qid,
        question_score=new_score,
        matrix=matrix_new,
        question_ids=question_ids_new,
        model_names=model_names_new,
        model_weights=new_model_weights,
    )
    
    if not contributions:
        print("  All models answered correctly; no contributions to report.")
    else:
        print(f"\n  Models that answered incorrectly (total: {len(contributions)}):")
        print(f"  {'Model':<40} {'Weight':>10} {'Mistakes':>10} {'Share %':>10} {'Contribution':>12}")
        print("  " + "-" * 82)
        for name, weight, mistakes, share, contrib in contributions:
            print(
                f"  {name:<40} {weight:>10.4f} {mistakes:>10d} "
                f"{share*100:>9.2f}% {contrib:>12.6f}"
            )
        
        total_contrib = sum(c[4] for c in contributions)
        print(f"\n  Total contribution: {total_contrib:.6f} (should equal difficulty: {new_score:.6f})")
    
    # Analyze correct models for question 14703
    print("\n" + "=" * 80)
    print("Step 4.5: Analyzing correct models for question 14703")
    print("=" * 80)
    
    # Find question indices
    try:
        old_q_idx = question_ids_old.index(target_qid)
        new_q_idx = question_ids_new.index(target_qid)
    except ValueError:
        print(f"Question {target_qid} not found in one of the datasets")
        return
    
    # Find models that answered correctly in both versions
    old_correct_mask = matrix_old[old_q_idx] >= 0.5
    new_correct_mask = matrix_new[new_q_idx] >= 0.5
    
    old_correct_models = [model_names_old[i] for i in np.where(old_correct_mask)[0]]
    new_correct_models = [model_names_new[i] for i in np.where(new_correct_mask)[0]]
    
    # Filter out copy models from new_correct_models for comparison
    new_correct_models_original = [m for m in new_correct_models 
                                   if not (m.endswith("-copy1") or m.endswith("-copy2"))]
    
    # Find common correct models
    common_correct = sorted(set(old_correct_models) & set(new_correct_models_original))
    
    print(f"\nCorrect models for question {target_qid}:")
    print(f"  Old version: {len(old_correct_models)} models answered correctly")
    print(f"  New version: {len(new_correct_models_original)} original models answered correctly")
    print(f"  Common correct models: {len(common_correct)}")
    
    if common_correct:
        print(f"\n  Model weight changes for correct models:")
        print(f"  {'Model':<40} {'Old Weight':>12} {'New Weight':>12} {'Change':>12} {'Change %':>10}")
        print("  " + "-" * 88)
        
        weight_changes = []
        for model in common_correct:
            old_w = old_model_weights.get(model, np.nan)
            new_w = new_model_weights.get(model, np.nan)
            if not (np.isnan(old_w) or np.isnan(new_w)):
                change = new_w - old_w
                change_pct = (change / old_w * 100) if old_w != 0 else 0
                weight_changes.append((model, old_w, new_w, change, change_pct))
        
        # Sort by absolute change
        weight_changes.sort(key=lambda x: abs(x[3]), reverse=True)
        
        for model, old_w, new_w, change, change_pct in weight_changes:
            sign = "+" if change >= 0 else ""
            print(f"  {model:<40} {old_w:>12.4f} {new_w:>12.4f} {sign}{change:>11.4f} {change_pct:>9.2f}%")
        
        if weight_changes:
            mean_change = np.mean([c[3] for c in weight_changes])
            mean_change_pct = np.mean([c[4] for c in weight_changes])
            print(f"\n  Summary:")
            print(f"    Mean absolute change: {np.mean([abs(c[3]) for c in weight_changes]):.6f}")
            print(f"    Mean change: {mean_change:.6f}")
            print(f"    Mean change percentage: {mean_change_pct:.2f}%")
    
    # Models that changed correctness status
    old_only_correct = set(old_correct_models) - set(new_correct_models_original)
    new_only_correct = set(new_correct_models_original) - set(old_correct_models)
    
    if old_only_correct:
        print(f"\n  Models that were correct in old but incorrect in new: {len(old_only_correct)}")
        for model in sorted(old_only_correct):
            print(f"    - {model}")
    
    if new_only_correct:
        print(f"\n  Models that were incorrect in old but correct in new: {len(new_only_correct)}")
        for model in sorted(new_only_correct):
            print(f"    - {model}")

if __name__ == "__main__":
    main()

