"""
Simulate adding a new 'super model' that answers 99%+ of questions correctly,
then recompute RankLLM rankings and analyze changes.

Outputs:
- Console report with correlations, rank-change distributions, and summaries.
- JSON summary saved to: simulate_super_model_results.json
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr

# Reuse RankLLM utilities from local RankLLM_gpu.py
from RankLLM_gpu import (
    compute_stationary_distributions_bipartite,
    filter_questions,
)


def short_model_name(column: str) -> str:
    """Convert column name to short model name for consistent matching."""
    return column.replace("MetaBench_", "").replace("-5-shot-CoT", "")


def load_metabench_matrix(path: Path) -> Tuple[np.ndarray, List[int], List[str]]:
    """
    Load MAIN_0125.json-like file, return:
    - matrix: (Q x M) with 0/1 entries
    - question_ids: list of metabench_id
    - model_names: short names matching RankLLM code expectations
    """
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

    # Ensure 0/1
    matrix = np.where(matrix >= 0.5, 1.0, 0.0)
    model_names = [short_model_name(c) for c in model_cols]
    return matrix, question_ids, model_names


def compute_difficulties_and_weights(
    matrix: np.ndarray, model_names: List[str]
) -> Tuple[Dict[int, float], Dict[str, float], np.ndarray, np.ndarray]:
    """
    Compute RankLLM difficulty for questions and weights for models.
    Returns:
      - question_difficulties: dict mapping question row index -> difficulty score
      - model_weights: dict mapping model name -> weight
      - pi_Q_raw: raw per-question array aligned with filtered indices
      - pi_M_raw: per-model array
    """
    all_correct, all_incorrect, filtered_data, _, _ = filter_questions(matrix)
    if filtered_data.shape[0] == 0:
        raise ValueError("No valid questions after filtering (all-correct or all-incorrect).")

    pi_Q, pi_M, _ = compute_stationary_distributions_bipartite(filtered_data)

    # Map back to original question indices
    remaining_indices = np.setdiff1d(
        np.arange(matrix.shape[0]),
        np.concatenate((all_correct, all_incorrect))
    )
    question_difficulties: Dict[int, float] = {}
    for idx, q_idx in enumerate(remaining_indices):
        question_difficulties[q_idx] = float(pi_Q[idx])

    # Assign fixed scores to edge cases for consistency with repo convention
    max_score = 120.0
    min_score = -20.0
    for q_idx in all_correct:
        question_difficulties[q_idx] = min_score
    for q_idx in all_incorrect:
        question_difficulties[q_idx] = max_score

    model_weights: Dict[str, float] = {}
    for i, name in enumerate(model_names):
        model_weights[name] = float(pi_M[i])

    return question_difficulties, model_weights, pi_Q, pi_M


def add_super_model(
    matrix: np.ndarray,
    success_rate: float = 0.99,
    seed: int = 42,
    ensure_at_least_one_error: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Append a 'super model' column to matrix that answers success_rate of questions correctly.
    To satisfy RankLLM constraints, we ensure the model has at least one mistake unless disabled.
    Returns:
      - new_matrix with one extra model column
      - wrong_count used for the super model
    """
    rng = np.random.default_rng(seed)
    Q = matrix.shape[0]
    wrong_target = int(np.floor(Q * (1.0 - success_rate)))
    if ensure_at_least_one_error:
        wrong_target = max(1, wrong_target)

    super_col = np.ones(Q, dtype=float)
    if wrong_target > 0:
        wrong_idx = rng.choice(Q, size=wrong_target, replace=False)
        super_col[wrong_idx] = 0.0

    new_matrix = np.concatenate([matrix, super_col.reshape(Q, 1)], axis=1)
    return new_matrix, wrong_target


def rank_map_from_scores(names: List[str], scores: List[float]) -> Dict[str, int]:
    """Return rank map (1-based) from names and scores sorted desc."""
    sorted_pairs = sorted(zip(names, scores), key=lambda x: -x[1])
    return {name: i + 1 for i, (name, _) in enumerate(sorted_pairs)}


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Simulate adding a super model (one or multiple correctness rates) and analyze RankLLM changes."
    )
    parser.add_argument(
        "--c", "--correctness",
        dest="correctness",
        nargs="+",
        default=["99"],
        help="One or more correctness rates in percent or fraction (e.g., 99 95 90 or 0.99 0.95).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2025,
        help="Random seed for choosing the few mistakes of the super model."
    )
    parser.add_argument(
        "--no-ensure-mistake",
        action="store_true",
        help="If set, do not force the super model to have at least one mistake."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to MAIN_0125.json (defaults to Experiments/ICLR2025/MAIN_0125.json)."
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path (defaults to Experiments/ICLR2025/simulate_super_model_results.json)."
    )
    args = parser.parse_args()

    # Parse correctness list into fractions in (0,1], allowing percentages like 99
    corr_rates: List[float] = []
    for token in args.correctness:
        try:
            val = float(token)
        except ValueError:
            raise SystemExit(f"Invalid correctness value: {token}")
        if val > 1.0:
            val = val / 100.0
        if not (0.0 <= val <= 1.0):
            raise SystemExit(f"Correctness must be between 0 and 1 (or 0-100 as percent): got {token}")
        corr_rates.append(val)

    base_dir = Path(__file__).parent
    data_path = Path(args.input) if args.input else (base_dir / "MAIN_0125.json")
    output_path = Path(args.out) if args.out else (base_dir / "simulate_super_model_results.json")

    print("=" * 80)
    print("Load original matrix")
    print("=" * 80)
    matrix, qids, model_names = load_metabench_matrix(data_path)
    print(f"Questions: {len(qids)}, Models: {len(model_names)}")

    print("\n" + "=" * 80)
    print("Baseline RankLLM (before)")
    print("=" * 80)
    qdiff_before, mweights_before, piQ_before, piM_before = compute_difficulties_and_weights(matrix, model_names)
    print(f"Difficulties computed for {len(qdiff_before)} questions; model weights for {len(mweights_before)} models")

    # Save JSON summary container
    results: Dict[str, object] = {
        "super_model": {
            "tested_rates": [],
        },
        "baseline": {
            "questions": len(qids),
            "models": len(model_names),
            "question_stats": None,  # filled below
            "model_weights": None,   # omitted for brevity
        },
        "by_rate": {}
    }
    # Baseline difficulty distribution (for reference)
    # Use the same common set later; here we just compute summary on all baseline questions
    baseline_scores = np.array([qdiff_before[i] for i in sorted(qdiff_before.keys())], dtype=float)
    results["baseline"]["question_stats"] = {
        "mean": float(baseline_scores.mean()),
        "std": float(baseline_scores.std()),
        "min": float(baseline_scores.min()),
        "max": float(baseline_scores.max()),
    }

    # Iterate through requested correctness rates
    for success_rate in corr_rates:
        print("\n" + "=" * 80)
        print(f"Simulate adding super model ({success_rate*100:.1f}% correct)")
        print("=" * 80)
        matrix_plus, wrong_count = add_super_model(
            matrix,
            success_rate=success_rate,
            seed=args.seed,
            ensure_at_least_one_error=not args.no_ensure_mistake,
        )
        super_name = f"SuperModel_{int(round(success_rate*100))}p"
        model_names_plus = model_names + [super_name]
        print(f"Super model '{super_name}' wrong_count = {wrong_count}")
        print(f"New shape: {matrix_plus.shape[0]} questions x {matrix_plus.shape[1]} models")

        print("\n" + "=" * 80)
        print("RankLLM (after adding super model)")
        print("=" * 80)
        qdiff_after, mweights_after, piQ_after, piM_after = compute_difficulties_and_weights(
            matrix_plus, model_names_plus
        )
        print(f"Difficulties computed for {len(qdiff_after)} questions; model weights for {len(mweights_after)} models")

        # Question difficulty correlation and distribution shift
        common_qidx = sorted(set(qdiff_before.keys()) & set(qdiff_after.keys()))
        old_scores = np.array([qdiff_before[i] for i in common_qidx], dtype=float)
        new_scores = np.array([qdiff_after[i] for i in common_qidx], dtype=float)
        q_pearson, q_p = pearsonr(old_scores, new_scores)
        q_spearman, q_sp = spearmanr(old_scores, new_scores)
        print("\n" + "=" * 80)
        print("Question Difficulty Correlation")
        print("=" * 80)
        print(f"Spearman rho (rank): {q_spearman:.6f}  (p={q_sp:.2e})")
        print(f"Pearson r (score):   {q_pearson:.6f}  (R^2={q_pearson**2:.6f}, p={q_p:.2e})")
        print("Before: mean={:.6f}, std={:.6f}, min={:.6f}, max={:.6f}".format(
            float(old_scores.mean()), float(old_scores.std()), float(old_scores.min()), float(old_scores.max())
        ))
        print("After : mean={:.6f}, std={:.6f}, min={:.6f}, max={:.6f}".format(
            float(new_scores.mean()), float(new_scores.std()), float(new_scores.min()), float(new_scores.max())
        ))
        mad_q = float(np.mean(np.abs(new_scores - old_scores)))
        print(f"Mean Abs Diff: {mad_q:.6f}  Max Abs Diff: {float(np.max(np.abs(new_scores - old_scores))):.6f}")

        # Question rank-change analysis
        qnames = [str(qids[i]) for i in common_qidx]
        rank_before_q = rank_map_from_scores(qnames, [qdiff_before[i] for i in common_qidx])
        rank_after_q = rank_map_from_scores(qnames, [qdiff_after[i] for i in common_qidx])
        q_rank_changes = np.array([rank_before_q[n] - rank_after_q[n] for n in qnames], dtype=int)
        print("\nQuestion rank-change summary (old_rank - new_rank):")
        print(f"  mean_abs={np.mean(np.abs(q_rank_changes)):.3f}  std={np.std(q_rank_changes):.3f}  "
              f"median_abs={np.median(np.abs(q_rank_changes)):.3f}  max_abs={np.max(np.abs(q_rank_changes))}")

        # Model rank correlation and changes (exclude the added super model for comparison)
        orig_names = model_names
        old_weights = [mweights_before[n] for n in orig_names]
        new_weights = [mweights_after[n] for n in orig_names]

        m_spearman, m_sp_p = spearmanr(old_weights, new_weights)
        m_pearson, m_pe_p = pearsonr(old_weights, new_weights)

        print("\n" + "=" * 80)
        print("Model Ranking Correlation (excluding super model)")
        print("=" * 80)
        print(f"Spearman rho: {m_spearman:.6f}  (p={m_sp_p:.2e})")
        print(f"Pearson r  : {m_pearson:.6f}  (p={m_pe_p:.2e})")

        rank_before_m = rank_map_from_scores(orig_names, old_weights)
        rank_after_m = rank_map_from_scores(orig_names, new_weights)
        m_rank_changes = np.array([rank_before_m[n] - rank_after_m[n] for n in orig_names], dtype=int)
        improved = int(np.sum(m_rank_changes > 0))
        declined = int(np.sum(m_rank_changes < 0))
        unchanged = int(np.sum(m_rank_changes == 0))
        print("\nModel rank-change summary (old_rank - new_rank):")
        print(f"  improved={improved}, declined={declined}, unchanged={unchanged}")
        print(f"  mean_abs={np.mean(np.abs(m_rank_changes)):.3f}  std={np.std(m_rank_changes):.3f}  "
              f"median_abs={np.median(np.abs(m_rank_changes)):.3f}  max_abs={np.max(np.abs(m_rank_changes))}")

        # Super model placement
        super_weight = float(mweights_after[super_name])
        super_rank = rank_map_from_scores(
            model_names_plus, list(mweights_after[n] for n in model_names_plus)
        )[super_name]
        print("\nSuper model placement:")
        print(f"  name={super_name}, weight={super_weight:.4f}, rank={super_rank}/{len(model_names_plus)}")

        # Record per-rate results into JSON
        results["super_model"]["tested_rates"].append(success_rate)
        results["by_rate"][f"{int(round(success_rate*100))}p"] = {
            "super_model": {
                "name": super_name,
                "success_rate": success_rate,
                "wrong_count": wrong_count,
                "placement": {"weight": super_weight, "rank": super_rank, "total_models": len(model_names_plus)},
            },
            "question_correlation": {
                "spearman_rho": float(q_spearman),
                "spearman_p": float(q_sp),
                "pearson_r": float(q_pearson),
                "p_value": float(q_p),
                "r_squared": float(q_pearson ** 2),
                "mean_abs_diff": mad_q,
                "stats_before": {
                    "mean": float(old_scores.mean()),
                    "std": float(old_scores.std()),
                    "min": float(old_scores.min()),
                    "max": float(old_scores.max()),
                },
                "stats_after": {
                    "mean": float(new_scores.mean()),
                    "std": float(new_scores.std()),
                    "min": float(new_scores.min()),
                    "max": float(new_scores.max()),
                },
                "rank_change_summary": {
                    "mean_abs": float(np.mean(np.abs(q_rank_changes))),
                    "std": float(np.std(q_rank_changes)),
                    "median_abs": float(np.median(np.abs(q_rank_changes))),
                    "max_abs": int(np.max(np.abs(q_rank_changes))),
                },
            },
            "model_correlation": {
                "spearman_rho": float(m_spearman),
                "spearman_p": float(m_sp_p),
                "pearson_r": float(m_pearson),
                "pearson_p": float(m_pe_p),
                "rank_change_summary": {
                    "improved": improved,
                    "declined": declined,
                    "unchanged": unchanged,
                    "mean_abs": float(np.mean(np.abs(m_rank_changes))),
                    "std": float(np.std(m_rank_changes)),
                    "median_abs": float(np.median(np.abs(m_rank_changes))),
                    "max_abs": int(np.max(np.abs(m_rank_changes))),
                },
            },
        }

    # Save results JSON
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
