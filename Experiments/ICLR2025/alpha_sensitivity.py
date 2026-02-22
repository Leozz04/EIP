"""
Alpha sensitivity analysis for the RankLLM-style random walk.

This script varies the damping factor (alpha) used in the bipartite random walk
and reports how model rankings and question scores change. It is adapted from
`Experiments/yue改图/RankLLM.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class StationaryResult:
    question_scores: np.ndarray
    model_scores: np.ndarray
    model_ranks: Dict[str, int]
    question_ranks: np.ndarray


def compute_stationary_distributions_bipartite(
    correctness_matrix: np.ndarray,
    damping_factor: float,
    max_iter: int,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the RankLLM bipartite walk and return normalized scores."""
    A = correctness_matrix.astype(float)
    num_questions, num_models = A.shape

    fail = 1.0 - A

    row_sum_q = A.sum(axis=1, keepdims=True)
    zero_question = (row_sum_q == 0).flatten()
    if zero_question.any():
        # Uniform transition for questions never answered correctly.
        row_sum_q[zero_question] = 1.0
        A[zero_question] = 1.0 / num_models
    PQM = A / row_sum_q

    fail_mq = fail.T
    row_sum_m = fail_mq.sum(axis=1, keepdims=True)
    zero_model = (row_sum_m == 0).flatten()
    if zero_model.any():
        row_sum_m[zero_model] = 1.0
        fail_mq[zero_model] = 1.0 / num_questions
    PMQ = fail_mq / row_sum_m

    alpha = damping_factor
    teleport_qm = np.full_like(PQM, 1.0 / num_models)
    teleport_mq = np.full_like(PMQ, 1.0 / num_questions)

    PQM = alpha * PQM + (1.0 - alpha) * teleport_qm
    PMQ = alpha * PMQ + (1.0 - alpha) * teleport_mq

    pi_q = np.full(num_questions, 1.0 / num_questions)
    pi_m = np.full(num_models, 1.0 / num_models)

    for _ in range(max_iter):
        next_pi_q = PMQ.T @ pi_m
        next_pi_m = PQM.T @ next_pi_q
        if (
            np.linalg.norm(next_pi_q - pi_q, 1) < tol
            and np.linalg.norm(next_pi_m - pi_m, 1) < tol
        ):
            pi_q, pi_m = next_pi_q, next_pi_m
            break
        pi_q, pi_m = next_pi_q, next_pi_m

    def normalize(vec: np.ndarray) -> np.ndarray:
        vmax = np.max(vec)
        if vmax == 0:
            return vec.copy()
        return (vec / vmax) * 100.0

    return normalize(pi_q), normalize(pi_m)


def filter_questions(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove all-correct and all-incorrect questions."""
    all_correct = np.where(np.all(data == 1, axis=1))[0]
    all_incorrect = np.where(np.all(data == 0, axis=1))[0]
    keep_mask = np.ones(data.shape[0], dtype=bool)
    keep_mask[all_correct] = False
    keep_mask[all_incorrect] = False
    remaining_idx = np.nonzero(keep_mask)[0]
    return data[remaining_idx], all_correct, all_incorrect


def expand_question_scores(
    filtered_scores: np.ndarray,
    remaining_idx: np.ndarray,
    all_correct: np.ndarray,
    all_incorrect: np.ndarray,
    total_questions: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map filtered question scores back to the original question index space."""
    full_scores = np.full(total_questions, np.nan, dtype=float)
    full_scores[remaining_idx] = filtered_scores
    full_scores[all_correct] = 0.0
    full_scores[all_incorrect] = 100.0

    ranks = average_rank(full_scores, descending=True)
    return full_scores, ranks.astype(int)


def compute_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = ~np.isnan(x) & ~np.isnan(y)
    if mask.sum() <= 1:
        return float("nan")
    xr = average_rank(x[mask], descending=True)
    yr = average_rank(y[mask], descending=True)
    return float(np.corrcoef(xr, yr)[0, 1])


def rank_models(model_scores: np.ndarray, model_names: Sequence[str]) -> Dict[str, int]:
    order = np.argsort(-model_scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(model_scores) + 1)
    return {model_names[i]: int(ranks[i]) for i in range(len(model_names))}


def summarize_rank_changes(
    base_ranks: Dict[str, int],
    compare_ranks: Dict[str, int],
    top_k: int = 5,
) -> List[Tuple[str, int]]:
    deltas = {
        name: base_ranks[name] - compare_ranks[name] for name in base_ranks.keys()
    }
    # Sort by absolute change, breaking ties by alphabetical order for determinism.
    sorted_deltas = sorted(deltas.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
    return sorted_deltas[:top_k]

def summarize_score_changes(
    baseline_scores: np.ndarray,
    current_scores: np.ndarray,
    model_names: Sequence[str],
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """
    Summarize largest absolute score changes between current and baseline.
    Positive delta means the model's score increased relative to baseline.
    """
    deltas = [
        (model_names[i], float(current_scores[i] - baseline_scores[i]))
        for i in range(len(model_names))
    ]
    # Sort by absolute change, breaking ties by alphabetical order for determinism.
    sorted_deltas = sorted(deltas, key=lambda kv: (-abs(kv[1]), kv[0]))
    return sorted_deltas[:top_k]


def analyze_alpha_grid(
    data: np.ndarray,
    model_names: Sequence[str],
    alphas: Sequence[float],
    baseline_alpha: float,
    max_iter: int,
    tol: float,
) -> Tuple[Dict[float, StationaryResult], List[Dict[str, float]]]:
    filtered, all_correct, all_incorrect = filter_questions(data)
    remaining_idx = np.setdiff1d(
        np.arange(data.shape[0]), np.concatenate([all_correct, all_incorrect])
    )

    alpha_results: Dict[float, StationaryResult] = {}
    for alpha in alphas:
        q_scores_filtered, m_scores = compute_stationary_distributions_bipartite(
            filtered, alpha, max_iter, tol
        )
        question_scores, question_ranks = expand_question_scores(
            q_scores_filtered,
            remaining_idx,
            all_correct,
            all_incorrect,
            total_questions=data.shape[0],
        )
        alpha_results[alpha] = StationaryResult(
            question_scores=question_scores,
            model_scores=m_scores,
            model_ranks=rank_models(m_scores, model_names),
            question_ranks=question_ranks,
        )

    if baseline_alpha not in alpha_results:
        raise ValueError(f"Baseline alpha {baseline_alpha} is not in the alpha grid.")

    baseline = alpha_results[baseline_alpha]
    records: List[Dict[str, float]] = []
    for alpha, result in alpha_results.items():
        records.append(
            {
                "alpha": alpha,
                "model_spearman": compute_spearman(
                    baseline.model_scores, result.model_scores
                ),
                "question_spearman": compute_spearman(
                    baseline.question_scores, result.question_scores
                ),
            }
        )
    records.sort(key=lambda row: row["alpha"])
    return alpha_results, records


def parse_alpha_list(alpha_values: Iterable[str]) -> List[float]:
    alphas = sorted({float(v) for v in alpha_values})
    for value in alphas:
        if not 0.0 < value < 1.0:
            raise ValueError(f"Alpha must be in (0,1); received {value}.")
    return alphas


def resolve_output_path(path_str: str) -> Path:
    """Resolve relative paths against the repository root and ensure parents exist."""
    path = Path(path_str)
    if not path.is_absolute():
        repo_root = Path(__file__).resolve().parents[2]
        path = repo_root / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def average_rank(values: np.ndarray, descending: bool = True) -> np.ndarray:
    """Compute average ranks while handling NaNs."""
    n = len(values)
    ranks = np.full(n, np.nan, dtype=float)
    mask = ~np.isnan(values)
    if not mask.any():
        return ranks

    valid_idx = np.where(mask)[0]
    valid_vals = values[mask]
    order = np.argsort(valid_vals, kind="mergesort")
    if descending:
        order = order[::-1]
    sorted_idx = valid_idx[order]
    sorted_vals = valid_vals[order]

    i = 0
    total = len(sorted_vals)
    while i < total:
        j = i + 1
        while j < total and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        ranks[sorted_idx[i:j]] = avg_rank
        i = j
    return ranks


def import_metabench() -> Tuple[np.ndarray, List[str]]:
    """Load the MetaBench matrix and filter to models with metadata."""

    model_info = {
        "Deepseek_Chat_V3": {"size": "L", "open_source": True},
        "gemini_1.5_pro_002": {"size": "L", "open_source": False},
        "gpt4o": {"size": "L", "open_source": False},
        "gpt4o_mini": {"size": "L", "open_source": False},
        "gemini_1.5_flash_002": {"size": "L", "open_source": False},
        "gemma-2-27b": {"size": "M", "open_source": True},
        "Yi-1.5-34B": {"size": "M", "open_source": True},
        "Qwen2.5-7B-Instruct": {"size": "S", "open_source": True},
        "Phi-3-medium-128k": {"size": "M", "open_source": True},
        "Phi-3-small-128k": {"size": "S", "open_source": True},
        "Qwen2-7B": {"size": "S", "open_source": True},
        "DeepSeek-Coder-V2-Lite-Instruct": {"size": "M", "open_source": True},
        "Phi-3.5-Mini": {"size": "S", "open_source": True},
        "Llama-3.1-8B": {"size": "S", "open_source": True},
        "Qwen2.5-3B-Instruct": {"size": "S", "open_source": True},
        "Qwen2-Math-7B": {"size": "S", "open_source": True},
        "Qwen2-Math-1.5B": {"size": "S", "open_source": True},
        "Yi-1.5-9B": {"size": "S", "open_source": True},
        "Qwen2.5-1.5B-Instruct": {"size": "S", "open_source": True},
        "gemma-2-9b": {"size": "S", "open_source": True},
        "Yi-1.5-6B": {"size": "S", "open_source": True},
        "Mistral-7B-Instruct-v0.3": {"size": "S", "open_source": True},
        "DeepSeek-V2-Lite-Chat": {"size": "M", "open_source": True},
        "Qwen2-0.5B": {"size": "S", "open_source": True},
        "Qwen2-1.5B": {"size": "S", "open_source": True},
        "Qwen2.5-0.5B-Instruct": {"size": "S", "open_source": True},
        "Llama-3.2-3B-Instruct": {"size": "S", "open_source": True},
        "gemma-2-2b": {"size": "S", "open_source": True},
        "Llama-3.2-1B-Instruct": {"size": "S", "open_source": True},
        "Qwen2.5-Math-1.5B-Instruct": {"size": "S", "open_source": True},
    }

    metadata_cols = {"metabench_id", "original_benchmark", "original_id"}
    repo_root = Path(__file__).resolve().parents[2]
    file_path = repo_root / "Experiments/Algorithm/MAIN_0125.json"
    rows = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise ValueError("MAIN_0125.json is empty.")

    original_model_cols = [k for k in rows[0].keys() if k not in metadata_cols]

    def short_name(col: str) -> str:
        return col.replace("MetaBench_", "").replace("-5-shot-CoT", "")

    selected_columns = [
        (col, short_name(col))
        for col in original_model_cols
        if short_name(col) in model_info
    ]
    data = np.zeros((len(rows), len(selected_columns)), dtype=float)
    for i, row in enumerate(rows):
        for j, (orig, short) in enumerate(selected_columns):
            value = row.get(orig, 0.0)
            if value in (None, "null"):
                value = 0.0
            data[i, j] = float(value)

    model_names = [short for _, short in selected_columns]
    print(
        f"Loaded MetaBench matrix with {data.shape[0]} questions × {len(model_names)} models."
    )
    return data, model_names


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze how the damping factor alpha affects RankLLM scores."
    )
    parser.add_argument(
        "--alphas",
        type=str,
        nargs="+",
        default=["0.1", "0.25", "0.4", "0.55", "0.7", "0.85", "0.95"],
        help="List of alpha values in (0,1). Example: --alphas 0.3 0.5 0.9",
    )
    parser.add_argument(
        "--baseline-alpha",
        type=float,
        default=0.85,
        help="Alpha treated as the reference point for correlations.",
    )
    parser.add_argument(
        "--max-iter", type=int, default=1000, help="Maximum iterations for convergence."
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-9,
        help="L1 tolerance for convergence of both distributions.",
    )
    parser.add_argument(
        "--summary-csv",
        type=str,
        default="Experiments/ICLR2025/alpha_sensitivity_summary.csv",
        help="Where to save the alpha correlation table.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="How many of the largest rank movers to display per alpha.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    alphas = parse_alpha_list(args.alphas)
    if args.baseline_alpha not in alphas:
        alphas.append(args.baseline_alpha)
        alphas = sorted(alphas)

    data, model_names = import_metabench()
    alpha_results, summary_rows = analyze_alpha_grid(
        data=data,
        model_names=model_names,
        alphas=alphas,
        baseline_alpha=args.baseline_alpha,
        max_iter=args.max_iter,
        tol=args.tol,
    )

    header = ["alpha", "model_spearman", "question_spearman"]
    summary_path = resolve_output_path(args.summary_csv)

    with summary_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=header)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("=== Alpha sensitivity (Spearman vs. baseline) ===")
    for row in summary_rows:
        alpha = row["alpha"]
        model_corr = row["model_spearman"]
        question_corr = row["question_spearman"]
        print(
            f"alpha={alpha:.2f} | model_spearman={model_corr: .4f} | "
            f"question_spearman={question_corr: .4f}"
        )
    print(f"\nSummary saved to: {summary_path}")

    baseline = alpha_results[args.baseline_alpha]
    for alpha, result in alpha_results.items():
        if alpha == args.baseline_alpha:
            print(f"\nAlpha {alpha:.2f} (baseline)")
            continue
        print(f"\nAlpha {alpha:.2f}")
        # Report rank changes for models.
        movers = summarize_rank_changes(baseline.model_ranks, result.model_ranks, args.topk)
        print("Top model rank changes (baseline rank - current rank):")
        for name, delta in movers:
            if delta == 0:
                break
            direction = "↑" if delta > 0 else "↓"
            print(f"  {name:30s} {delta:+d} ({direction})")

        question_score_diff = result.question_scores - baseline.question_scores
        # Use nanmean in case any NaNs are present (shouldn't be after expansion).
        avg_question_score_change = float(np.nanmean(np.abs(question_score_diff)))
        print(f"Average question score change: {avg_question_score_change:.4f}")


if __name__ == "__main__":
    main()
