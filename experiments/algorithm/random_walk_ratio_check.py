"""
Verify that RankLLM's stationary weights preserve the same ratios as the
iterative random walk during convergence.

The script selects two questions and two models, runs the bipartite random walk,
and records the ratio of their weights after every iteration. After convergence,
it compares the final ratios with the intermediate ones to confirm consistency.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


# -- Data helpers -----------------------------------------------------------

MODEL_INFO = {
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


@dataclass
class MetaBenchData:
    matrix: np.ndarray
    question_ids: List[int]
    model_names: List[str]
    remaining_indices: np.ndarray


def short_model_name(column: str) -> str:
    return column.replace("MetaBench_", "").replace("-5-shot-CoT", "")


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    from experiments.common import REPO_ROOT
    return REPO_ROOT / path


def load_metabench_data(path: Path) -> MetaBenchData:
    rows: List[Dict[str, float]] = []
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
    original_model_cols = [c for c in rows[0].keys() if c not in metadata_cols]

    selected_cols: List[Tuple[str, str]] = []
    for col in original_model_cols:
        short = short_model_name(col)
        if short in MODEL_INFO:
            selected_cols.append((col, short))

    matrix = np.zeros((len(rows), len(selected_cols)), dtype=float)
    for row_idx, row in enumerate(rows):
        for col_idx, (orig, _) in enumerate(selected_cols):
            value = row.get(orig, 0.0)
            if value in (None, "null"):
                value = 0.0
            matrix[row_idx, col_idx] = float(value)

    matrix = np.where(matrix >= 0.5, 1.0, 0.0)

    all_correct = np.where(np.all(matrix == 1, axis=1))[0]
    all_incorrect = np.where(np.all(matrix == 0, axis=1))[0]
    mask = np.ones(matrix.shape[0], dtype=bool)
    mask[all_correct] = False
    mask[all_incorrect] = False
    remaining_indices = np.where(mask)[0]
    filtered_matrix = matrix[remaining_indices]

    return MetaBenchData(
        matrix=filtered_matrix,
        question_ids=[question_ids[i] for i in remaining_indices],
        model_names=[short for _, short in selected_cols],
        remaining_indices=remaining_indices,
    )


# -- Random walk ------------------------------------------------------------

def build_transition_matrices(
    correctness_matrix: np.ndarray, alpha: float
) -> Tuple[np.ndarray, np.ndarray]:
    A = correctness_matrix.astype(float)
    Q, M = A.shape

    fail = 1.0 - A

    row_sum_q = A.sum(axis=1, keepdims=True)
    zero_question = (row_sum_q == 0).flatten()
    if zero_question.any():
        row_sum_q[zero_question] = 1.0
        A[zero_question] = 1.0 / M
    PQM = A / row_sum_q

    fail_mq = fail.T
    row_sum_m = fail_mq.sum(axis=1, keepdims=True)
    zero_model = (row_sum_m == 0).flatten()
    if zero_model.any():
        row_sum_m[zero_model] = 1.0
        fail_mq[zero_model] = 1.0 / Q
    PMQ = fail_mq / row_sum_m

    teleport_qm = np.full_like(PQM, 1.0 / M)
    teleport_mq = np.full_like(PMQ, 1.0 / Q)

    PQM = alpha * PQM + (1.0 - alpha) * teleport_qm
    PMQ = alpha * PMQ + (1.0 - alpha) * teleport_mq
    return PQM, PMQ


def ratio(values: np.ndarray, idx_a: int, idx_b: int) -> float:
    denom = values[idx_b]
    if denom == 0:
        return float("inf")
    return float(values[idx_a] / denom)


def run_random_walk_with_tracking(
    correctness_matrix: np.ndarray,
    alpha: float,
    q_pair: Tuple[int, int],
    m_pair: Tuple[int, int],
    max_iter: int,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, float]]]:
    PQM, PMQ = build_transition_matrices(correctness_matrix, alpha)
    Q, M = correctness_matrix.shape

    pi_q = np.full(Q, 1.0 / Q)
    pi_m = np.full(M, 1.0 / M)

    history: List[Dict[str, float]] = []
    for iteration in range(1, max_iter + 1):
        next_pi_q = PMQ.T @ pi_m
        next_pi_m = PQM.T @ next_pi_q

        history.append(
            {
                "iteration": iteration,
                "question_ratio": ratio(next_pi_q, *q_pair),
                "model_ratio": ratio(next_pi_m, *m_pair),
            }
        )

        if (
            np.linalg.norm(next_pi_q - pi_q, 1) < tol
            and np.linalg.norm(next_pi_m - pi_m, 1) < tol
        ):
            pi_q, pi_m = next_pi_q, next_pi_m
            break

        pi_q, pi_m = next_pi_q, next_pi_m
    return pi_q, pi_m, history


def normalize(vec: np.ndarray) -> np.ndarray:
    vmax = np.max(vec)
    if vmax == 0:
        return vec.copy()
    return vec / vmax * 100.0


# -- CLI --------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare RankLLM weight ratios during iteration vs. after convergence."
    )
    parser.add_argument(
        "--dataset-file",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data" / "response_matrix.jsonl"),
        help="MetaBench dataset file.",
    )
    parser.add_argument(
        "--damping-factor",
        type=float,
        default=0.85,
        help="Random walk damping factor (alpha).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=200,
        help="Maximum iterations for the random walk.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-9,
        help="L1 tolerance for convergence.",
    )
    parser.add_argument(
        "--question-ids",
        type=int,
        nargs=2,
        help="Two MetaBench question IDs to compare. Defaults to random selection.",
    )
    parser.add_argument(
        "--model-names",
        type=str,
        nargs=2,
        help="Two model names (short form) to compare. Defaults to strongest/weakest.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducibility when sampling questions.",
    )
    parser.add_argument(
        "--print-steps",
        type=int,
        default=10,
        help="Number of early iterations to print in detail.",
    )
    return parser.parse_args()


# -- Selection utilities ----------------------------------------------------

def pick_question_pair(
    data: MetaBenchData, question_ids_arg: Sequence[int] | None, rng: random.Random
) -> Tuple[int, int, Tuple[int, int]]:
    question_id_to_idx = {qid: idx for idx, qid in enumerate(data.question_ids)}
    if question_ids_arg:
        if len(question_ids_arg) != 2:
            raise ValueError("Please provide exactly two question IDs.")
        idx_pair = []
        for qid in question_ids_arg:
            if qid not in question_id_to_idx:
                raise KeyError(f"Question ID {qid} is not available in filtered data.")
            idx_pair.append(question_id_to_idx[qid])
        qid_pair = (question_ids_arg[0], question_ids_arg[1])
        return qid_pair[0], qid_pair[1], (idx_pair[0], idx_pair[1])

    chosen = rng.sample(range(len(data.question_ids)), 2)
    qid_pair = (data.question_ids[chosen[0]], data.question_ids[chosen[1]])
    return qid_pair[0], qid_pair[1], (chosen[0], chosen[1])


def pick_model_pair(
    model_names: Sequence[str],
    correctness_matrix: np.ndarray,
    model_names_arg: Sequence[str] | None,
) -> Tuple[str, str, Tuple[int, int]]:
    model_name_to_idx = {name: idx for idx, name in enumerate(model_names)}
    if model_names_arg:
        if len(model_names_arg) != 2:
            raise ValueError("Please specify exactly two model names.")
        idx_pair = []
        for name in model_names_arg:
            if name not in model_name_to_idx:
                raise KeyError(
                    f"Model '{name}' not found. Available models: {', '.join(model_names)}"
                )
            idx_pair.append(model_name_to_idx[name])
        return model_names_arg[0], model_names_arg[1], (idx_pair[0], idx_pair[1])

    wrong_counts = np.sum(correctness_matrix == 0, axis=0)
    strongest_idx = int(np.argmin(wrong_counts))
    weakest_idx = int(np.argmax(wrong_counts))
    if strongest_idx == weakest_idx:
        # All models equally strong; just pick the first two.
        strongest_idx, weakest_idx = 0, min(1, len(model_names) - 1)
    return (
        model_names[strongest_idx],
        model_names[weakest_idx],
        (strongest_idx, weakest_idx),
    )


# -- Main -------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    data = load_metabench_data(resolve_path(args.dataset_file))
    print(
        f"Loaded filtered MetaBench matrix: {data.matrix.shape[0]} questions × "
        f"{data.matrix.shape[1]} models."
    )

    qid_a, qid_b, q_idx_pair = pick_question_pair(data, args.question_ids, rng)
    model_a, model_b, m_idx_pair = pick_model_pair(
        data.model_names, data.matrix, args.model_names
    )
    print(
        f"Comparing question IDs {qid_a} vs {qid_b} "
        f"and models {model_a} vs {model_b}."
    )

    pi_q, pi_m, history = run_random_walk_with_tracking(
        correctness_matrix=data.matrix,
        alpha=args.damping_factor,
        q_pair=q_idx_pair,
        m_pair=m_idx_pair,
        max_iter=args.max_iter,
        tol=args.tol,
    )

    final_question_ratio = ratio(pi_q, *q_idx_pair)
    final_model_ratio = ratio(pi_m, *m_idx_pair)

    print("\nIteration ratios (question/model):")
    for entry in history[: args.print_steps]:
        iter_id = entry["iteration"]
        q_r = entry["question_ratio"]
        m_r = entry["model_ratio"]
        print(
            f"  Iter {iter_id:3d} | question ratio={q_r: .6f} "
            f"| model ratio={m_r: .6f}"
        )
    if len(history) > args.print_steps:
        last = history[-1]
        print(
            f"  ...\n  Iter {last['iteration']:3d} | question ratio={last['question_ratio']: .6f} "
            f"| model ratio={last['model_ratio']: .6f}"
        )

    max_q_diff = max(abs(entry["question_ratio"] - final_question_ratio) for entry in history)
    max_m_diff = max(abs(entry["model_ratio"] - final_model_ratio) for entry in history)

    print("\nFinal ratios after convergence:")
    print(f"  Question ratio ({qid_a}/{qid_b}) = {final_question_ratio:.6f}")
    print(f"  Model ratio ({model_a}/{model_b}) = {final_model_ratio:.6f}")
    print(
        f"\nMaximum deviation during iterations:\n"
        f"  Questions: {max_q_diff:.6e}\n"
        f"  Models   : {max_m_diff:.6e}"
    )
    print(
        "\nIf the deviations are near zero, the random walk preserves the same "
        "relative weights as the final stationary solution."
    )


if __name__ == "__main__":
    main()
