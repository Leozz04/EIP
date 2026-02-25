"""
Sample RankLLM questions and attribute their difficulty scores to models.

For each randomly selected MetaBench question, we distribute its RankLLM
difficulty to the models that answered incorrectly. A model's share is
proportional to its RankLLM weight (pi_M) divided by its total number of
mistakes, matching the `pi_Q = alpha * PMQ^T pi_M` formulation in
`Experiments/Algorithm/RankLLM.py`, where `PMQ[m,q] = 1 / (# mistakes by m)`
whenever model m fails question q.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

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
    model_wrong_counts: np.ndarray


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Attribute RankLLM question difficulty to contributing models."
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=5,
        help="Number of questions to sample for analysis.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducible sampling.",
    )
    parser.add_argument(
        "--question-file",
        type=str,
        default="Experiments/Algorithm/Ranked_question/RankLLM_question_difficulty.json",
        help="Path to RankLLM question difficulty JSONL file.",
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data" / "RankLLM_Model_difficulty.json"),
        help="Path to RankLLM model performance JSONL file.",
    )
    parser.add_argument(
        "--dataset-file",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data" / "response_matrix.jsonl"),
        help="MetaBench dataset used to derive correctness matrix.",
    )
    parser.add_argument(
        "--max-incorrect-models",
        type=int,
        default=6,
        help="Upper bound on number of models allowed to miss a sampled question.",
    )
    parser.add_argument(
        "--num-strong-extremes",
        type=int,
        default=5,
        help="How many of the lowest-mistake models count as 'strong'.",
    )
    parser.add_argument(
        "--num-weak-extremes",
        type=int,
        default=5,
        help="How many of the highest-mistake models count as 'weak'.",
    )
    parser.add_argument(
        "--require-both-extremes",
        dest="require_both_extremes",
        action="store_true",
        help="Only keep questions where both strongest and weakest groups make mistakes.",
    )
    parser.add_argument(
        "--allow-single-extreme",
        dest="require_both_extremes",
        action="store_false",
        help="Allow questions where only one extreme group makes mistakes.",
    )
    parser.set_defaults(require_both_extremes=True)
    return parser


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    from experiments.common import REPO_ROOT as repo_root
    return repo_root / path


def load_question_scores(path: Path) -> Dict[int, float]:
    scores: Dict[int, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            scores[int(obj["metabench_id"])] = float(obj["difficulty"])
    return scores


def load_model_weights(path: Path) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            weights[str(obj["model_id"])] = float(obj["performance"])
    return weights


def short_model_name(column: str) -> str:
    return column.replace("MetaBench_", "").replace("-5-shot-CoT", "")


def load_metabench_matrix(path: Path) -> MetaBenchData:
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

    # Treat any non-zero entry as correct.
    matrix = np.where(matrix >= 0.5, 1.0, 0.0)
    model_wrong_counts = np.sum(matrix == 0.0, axis=0)

    return MetaBenchData(
        matrix=matrix,
        question_ids=question_ids,
        model_names=[short for _, short in selected_cols],
        model_wrong_counts=model_wrong_counts,
    )


def select_preferred_questions(
    preferred: Sequence[int],
    fallback: Sequence[int],
    num_questions: int,
    rng: random.Random,
) -> Tuple[List[int], int]:
    chosen: List[int] = []
    pref_list = list(preferred)
    fallback_list = list(fallback)
    pref_available = min(len(pref_list), num_questions)
    if pref_available > 0:
        chosen.extend(rng.sample(pref_list, pref_available))
    needed = num_questions - len(chosen)
    if needed <= 0:
        return chosen, len(pref_list)

    remaining_pool = [qid for qid in fallback_list if qid not in chosen]
    if len(remaining_pool) < needed:
        raise ValueError(
            f"Unable to sample {num_questions} questions; only "
            f"{len(fallback_list)} candidates available."
        )
    chosen.extend(rng.sample(remaining_pool, needed))
    return chosen, len(pref_list)


def build_extreme_sets(
    wrong_counts: np.ndarray, num_strong: int, num_weak: int
) -> Tuple[np.ndarray, np.ndarray]:
    if num_strong < 1 or num_weak < 1:
        raise ValueError("num_strong_extremes and num_weak_extremes must be >= 1.")
    num_models = wrong_counts.size
    if num_strong + num_weak > num_models:
        raise ValueError(
            f"Requested {num_strong} strong and {num_weak} weak models, "
            f"but only {num_models} models exist."
        )
    order = np.argsort(wrong_counts)
    strong_idx = order[:num_strong]
    weak_idx = order[-num_weak:]
    return strong_idx, weak_idx


def filter_question_candidates(
    question_scores: Dict[int, float],
    data: MetaBenchData,
    q_index_lookup: Dict[int, int],
    strong_idx: Sequence[int],
    weak_idx: Sequence[int],
    max_incorrect: int,
    require_both_extremes: bool,
) -> List[int]:
    strong_set = set(strong_idx)
    weak_set = set(weak_idx)
    eligible: List[int] = []
    for qid in question_scores.keys():
        idx = q_index_lookup.get(qid)
        if idx is None:
            continue
        incorrect = np.where(data.matrix[idx] < 0.5)[0]
        num_wrong = incorrect.size
        if num_wrong == 0:
            continue
        if max_incorrect > 0 and num_wrong > max_incorrect:
            continue
        incorrect_set = set(incorrect.tolist())
        if any(
            (m not in strong_set and m not in weak_set) for m in incorrect_set
        ):
            continue
        if require_both_extremes:
            if not (incorrect_set & strong_set):
                continue
            if not (incorrect_set & weak_set):
                continue
        eligible.append(qid)
    return eligible


def compute_contributions_for_question(
    qid: int,
    question_score: float,
    data: MetaBenchData,
    model_weights: Dict[str, float],
    q_index_lookup: Dict[int, int],
    tolerance: float = 1e-9,
) -> List[Tuple[str, float, int, float, float]]:
    if qid not in q_index_lookup:
        raise KeyError(f"Question {qid} not found in MetaBench dataset.")
    idx = q_index_lookup[qid]

    answers = data.matrix[idx]
    incorrect_mask = answers < 0.5
    if not np.any(incorrect_mask):
        return []

    wrong_indices = np.where(incorrect_mask)[0]
    wrong_counts = data.model_wrong_counts[wrong_indices]
    model_names = [data.model_names[i] for i in wrong_indices]
    weights = np.array(
        [model_weights.get(name, np.nan) for name in model_names], dtype=float
    )
    if np.isnan(weights).any():
        missing = [model_names[i] for i in np.where(np.isnan(weights))[0]]
        raise KeyError(
            f"Missing RankLLM performance weights for models: {', '.join(missing)}"
        )

    effective_counts = np.maximum(wrong_counts, 1)
    base = weights / effective_counts
    total = base.sum()
    if total < tolerance:
        return []
    normalized_share = base / total
    contributions = normalized_share * question_score

    result: List[Tuple[str, float, int, float, float]] = []
    for name, weight, mistakes, share, contrib in sorted(
        zip(model_names, weights, wrong_counts, normalized_share, contributions),
        key=lambda x: -x[4],
    ):
        result.append((name, float(weight), int(mistakes), float(share), float(contrib)))
    return result


def main() -> None:
    parser = parse_args()
    args = parser.parse_args()
    rng = random.Random(args.seed)

    question_path = resolve_path(args.question_file)
    model_path = resolve_path(args.model_file)
    dataset_path = resolve_path(args.dataset_file)

    question_scores = load_question_scores(question_path)
    model_weights = load_model_weights(model_path)
    data = load_metabench_matrix(dataset_path)

    question_lookup = {qid: idx for idx, qid in enumerate(data.question_ids)}
    strong_idx, weak_idx = build_extreme_sets(
        data.model_wrong_counts, args.num_strong_extremes, args.num_weak_extremes
    )

    eligible_questions = filter_question_candidates(
        question_scores=question_scores,
        data=data,
        q_index_lookup=question_lookup,
        strong_idx=strong_idx,
        weak_idx=weak_idx,
        max_incorrect=args.max_incorrect_models,
        require_both_extremes=args.require_both_extremes,
    )

    if len(eligible_questions) < args.num_questions:
        print(
            f"Only {len(eligible_questions)} questions satisfy the extreme-model filter; "
            "supplementing with general samples."
        )

    selected_questions, _ = select_preferred_questions(
        preferred=eligible_questions,
        fallback=list(question_scores.keys()),
        num_questions=args.num_questions,
        rng=rng,
    )

    print(
        f"Analyzing {len(selected_questions)} questions sampled from "
        f"{len(question_scores)} RankLLM entries "
        f"(eligible under extreme-constraint={len(eligible_questions)})."
    )
    for qid in selected_questions:
        score = question_scores[qid]
        if qid not in question_lookup:
            print(f"\nQuestion {qid} not found in dataset; skipping.")
            continue
        contributions = compute_contributions_for_question(
            qid=qid,
            question_score=score,
            data=data,
            model_weights=model_weights,
            q_index_lookup=question_lookup,
        )
        wrong_models = len(contributions)
        print(f"\nQuestion {qid} | difficulty={score:.4f} | wrong models={wrong_models}")
        if not contributions:
            print("  All tracked models answered correctly; no contributions to report.")
            continue
        for name, weight, mistakes, share, contrib in contributions:
            print(
                f"  {name:30s} weight={weight:8.4f} mistakes={mistakes:5d} "
                f"share={share*100:6.2f}% contribution={contrib:8.4f}"
            )


if __name__ == "__main__":
    main()
