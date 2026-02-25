"""
Select high-difficulty MetaBench anchor questions and evaluate how well
they preserve RankLLM model rankings when only a small percentage of
questions (e.g., 5/10/20/30%) are used.

This script ranks questions by RankLLM difficulty, then either keeps the
hardest Z%, performs percentile-based stratified sampling (so anchors
span easy-to-hard bands), or ignores difficulty entirely and samples
uniformly at random. It recomputes RankLLM model abilities using only
those anchors, reports Spearman correlation plus average rank shift, and
shows whether a "new model" scored on just the anchors
would receive a stable ability estimate.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr


@dataclass
class MetaBenchMatrix:
    matrix: np.ndarray
    question_ids: List[int]
    model_names: List[str]
    benchmarks: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample top difficulty questions (anchor strata) and evaluate how "
            "RankLLM rankings computed on those anchors correlate with the "
            "full-question rankings."
        )
    )
    parser.add_argument(
        "--question-file",
        type=str,
        default="Experiments/Algorithm/Ranked_question/RankLLM_question_difficulty.json",
        help="Path to RankLLM question difficulty JSON (JSONL or JSON list).",
    )
    parser.add_argument(
        "--dataset-file",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data" / "response_matrix.jsonl"),
        help="MetaBench dataset containing model correctness (JSONL).",
    )
    parser.add_argument(
        "--percents",
        type=float,
        nargs="+",
        default=[5.0, 10.0, 20.0, 30.0],
        help="Percentages of hardest questions to keep as anchors.",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=("top", "benchmark", "difficulty_strata", "random"),
        default="top",
        help=(
            "Anchor selection strategy. 'top' keeps the hardest global Z%%; "
            "'benchmark' keeps the hardest Z%% within each original benchmark; "
            "'difficulty_strata' performs percentile-based stratified sampling; "
            "'random' ignores difficulty and samples uniformly at random."
        ),
    )
    parser.add_argument(
        "--difficulty-strata",
        type=float,
        default=None,
        help=(
            "If set (e.g., 10 for deciles), enable difficulty-level stratified "
            "sampling with this percentile width."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2025,
        help="Random seed for stratified sampling.",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help="Optional path to dump the per-percent correlation summary as JSON.",
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    from experiments.common import REPO_ROOT
    path = Path(path_str)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def short_model_name(column: str) -> str:
    return column.replace("MetaBench_", "").replace("-5-shot-CoT", "")


def compute_stationary_distributions_bipartite(
    A_QM: np.ndarray,
    damping_factor: float = 0.85,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, None]:
    """CPU implementation of RankLLM's bipartite PageRank."""
    Q, M = A_QM.shape
    if Q == 0 or M == 0:
        raise ValueError("Matrix must contain at least one question and one model.")

    Fail_QM = 1.0 - A_QM
    row_sum_q = A_QM.sum(axis=1, keepdims=True)
    if (row_sum_q == 0).any() or (row_sum_q == M).any():
        raise ValueError("Some question was always incorrect or always correct in filtered data.")
    PQM = A_QM / row_sum_q

    Fail_MQ = Fail_QM.T
    row_sum_m = Fail_MQ.sum(axis=1, keepdims=True)
    if (row_sum_m == 0).any():
        raise ValueError("A model never made a mistake; cannot build PMQ.")
    PMQ = Fail_MQ / row_sum_m

    alpha = damping_factor
    pi_Q = np.full(Q, 1.0 / Q)
    pi_M = np.full(M, 1.0 / M)
    uniform_Q = np.ones(Q) / Q
    uniform_M = np.ones(M) / M

    for _ in range(max_iter):
        pi_Q_new = alpha * (PMQ.T @ pi_M) + (1 - alpha) * uniform_Q
        pi_M_new = alpha * (PQM.T @ pi_Q_new) + (1 - alpha) * uniform_M

        delta_Q = np.linalg.norm(pi_Q_new - pi_Q, 1)
        delta_M = np.linalg.norm(pi_M_new - pi_M, 1)
        pi_Q, pi_M = pi_Q_new, pi_M_new
        if delta_Q < tol and delta_M < tol:
            break

    max_q = np.max(pi_Q)
    max_m = np.max(pi_M)
    if max_q == 0 or max_m == 0:
        raise ValueError("RankLLM stationary distribution collapsed to zero.")
    pi_Q_normalized = (pi_Q / max_q) * 100.0
    pi_M_normalized = (pi_M / max_m) * 100.0
    return pi_Q_normalized, pi_M_normalized, None


def filter_questions(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_correct = np.where(np.all(data == 1, axis=1))[0]
    all_incorrect = np.where(np.all(data == 0, axis=1))[0]
    if all_correct.size + all_incorrect.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int), data
    remaining = np.setdiff1d(
        np.arange(data.shape[0]),
        np.concatenate((all_correct, all_incorrect)),
    )
    filtered = data[remaining]
    return all_correct, all_incorrect, filtered


def load_question_difficulties(path: Path) -> Dict[int, float]:
    scores: Dict[int, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        # Detect JSON list vs JSONL by peeking at the first non-whitespace char.
        prefix = ""
        while True:
            char = fh.read(1)
            if not char:
                break
            if not char.isspace():
                prefix = char
                break
        fh.seek(0)
        if prefix == "[":
            data = json.load(fh)
            iterable = data
        else:
            iterable = (json.loads(line) for line in fh if line.strip())
        for record in iterable:
            qid = int(record["metabench_id"])
            scores[qid] = float(record["difficulty"])
    return scores


def load_metabench_matrix(path: Path) -> MetaBenchMatrix:
    rows: List[Dict[str, float]] = []
    question_ids: List[int] = []
    benchmarks: List[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            question_ids.append(int(obj["metabench_id"]))
            benchmarks.append(str(obj.get("original_benchmark", "unknown")))
            rows.append(obj)
    if not rows:
        raise ValueError(f"No rows were loaded from {path}")

    metadata_cols = {"metabench_id", "original_benchmark", "original_id"}
    original_model_cols = [c for c in rows[0].keys() if c not in metadata_cols]

    matrix = np.zeros((len(rows), len(original_model_cols)), dtype=float)
    for row_idx, row in enumerate(rows):
        for col_idx, col in enumerate(original_model_cols):
            value = row.get(col, 0.0)
            if value in (None, "null"):
                value = 0.0
            matrix[row_idx, col_idx] = float(value)
    matrix = np.where(matrix >= 0.5, 1.0, 0.0)
    model_names = [short_model_name(c) for c in original_model_cols]
    return MetaBenchMatrix(matrix=matrix, question_ids=question_ids, model_names=model_names, benchmarks=benchmarks)


def compute_rankllm_model_scores(matrix: np.ndarray) -> np.ndarray:
    _, _, filtered_data = filter_questions(matrix)
    if filtered_data.size == 0:
        raise ValueError("No valid questions left after filtering out all-correct/all-incorrect rows.")

    _, pi_M, _ = compute_stationary_distributions_bipartite(filtered_data)
    # pi_M length equals #models in the original matrix.
    assert len(pi_M) == matrix.shape[1], "RankLLM returned unexpected number of model scores."
    return pi_M


def rank_map(names: Sequence[str], scores: Sequence[float]) -> Dict[str, int]:
    ordered = sorted(range(len(names)), key=lambda idx: (-scores[idx], names[idx]))
    return {names[idx]: rank + 1 for rank, idx in enumerate(ordered)}


def select_anchor_questions(
    question_ids: Sequence[int],
    difficulties: Dict[int, float],
    benchmarks: Sequence[str],
    percent: float,
    sampling_mode: str,
    strata_percent: Optional[float],
    rng: Optional[np.random.Generator],
) -> Dict[str, object]:
    available: List[tuple[int, float]] = []
    missing = 0
    for idx, qid in enumerate(question_ids):
        if qid not in difficulties:
            missing += 1
            continue
        available.append((idx, difficulties[qid]))
    if not available:
        raise ValueError("No question IDs overlap with the difficulty file.")

    available.sort(key=lambda item: (-item[1], question_ids[item[0]]))
    target = max(1, int(math.ceil(len(available) * (percent / 100.0))))

    if sampling_mode == "difficulty_strata":
        if strata_percent is None:
            raise ValueError("difficulty_strata mode requires --difficulty-strata to be set.")
        selected_indices = stratified_by_difficulty(
            available,
            percent,
            strata_percent,
            rng,
        )
    elif sampling_mode == "random":
        pool = [idx for idx, _ in available]
        if rng is None:
            rng = np.random.default_rng()
        take = min(len(pool), max(1, target))
        selected_indices = sorted(rng.choice(pool, size=take, replace=False).tolist())
    elif sampling_mode == "top":
        selected_indices = [idx for idx, _ in available[:target]]
    elif sampling_mode == "benchmark":
        per_benchmark: Dict[str, List[tuple[int, float]]] = defaultdict(list)
        for idx, score in available:
            key = benchmarks[idx] if benchmarks else "unknown"
            per_benchmark[key].append((idx, score))
        candidate_indices: List[int] = []
        for bench, items in per_benchmark.items():
            items.sort(key=lambda item: (-item[1], question_ids[item[0]]))
            take = max(1, int(math.ceil(len(items) * (percent / 100.0))))
            candidate_indices.extend(idx for idx, _ in items[:take])
        candidate_indices = sorted(
            set(candidate_indices),
            key=lambda idx: (-difficulties[question_ids[idx]], question_ids[idx]),
        )
        selected_indices = candidate_indices[:target]
    else:
        raise ValueError(f"Unsupported sampling mode: {sampling_mode}")

    selected_indices = sorted(selected_indices)
    anchor_info = {
        "selected_indices": selected_indices,
        "target": target,
        "available_questions": len(available),
        "missing_questions": missing,
    }
    return anchor_info


def describe_benchmark_mix(indices: Iterable[int], benchmarks: Sequence[str]) -> str:
    if not benchmarks:
        return "n/a"
    counter = Counter(benchmarks[idx] for idx in indices)
    if not counter:
        return "n/a"
    pieces = [f"{name}:{count}" for name, count in counter.most_common(5)]
    return ", ".join(pieces)


def format_rank_shifts(rank_changes: Dict[str, int], top_k: int = 3) -> Dict[str, List[tuple[str, int]]]:
    improvements = sorted(
        [(name, delta) for name, delta in rank_changes.items() if delta < 0],
        key=lambda item: (item[1], item[0]),
    )
    drops = sorted(
        [(name, delta) for name, delta in rank_changes.items() if delta > 0],
        key=lambda item: (-item[1], item[0]),
    )
    return {
        "up": improvements[:top_k],
        "down": drops[:top_k],
    }


def stratified_by_difficulty(
    available: Sequence[tuple[int, float]],
    sample_percent: float,
    strata_percent: float,
    rng: Optional[np.random.Generator],
) -> List[int]:
    if not (0 < strata_percent <= 100):
        raise ValueError("difficulty strata percentile must be within (0, 100].")
    if rng is None:
        rng = np.random.default_rng()

    sorted_pairs = sorted(available, key=lambda item: item[1])  # ascending difficulty
    n = len(sorted_pairs)
    num_strata = max(1, int(math.ceil(100.0 / strata_percent)))
    strata_members: List[List[int]] = [[] for _ in range(num_strata)]
    for rank, (idx, _) in enumerate(sorted_pairs):
        percentile = ((rank + 0.5) / n) * 100.0
        bucket = min(num_strata - 1, int(percentile // strata_percent))
        strata_members[bucket].append(idx)

    selected: List[int] = []
    for members in strata_members:
        if not members:
            continue
        take = max(1, int(math.ceil(len(members) * sample_percent / 100.0)))
        take = min(len(members), take)
        chosen = rng.choice(members, size=take, replace=False)
        selected.extend(chosen.tolist())
    return sorted(set(selected))


def run_analysis(args: argparse.Namespace) -> List[Dict[str, object]]:
    question_path = resolve_path(args.question_file)
    dataset_path = resolve_path(args.dataset_file)

    difficulties = load_question_difficulties(question_path)
    metabench = load_metabench_matrix(dataset_path)
    base_scores = compute_rankllm_model_scores(metabench.matrix)
    base_ranks = rank_map(metabench.model_names, base_scores)

    results: List[Dict[str, object]] = []
    print(f"Loaded {len(metabench.question_ids)} questions, {len(metabench.model_names)} models.")
    print(f"{len(difficulties)} questions have RankLLM difficulty scores.")
    rng = np.random.default_rng(args.seed)

    for percent in args.percents:
        if not (0 < percent <= 100):
            raise ValueError(f"Invalid percent {percent}; expected (0, 100].")
        anchor_info = select_anchor_questions(
            metabench.question_ids,
            difficulties,
            metabench.benchmarks,
            percent,
            args.sampling_mode,
            args.difficulty_strata,
            rng,
        )
        indices = anchor_info["selected_indices"]
        if not indices:
            print(f"[WARN] Percent {percent} produced zero anchor questions, skipping.")
            continue

        anchor_matrix = metabench.matrix[indices, :]
        try:
            anchor_scores = compute_rankllm_model_scores(anchor_matrix)
        except ValueError as exc:
            print(f"[WARN] Percent {percent}: unable to compute scores ({exc}).")
            continue

        corr, p_value = spearmanr(base_scores, anchor_scores)
        if math.isnan(corr):
            print(f"[WARN] Percent {percent}: Spearman correlation undefined (constant scores).")
        anchor_ranks = rank_map(metabench.model_names, anchor_scores)
        rank_deltas = {name: anchor_ranks[name] - base_ranks[name] for name in metabench.model_names}
        avg_rank_shift = float(np.mean([abs(delta) for delta in rank_deltas.values()]))
        rank_shift_summary = format_rank_shifts(rank_deltas, top_k=5)
        benchmark_mix = describe_benchmark_mix(indices, metabench.benchmarks)

        print("=" * 80)
        print(
            f"Top {percent:.1f}% anchors -> {len(indices)} questions "
            f"(target {anchor_info['target']}, "
            f"coverage {len(indices) / anchor_info['available_questions'] * 100:.2f}% "
            f"of difficulty-tagged questions)"
        )
        print(f"Benchmark mix (top 5): {benchmark_mix}")
        print(f"Spearman correlation vs. full ranking: rho={corr:.4f}, p={p_value:.2e}")
        print(f"Average |rank shift|: {avg_rank_shift:.2f}")
        if rank_shift_summary["up"]:
            print("Largest upward moves (rank delta): " + ", ".join(f"{n} {d}" for n, d in rank_shift_summary["up"]))
        if rank_shift_summary["down"]:
            print("Largest downward moves (rank delta): " + ", ".join(f"{n} +{d}" for n, d in rank_shift_summary["down"]))

        results.append(
            {
                "percent": percent,
                "num_anchor_questions": len(indices),
                "target_anchor_questions": anchor_info["target"],
                "difficulty_questions": anchor_info["available_questions"],
                "missing_difficulty_questions": anchor_info["missing_questions"],
                "spearman_r": corr,
                "spearman_p": p_value,
                "average_rank_shift": avg_rank_shift,
                "top_rank_improvements": rank_shift_summary["up"],
                "top_rank_drops": rank_shift_summary["down"],
                "benchmark_mix": benchmark_mix,
            }
        )
    return results


def main() -> None:
    args = parse_args()
    results = run_analysis(args)
    if args.summary_json and results:
        out_path = resolve_path(args.summary_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
