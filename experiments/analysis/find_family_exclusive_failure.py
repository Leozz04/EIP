"""
Analyze family dominance in question difficulty contributions across the whole dataset.

For each question, distribute its EIP difficulty to the models that answered
incorrectly, with each model's share proportional to `weight / total_mistakes`
(same attribution as in question_contribution_analysis.py for PMQ^T * pi_M).
Then aggregate these contributions by model family (Qwen, Llama).

We count how many questions are dominated by a single family, i.e., a family
contributes at least `dominance_threshold` (e.g., 0.7) of the total wrong-side
contribution for that question and has at least `min_family_wrong_count` wrong
members on that question.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


# Subset of models we track (same universe as other ICLR2025 scripts)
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
        description="Count questions whose difficulty is dominated by a single family (Qwen or Llama)."
    )
    parser.add_argument(
        "--dataset-file",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data" / "response_matrix.jsonl"),
        help="MetaBench dataset JSONL (ICLR2025 version).",
    )
    parser.add_argument(
        "--question-file",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data" / "EIP_question_difficulty.json"),
        help="EIP question difficulty. Supports JSONL (one object per line) or a single JSON array.",
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "data" / "EIP_Model_difficulty.json"),
        help="EIP model performance/weights (JSON array).",
    )
    parser.add_argument(
        "--dominance-threshold",
        type=float,
        default=0.7,
        help="Minimum fraction of a question's wrong-side contribution that must come from a single family.",
    )
    parser.add_argument(
        "--min-family-wrong-count",
        type=int,
        default=1,
        help="Minimum number of wrong models required within the dominating family for the question to count.",
    )
    parser.add_argument(
        "--show-top",
        type=int,
        default=10,
        help="How many example questions to list per family (0 to suppress).",
    )
    parser.add_argument(
        "--families",
        type=str,
        nargs="+",
        default=["auto"],
        help="Families to include (e.g., Qwen Llama Yi Gemma Phi DeepSeek Mistral Gemini OpenAI). "
        "Use 'auto' to detect from model names.",
    )
    return parser


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    # Repo root = two levels up from this file
    from experiments.common import REPO_ROOT as repo_root
    return repo_root / p


def short_model_name(column: str) -> str:
    # Normalize dataset column names into the short names used in MODEL_INFO/weights.
    return column.replace("MetaBench_", "").replace("-5-shot-CoT", "")


def load_metabench_matrix(path: Path) -> MetaBenchData:
    rows: List[Dict[str, float]] = []
    qids: List[int] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qids.append(int(obj["metabench_id"]))
            rows.append(obj)
    if not rows:
        raise ValueError(f"No rows in dataset {path}")

    metadata_cols = {"metabench_id", "original_benchmark", "original_id"}
    all_cols = [c for c in rows[0].keys() if c not in metadata_cols]
    selected_cols: List[Tuple[str, str]] = []
    for col in all_cols:
        short = short_model_name(col)
        if short in MODEL_INFO:
            selected_cols.append((col, short))
    if not selected_cols:
        raise ValueError("No known model columns found in dataset.")

    M = np.zeros((len(rows), len(selected_cols)), dtype=float)
    for i, row in enumerate(rows):
        for j, (orig, _) in enumerate(selected_cols):
            val = row.get(orig, 0.0)
            if val in (None, "null"):
                val = 0.0
            M[i, j] = float(val)
    # Treat >=0.5 as correct; dataset uses 0/1 already.
    M = np.where(M >= 0.5, 1.0, 0.0)
    wrong_counts = np.sum(M == 0.0, axis=0)
    return MetaBenchData(
        matrix=M,
        question_ids=qids,
        model_names=[short for _, short in selected_cols],
        model_wrong_counts=wrong_counts,
    )


def load_question_scores_flexible(path: Path) -> Dict[int, float]:
    """
    Load question difficulties from either:
      - JSON array: [{metabench_id, difficulty}, ...]
      - JSON Lines: one object per line
    """
    # Peek first non-whitespace char to choose parser
    with path.open("r", encoding="utf-8") as fh:
        first_chunk = fh.read(2048)
    first_non_ws = next((ch for ch in first_chunk if not ch.isspace()), "")
    out: Dict[int, float] = {}
    if first_non_ws == "[":
        with path.open("r", encoding="utf-8") as fh:
            arr = json.load(fh)
        for obj in arr:
            out[int(obj["metabench_id"])] = float(obj["difficulty"])
    else:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                out[int(obj["metabench_id"])] = float(obj["difficulty"])
    return out


def load_model_weights_array(path: Path) -> Dict[str, float]:
    with path.open("r", encoding="utf-8") as fh:
        arr = json.load(fh)
    out: Dict[str, float] = {}
    for obj in arr:
        out[str(obj["model_id"])] = float(obj["performance"])
    return out


def model_family(name: str) -> str | None:
    """Map model short name to a coarse family."""
    s = name.strip()
    ls = s.lower()
    if ls.startswith("qwen"):
        return "Qwen"
    if ls.startswith("llama"):
        return "Llama"
    if ls.startswith("yi-"):
        return "Yi"
    if ls.startswith("gemma"):
        return "Gemma"
    if ls.startswith("phi-"):
        return "Phi"
    if ls.startswith("deepseek"):
        return "DeepSeek"
    if ls.startswith("mistral"):
        return "Mistral"
    if ls.startswith("gemini"):
        return "Gemini"
    if ls.startswith("gpt"):
        return "OpenAI"
    return None


def normalize_family_labels(labels: Sequence[str]) -> List[str]:
    """Normalize family labels given by user into canonical labels."""
    alias = {
        "qwen": "Qwen",
        "llama": "Llama",
        "yi": "Yi",
        "gemma": "Gemma",
        "phi": "Phi",
        "deepseek": "DeepSeek",
        "mistral": "Mistral",
        "gemini": "Gemini",
        "gpt": "OpenAI",
        "openai": "OpenAI",
    }
    out: List[str] = []
    for x in labels:
        key = x.strip().lower()
        out.append(alias.get(key, x))
    return out


def analyze_family_dominance(
    data: MetaBenchData,
    q_scores: Dict[int, float],
    m_weights: Dict[str, float],
    dominance_threshold: float,
    min_family_wrong_count: int,
    families: Sequence[str] = ("Qwen", "Llama"),
) -> Tuple[
    Dict[str, List[int]],  # dominant_qids
    Dict[str, int],        # wrong_counts
    int,                   # total_considered
    float,                 # total_difficulty_considered
    Dict[str, float],      # dominated_difficulty_by_family
    float,                 # dominated_difficulty_total
    float,                 # total_difficulty_all
]:
    """
    Scan all questions and return:
      - dominant_qids: dict family -> list of question ids dominated by that family
      - wrong_counts: dict family -> total number of dominated questions
      - total_considered: number of questions that had a valid difficulty and at least one wrong model
    """
    dominant_qids: Dict[str, List[int]] = {fam: [] for fam in families}
    wrong_counts: Dict[str, int] = {fam: 0 for fam in families}
    total_considered = 0
    total_difficulty = 0.0  # considered only (has at least one wrong)
    total_difficulty_all = 0.0  # across all questions with a difficulty
    dominated_difficulty_by_family: Dict[str, float] = {fam: 0.0 for fam in families}
    dominated_difficulty_total = 0.0

    name_to_index = {name: idx for idx, name in enumerate(data.model_names)}
    # Pre-cache mistakes counts for all models (already available in data.model_wrong_counts)

    for q_index, qid in enumerate(data.question_ids):
        q_score = q_scores.get(qid)
        if q_score is None:
            continue
        row = data.matrix[q_index]
        wrong_idx = np.where(row < 0.5)[0]
        # accumulate over all questions that have a difficulty
        total_difficulty_all += float(q_score)
        if wrong_idx.size == 0:
            continue
        total_considered += 1
        # Accumulate total difficulty mass among considered questions
        total_difficulty += float(q_score)

        # Compute wrong-side contributions
        wrong_rows = compute_wrong_side_contributions(
            q_index=q_index,
            data=data,
            model_weights=m_weights,
            question_score=q_score,
        )
        if not wrong_rows:
            continue
        total_contrib = sum(r[4] for r in wrong_rows)
        if total_contrib <= 0:
            continue

        # Aggregate by family
        fam_contribs: Dict[str, float] = {fam: 0.0 for fam in families}
        fam_wrong_counts: Dict[str, int] = {fam: 0 for fam in families}
        for i in wrong_idx:
            n = data.model_names[i]
            fam = model_family(n)
            if fam in fam_contribs:
                fam_wrong_counts[fam] += 1
        for name, _w, _m, _s, c in wrong_rows:
            fam = model_family(name)
            if fam in fam_contribs:
                fam_contribs[fam] += float(c)

        # Find dominating family
        best_fam = None
        best_ratio = 0.0
        for fam in families:
            ratio = fam_contribs[fam] / total_contrib if total_contrib > 0 else 0.0
            if ratio > best_ratio:
                best_ratio = ratio
                best_fam = fam

        if (
            best_fam is not None
            and best_ratio >= dominance_threshold
            and fam_wrong_counts[best_fam] >= min_family_wrong_count
        ):
            wrong_counts[best_fam] += 1
            dominant_qids[best_fam].append(qid)
            dominated_difficulty_by_family[best_fam] += float(q_score)
            dominated_difficulty_total += float(q_score)

    return (
        dominant_qids,
        wrong_counts,
        total_considered,
        total_difficulty,
        dominated_difficulty_by_family,
        dominated_difficulty_total,
        total_difficulty_all,
    )


def compute_wrong_side_contributions(
    q_index: int,
    data: MetaBenchData,
    model_weights: Dict[str, float],
    question_score: float,
    tol: float = 1e-12,
) -> List[Tuple[str, float, int, float, float]]:
    """
    Distribute question_score to the models that answered q incorrectly,
    with each model's share proportional to weight / total_mistakes.
    Returns list of tuples: (name, weight, mistakes, share, contribution), sorted by contribution desc.
    """
    row = data.matrix[q_index]
    wrong_idx = np.where(row < 0.5)[0]
    if wrong_idx.size == 0:
        return []
    names = [data.model_names[i] for i in wrong_idx]
    mistakes = data.model_wrong_counts[wrong_idx]
    weights = np.array([model_weights.get(n, np.nan) for n in names], dtype=float)
    if np.isnan(weights).any():
        missing = [names[i] for i in np.where(np.isnan(weights))[0]]
        raise KeyError(f"Missing model weights for: {', '.join(missing)}")
    eff_mistakes = np.maximum(mistakes, 1)
    base = weights / eff_mistakes
    denom = base.sum()
    if denom < tol:
        shares = np.full_like(base, 0.0)
    else:
        shares = base / denom
    contribs = shares * question_score
    rows: List[Tuple[str, float, int, float, float]] = []
    for n, w, m, s, c in sorted(
        zip(names, weights, mistakes, shares, contribs), key=lambda t: -t[4]
    ):
        rows.append((n, float(w), int(m), float(s), float(c)))
    return rows


def compute_correct_side_contributions(
    q_index: int,
    data: MetaBenchData,
    question_score: float,
) -> List[Tuple[str, float]]:
    """
    Distribute question_score evenly to models that answered q correctly,
    mirroring PQM (row-normalized correctness).
    Returns list of (model_name, contribution).
    """
    row = data.matrix[q_index]
    correct_idx = np.where(row >= 0.5)[0]
    if correct_idx.size == 0:
        return []
    per_model = float(question_score) / float(correct_idx.size)
    return [(data.model_names[i], per_model) for i in correct_idx]


def main() -> None:
    parser = parse_args()
    args = parser.parse_args()

    dataset_path = resolve_path(args.dataset_file)
    qscore_path = resolve_path(args.question_file)
    mweight_path = resolve_path(args.model_file)

    data = load_metabench_matrix(dataset_path)
    q_scores = load_question_scores_flexible(qscore_path)
    m_weights = load_model_weights_array(mweight_path)

    # Validate args
    if not (0.0 <= args.dominance_threshold <= 1.0):
        raise ValueError("--dominance-threshold must be within [0,1].")
    if args.min_family_wrong_count < 1:
        raise ValueError("--min-family-wrong-count must be >= 1.")

    # Determine families to include
    families: Tuple[str, ...]
    if len(args.families) == 1 and args.families[0].lower() == "auto":
        detected = sorted(
            {f for f in (model_family(n) for n in data.model_names) if f is not None}
        )
        families = tuple(detected)
    else:
        fams = normalize_family_labels(args.families)
        # Keep only families that appear in the dataset (silently drop others)
        present = {f for f in (model_family(n) for n in data.model_names) if f}
        families = tuple([f for f in fams if f in present])
        if not families:
            raise ValueError(
                "None of the specified --families appear in the dataset. "
                f"Present families: {sorted(present)}"
            )
    (
        dominant_qids,
        counts,
        total_considered,
        total_diff_considered,
        diff_by_family,
        diff_dominated_total,
        total_diff_all,
    ) = analyze_family_dominance(
        data=data,
        q_scores=q_scores,
        m_weights=m_weights,
        dominance_threshold=args.dominance_threshold,
        min_family_wrong_count=args.min_family_wrong_count,
        families=families,
    )

    total_dominated = sum(counts[f] for f in families)
    print("=== Family Dominance Summary ===")
    print(f"Total questions considered (has >=1 wrong model): {total_considered}")
    print(f"Dominance threshold: {args.dominance_threshold:.2f}")
    print(f"Min family wrong count: {args.min_family_wrong_count}")
    for fam in families:
        c = counts[fam]
        pct = (c / total_considered * 100.0) if total_considered > 0 else 0.0
        print(f"- {fam:6s}: {c:6d} questions ({pct:6.2f}%)")
    pct_all = (total_dominated / total_considered * 100.0) if total_considered > 0 else 0.0
    print(f"Total dominated by a single family: {total_dominated} ({pct_all:.2f}%)")

    # Difficulty mass accounting
    print("\n=== Difficulty Mass Accounting ===")
    print(f"Total difficulty (all questions with difficulty): {total_diff_all:.4f}")
    print(f"Total difficulty (considered, has >=1 wrong): {total_diff_considered:.4f}")
    print(f"Dominated difficulty total: {diff_dominated_total:.4f}")
    share_all = (diff_dominated_total / total_diff_all * 100.0) if total_diff_all > 0 else 0.0
    share_cons = (diff_dominated_total / total_diff_considered * 100.0) if total_diff_considered > 0 else 0.0
    print(f"Share over all-questions difficulty: {share_all:.2f}%")
    print(f"Share over considered-questions difficulty: {share_cons:.2f}%")

    print("\nPer-family dominated difficulty:")
    for fam in families:
        fam_diff = diff_by_family.get(fam, 0.0)
        fam_all = (fam_diff / total_diff_all * 100.0) if total_diff_all > 0 else 0.0
        fam_cons = (fam_diff / total_diff_considered * 100.0) if total_diff_considered > 0 else 0.0
        fam_dom = (fam_diff / diff_dominated_total * 100.0) if diff_dominated_total > 0 else 0.0
        print(
            f"- {fam:6s}: {fam_diff:10.4f} | of all: {fam_all:6.2f}% | of considered: {fam_cons:6.2f}% | of dominated: {fam_dom:6.2f}%"
        )

    if args.show_top > 0:
        for fam in families:
            qids = dominant_qids[fam]
            if not qids:
                continue
            print(f"\nExample questions dominated by {fam} (showing up to {args.show_top}):")
            for qid in qids[: args.show_top]:
                print(f"  metabench_id={qid}")


if __name__ == "__main__":
    main()
