"""
EIP (Empirical Interaction Propagation): standalone difficulty-aware ranking via bidirectional score propagation.
All I/O paths come from CLI args or environment variables (no hardcoded paths).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


METADATA_COLS = {"metabench_id", "original_benchmark", "original_id"}


def _short_model_name(col: str) -> str:
    for prefix in ("MetaBench_", "EIP_"):
        if col.startswith(prefix):
            col = col[len(prefix):]
            break
    return col.replace("-5-shot-CoT", "").split(".processed")[0]


def load_response_matrix(input_path: str, model_info_path: str | None = None):
    """
    Load response matrix from JSONL. Each line: metabench_id, original_benchmark, original_id, then one key per model with 0/1.
    If model_info_path is set, only columns whose short name appears in that JSON are kept; else all model columns are used.
    Returns (data: np.ndarray shape Q x M, model_names: list of str).
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Response matrix not found: {input_path}")
    df = pd.read_json(path, lines=True)
    original_model_columns = [c for c in df.columns if c not in METADATA_COLS]
    df[original_model_columns] = df[original_model_columns].replace("null", np.nan).astype(float)
    df[original_model_columns] = df[original_model_columns].fillna(0)
    column_to_short = {col: _short_model_name(col) for col in original_model_columns}
    df = df.rename(columns=column_to_short)
    model_columns = [c for c in df.columns if c not in METADATA_COLS]
    if model_info_path:
        with open(model_info_path) as f:
            info = json.load(f)
        if isinstance(info, dict) and all(isinstance(v, dict) for v in info.values()):
            allowed = set(info.keys())
        elif isinstance(info, list):
            allowed = {m.get("model_id", m) if isinstance(m, dict) else m for m in info}
        else:
            allowed = set(info) if isinstance(info, (list, set)) else set()
        model_columns = [m for m in model_columns if m in allowed]
    if not model_columns:
        raise ValueError("No model columns remaining after filtering.")
    data = df[model_columns].to_numpy()
    return data, model_columns


def compute_stationary_distributions_bipartite(
    A_QM,
    damping_factor=0.85,
    max_iter=1000,
    tol=1e-9,
):
    """
    A_QM: (Q x M), A_QM[q,m] = 1 if model m answered question q correctly.
    Returns (pi_Q_normalized, pi_M_normalized, total_time).
    """
    Q, M = A_QM.shape
    J = np.ones_like(A_QM)
    Fail_QM = J - A_QM
    row_sum_q = A_QM.sum(axis=1, keepdims=True)
    if (row_sum_q == 0).any() or (row_sum_q == M).any():
        raise ValueError("Some question was never correctly answered.")
    PQM = A_QM / row_sum_q
    Fail_MQ = Fail_QM.T
    row_sum_m = Fail_MQ.sum(axis=1, keepdims=True)
    if (row_sum_m == 0).any():
        raise ValueError("Some model never answered incorrectly.")
    PMQ = Fail_MQ / row_sum_m
    alpha = damping_factor
    pi_Q = np.full(Q, 1.0 / Q)
    pi_M = np.full(M, 1.0 / M)
    total_start = time.perf_counter()
    for it in range(max_iter):
        pi_Q_new = alpha * (PMQ.T @ pi_M) + (1 - alpha) * np.ones(Q) / Q
        pi_M_new = alpha * (PQM.T @ pi_Q_new) + (1 - alpha) * np.ones(M) / M
        if np.linalg.norm(pi_Q_new - pi_Q, 1) < tol and np.linalg.norm(pi_M_new - pi_M, 1) < tol:
            pi_Q, pi_M = pi_Q_new, pi_M_new
            print(f"Converged after {it + 1} iterations.")
            break
        pi_Q, pi_M = pi_Q_new, pi_M_new
    else:
        print("Warning: max_iter reached without full convergence.")
    total_time = time.perf_counter() - total_start
    pi_Q_normalized = (pi_Q / pi_Q.max()) * 100
    pi_M_normalized = (pi_M / pi_M.max()) * 100
    return pi_Q_normalized, pi_M_normalized, total_time


def compute_stationary_distributions_bipartite_gpu(
    A_QM,
    damping_factor=0.85,
    max_iter=1000,
    tol=1e-9,
    device=None,
):
    """GPU-accelerated version. Returns (pi_Q_normalized, pi_M_normalized, total_time)."""
    if device is None:
        if getattr(torch.backends.mps, "is_available", lambda: False)():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    print(f"Using device: {device}")
    if isinstance(A_QM, np.ndarray):
        A_QM_t = torch.from_numpy(A_QM).float().to(device)
    else:
        A_QM_t = A_QM.float().to(device)
    Q, M = A_QM_t.shape
    Fail_QM = 1 - A_QM_t
    row_sum_q = A_QM_t.sum(dim=1, keepdim=True)
    if (row_sum_q == 0).any().item() or (row_sum_q == M).any().item():
        raise ValueError("Some question was never correctly answered.")
    PQM = A_QM_t / row_sum_q
    Fail_MQ = Fail_QM.T
    row_sum_m = Fail_MQ.sum(dim=1, keepdim=True)
    if (row_sum_m == 0).any().item():
        raise ValueError("Some model never answered incorrectly.")
    PMQ = Fail_MQ / row_sum_m
    alpha = damping_factor
    pi_Q = torch.full((Q,), 1.0 / Q, device=device, dtype=torch.float32)
    pi_M = torch.full((M,), 1.0 / M, device=device, dtype=torch.float32)
    ones_Q = torch.ones(Q, device=device, dtype=torch.float32) / Q
    ones_M = torch.ones(M, device=device, dtype=torch.float32) / M
    total_start = time.perf_counter()
    for it in range(max_iter):
        pi_Q_new = alpha * (PMQ.T @ pi_M) + (1 - alpha) * ones_Q
        pi_M_new = alpha * (PQM.T @ pi_Q_new) + (1 - alpha) * ones_M
        if torch.norm(pi_Q_new - pi_Q, p=1).item() < tol and torch.norm(pi_M_new - pi_M, p=1).item() < tol:
            pi_Q, pi_M = pi_Q_new, pi_M_new
            print(f"Converged after {it + 1} iterations.")
            break
        pi_Q, pi_M = pi_Q_new, pi_M_new
    else:
        print("Warning: max_iter reached without full convergence.")
    total_time = time.perf_counter() - total_start
    pi_Q_np = (pi_Q / pi_Q.max() * 100).cpu().numpy()
    pi_M_np = (pi_M / pi_M.max() * 100).cpu().numpy()
    return pi_Q_np, pi_M_np, total_time


def filter_questions(data, assign_scores=True):
    all_correct = np.where(np.all(data == 1, axis=1))[0]
    all_incorrect = np.where(np.all(data == 0, axis=1))[0]
    remaining_indices = np.setdiff1d(
        np.arange(data.shape[0]),
        np.concatenate((all_correct, all_incorrect)),
    )
    filtered_data = data[remaining_indices]
    correct_scores = np.zeros_like(all_correct, dtype=float) if assign_scores else None
    incorrect_scores = np.full_like(all_incorrect, np.nan, dtype=float) if assign_scores else None
    return all_correct, all_incorrect, filtered_data, remaining_indices, correct_scores, incorrect_scores


def store_pi_json(
    data,
    model_names,
    output_dir: str | Path,
    use_gpu: bool = True,
    damping: float = 0.85,
):
    """Run EIP and write EIP_question_difficulty.json and EIP_Model_difficulty.json under output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_correct, all_incorrect, filtered_data, remaining_indices, _, _ = filter_questions(data)
    if use_gpu and (torch.cuda.is_available() or getattr(torch.backends.mps, "is_available", lambda: False)()):
        pi_Q, pi_M, _ = compute_stationary_distributions_bipartite_gpu(filtered_data, damping_factor=damping)
    else:
        pi_Q, pi_M, _ = compute_stationary_distributions_bipartite(filtered_data, damping_factor=damping)
    max_score, min_score = 120, -20
    extended_scores = np.full(data.shape[0], np.nan)
    extended_scores[remaining_indices] = pi_Q
    extended_scores[all_correct] = min_score
    extended_scores[all_incorrect] = max_score
    order = np.argsort(-extended_scores)
    question_difficulty = [
        {"metabench_id": int(qid), "difficulty": f"{extended_scores[qid]:.6f}"}
        for qid in order
    ]
    question_path = output_dir / "EIP_question_difficulty.json"
    with open(question_path, "w") as f:
        json.dump(question_difficulty, f, indent=2)
    model_performance = []
    for name, perf in sorted(zip(model_names, pi_M), key=lambda x: x[1], reverse=True):
        short = _short_model_name(name)
        model_performance.append({"model_id": short, "performance": f"{perf:.4f}"})
    model_path = output_dir / "EIP_Model_difficulty.json"
    with open(model_path, "w") as f:
        json.dump(model_performance, f, indent=2)
    print(f"Wrote {question_path} and {model_path}")


def run(
    input_path: str | None = None,
    output_dir: str | None = None,
    model_info_path: str | None = None,
    use_gpu: bool = True,
    damping: float = 0.85,
):
    """Load response matrix, run EIP, write outputs. Paths from args or env."""
    input_path = input_path or os.environ.get("EIP_INPUT") or os.environ.get("RANKLLM_INPUT")
    output_dir = output_dir or os.environ.get("EIP_OUTPUT_DIR") or os.environ.get("RANKLLM_OUTPUT_DIR")
    if not input_path or not output_dir:
        raise ValueError(
            "Set --input and --output-dir, or EIP_INPUT/EIP_OUTPUT_DIR (legacy: RANKLLM_INPUT/RANKLLM_OUTPUT_DIR)"
        )
    data, model_names = load_response_matrix(input_path, model_info_path)
    print(f"Loaded {data.shape[0]} questions, {len(model_names)} models")
    store_pi_json(data, model_names, output_dir, use_gpu=use_gpu, damping=damping)


def main():
    parser = argparse.ArgumentParser(description="EIP: difficulty-aware ranking from response matrix JSONL")
    parser.add_argument("--input", "-i", help="Path to response matrix JSONL (or set EIP_INPUT)")
    parser.add_argument("--output-dir", "-o", help="Directory for output JSON files (or set EIP_OUTPUT_DIR)")
    parser.add_argument("--model-info", help="Optional JSON: model_id list or dict for filtering columns")
    parser.add_argument("--no-gpu", action="store_true", help="Use CPU only")
    parser.add_argument("--damping", type=float, default=0.85, help="Damping factor alpha (default 0.85)")
    args = parser.parse_args()
    run(
        input_path=args.input,
        output_dir=args.output_dir,
        model_info_path=args.model_info,
        use_gpu=not args.no_gpu,
        damping=args.damping,
    )


if __name__ == "__main__":
    main()
