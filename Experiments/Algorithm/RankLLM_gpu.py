import json
import os.path
import pandas as pd
import numpy as np
import time
import torch

model_info = {
    #S <10B, M 10B~50B, L >50B
    "Deepseek_Chat_V3": {
        "size": "L",
        "open_source": True
    },
    "gemini_1.5_pro_002": {
        "size": "L",
        "open_source": False
    },
    "gpt4o": {
        "size": "L",
        "open_source": False
    },
    "gpt4o_mini": {
        "size": "L",
        "open_source": False
    },
    "gemini_1.5_flash_002": {
        "size": "L",
        "open_source": False
    },
    "gemma-2-27b": {
        "size": "M",      # 27B => 10B~50B
        "open_source": True
    },
    "Yi-1.5-34B": {
        "size": "M",      # 34B => 10B~50B
        "open_source": True
    },
    "Qwen2.5-7B-Instruct": {
        "size": "S",      # 7B => <10B
        "open_source": True
    },
    "Phi-3-medium-128k": {
        "size": "M",      # 名称推测 ~3B
        "open_source": True
    },
    "Phi-3-small-128k": {
        "size": "S",      # 名称推测 ~3B
        "open_source": True
    },
    "Qwen2-7B": {
        "size": "S",      # 7B => <10B
        "open_source": True
    },
    "DeepSeek-Coder-V2-Lite-Instruct": {
        "size": "M",
        "open_source": True
    },
    "Phi-3.5-Mini": {
        "size": "S",      # 名称推测 ~3-4B
        "open_source": True
    },
    "Llama-3.1-8B": {
        "size": "S",      # 8B => <10B
        "open_source": True
    },
    "Qwen2.5-3B-Instruct": {
        "size": "S",      # 3B => <10B
        "open_source": True
    },
    "Qwen2-Math-7B": {
        "size": "S",
        "open_source": True
    },
    "Qwen2-Math-1.5B": {
        "size": "S",
        "open_source": True
    },
    "Yi-1.5-9B": {
        "size": "S",      # 9B => <10B
        "open_source": True
    },
    "Qwen2.5-1.5B-Instruct": {
        "size": "S",
        "open_source": True
    },
    "gemma-2-9b": {
        "size": "S",      # 9B => <10B
        "open_source": True
    },
    "Yi-1.5-6B": {
        "size": "S",      # 6B => <10B
        "open_source": True
    },
    "Mistral-7B-Instruct-v0.3": {
        "size": "S",      # 7B => <10B
        "open_source": True
    },
    "DeepSeek-V2-Lite-Chat": {
        "size": "M",
        "open_source": True
    },
    "Qwen2-0.5B": {
        "size": "S",      # 0.5B => <10B
        "open_source": True
    },
    "Qwen2-1.5B": {
        "size": "S",      # 1.5B => <10B
        "open_source": True
    },
    "Qwen2.5-0.5B-Instruct": {
        "size": "S",
        "open_source": True
    },
    "Llama-3.2-3B-Instruct": {
        "size": "S",      # 3B => <10B
        "open_source": True
    },
    "gemma-2-2b": {
        "size": "S",      # 2B => <10B
        "open_source": True
    },
    "Llama-3.2-1B-Instruct": {
        "size": "S",      # 1B => <10B
        "open_source": True
    },
    'Qwen2.5-Math-1.5B-Instruct': {
        "size": "S",
        "open_source": True
    },
}

def import_metabench():
    file_path = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    df = pd.read_json(file_path, lines=True)

    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]
    original_model_columns = [c for c in df.columns if c not in metadata_cols]

    def short_model_name(c):
        return c.replace("MetaBench_", "").replace("-5-shot-CoT", "")

    df[original_model_columns] = df[original_model_columns].replace("null", np.nan).astype(float)
    df[original_model_columns] = df[original_model_columns].fillna(0)

    column_to_short = {col: short_model_name(col) for col in original_model_columns}
    df.rename(columns=column_to_short, inplace=True)

    model_columns = [c for c in df.columns if c not in metadata_cols]

    models_to_exclude = []

    matched_models = {m: model_info[m] for m in model_columns if m in model_info}

    filtered_model_columns = [m for m in model_columns
                              if m in matched_models and m not in models_to_exclude]

    print(f"有效模型数量：{len(filtered_model_columns)}")

    filtered_data = df[filtered_model_columns]

    data = filtered_data.to_numpy()
    return data, filtered_model_columns

def compute_stationary_distributions_bipartite(
        A_QM,  # shape=(Q, M).  A_QM[q,m] = 1 if question q is correct by model m
        damping_factor=0.85,
        max_iter=1000,
        tol=1e-9
):
    """
    A_QM: (Q x M)
      A_QM[q,m] = 1 if model m answered question q correctly
      Then Fail_QM = 1 - A_QM  means model m answered question q incorrectly
    """

    Q, M = A_QM.shape
    J = np.ones_like(A_QM)
    Fail_QM = J - A_QM
    row_sum_q = A_QM.sum(axis=1, keepdims=True)  # shape=(Q,1)
    # 若有问题没有被任何模型答对, row_sum_q会=0, 需检查:
    if (row_sum_q == 0).any() or (row_sum_q ==M).any():
        raise ValueError("Some question was never correctly answered.")
    PQM = A_QM / row_sum_q

    Fail_MQ = Fail_QM.T
    row_sum_m = Fail_MQ.sum(axis=1, keepdims=True)
    if (row_sum_m == 0).any():
        raise ValueError("Some model never answered incorrectly.")
    PMQ = Fail_MQ / row_sum_m  # row-based => sum_{q} PMQ[m,q]=1

    alpha = damping_factor

    pi_Q = np.full(Q, 1.0 / Q)
    pi_M = np.full(M, 1.0 / M)
    
    total_start_time = time.perf_counter()
    iteration_times = []

    for it in range(max_iter):
        iter_start = time.perf_counter()
        pi_Q_new = alpha * (PMQ.T @ pi_M) + (1 - alpha) * np.ones(Q) / Q
        pi_M_new = alpha * (PQM.T @ pi_Q_new) + (1 - alpha) * np.ones(M) / M

        delta_Q = np.linalg.norm(pi_Q_new - pi_Q, 1)
        delta_M = np.linalg.norm(pi_M_new - pi_M, 1)
        iter_end = time.perf_counter()
        iteration_times.append(iter_end - iter_start)
        if delta_Q < tol and delta_M < tol:
            pi_Q, pi_M = pi_Q_new, pi_M_new
            print(f"Converged after {it + 1} iterations.")
            break
        pi_Q, pi_M = pi_Q_new, pi_M_new
    else:
        print("Warning: max_iter reached without full convergence.")

    total_time = time.perf_counter() - total_start_time
    avg_iter_time = np.mean(iteration_times) if iteration_times else float('nan')
    print(f"总迭代时间：{total_time:.6f}秒")
    print(f"平均每次迭代耗时：{avg_iter_time:.6f}秒")

    pi_Q_normalized = (pi_Q / pi_Q.max()) * 100
    pi_M_normalized = (pi_M / pi_M.max()) * 100
    return pi_Q_normalized, pi_M_normalized, total_time


def compute_stationary_distributions_bipartite_gpu(
        A_QM,  # shape=(Q, M).  A_QM[q,m] = 1 if question q is correct by model m
        damping_factor=0.85,
        max_iter=1000,
        tol=1e-9,
        device=None
):
    """
    GPU-accelerated version of compute_stationary_distributions_bipartite.
    
    A_QM: (Q x M)
      A_QM[q,m] = 1 if model m answered question q correctly
      Then Fail_QM = 1 - A_QM  means model m answered question q incorrectly
    
    device: torch.device or None. If None, automatically detects GPU availability.
    Priority: MPS (Mac GPU) > CUDA > CPU
    """
    # Auto-detect device if not specified
    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device('mps')
        elif torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Convert input to torch tensor and move to device
    if isinstance(A_QM, np.ndarray):
        A_QM_t = torch.from_numpy(A_QM).float().to(device)
    elif isinstance(A_QM, torch.Tensor):
        A_QM_t = A_QM.float().to(device)
    else:
        raise TypeError(f"Expected numpy array or torch tensor, got {type(A_QM)}")
    
    Q, M = A_QM_t.shape
    J = torch.ones_like(A_QM_t)
    Fail_QM = J - A_QM_t
    
    # Build Q->M probability: PQM
    row_sum_q = A_QM_t.sum(dim=1, keepdim=True)  # shape=(Q,1)
    if (row_sum_q == 0).any().item() or (row_sum_q == M).any().item():
        raise ValueError("Some question was never correctly answered.")
    PQM = A_QM_t / row_sum_q  # row-based normalization
    
    # Build M->Q probability: PMQ
    Fail_MQ = Fail_QM.T  # shape=(M,Q)
    row_sum_m = Fail_MQ.sum(dim=1, keepdim=True)
    if (row_sum_m == 0).any().item():
        raise ValueError("Some model never answered incorrectly.")
    PMQ = Fail_MQ / row_sum_m  # row-based normalization
    
    alpha = damping_factor
    
    # Initialize pi_Q, pi_M
    pi_Q = torch.full((Q,), 1.0 / Q, device=device, dtype=torch.float32)
    pi_M = torch.full((M,), 1.0 / M, device=device, dtype=torch.float32)
    
    total_start_time = time.perf_counter()
    iteration_times = []
    
    # Pre-compute constant vectors for damping
    ones_Q = torch.ones(Q, device=device, dtype=torch.float32) / Q
    ones_M = torch.ones(M, device=device, dtype=torch.float32) / M
    
    for it in range(max_iter):
        iter_start = time.perf_counter()
        # Update pi_Q: alpha * (PMQ.T @ pi_M) + (1 - alpha) * ones_Q / Q
        pi_Q_new = alpha * (PMQ.T @ pi_M) + (1 - alpha) * ones_Q
        # Update pi_M: alpha * (PQM.T @ pi_Q_new) + (1 - alpha) * ones_M / M
        pi_M_new = alpha * (PQM.T @ pi_Q_new) + (1 - alpha) * ones_M
        
        # Check convergence
        delta_Q = torch.norm(pi_Q_new - pi_Q, p=1).item()
        delta_M = torch.norm(pi_M_new - pi_M, p=1).item()
        iter_end = time.perf_counter()
        iteration_times.append(iter_end - iter_start)
        
        if delta_Q < tol and delta_M < tol:
            pi_Q, pi_M = pi_Q_new, pi_M_new
            print(f"Converged after {it + 1} iterations.")
            break
        pi_Q, pi_M = pi_Q_new, pi_M_new
    else:
        print("Warning: max_iter reached without full convergence.")
    
    total_time = time.perf_counter() - total_start_time
    avg_iter_time = np.mean(iteration_times) if iteration_times else float('nan')
    print(f"总迭代时间：{total_time:.6f}秒")
    print(f"平均每次迭代耗时：{avg_iter_time:.6f}秒")
    
    # Normalize and convert back to numpy
    pi_Q_normalized = (pi_Q / pi_Q.max()) * 100
    pi_M_normalized = (pi_M / pi_M.max()) * 100
    
    # Convert back to numpy arrays
    pi_Q_normalized = pi_Q_normalized.cpu().numpy()
    pi_M_normalized = pi_M_normalized.cpu().numpy()
    
    return pi_Q_normalized, pi_M_normalized, total_time


def filter_questions(data, assign_scores=True):
    all_correct_questions = np.where(np.all(data == 1, axis=1))[0]
    all_incorrect_questions = np.where(np.all(data == 0, axis=1))[0]
    for q in all_correct_questions:
        assert np.all(data[q] == 1)

    for q in all_incorrect_questions:
        assert np.all(data[q] == 0)

    remaining_indices = np.setdiff1d(np.arange(data.shape[0]), np.concatenate((all_correct_questions, all_incorrect_questions)))
    filtered_data = data[remaining_indices]
    correct_scores = None
    incorrect_scores = None
    if assign_scores:
        correct_scores = np.zeros_like(all_correct_questions, dtype=float)
        incorrect_scores = np.full_like(all_incorrect_questions, np.nan, dtype=float)  # Set to NaN for now
    return all_correct_questions, all_incorrect_questions, filtered_data, correct_scores, incorrect_scores


def store_pi_json(data, model_name, use_gpu=True):
    all_correct_questions, all_incorrect_questions, filtered_data, correct_scores, incorrect_scores = filter_questions(
        data)
    if use_gpu:
        pi_Q, pi_M, total_time = compute_stationary_distributions_bipartite_gpu(filtered_data)
    else:
        pi_Q, pi_M, total_time = compute_stationary_distributions_bipartite(filtered_data)
    max_score = 120
    # Assign scores to all correct and all incorrect questions
    min_score = -20
    extended_scores =pi_Q
    extended_scores[all_correct_questions] = min_score
    extended_scores[all_incorrect_questions] = max_score

    sorted_indices = np.argsort(-extended_scores)
    sorted_scores = extended_scores[sorted_indices]
    sorted_questions = dict(zip(sorted_indices, sorted_scores))
    question_difficulty = []
    for question_id, score in sorted(sorted_questions.items(), key=lambda x: x[1], reverse=True):
        #print(f"Question ID: {question_id}, Difficulty: {score:.2f}")
        question_difficulty.append({
            "metabench_id": int(question_id),  # Convert to native Python int
            "difficulty": f"{score:.6f}",


        })

    question_output_path = "RankLLM_question_difficulty.json"
    with open(question_output_path, "w") as f:
        json.dump(question_difficulty, f, indent=2)
    model_performance = []
    for model_id, performance in sorted(zip(model_name, pi_M), key=lambda x: x[1], reverse=True):
        model_id = model_id.split("-5-shot-CoT")[0].split("MetaBench_")[-1].split(".processed")[0]
        #print(f"Model ID: {model_id}, Performance: {performance:.2f}")


        model_performance.append({
            "model_id": model_id,
            "performance": f"{performance:.4f}"
        })
    model_output_path = "RankLLM_Model_difficulty.json"
    with open(model_output_path, "w") as f:
        json.dump(model_performance, f, indent=2)





if __name__ == '__main__':
    data, model_name = import_metabench()

    all_correct_questions, all_incorrect_questions, filtered_data, correct_scores, incorrect_scores = filter_questions(
        data)
    pi_Q, pi_M, total_time = compute_stationary_distributions_bipartite(filtered_data)
    store_pi_json(data, model_name)
