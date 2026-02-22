import os.path
from Experiments.Algorithm.util import import_metabench
import pandas as pd

import numpy as np
from matplotlib import pyplot as plt

from config.utils import write_jsonl


def compute_stationary_distributions_bipartite(
        A_QM,  # shape=(Q, M).  A_QM[q,m] = 1 if question q is correct by model m
        damping_factor=0.85,
        max_iter=1000,
        tol=1e-9
):
    """
    构建一个双向随机游走:
        Q -> M : 正确回答
        M -> Q : 错误回答
    并同时得到 pi_Q, pi_M 的平稳分布。

    A_QM: (Q x M)
      A_QM[q,m] = 1 if model m answered question q correctly
      Then Fail_QM = 1 - A_QM  means model m answered question q incorrectly
    """

    Q, M = A_QM.shape
    J = np.ones_like(A_QM)
    Fail_QM = J - A_QM  # shape=(Q,M)

    # 构建 Q->M 概率: PQM, 行是 Q, 列是 M
    row_sum_q = A_QM.sum(axis=1, keepdims=True)  # shape=(Q,1)
    # 若有问题没有被任何模型答对, row_sum_q会=0, 需检查:
    if (row_sum_q == 0).any():
        raise ValueError("Some question was never correctly answered.")
    PQM = A_QM / row_sum_q  # row-based normalization => sum_{m} PQM[q,m]=1

    # 构建 M->Q 概率: PMQ, 行是 M, 列是 Q
    Fail_MQ = Fail_QM.T  # shape=(M,Q)
    row_sum_m = Fail_MQ.sum(axis=1, keepdims=True)
    if (row_sum_m == 0).any():
        raise ValueError("Some model never answered incorrectly.")
    PMQ = Fail_MQ / row_sum_m  # row-based => sum_{q} PMQ[m,q]=1

    alpha = damping_factor
    # 对 Q->M 做 damping
    #   行数=Q, 每行加上均匀分布到 M 的 teleport
    #   teleport_QM[q,m] = 1/M
    teleport_QM = np.full_like(PQM, 1.0 / M)
    PQM = alpha * PQM + (1 - alpha) * teleport_QM
    # 对 M->Q 做 damping
    #   PMQ[m,q], teleport_MQ[m,q] = 1/Q
    teleport_MQ = np.full_like(PMQ, 1.0 / Q)
    PMQ = alpha * PMQ + (1 - alpha) * teleport_MQ

    # 初始化 pi_Q, pi_M
    pi_Q = np.full(Q, 1.0 / Q)
    pi_M = np.full(M, 1.0 / M)

    # 迭代更新:
    #   pi_Q^{(k+1)} = PMQ^T * pi_M^{(k)}
    #   pi_M^{(k+1)} = PQM^T * pi_Q^{(k+1)}
    #  也可以做 Q->M->Q 同理。
    for it in range(max_iter):
        # 先更新 pi_Q
        pi_Q_new = PMQ.T @ pi_M  # (Q,) = (Q,M) if PMQ=(M,Q) => 需要小心形状.
        # 这里 PMQ是(M,Q).T =>(Q,M) => 乘 (M,) =>(Q,)
        # 再更新 pi_M
        pi_M_new = PQM.T @ pi_Q_new  # shape=(M,)

        # 检查收敛
        delta_Q = np.linalg.norm(pi_Q_new - pi_Q, 1)
        delta_M = np.linalg.norm(pi_M_new - pi_M, 1)
        if delta_Q < tol and delta_M < tol:
            pi_Q, pi_M = pi_Q_new, pi_M_new
            print(f"Converged after {it + 1} iterations.")
            break
        pi_Q, pi_M = pi_Q_new, pi_M_new
    else:
        print("Warning: max_iter reached without full convergence.")
    pi_Q_normalized = (pi_Q / pi_Q.max()) * 100
    pi_M_normalized = (pi_M / pi_M.max()) * 100
    return pi_Q_normalized, pi_M_normalized


def plot_question_score_distribution(pi_question):
    plt.figure(figsize=(10, 6))
    plt.hist(pi_question, bins=20, edgecolor='black')
    plt.title('Distribution of Question Scores')
    plt.xlabel('Score')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.show()
def plot_model_rank_by_performance(sorted_model):
    plt.figure(figsize=(22, 7))
    model_ids = list(sorted_model.keys())
    model_ids = [model_id.split("MetaBench_")[-1] for model_id in model_ids]


    performances = list(sorted_model.values())
    plt.barh(model_ids, performances, color='skyblue')
    plt.xlabel('Performance')
    plt.ylabel('Model ID')
    plt.title('Model Rank by Performance')
    plt.gca().invert_yaxis()  # Highest performance at the top
    plt.grid(True)
    plt.savefig('model_rank_by_performance.png')
    plt.show()

def plot_question_score_distribution_semi_log(pi_question):
    plt.figure(figsize=(10, 6))
    # Here, we use the semilogy function from matplotlib to make the y-axis logarithmic.
    plt.hist(pi_question, bins=20, edgecolor='black', log=True)
    plt.title('Semi-Logarithmic Distribution of Question Scores')
    plt.xlabel('Score')
    plt.ylabel('Log Frequency')  # Updating the label to reflect the logarithmic scale
    plt.grid(True)
    plt.show()
def plot_question_score_distribution_log_from_dict(sorted_question):
    # Extract scores from the dictionary
    scores = list(sorted_question.values())

    # Calculate histogram data
    counts, bin_edges = np.histogram(scores, bins=20)

    # Shift bin edges to bin centers for plotting
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Handle zeros in counts for log transformation
    counts = counts.astype(float)
    counts[counts == 0] = np.nan  # Replace 0 with NaN to avoid log(0)

    # Apply log transformation to counts and bin_centers
    log_counts = np.log(counts)
    log_scores = np.log(bin_centers)

    # Plotting
    plt.figure(figsize=(11, 6))
    plt.plot(log_scores, log_counts, marker='o', linestyle='-')  # Using line plot with markers
    plt.title('Log-Log Distribution of Sorted Question Scores')
    plt.xlabel('Log of Score')
    plt.ylabel('Log of Frequency')
    plt.grid(True)
    plt.show()




def filter_questions(data, assign_scores=True):
    all_correct_questions = np.where(np.all(data == 1, axis=1))[0]
    all_incorrect_questions = np.where(np.all(data == 0, axis=1))[0]
    for q in all_correct_questions:
        assert np.all(data[q] == 1)
        print(q)
    for q in all_incorrect_questions:
        assert np.all(data[q] == 0)
        print(q)
    remaining_indices = np.setdiff1d(np.arange(data.shape[0]), np.concatenate((all_correct_questions, all_incorrect_questions)))
    filtered_data = data[remaining_indices]
    correct_scores = None
    incorrect_scores = None
    if assign_scores:
        correct_scores = np.zeros_like(all_correct_questions, dtype=float)
        incorrect_scores = np.full_like(all_incorrect_questions, np.nan, dtype=float)  # Set to NaN for now
    return all_correct_questions, all_incorrect_questions, filtered_data, correct_scores, incorrect_scores


def store_pi_json(data, model_name, output_dir):
    all_correct_questions, all_incorrect_questions, filtered_data, correct_scores, incorrect_scores = filter_questions(
        data)
    pi_Q, pi_M = compute_stationary_distributions_bipartite(filtered_data)
    max_score = 100
    min_score = 0
    extended_scores =pi_Q
    #extended_scores[all_correct_questions] = min_score
    #extended_scores[all_incorrect_questions] = max_score

    sorted_indices = np.argsort(-extended_scores)
    sorted_scores = extended_scores[sorted_indices]
    sorted_questions = dict(zip(sorted_indices, sorted_scores))
    question_difficulty = []
    plot_question_score_distribution_log_from_dict(sorted_questions)
    plot_question_score_distribution(sorted_scores)
    plot_model_rank_by_performance(dict(sorted(zip(model_name, pi_M), key=lambda x: x[1], reverse=True)))
    for question_id, score in sorted(sorted_questions.items(), key=lambda x: x[1], reverse=True):
        print(f"Question ID: {question_id}, Difficulty: {score:.2f}")
        question_difficulty.append({
            "metabench_id": int(question_id),  # Convert to native Python int
            "difficulty": f"{score:.6f}",


        })

    question_output_path = os.path.join(output_dir, "RankLLM_question_difficulty.json")
    #write_jsonl(question_difficulty, question_output_path, mode="w+")
    excel_version = pd.DataFrame(question_difficulty)

    #excel_version.to_excel(os.path.join(output_dir, "RankLLM_question_difficulty.xlsx"), index=False)
    model_performance = []
    for model_id, performance in sorted(zip(model_name, pi_M), key=lambda x: x[1], reverse=True):
        model_id = model_id.split("-5-shot-CoT")[0].split("MetaBench_")[-1].split(".processed")[0]
        print(f"Model ID: {model_id}, Performance: {performance:.2f}")


        model_performance.append({
            "model_id": model_id,
            "performance": f"{performance:.4f}"
        })
    excel_version = pd.DataFrame(model_performance)
    #excel_version.to_excel(os.path.join(output_dir, "RankLLM_Model_difficulty.xlsx"), index=False)
    model_output_path = os.path.join(output_dir, "RankLLM_Model_difficulty.json")
    #write_jsonl(model_performance, model_output_path, mode="w+")




if __name__ == '__main__':
    #data, model_name = import_metabench()


    data = np.array([[1, 0, 1, 0, 0],
                  [0, 1, 0, 1, 1],
                  [0, 0, 1, 0, 0], ])
    model_name = ["model1", "model2", "model3", "model4", "model5"]
    all_correct_questions, all_incorrect_questions, filtered_data, correct_scores, incorrect_scores = filter_questions(
        data)
    pi_Q, pi_M = compute_stationary_distributions_bipartite(filtered_data)

    store_pi_json(data, model_name, "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/Ranked_question")
