import numpy as np
from scipy.stats import spearmanr  # 新增导入

from Experiments.Algorithm.RankLLM import filter_questions
from Experiments.Algorithm.util import import_metabench
import numpy as np
from tabulate import tabulate

def compute_stationary_distributions_bipartite_with_delta(
        A_QM,
        damping_factor=1,
        max_iter=1000,
        tol=1e-9
):
    """
    与原函数类似，只是额外返回在迭代过程中每一步的 Delta（这里示例用 L1 范数之和：delta_Q + delta_M）。
    """
    Q, M = A_QM.shape
    J = np.ones_like(A_QM)
    Fail_QM = J - A_QM  # shape=(Q,M)

    row_sum_q = A_QM.sum(axis=1, keepdims=True)  # shape=(Q,1)
    if (row_sum_q == 0).any():
        raise ValueError("Some question was never correctly answered.")
    PQM = A_QM / row_sum_q

    Fail_MQ = Fail_QM.T  # shape=(M,Q)
    row_sum_m = Fail_MQ.sum(axis=1, keepdims=True)
    if (row_sum_m == 0).any():
        raise ValueError("Some model never answered incorrectly.")
    PMQ = Fail_MQ / row_sum_m


    pi_Q = np.full(Q, 1.0 / Q)
    pi_M = np.full(M, 1.0 / M)

    deltas = []  # 记录每次迭代的 Delta
    alpha = damping_factor
    for it in range(max_iter):
        pi_Q_new = alpha * (PMQ.T @ pi_M) + (1 - alpha) * np.ones(Q) / Q
        pi_M_new = alpha * (PQM.T @ pi_Q_new) + (1 - alpha) * np.ones(M) / M

        # 用 L1 范数之和来作为 delta 记录
        delta_Q = np.linalg.norm(pi_Q_new - pi_Q, 1)
        delta_M = np.linalg.norm(pi_M_new - pi_M, 1)
        delta = delta_Q + delta_M
        deltas.append(delta)

        pi_Q, pi_M = pi_Q_new, pi_M_new

        if delta_Q < tol and delta_M < tol:
            # 收敛，则提前停止
            break

    return deltas


# ===== 下面是主程序示例 =====

if __name__ == "__main__":
    data, model_name = import_metabench()
    all_correct_questions, all_incorrect_questions, filtered_data, _, _ = filter_questions(data)
    damping_factors = np.arange(0.1, 1.1, 0.1)

    max_iter = 11  # 为了在表格中对齐，可以人为设一个最大迭代次数
    all_deltas = np.full((max_iter, len(damping_factors)), np.nan)
    # all_deltas 的行表示迭代步数，列表示不同 damping factor

    for col_idx, df in enumerate(damping_factors):
        deltas = compute_stationary_distributions_bipartite_with_delta(
            A_QM=filtered_data,
            damping_factor=df,
            max_iter=max_iter,
            tol=1e-8
        )
        # 将获取到的 deltas 填入 all_deltas
        for row_idx, delta_val in enumerate(deltas):
            all_deltas[row_idx, col_idx] = delta_val
        # 若提前收敛，剩余行会保持为 NaN

    # 准备打印表格
    # 1. 构建表头
    headers = ["Iteration"] + [f"DF={df:.2f}" for df in damping_factors]

    # 2. 构建表格行
    table_rows = []
    for i in range(max_iter):
        row = [i] + list(all_deltas[i, :])  # 第 i 行 + 该行对应所有 damping factor 下的 delta
        table_rows.append(row)

    # 3. 打印表格
    #   floatfmt=".6f" 可根据需要调整小数位
    print(tabulate(table_rows, headers=headers, tablefmt="plain", floatfmt=".3e"))

    # 保存为 CSV 文件，强制科学计数法
    with open("deltas.csv", "w") as f:
        f.write(tabulate(table_rows, headers=headers, tablefmt="csv", floatfmt=".3e"))