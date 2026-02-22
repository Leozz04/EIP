import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, pearsonr
import json

import matplotlib.pyplot as plt
import seaborn as sns

# 假设你已经在 Model_Source_Para.py 中定义了 model_info
# model_info = {
#     "Qwen2.5-Math-1.5B-Instruct": {"open_source": True, "size":"S", ...},
#     ...
# }

from Experiments.Algorithm.util import model_info
from Experiments.Algorithm.RankLLM import compute_stationary_distributions_bipartite

from scipy.stats import kendalltau, spearmanr, pearsonr


# 假设 model_info 已经在外部定义并正确导入
# 例如:
# model_info = {
#     "Qwen2.5-Math-1.5B-Instruct": {"open_source": True, "size": "S", ...},
#     ...
# }

def leave_one_out_experiment(df):
    """
    对不同模型分类组执行留一实验，并可视化留出的模型在各难度分位下的正确率。
    同时，基于每个组的难度分位，评估其他组模型的表现，以衡量跨组匹配度。

    参数:
        df: pandas DataFrame
            包含若干列（每列对应一个模型回答0/1）
            元数据列: ["metabench_id", "original_benchmark", "original_id"]
            模型回答列: "MetaBench_XXX-5-shot-CoT" 的形式

    返回:
        results_df: pandas DataFrame
            包含留一法和跨组评估的结果
    """

    # 1) 分离元数据列和模型回答列
    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]
    all_columns = df.columns.tolist()
    model_cols_full = [c for c in all_columns if c not in metadata_cols]

    # 提取简洁的模型名称
    def short_model_name(c):
        c1 = c.replace("MetaBench_", "")
        c2 = c1.replace("-5-shot-CoT", "")
        return c2

    # 构造映射: df_col_name -> short_name
    column_to_short = {col: short_model_name(col) for col in model_cols_full}
    # 反向映射: short_name -> df_col_name
    short_to_column = {v: k for k, v in column_to_short.items()}
    short_names_sorted = sorted(column_to_short.values())

    # 2) 根据 model_info 分类出不同组
    matched_models = {m: model_info[m] for m in short_names_sorted if m in model_info}

    open_source_models = [m for m, info in matched_models.items() if info["open_source"]]
    close_source_models = [m for m, info in matched_models.items() if not info["open_source"]]
    small_models = [m for m, info in matched_models.items() if info["size"] == "S"]
    medium_models = [m for m, info in matched_models.items() if info["size"] == "M"]
    large_models = [m for m, info in matched_models.items() if info["size"] == "L"]

    model_groups = {
        "open_source": open_source_models,
        "closed_source": close_source_models,
        "small": small_models,
        "medium": medium_models,
        "large": large_models
    }

    # 3) 创建结果容器
    # 存储留一法结果
    loo_results = []
    # 存储跨组评估结果
    cross_group_results = []

    # 4) 对每个分类组执行留一法实验
    for group_name, model_list in model_groups.items():
        print(f"\n==== Group: {group_name} ====\n")
        if len(model_list) == 0:
            print("No models in this group.")
            continue

        for removed_model in model_list:
            print(f"  [Leave out] model: {removed_model}")

            # 4.1 构造去除 removed_model 后的 A_QM 矩阵
            remain_models = [m for m in model_list if m != removed_model]
            if len(remain_models) == 0:
                print("    -> No remaining models in this group after removal. Skip.")
                continue

            A_list = []
            for m in remain_models:
                col = short_to_column[m]
                A_list.append(df[col].values.astype(np.int32))  # shape=(N_questions,)
            A_QM_raw = np.array(A_list).T  # shape=(Q, M_sub)
            Q, M = A_QM_raw.shape

            # 4.2 过滤全对/全错的题目
            mask_all_correct = (A_QM_raw.sum(axis=1) == M)
            mask_all_wrong = (A_QM_raw.sum(axis=1) == 0)
            valid_mask = ~(mask_all_correct | mask_all_wrong)
            A_QM = A_QM_raw[valid_mask, :]

            if A_QM.shape[0] < 5:
                print("    -> After filtering, too few questions remain. Skip.")
                continue

            # 4.3 计算 pi_Q, pi_M
            try:
                pi_Q, pi_M = compute_stationary_distributions_bipartite(A_QM)
            except ValueError as e:
                print("    -> Error during bipartite stationary distribution:", e)
                continue

            # 4.4 难度排序与分段
            difficulty_order = np.argsort(-pi_Q)  # 从大到小排序
            ranked_q_indices = np.where(valid_mask)[0][difficulty_order]  # 原始 df 的行索引

            # 4.5 分段统计: 10个难度分位
            num_bins = 10
            bin_size = int(np.ceil(len(ranked_q_indices) / num_bins))
            for b in range(num_bins):
                start_idx = b * bin_size
                end_idx = min((b + 1) * bin_size, len(ranked_q_indices))
                if start_idx >= end_idx:
                    break
                bin_q_indices = ranked_q_indices[start_idx:end_idx]
                # removed_model 在这些题上的正确率
                rm_col_name = short_to_column[removed_model]
                rm_answers = df[rm_col_name].values.astype(np.int32)
                bin_correct = rm_answers[bin_q_indices].sum()
                bin_total = len(bin_q_indices)
                acc = bin_correct / bin_total if bin_total > 0 else 0.0

                # 存储留一法结果
                loo_results.append({
                    "experiment_type": "leave_one_out",
                    "group": group_name,
                    "removed_model": removed_model,
                    "difficulty_bin": b,  # 0 表示最难
                    "num_questions": bin_total,
                    "model_accuracy": acc
                })

    # 5) 执行跨组评估
    # 这里，我们基于每个组的全体模型计算 pi_Q，并评估其他组模型在这些难度分位上的表现
    for group_name, model_list in model_groups.items():
        print(f"\n==== Cross-Group Evaluation for Group: {group_name} ====\n")
        if len(model_list) == 0:
            print("No models in this group.")
            continue

        # 5.1 构造 A_QM 矩阵（不进行留一法，使用组内所有模型）
        A_list = []
        for m in model_list:
            col = short_to_column[m]
            A_list.append(df[col].values.astype(np.int32))
        A_QM_raw = np.array(A_list).T  # shape=(Q, M)
        Q, M = A_QM_raw.shape

        # 5.2 过滤全对/全错的题目
        mask_all_correct = (A_QM_raw.sum(axis=1) == M)
        mask_all_wrong = (A_QM_raw.sum(axis=1) == 0)
        valid_mask = ~(mask_all_correct | mask_all_wrong)
        A_QM = A_QM_raw[valid_mask, :]

        if A_QM.shape[0] < 5:
            print("  -> After filtering, too few questions remain. Skip.")
            continue

        # 5.3 计算 pi_Q, pi_M
        try:
            pi_Q, pi_M = compute_stationary_distributions_bipartite(A_QM)
        except ValueError as e:
            print("  -> Error during bipartite stationary distribution:", e)
            continue

        # 5.4 难度排序与分段
        difficulty_order = np.argsort(-pi_Q)  # 从大到小排序
        ranked_q_indices = np.where(valid_mask)[0][difficulty_order]  # 原始 df 的行索引

        # 5.5 分段统计: 10个难度分位
        num_bins = 10
        bin_size = int(np.ceil(len(ranked_q_indices) / num_bins))
        bin_definitions = []
        for b in range(num_bins):
            start_idx = b * bin_size
            end_idx = min((b + 1) * bin_size, len(ranked_q_indices))
            if start_idx >= end_idx:
                break
            bin_q_indices = ranked_q_indices[start_idx:end_idx]
            bin_definitions.append(bin_q_indices)

        # 5.6 评估其他组模型在这些难度分位上的正确率
        for target_group_name, target_model_list in model_groups.items():
            if target_group_name == group_name:
                # 跳过同组
                continue
            if len(target_model_list) == 0:
                print(f"  -> No models in target group: {target_group_name}. Skip.")
                continue
            print(f"  Evaluating target group: {target_group_name}")
            for b, bin_q_indices in enumerate(bin_definitions):
                accuracies = []
                for target_model in target_model_list:
                    target_col_name = short_to_column[target_model]
                    target_answers = df[target_col_name].values.astype(np.int32)
                    bin_correct = target_answers[bin_q_indices].sum()
                    bin_total = len(bin_q_indices)
                    acc = bin_correct / bin_total if bin_total > 0 else 0.0
                    accuracies.append(acc)
                # 计算平均正确率
                avg_acc = np.mean(accuracies)

                # 存储跨组评估结果
                cross_group_results.append({
                    "experiment_type": "cross_group",
                    "base_group": group_name,
                    "target_group": target_group_name,
                    "difficulty_bin": b,  # 0 表示最难
                    "num_questions": len(bin_q_indices),
                    "model_accuracy": avg_acc
                })

    # 6) 整理结果为 DataFrame
    # 合并留一法和跨组评估结果
    all_results = loo_results + cross_group_results
    results_df = pd.DataFrame(all_results)

    # 选择性保存结果
    results_df.to_json('/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/leave_one_out/loo_df.json',
                       orient='records', lines=True)
    loo_df = results_df[results_df['experiment_type'] == 'leave_one_out']

    # 绘制每个组的模型在不同难度分位上的准确率
    plt.figure(figsize=(12, 8))
    sns.lineplot(data=loo_df, x='difficulty_bin', y='model_accuracy', hue='group', style='removed_model', markers=True)
    plt.title('Leave-One-Out: Model Accuracy Across Difficulty Bins')
    plt.xlabel('Difficulty Bin (0 = Most Difficult)')
    plt.ylabel('Accuracy')
    plt.legend(title='Group and Model', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()
    # 跨组评估部分
    cross_df = results_df[results_df['experiment_type'] == 'cross_group']

    # 创建透视表
    pivot_df = cross_df.pivot_table(index=['base_group', 'difficulty_bin'],
                                    columns='target_group',
                                    values='model_accuracy',
                                    aggfunc='mean').reset_index()

    # 可视化：分组的难度分位与目标组的准确率
    plt.figure(figsize=(14, 10))
    sns.heatmap(cross_df.pivot_table(index=['base_group', 'difficulty_bin'],
                                     columns='target_group',
                                     values='model_accuracy',
                                     aggfunc='mean'),
                annot=True, fmt=".2f", cmap='viridis')
    plt.title('Cross-Group Evaluation: Target Group Model Accuracy Across Base Group Difficulty Bins')
    plt.xlabel('Target Group')
    plt.ylabel('Base Group & Difficulty Bin')
    plt.tight_layout()
    plt.show()
    from scipy.stats import ttest_ind

    # 示例：比较目标组在最难分位和最易分位的准确率差异
    for target_group in model_groups.keys():
        if target_group in ["open_source", "closed_source", "small", "medium", "large"]:
            subset = cross_df[cross_df['target_group'] == target_group]
            most_difficult = subset[subset['difficulty_bin'] == 0]['model_accuracy']
            easiest = subset[subset['difficulty_bin'] == 9]['model_accuracy']
            t_stat, p_val = ttest_ind(most_difficult, easiest, equal_var=False)
            print(f"Target Group: {target_group}")
            print(f"  Most Difficult Bin Accuracy: {most_difficult.mean():.4f}")
            print(f"  Easiest Bin Accuracy: {easiest.mean():.4f}")
            print(f"  T-test p-value: {p_val:.4e}\n")

    return results_df






# 假设 results_df 已经通过 leave_one_out_experiment 函数获得
# results_df = leave_one_out_experiment(df)

# 调用可视化函数
if __name__ == '__main__':
    metabench_path = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    df = pd.read_json(metabench_path, lines=True)

    results_df = leave_one_out_experiment(df)

