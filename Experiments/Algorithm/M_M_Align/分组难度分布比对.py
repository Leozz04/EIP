import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from Experiments.Algorithm.util import model_info
from Experiments.Algorithm.RankLLM import compute_stationary_distributions_bipartite

def calculate_group_difficulty(df, model_groups, short_to_column):
    """
    计算每个模型组的问题难度分布
    """
    group_difficulty = {}

    for group_name, model_list in model_groups.items():
        if not model_list:
            print(f"Skipping empty group: {group_name}")
            continue

        print(f"\nProcessing group: {group_name} ({len(model_list)} models)")

        # 获取该组的模型列
        model_cols = [short_to_column[m] for m in model_list if m in short_to_column]
        if not model_cols:
            print(f"No valid columns found for group {group_name}")
            continue

        # 构建回答矩阵
        A_list = [df[col].values.astype(int) for col in model_cols]
        A_QM_raw = np.array(A_list).T  # 转换为 (questions, models)

        # 过滤无效题目
        mask_all_correct = (A_QM_raw.sum(axis=1) == len(model_cols)+1)
        print(f"Group {group_name}: {sum(mask_all_correct)} questions answered correctly by all models")
        mask_all_wrong = (A_QM_raw.sum(axis=1) == 0)
        valid_mask = ~(mask_all_correct | mask_all_wrong)
        valid_indices = df.index[valid_mask]

        print(f"Valid questions after filtering: {sum(valid_mask)}/{len(df)}")

        if sum(valid_mask) < 10:
            print(f"Not enough valid questions for group {group_name}")
            continue

        try:
            pi_Q, pi_M = compute_stationary_distributions_bipartite(A_QM_raw[valid_mask])
            pi_Q_normalized = (pi_Q / pi_Q.max()) * 100
            pi_M_normalized = (pi_M / pi_M.max()) * 100
        except Exception as e:
            print(f"Error calculating difficulty for {group_name}: {str(e)}")
            continue

        # 保存结果
        difficulty_df = pd.DataFrame({
            'metabench_id': df.loc[valid_indices, 'metabench_id'],
            'original_id': df.loc[valid_indices, 'original_id'],
            'pi_Q': pi_Q_normalized,
            'group': group_name
        })
        difficulty_df = difficulty_df.sort_values(by='pi_Q', ascending=False)

        group_difficulty[group_name] = difficulty_df

    return group_difficulty


def plot_correlation(difficulty_df, group1, group2):
    """
    绘制两组的难度相关性散点图
    """
    merged = pd.merge(
        difficulty_df[difficulty_df.group == group1],
        difficulty_df[difficulty_df.group == group2],
        on=['metabench_id', 'original_id'],
        suffixes=('_1', '_2')
    )

    if merged.empty:
        print(f"No common questions between {group1} and {group2}")
        return

    plt.figure(figsize=(10, 8))
    sns.regplot(
        x='pi_Q_1', y='pi_Q_2',
        data=merged,
        scatter_kws={'alpha': 0.4, 's': 30},
        line_kws={'color': 'red'}
    )

    # 计算相关系数
    spearman = stats.spearmanr(merged.pi_Q_1, merged.pi_Q_2)
    pearson = stats.pearsonr(merged.pi_Q_1, merged.pi_Q_2)

    plt.title(f'Difficulty Correlation: {group1} vs {group2}\n'
              f'Spearman ρ = {spearman.correlation:.2f} (p={spearman.pvalue:.2e})\n'
              f'Pearson r = {pearson[0]:.2f} (p={pearson[1]:.2e})')
    plt.xlabel(f'Difficulty ({group1})')
    plt.ylabel(f'Difficulty ({group2})')
    plt.grid(True)
    plt.show()


def plot_difficulty_distribution(difficulty_df, groups):
    """
    绘制难度分布对比图
    """
    plt.figure(figsize=(12, 6))

    # 合并所有组的数据
    combined = pd.concat([
        df.assign(Group=group)
        for group, df in difficulty_df.items()
        if group in groups
    ])

    sns.violinplot(
        x='Group', y='pi_Q',
        data=combined,
        palette='Set2',
        inner='quartile'
    )

    plt.title('Difficulty Distribution Comparison')
    plt.xlabel('Model Group')
    plt.ylabel('Difficulty (pi_Q)')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.show()


# 主程序流程
if __name__ == "__main__":
    metabench_path = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0121.json"
    df = pd.read_json(metabench_path, lines=True)
    # 初始设置（复用你的原始代码中的变量）
    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]
    all_columns = df.columns.tolist()
    model_cols_full = [c for c in all_columns if c not in metadata_cols]


    # 由于 df.columns 类似于 ["MetaBench_Qwen2.5-Math-1.5B-Instruct-5-shot-CoT", ...]
    # 我们可以提取更简洁的模型名称:
    #   model_names = ["Qwen2.5-Math-1.5B-Instruct", ...]
    def short_model_name(c):
        c1 = c.replace("MetaBench_", "")
        c2 = c1.replace("-5-shot-CoT", "")
        return c2


    # 构造一个映射: df_col_name -> short_name
    column_to_short = {col: short_model_name(col) for col in model_cols_full}
    # 反过来也可以 short_name -> df_col_name
    short_to_column = {v: k for k, v in column_to_short.items()}
    short_names_sorted = sorted(column_to_short.values())

    matched_models = {m: model_info[m] for m in short_names_sorted if m in model_info}

    open_source_large_models = [m for m, info in matched_models.items() if info["open_source"] and info["size"] == "L" or info["size"] == "M"]
    open_source_models = [m for m, info in matched_models.items() if info["open_source"]]
    whole_models = [m for m, info in matched_models.items()]
    close_source_models = [m for m, info in matched_models.items() if not info["open_source"]]
    small_models = [m for m, info in matched_models.items() if info["size"] == "S"]
    medium_models = [m for m, info in matched_models.items() if info["size"] == "M"]
    large_models = [m for m, info in matched_models.items() if info["size"] == "L"]


    # 定义模型分组（复用你的原始代码）
    model_groups = {
        "whole": whole_models,
        "open_source": open_source_models,
        "open_source_large": open_source_large_models,
        "closed_source": close_source_models,
        "small": small_models,
        "medium": medium_models,
        "large": large_models
    }

    # 步骤1：计算各组的难度分布
    group_difficulty = calculate_group_difficulty(df, model_groups, short_to_column)

    # 步骤2：保存所有组的难度数据
    all_difficulty = pd.concat(group_difficulty.values())
    all_difficulty.to_csv('group_difficulty_comparison.csv', index=False)

    # 步骤3：可视化开源 vs 闭源
    print("\nVisualizing Open Source vs Closed Source Correlation")
    plot_correlation(all_difficulty, 'open_source_large', 'closed_source')
    print("\nVisualizing Open Source large vs Whole Correlation")
    plot_correlation(all_difficulty, 'open_source_large', 'whole')
    print("\nVisualizing Open Source vs Whole Correlation")
    plot_correlation(all_difficulty, 'open_source', 'whole')
    # 步骤4：可视化不同规模模型
    #print("\nVisualizing Model Size Groups Correlation")
    #plot_correlation(all_difficulty, 'small', 'medium')
   # plot_correlation(all_difficulty, 'medium', 'large')
    #plot_correlation(all_difficulty, 'small', 'large')

    # 步骤5：绘制难度分布对比图
    #print("\nVisualizing Difficulty Distributions")
   # plot_difficulty_distribution(group_difficulty, ['open_source_large', 'closed_source'])
    #plot_difficulty_distribution(group_difficulty, ['small', 'medium', 'large'])