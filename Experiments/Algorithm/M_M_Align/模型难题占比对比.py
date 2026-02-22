import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Experiments.Algorithm.RankLLM import compute_stationary_distributions_bipartite


def difficulty_distribution_comparison(df, similarity_thresh):
    """
    改进版难度分布对比分析（自定义分箱规则）
    """
    # ================== 数据预处理 ==================
    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]
    model_cols = [c for c in df.columns if c not in metadata_cols]

    def clean_name(col):
        return col.replace("MetaBench_", "").replace("-5-shot-CoT", "").split(".processed")[0]

    # ================== 全局难度计算 ==================
    print("Step 1/3: 计算题目难度分布...")
    A_QM = np.array([df[c].values for c in model_cols]).T

    valid_mask = ~((A_QM.sum(axis=1) == len(model_cols)) |
                   (A_QM.sum(axis=1) == 0))
    valid_indices = np.where(valid_mask)[0]

    try:
        pi_Q, pi_M = compute_stationary_distributions_bipartite(A_QM[valid_mask])
    except Exception as e:
        print(f"难度计算失败: {e}")
        return

    # ================== 自定义分箱策略 ==================
    print("\nStep 2/3: 应用自定义分箱规则...")
    bins = [0, 40, 80, 100]  # 左开右闭区间
    labels = ['Easy (0-39)', 'Mid (40-79)', 'Hard (80-100)']

    valid_df = df.iloc[valid_indices].copy()
    valid_df['difficulty_bin'] = pd.cut(pi_Q, bins=bins, labels=labels, right=False)

    # 验证分箱分布
    bin_dist = valid_df['difficulty_bin'].value_counts(normalize=True)
    print("\n题目难度分布:")
    print(bin_dist)

    # ================== 模型评分与配对 ==================
    print("\nStep 3/3: 构建相似模型对...")
    model_scores = {clean_name(c): pi_M[i] for i, c in enumerate(model_cols)}
    sorted_models = sorted(model_scores.items(), key=lambda x: x[1])
    print(sorted_models)
    # 寻找相邻相似模型对（总分差异<3分）
    similar_pairs = []
    for i in range(len(sorted_models) - 1):
        score_diff = abs(sorted_models[i][1] - sorted_models[i + 1][1])
        if score_diff < similarity_thresh:
            similar_pairs.append((sorted_models[i][0], sorted_models[i + 1][0]))

    if not similar_pairs:
        print("未找到足够相似的模型对（总分差异<3）")
        return

    # ================== 分布对比可视化 ==================
    colors = {'Easy (0-39)': '#66c2a5', 'Mid (40-79)': '#fc8d62', 'Hard (80-100)': '#d53e4f'}

    for pair in similar_pairs:  # 可视化前三对
        model_a, model_b = pair
        col_a = [c for c in model_cols if clean_name(c) == model_a][0]
        col_b = [c for c in model_cols if clean_name(c) == model_b][0]

        # 获取各分箱正确题目数
        df_a = valid_df[valid_df[col_a] == 1].groupby('difficulty_bin').size()
        df_b = valid_df[valid_df[col_b] == 1].groupby('difficulty_bin').size()
        raw_acc_a = valid_df[col_a].mean() * 100  # 转换为百分比
        raw_acc_b = valid_df[col_b].mean() * 100
        # 转换为比例
        dist_a = df_a.reindex(labels, fill_value=0) / df_a.sum()
        dist_b = df_b.reindex(labels, fill_value=0) / df_b.sum()

        # ================== 可视化 ==================
        plt.figure(figsize=(12, 6))

        # 模型A分布
        plt.subplot(121)
        plt.pie(dist_a, labels=dist_a.index, autopct='%1.1f%%',
                colors=[colors[l] for l in dist_a.index],
                startangle=90, counterclock=False)
        plt.title(f"{model_a}\nRankLLM score: {model_scores[model_a]:.1f}| Raw Accuracy: {raw_acc_a:.1f}")

        # 模型B分布
        plt.subplot(122)
        plt.pie(dist_b, labels=dist_b.index, autopct='%1.1f%%',
                colors=[colors[l] for l in dist_b.index],
                startangle=90, counterclock=False)
        plt.title(f"{model_b}\nRankLLM score: {model_scores[model_b]:.1f}| Raw Accuracy: {raw_acc_b:.1f}")

        plt.suptitle(f"正确题目难度分布对比\n({model_a} vs {model_b})", y=1.05)
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    df = pd.read_json("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json", lines=True)
    difficulty_distribution_comparison(df, similarity_thresh=15)