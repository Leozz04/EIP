
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Experiments.Algorithm.util import model_info
from Experiments.Algorithm.RankLLM import compute_stationary_distributions_bipartite
from config.utils import write_jsonl

def leave_one_out_experiment(df):
    """
    执行留一法实验，专注于开源/闭源分组，模拟新闭源模型加入场景
    """
    # 元数据处理
    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]
    model_cols_full = [c for c in df.columns if c not in metadata_cols]

    # 模型名称处理
    def short_model_name(c):
        return c.replace("MetaBench_", "").replace("-5-shot-CoT", "")

    column_to_short = {col: short_model_name(col) for col in model_cols_full}
    short_to_column = {v: k for k, v in column_to_short.items()}

    # 构建模型分组
    matched_models = {m: model_info[m] for m in column_to_short.values() if m in model_info}
    open_source_models = [m for m, info in matched_models.items() if info["open_source"]]
    closed_source_models = [m for m, info in matched_models.items() if not info["open_source"]]

    # 配置实验参数
    MIN_QUESTIONS = 5
    results = []
    SAMPLE_RATE = 1
    WINDOW_SIZE = 10  # 滑动窗口大小



    # 主实验循环（仅闭源模型）
    print("\n=== Running Closed Source Simulation ===")
    for target_model in closed_source_models:
        print(f"\n[Simulating New Model] {target_model}")

        # 构建剩余模型集合（所有闭源模型）
        remain_models = [
            m for m in column_to_short.values()
            if m != target_model
        ]

        # 构建响应矩阵
        A_QM = np.array([df[short_to_column[m]].values for m in remain_models]).T

        # 过滤无效问题
        valid_mask = ~((A_QM.sum(axis=1) == len(remain_models)) | (A_QM.sum(axis=1) == 0))
        A_QM_valid = A_QM[valid_mask]
        if A_QM_valid.shape[0] < MIN_QUESTIONS:
            print(f"跳过：有效问题不足（{A_QM_valid.shape[0]}）")
            continue

        # 计算题目难度分布
        try:

            pi_Q, pi_M_normalized = compute_stationary_distributions_bipartite(A_QM_valid)
            for model_id, performance in sorted(zip(remain_models, pi_M_normalized), key=lambda x: x[1], reverse=True):
                model_id = model_id.split("-5-shot-CoT")[0].split("MetaBench_")[-1].split(".processed")[0]
                print(f"Model ID: {model_id}, Performance: {performance:.2f}")

        except ValueError as e:
            print(f"计算失败：{e}")
            continue

            # 获取目标模型答案
        target_answers = df[short_to_column[target_model]].values.astype(int)

        # 记录每个问题的详细信息
        # ... [保持之前的处理流程直到获取valid_indices和pi_Q] ...

        # 优化数据记录（带采样和窗口统计）
        valid_indices = np.where(valid_mask)[0]
        sorted_indices = valid_indices[np.argsort(-pi_Q)]  # 按难度降序排列

        # 滑动窗口统计
        n = len(sorted_indices)
        for i in range(0, n, WINDOW_SIZE):
            window_indices = sorted_indices[i:i + WINDOW_SIZE]
            window_acc = target_answers[window_indices].mean()
            avg_diff = pi_Q[i:i + WINDOW_SIZE].mean()

            # 添加采样机制
            if np.random.rand() < SAMPLE_RATE:
                results.append({
                    "model": target_model,
                    "window_start": i,
                    "window_accuracy": window_acc,
                    "avg_difficulty": avg_diff,
                    "sample_size": len(window_indices)
                })

        # 结果处理
    results_df = pd.DataFrame(results)

    # 添加排序信息
    results_df = results_df.sort_values(["model", "avg_difficulty"], ascending=[True, True])
    write_jsonl(results_df.to_dict(orient="records"), "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/leave_one_out/loo_closed_source_simulation.json")

    return results_df

def plot_optimized_results(results_df):
    """
    高效可视化方法
    """
    plt.figure(figsize=(15, 8))

    # 使用阶梯图+平滑曲线
    for model in results_df["model"].unique():
        model_data = results_df[results_df["model"] == model].sort_values("avg_difficulty")


        # 平滑处理
        smooth_window = 50  # 二次平滑窗口
        smoothed = model_data["window_accuracy"].rolling(
            smooth_window, min_periods=1, center=True
        ).mean()

        plt.plot(
            model_data["avg_difficulty"],
            smoothed,
            lw=3,
            label=model
        )
    plt.xlim(0, 100)
    plt.ylim(0, 1)
    plt.title("Model Performance with Adaptive Smoothing")
    plt.xlabel("Average Difficulty per Window")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 结果分析示例
def analyze_simulation(results_df, num_bins=10):
    """
    分析闭源模型在不同难度区间的表现差异，支持动态分箱策略
    """
    # 动态分箱处理（按模型分组进行等频分箱）
    results_df['difficulty_bin'] = results_df.groupby('model')['avg_difficulty'].transform(
        lambda x: pd.qcut(-x.rank(method='first'),  # 处理重复值
                          q=num_bins,
                          labels=False,
                          duplicates='drop') if len(x) >= num_bins else None
    )

    # 过滤无法分箱的数据
    valid_df = results_df.dropna(subset=['difficulty_bin']).copy()
    valid_df['difficulty_bin'] = valid_df['difficulty_bin'].astype(int)

    # 合并极端分箱数据
    bin_edges = valid_df.groupby(['model', 'difficulty_bin'])['avg_difficulty'].mean().unstack()

    # 计算各分箱表现
    bin_performance = valid_df.groupby(['model', 'difficulty_bin']).agg({
        'window_accuracy': ['mean', 'sem'],
        'avg_difficulty': 'mean'
    }).reset_index()

    # 提取极端分箱对比
    extreme_bins = bin_performance.groupby('model').apply(
        lambda x: pd.Series({
            'hardest_acc': x.loc[x['difficulty_bin'] == 0, ('window_accuracy', 'mean')].values[0],
            'hardest_diff': x.loc[x['difficulty_bin'] == 0, ('avg_difficulty', 'mean')].values[0],
            'easiest_acc': x.loc[x['difficulty_bin'] == num_bins - 1, ('window_accuracy', 'mean')].values[0],
            'easiest_diff': x.loc[x['difficulty_bin'] == num_bins - 1, ('avg_difficulty', 'mean')].values[0],
            'acc_diff': x.loc[x['difficulty_bin'] == num_bins - 1, ('window_accuracy', 'mean')].values[0] -
                        x.loc[x['difficulty_bin'] == 0, ('window_accuracy', 'mean')].values[0]
        })
    ).reset_index()

    # 打印关键指标
    print("=== 极端分箱表现对比 ===")
    print(extreme_bins[['model', 'acc_diff', 'hardest_acc', 'easiest_acc']])

    print("\n=== 全局统计 ===")
    print(f"平均准确率差异: {extreme_bins['acc_diff'].mean():.3f} ± {extreme_bins['acc_diff'].sem():.3f}")
    print(
        f"最大正向差异: {extreme_bins['acc_diff'].max():.3f} ({extreme_bins.loc[extreme_bins['acc_diff'].idxmax(), 'model']})")
    print(
        f"最大负向差异: {extreme_bins['acc_diff'].min():.3f} ({extreme_bins.loc[extreme_bins['acc_diff'].idxmin(), 'model']})")

    return bin_performance, extreme_bins


def plot_enhanced_trend(bin_performance, extreme_bins):
    """
    带统计标注的增强型趋势可视化（修正坐标方向）
    """
    plt.figure(figsize=(16, 8))

    # 主趋势曲线（按实际难度值排序）
    ax1 = plt.subplot(121)
    for model in bin_performance['model'].unique():
        model_data = bin_performance[bin_performance['model'] == model].sort_values(('avg_difficulty', 'mean'))

        # 使用实际难度值作为x轴
        ax1.plot(model_data[('avg_difficulty', 'mean')],
                 model_data[('window_accuracy', 'mean')],
                 lw=2, marker='o', label=model)

        # 绘制置信区间
        ax1.fill_between(
            model_data[('avg_difficulty', 'mean')],
            model_data[('window_accuracy', 'mean')] - model_data[('window_accuracy', 'sem')],
            model_data[('window_accuracy', 'mean')] + model_data[('window_accuracy', 'sem')],
            alpha=0.1
        )

    ax1.set_title("Performance-Difficulty Trend with Confidence Bands")
    ax1.set_xlabel("Average Difficulty (Higher = Harder)")
    ax1.set_ylabel("Accuracy")
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True)
    ax1.set_xlim(0, 100)
    # 差异分布图（修正标签方向）
    ax2 = plt.subplot(122)
    sns.boxplot(y='acc_diff', data=extreme_bins, ax=ax2, width=0.4)
    sns.swarmplot(y='acc_diff', data=extreme_bins, ax=ax2, color='.3')
    ax2.axhline(0, ls='--', color='grey')
    ax2.set_title("Hardest-Easiest Bin Accuracy Differences")
    ax2.set_ylabel("Δ Accuracy (Hardest - Easiest)")  # 修正标签语义

    plt.tight_layout()
    plt.show()
if __name__ == '__main__':
    metabench_path = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    df = pd.read_json(metabench_path, lines=True)
    results = leave_one_out_experiment(df)
    plot_optimized_results(results)
    bin_stats, extreme_stats = analyze_simulation(results)
    plot_enhanced_trend(bin_stats, extreme_stats)