import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess
from Experiments.Algorithm.util import model_info
from Experiments.Algorithm.RankLLM import compute_stationary_distributions_bipartite


# 列名处理函数
def short_model_name(c):
    """将列名转换为模型简称"""
    return c.replace("MetaBench_", "").replace("-5-shot-CoT", "")


def generate_model_groups(all_models):
    """根据model_info动态生成模型分组"""
    groups = {
        "Both whole": all_models,
        "Open Weight whole": [m for m in all_models if model_info[m]["open_source"]],
        "Proprietary whole": [m for m in all_models if not model_info[m]["open_source"]],
        "Open Weight small": [m for m in all_models if model_info[m]["open_source"] and model_info[m]["size"] == "S"],
        "Open Weight medium": [m for m in all_models if model_info[m]["open_source"] and model_info[m]["size"] == "M"],
        "Open Weight large": [m for m in all_models if model_info[m]["open_source"] and model_info[m]["size"] == "L"],
        "Both large": [m for m in all_models if model_info[m]["size"] == "L"]
    }
    return {k: v for k, v in groups.items() if len(v) > 0}


def calculate_global_difficulty(df, model_cols):
    """使用所有模型计算全局难度分布"""
    print(f"Calculating global difficulty using {len(model_cols)} models...")

    # 构建回答矩阵
    A = df[model_cols].values.astype(int)

    # 过滤无效问题（至少有一个正确和一个错误）
    valid_mask = (A.sum(axis=1) > 0) & (A.sum(axis=1) < A.shape[1])
    print(f"Valid questions: {sum(valid_mask)}/{len(df)}")

    try:
        pi_Q, _ = compute_stationary_distributions_bipartite(A[valid_mask])
        # 线性归一化到0-100
        pi_Q_normalized = (pi_Q - pi_Q.min()) / (pi_Q.ptp()) * 100
        return pd.Series(pi_Q_normalized, index=df.index[valid_mask])
    except Exception as e:
        raise RuntimeError(f"Difficulty calculation failed: {str(e)}")


def plot_group_performance(df, model_groups, short_to_column, difficulty_series, num_bins=20):
    """
    分组绘制性能曲线
    :param df: 原始数据
    :param model_groups: 模型分组字典 {组名: [模型简称列表]}
    :param short_to_column: 模型简称到列名的映射
    :param difficulty_series: 全局难度序列
    :param num_bins: 分箱数量
    """
    sns.set_theme(style="whitegrid", font_scale=1.1)
    palette = sns.color_palette("husl", 8)
    bins = np.linspace(0, 100, num_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    # 遍历每个模型组
    for group_name, model_list in model_groups.items():
        if not model_list:
            print(f"Skipping empty group: {group_name}")
            continue

        plt.figure(figsize=(12, 7))
        ax = plt.gca()
        valid_models = 0

        # 遍历组内每个模型
        for model in model_list:
            # 获取完整列名
            col = short_to_column.get(model)
            if not col or col not in df.columns:
                print(f"Missing data for {model} in group {group_name}")
                continue

            # 合并数据
            model_data = pd.DataFrame({
                'difficulty': difficulty_series,
                'correct': df.loc[difficulty_series.index, col]
            }).dropna()

            # 分箱统计
            try:
                binned = model_data.groupby(
                    pd.cut(model_data['difficulty'], bins=bins, labels=bin_centers)
                )['correct'].agg(['mean', 'sem', 'count'])
                valid_bins = binned[binned['count'] >= 10]
                if len(valid_bins) < 3:
                    continue
            except Exception as e:
                print(f"Binning failed for {model}: {str(e)}")
                continue

            # LOWESS平滑
            smoothed = lowess(valid_bins['mean'], valid_bins.index.astype(float), frac=0.3)

            # 绘制曲线
            ax.plot(smoothed[:, 0], smoothed[:, 1],
                    label=f"{model} ({model_info[model]['size']})",
                    linewidth=2.5, alpha=0.8,
                    color=palette[valid_models % len(palette)])
            valid_models += 1

        if valid_models == 0:
            plt.close()
            continue

        # 图表装饰
        ax.set_title(f"Performance Landscape: {group_name}", pad=15)
        ax.set_xlabel("Difficulty Score (0=Easy, 100=Hard)")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(np.linspace(0, 100, 6))

        # 智能图例布局
        if valid_models > 5:
            cols = 2
        else:
            cols = 1
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left',
                  ncol=cols, frameon=False)

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # 加载数据
    metabench_path = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    df = pd.read_json(metabench_path, lines=True)

    # 构建列名映射
    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]
    model_cols_full = [c for c in df.columns if c not in metadata_cols]
    column_to_short = {col: short_model_name(col) for col in model_cols_full}
    short_to_column = {v: k for k, v in column_to_short.items()}
    all_models = list(short_to_column.keys())

    # 动态生成分组
    model_groups = generate_model_groups(all_models)
    print("Model groups generated:")
    for k, v in model_groups.items():
        print(f"- {k}: {len(v)} models")

    # 计算全局难度
    global_difficulty = calculate_global_difficulty(df, model_cols_full)

    # 绘制分组曲线
    plot_group_performance(
        df=df,
        model_groups=model_groups,
        short_to_column=short_to_column,
        difficulty_series=global_difficulty
    )