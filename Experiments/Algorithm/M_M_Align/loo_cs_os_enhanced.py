import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from tqdm import tqdm
from Experiments.Algorithm.util import model_info
from Experiments.Algorithm.RankLLM import compute_stationary_distributions_bipartite
from config.utils import write_jsonl
from concurrent.futures import ProcessPoolExecutor

# 配置参数
CONFIG = {
    "min_questions": 50,  # 有效问题最小数量
    "num_bins": 10,  # 难度分箱数
    "num_permutations": 1000,  # 蒙特卡洛置换次数
    "confidence_level": 0.95,  # 置信水平
    "random_seed": 42,  # 随机种子
    "parallel_workers": 4  # 并行工作进程数
}


def enhanced_leave_one_out(df):
    """增强版留一法实验框架"""
    np.random.seed(CONFIG["random_seed"])

    # 元数据处理
    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]
    model_cols = [c for c in df.columns if c not in metadata_cols]

    # 模型分类
    closed_models = [m for m in model_info if not model_info[m]["open_source"]]
    open_models = [m for m in model_info if model_info[m]["open_source"]]

    results = []

    # 并行处理闭源模型
    with ProcessPoolExecutor(max_workers=CONFIG["parallel_workers"]) as executor:
        futures = [executor.submit(process_model, df, model, "closed") for model in closed_models]
        for future in tqdm(futures, desc="Processing Closed Models"):
            results.extend(future.result())

    # 并行处理开源模型
    with ProcessPoolExecutor(max_workers=CONFIG["parallel_workers"]) as executor:
        futures = [executor.submit(process_model, df, model, "open") for model in open_models]
        for future in tqdm(futures, desc="Processing Open Models"):
            results.extend(future.result())

    return pd.DataFrame(results)


def process_model(df, target_model, model_type):
    """处理单个模型的留一法实验"""
    model_cols = [c for c in df.columns if c not in ["metabench_id", "original_benchmark", "original_id"]]
    other_models = [m for m in model_cols if model_info.get(m, {}).get("open_source") == (model_type == "open")]

    try:
        # 构建响应矩阵
        A = df[other_models].values.astype(int)
        target = df[target_model].values.astype(int)

        # 数据清洗
        valid_mask = ~((A.sum(1) == 0) | (A.sum(1) == A.shape[1]))
        A_valid = A[valid_mask]
        target_valid = target[valid_mask]

        if A_valid.shape[0] < CONFIG["min_questions"]:
            return []

        # 核心计算
        pi_q, _ = compute_stationary_distributions_bipartite(A_valid)
        observed = analyze_performance(pi_q, target_valid)
        null_dist = monte_carlo_permutation(pi_q, target_valid)

        # 统计检验
        effect_size = observed["effect_size"]
        p_value = (null_dist > effect_size).mean()

        return [{
            "model": target_model,
            "type": model_type,
            "effect_size": effect_size,
            "p_value": p_value,
            "num_questions": A_valid.shape[0],
            **observed
        }]

    except Exception as e:
        print(f"Error processing {target_model}: {str(e)}")
        return []


def analyze_performance(pi_q, target):
    """Analyze model performance"""
    bins = pd.qcut(pi_q, CONFIG["num_bins"], labels=False, duplicates="drop")
    bin_stats = pd.DataFrame({'target': target, 'bins': bins}).groupby('bins')['target'].agg(['mean', 'count'])

    # Calculate effect size
    hardest = bin_stats.iloc[0]["mean"]
    easiest = bin_stats.iloc[-1]["mean"]
    effect = easiest - hardest

    return {
        "hardest_acc": hardest,
        "easiest_acc": easiest,
        "effect_size": effect,
        "bin_data": bin_stats.to_dict()
    }


def monte_carlo_permutation(pi_q, target):
    """蒙特卡洛置换检验"""
    null_dist = []
    for _ in range(CONFIG["num_permutations"]):
        np.random.shuffle(target)
        null_effect = analyze_performance(pi_q, target)["effect_size"]
        null_dist.append(null_effect)
    return np.array(null_dist)


def visualize_results(results_df):
    """增强可视化"""
    plt.figure(figsize=(14, 6))

    # 效应量分布
    plt.subplot(121)
    sns.violinplot(x="type", y="effect_size", data=results_df, cut=0)
    plt.title("Effect Size Distribution by Model Type")
    plt.xlabel("Model Category")
    plt.ylabel("Accuracy Difference (Easiest - Hardest)")

    # 显著性标注
    plt.subplot(122)
    sig_mask = results_df["p_value"] < 0.05
    ax = sns.scatterplot(x="effect_size", y="num_questions",
                         hue="type", style=sig_mask,
                         data=results_df, s=100)

    # 标注异常值
    for _, row in results_df[results_df["p_value"] < 0.001].iterrows():
        ax.annotate(row["model"], (row["effect_size"], row["num_questions"]),
                    xytext=(10, 5), textcoords="offset points")

    plt.title("Effect Size vs Data Size")
    plt.xlabel("Effect Size")
    plt.ylabel("Number of Questions")
    plt.tight_layout()
    plt.show()
    # 输出统计摘要
    print("\n=== Statistical Summary ===")
    print(results_df.groupby("type").agg({
        "effect_size": ["mean", "std"],
        "p_value": lambda x: (x < 0.05).mean()
    }))


if __name__ == "__main__":
    # 加载数据
    metabench_path = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    df = pd.read_json(metabench_path, lines=True)

    # 执行实验
    results = enhanced_leave_one_out(df)

    # 保存结果
    write_jsonl(results.to_dict("records"), "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/experiment_results.jsonl")

    # 可视化分析
    visualize_results(results)

    # 生成Latex表格
    print(results.to_latex(index=False, float_format="%.3f",
                           columns=["model", "type", "effect_size", "p_value", "num_questions"],
                           caption="Leave-One-Out Experiment Results"))