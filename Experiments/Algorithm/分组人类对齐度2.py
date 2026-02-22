import pandas as pd
from pathlib import Path
from sklearn.metrics import cohen_kappa_score
import matplotlib.pyplot as plt
import seaborn as sns


def plot(results_df):
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x=results_df.index,
        y=results_df["Alignment with Human Consensus"],
        palette="viridis",
        edgecolor="black"
    )

    plt.title("Human-Algorithm Alignment by Model Group")
    plt.xlabel("Model Group")
    plt.ylabel("Matching Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    plt.grid(axis="y", linestyle="--")

    # 标注统计显著性
    for i, (_, row) in enumerate(results_df.iterrows()):
        plt.text(
            i, row["Alignment with Human Consensus"] + 0.03,
            f"κ={row['Kappa']:.2f}\n(n={row['Sample_Size']})",
            ha="center",
            fontsize=8
        )

    plt.tight_layout()
    plt.show()

def generate_predictions(human_df, model_df, group_name):
    """为指定模型组生成预测"""
    # 过滤当前组的难度数据
    group_df = model_df[model_df.group == group_name]

    results = []
    for _, row in human_df.iterrows():
        q1_data = group_df[group_df.original_id == row["q1_id"]]
        q2_data = group_df[group_df.original_id == row["q2_id"]]

        if not q1_data.empty and not q2_data.empty:
            q1_difficulty = q1_data["pi_Q"].values[0]
            q2_difficulty = q2_data["pi_Q"].values[0]

            if q1_difficulty > q2_difficulty:
                prediction = 1
            elif q1_difficulty < q2_difficulty:
                prediction = 2
            elif q1_difficulty == q2_difficulty:
                prediction = 0
            else:
                prediction = -1


            results.append({
                "q1_id": row["q1_id"],
                "q2_id": row["q2_id"],
                "human": row["human"],
                "model_pred": prediction,
                "q1_difficulty": q1_difficulty,
                "q2_difficulty": q2_difficulty,
                "group": group_name
            })

    return pd.DataFrame(results)


def calculate_alignment(df):
    """计算对齐指标"""
    accuracy = (df["model_pred"] == df["human"]).mean()
    confusion = pd.crosstab(df["human"], df["model_pred"])
    dict = {
        "Accuracy": accuracy,
        "Confusion Matrix": confusion,
        "Cohen's Kappa": cohen_kappa_score(df["human"], df["model_pred"])
    }
    print(dict)
    return dict


if __name__ == '__main__':

    # 路径配置
    MODEL_DATA_PATH = Path("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/M_M_Align/group_difficulty_comparison.csv")
    HUMAN_DATA_PATH = Path("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/human_evaluation_data.xlsx")

    # 加载数据
    model_difficulty = pd.read_csv(MODEL_DATA_PATH)
    human_eval = pd.read_excel(HUMAN_DATA_PATH)

    # 预处理
    model_difficulty = model_difficulty[["metabench_id", "original_id", "pi_Q", "group"]]
    human_eval = human_eval[["group_id", "q1_id", "q2_id", "human"]]

    # 定义分析组别
    MODEL_GROUPS = [
        "Open Weight small",
        "Open Weight medium",
        "Both large",
        "Open Weight whole",
        "Proprietary whole",
    ]

    # 结果容器
    alignment_results = {}

    for group in MODEL_GROUPS:
        pred_df = generate_predictions(human_eval, model_difficulty, group)
        pred_df.to_excel(f"/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/alignment/predictions_{group}.xlsx")
        metrics = calculate_alignment(pred_df)

        alignment_results[group] = {
            "Alignment with Human Consensus": metrics["Accuracy"],
            "Kappa": metrics["Cohen's Kappa"],
            "Sample_Size": len(pred_df)
        }


    # 转换为DataFrame展示
    results_df = pd.DataFrame(alignment_results).T
    print(results_df.sort_values("Alignment with Human Consensus", ascending=False))
    plot(results_df)

