import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Experiments.Algorithm.util import model_info
from Experiments.Algorithm.RankLLM import compute_stationary_distributions_bipartite

def leave_one_out_experiment(df):
    """
    对不同模型分类组执行留一实验，并可视化留出的模型在各难度分位下的正确率。
    df: 包含若干列（每列对应一个模型回答0/1）的 DataFrame
        其中元数据列: ["metabench_id", "original_benchmark", "original_id"]
        其余列: MetaBench_XXX-5-shot-CoT 的形式，表示模型回答。
    """

    # 1) 从 df 中分离出元数据列 和 模型回答列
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

    # 2) 根据给定的 model_info，分类出不同组
    # 这里你提到的 model_info 已经在外部定义，如：
    #   model_info = {
    #       "Qwen2.5-Math-1.5B-Instruct": {"open_source": True, "size":"S", ...},
    #       ...
    #   }
    # 需要保证在这里能够正常import或引用


    matched_models = {m: model_info[m] for m in short_names_sorted if m in model_info}
    print(matched_models)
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

    # 3) 为了更好地可视化对比，我们创建一个结果容器
    #    存储: group_name, removed_model, difficulty_bin, num_questions, model_accuracy
    results = []

    # 4) 对每个分类组的模型执行留一法
    for group_name, model_list in model_groups.items():
        print(f"\n==== Group: {group_name} ====\n")
        if len(model_list) == 0:
            print("No models in this group.")
            continue

        for removed_model in model_list:
            print(f"  [Leave out] model: {removed_model}")

            # 4.1 去除 removed_model 后的矩阵
            remain_models = [m for m in short_names_sorted if m != removed_model]
            # 构造 A_QM:
            #   rows = 问题
            #   cols = remain_models
            #   A_QM[q,m] = 1/0
            A_list = []
            for m in remain_models:
                col = short_to_column[m]
                A_list.append(df[col].values.astype(np.int32))  # shape=(N_questions,)
            # A_QM_raw shape = (num_remain_models, N_questions) => 转置 => (N_questions, num_remain_models)
            A_QM_raw = np.array(A_list).T
            # Q = N_questions
            Q, M = A_QM_raw.shape

            # 如果所有题都是 0 或所有题都答对 1(极端情况)，会在后面出现报错或无效
            # 最简单做法：先去除 全对 / 全错 的question
            # 也可以看 compute_stationary_distributions_bipartite 里是否已检查
            # 这里演示一次过滤:
            mask_all_correct = (A_QM_raw.sum(axis=1) == M)
            mask_all_wrong = (A_QM_raw.sum(axis=1) == 0)
            # 保留那些介于(0, M)之间的题
            valid_mask = ~(mask_all_correct | mask_all_wrong)
            A_QM = A_QM_raw[valid_mask, :]

            # 若valid_mask后题目数量过少，会导致实验不稳定
            if A_QM.shape[0] < 5:
                print("    -> After filtering out all-correct/all-wrong questions, too few remain. Skip.")
                continue

            # 4.2 调用随机游走算法计算 pi_Q, pi_M

            try:
                pi_Q, pi_M = compute_stationary_distributions_bipartite(A_QM)
            except ValueError as e:
                print("    -> Error during bipartite stationary distribution:", e)
                continue

            # 4.3 根据 pi_Q 对题目进行难度排序，从大到小
            #     索引是 [0..(Q-1)] 但被 valid_mask 过滤过
            #     需要映射回原始题目df的行索引
            difficulty_order = np.argsort(-pi_Q)  # 从大到小排序
            ranked_q_indices = np.where(valid_mask)[0][difficulty_order]  # 这是在 df 中的行索引

            # 4.4 分段统计：把题目分成 10 个 difficulty bin，查看 removed_model 在其中的答题正确率
            #     先获取 removed_model 在所有题目的回答情况
            rm_col_name = short_to_column[removed_model]
            # shape=(N_questions,)
            rm_answers = df[rm_col_name].values.astype(np.int32)

            # 我们只对保留的问题进行分桶
            # bins数=10
            num_bins = 10
            bin_size = int(np.ceil(len(ranked_q_indices) / num_bins))
            for b in range(num_bins):
                start_idx = b * bin_size
                end_idx = min((b + 1) * bin_size, len(ranked_q_indices))
                if start_idx >= end_idx:
                    break
                bin_q_indices = ranked_q_indices[start_idx:end_idx]
                # 统计 removed_model 在这些题上的正确率
                bin_correct = rm_answers[bin_q_indices].sum()
                bin_total = len(bin_q_indices)
                acc = bin_correct / bin_total if bin_total > 0 else 0.0

                # 存储结果
                results.append({
                    "group": group_name,
                    "removed_model": removed_model,
                    "difficulty_bin": b,  # 0 表示最难的一段 or 最易？
                    # 这里要注意排序方式：如果 pi_Q 大=难度高, 排在 difficulty_order 前面的题更难
                    # 也可以将 bin=0 视为最难分段
                    "num_questions": bin_total,
                    "model_accuracy": acc
                })

    # 5) 把结果整理成 DataFrame，方便后面做可视化或统计
    results_df = pd.DataFrame(results)
    results_df.to_json('/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/leave_one_out/loo_df.json', orient='records', lines=True)
    return results_df


def exp_by_group(df):
    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]
    model_cols = [c.split("MetaBench_")[-1].split("-5-shot-CoT")[0]
                  for c in df.columns if c not in metadata_cols]
    model_cols = sorted(model_cols)

    matched_models = {model: model_info[model] for model in model_cols if model in model_info}

    # 模型分类
    open_source_models = [model for model, info in matched_models.items() if info["open_source"]]
    close_source_models = [model for model, info in matched_models.items() if not info["open_source"]]
    small_models = [model for model, info in matched_models.items() if info["size"] == "S"]
    medium_models = [model for model, info in matched_models.items() if info["size"] == "M"]
    large_models = [model for model, info in matched_models.items() if info["size"] == "L"]

    # 定义分组
    groups = {
        'open_source': open_source_models,
        'close_source': close_source_models,
        'small': small_models,
        'medium': medium_models,
        'large': large_models
    }

    # 初始化结果存储
    result_df = pd.DataFrame(index=df['metabench_id'].unique())

    for group_name, models in groups.items():
        if not models:
            print(f"Group {group_name} has no models. Skipping.")
            continue

        # 构造该分组的列名
        columns = [f"MetaBench_{model}-5-shot-CoT" for model in models]
        valid_columns = [col for col in columns if col in df.columns]
        if not valid_columns:
            print(f"No valid columns for group {group_name}. Skipping.")
            continue

        # 提取数据并过滤无效问题
        group_data = df[valid_columns]
        A_QM = group_data.values.astype(int)
        valid_rows = (A_QM.sum(axis=1) < 0)
        valid_metabench_ids = df.loc[valid_rows, 'metabench_id']

        if len(valid_metabench_ids) == 0:
            print(f"No valid questions for group {group_name}. Skipping.")
            continue

        try:
            pi_Q, _ = compute_stationary_distributions_bipartite(A_QM[valid_rows, :])
            result_df.loc[valid_metabench_ids, group_name] = pi_Q
        except ValueError as e:
            print(f"Error in group {group_name}: {e}")
            continue

    # 计算组间相关性（斯皮尔曼秩相关）
    group_names = [g for g in groups.keys() if g in result_df.columns]
    correlation_matrix = pd.DataFrame(index=group_names, columns=group_names)

    for group_a in group_names:
        for group_b in group_names:
            if group_a == group_b:
                correlation_matrix.loc[group_a, group_b] = 1.0
                continue
            # 取两组的交集数据
            combined = result_df[[group_a, group_b]].dropna()
            if len(combined) < 2:
                correlation_matrix.loc[group_a, group_b] = np.nan
            else:
                corr = combined[group_a].corr(combined[group_b], method='spearman')
                correlation_matrix.loc[group_a, group_b] = corr

    return result_df, correlation_matrix


def plot_differential_heatmap(df):
    """绘制组间差异热力图"""
    plt.figure(figsize=(10,6))
    pivot_df = df.pivot_table(values='acc_diff', index='group', columns='removed_model')
    sns.heatmap(pivot_df, annot=True, fmt=".2f", cmap="viridis",
                cbar_kws={'label': 'Accuracy Difference'})
    plt.title("Accuracy Gap (Easiest vs Hardest Bin) by Model Group")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def plot_leave_one_out_results_separate(results_df):
    """
    For each model group, plot the accuracy trend of the left-out model across different difficulty bins.
    """
    # Preprocess: Calculate easy bins and ensure data correctness
    results_df["easy_bin"] = 9 - results_df["difficulty_bin"]  # 0=Easiest, 9=Hardest

    # Get all model groups
    groups = results_df["group"].unique()

    # Set visualization style
    sns.set_theme(style="whitegrid", font_scale=1.2)

    # Create a separate plot for each group
    for group in groups:
        group_data = results_df[results_df["group"] == group]

        plt.figure(figsize=(10, 6))

        # Get unique models in the group
        unique_models = group_data["removed_model"].unique()

        # Generate a color palette with enough colors
        palette = sns.color_palette("husl", n_colors=len(unique_models))

        # Plot the trend line for each model
        for i, model in enumerate(unique_models):
            model_data = group_data[group_data["removed_model"] == model]
            agg_data = model_data.groupby("easy_bin")["model_accuracy"].mean().reset_index()

            sns.lineplot(
                data=agg_data,
                x="easy_bin",
                y="model_accuracy",
                label=model,
                marker="o",
                markersize=8,
                color=palette[i],
                linewidth=2.5
            )

        # Chart decorations
        plt.title(f"Accuracy Trend by Difficulty: {group.capitalize()} Models", pad=20)
        plt.xlabel("Difficulty Bins (0 = Easiest, 9 = Hardest)")
        plt.ylabel("Accuracy")
        plt.ylim(0, 1.05)
        plt.xticks(range(0, 10))

        # Place the legend outside the plot
        plt.legend(
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            borderaxespad=0.,
            frameon=False
        )

        plt.tight_layout()
        plt.show()

def analyze_results(results_df):
    """
    做一些基础的数值分析：比如计算每个 group 中，被留出的模型在最难 bin vs. 最易 bin 的准确率差异。
    """
    # 这里按 difficulty_bin 排序后，只看最难 bin=0 vs 最易 bin=9
    # (如果你没有做翻转，那么你要对应起来)
    df_bin0 = results_df[results_df["difficulty_bin"] == 0]
    df_bin9 = results_df[results_df["difficulty_bin"] == 9]

    # 聚合
    merge_cols = ["group", "removed_model"]
    df_merge = pd.merge(
        df_bin0, df_bin9, on=merge_cols, suffixes=("_hard", "_easy")
    )
    # df_merge 包含: group, removed_model, difficulty_bin_hard=0, model_accuracy_hard, ...
    #               difficulty_bin_easy=9, model_accuracy_easy, ...

    df_merge["acc_diff"] = df_merge["model_accuracy_easy"] - df_merge["model_accuracy_hard"]

    # 看一下平均差异
    summary = df_merge.groupby("group")["acc_diff"].agg(["mean", "std", "count"])
    print("=== Average accuracy difference (Easiest bin - Hardest bin) by group ===")
    print(summary)


if __name__ == '__main__':

    metabench_path = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    df = pd.read_json( metabench_path, lines=True)
    # Calculate and print the average accuracy of each model
    model_accuracies = df.iloc[:, 3:].mean()
    print("Average accuracy of each model:")
    print(model_accuracies.sort_values(ascending=False))



    leave_one_out = leave_one_out_experiment(df)
    print(leave_one_out)
    plot_leave_one_out_results_separate(leave_one_out)
    analyze_results(leave_one_out)



