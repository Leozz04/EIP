import json
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
from rankllm.rankllm import compute_stationary_distributions_bipartite
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
with open(_REPO_ROOT / "rankllm" / "model_info.json") as _f:
    model_info = json.load(_f)

def calculate_group_difficulty(df, model_groups, short_to_column):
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

        # 构建回答矩阵 A_QM_raw: (num_questions, num_models)
        A_list = [df[col].values.astype(int) for col in model_cols]
        A_QM_raw = np.array(A_list).T

        # 1) 判断哪些题是全对、全错
        #    注意：原代码里是 (A_QM_raw.sum(axis=1) == len(model_cols)+1)，
        #    若每题除了模型，还可能有额外的“答案列”或其他因素，请根据实际情况调整。
        num_models = len(model_cols)
        mask_all_correct = (A_QM_raw.sum(axis=1) == num_models)  # 如果题目列本身就是0/1答案，直接用num_models对比
        mask_all_wrong = (A_QM_raw.sum(axis=1) == 0)

        print(f"Group {group_name}: {sum(mask_all_correct)} questions answered correctly by all models")
        print(f"Group {group_name}: {sum(mask_all_wrong)} questions answered incorrectly by all models")

        # 先为每道题目准备一个难度数组，初始化为 NaN
        difficulty_values = np.full(len(df), np.nan)

        # 2) 全对题目的难度记为 -1，全错题目的难度记为 101
        difficulty_values[mask_all_correct] = -20
        difficulty_values[mask_all_wrong] = 120

        # 3) 对剩余“既非全对也非全错”的题目做 bipartite 难度计算
        valid_mask = ~(mask_all_correct | mask_all_wrong)
        valid_indices = df.index[valid_mask]
        num_valid = valid_mask.sum()
        print(f"Valid (for bipartite) questions: {num_valid}/{len(df)}")

        if num_valid < 10:
            # 如果剩下的题目太少，不足以做可靠的难度计算，则看业务需求如何处理
            print(f"Not enough valid questions for bipartite calculation in group {group_name}, skip or fallback.")
        else:
            try:
                # 只对 valid_indices 这部分题目做 bipartite
                A_QM_valid = A_QM_raw[valid_mask]
                pi_Q, pi_M = compute_stationary_distributions_bipartite(A_QM_valid)

                # 将题目难度做归一化到 [0, 100]，并映射回 difficulty_values
                pi_Q_normalized = (pi_Q / pi_Q.max()) * 100
                difficulty_values[valid_mask] = pi_Q_normalized
            except Exception as e:
                print(f"Error calculating bipartite difficulty for {group_name}: {e}")

        # 4) 组装最终的难度 DataFrame（包含所有题目）
        difficulty_df = pd.DataFrame({
            'metabench_id': df['metabench_id'],
            'original_id': df['original_id'],
            'pi_Q': difficulty_values,
            'group': group_name
        })

        # 根据难度值降序排序，保留全部题目
        difficulty_df = difficulty_df.sort_values(by='pi_Q', ascending=False)

        # 将结果放入 group_difficulty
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
    绘制难度分布对比图（禁用平滑，加粗0和100参考线）
    """
    plt.rcParams.update({
        'xtick.labelsize': 15,  # x轴刻度
        'ytick.labelsize': 15,  # y轴刻度
    })
    plt.figure(figsize=(12, 6))

    # 合并所有组的数据
    combined = pd.concat([
        df.assign(Group=group)
        for group, df in difficulty_df.items()
        if group in groups
    ])

    custom_palette = [ '#A5CDE3','#79B5D9',  '#529DCC', '#1D6CB1',]

    # 绘制小提琴图
    sns.violinplot(
        x='Group', y='pi_Q',
        data=combined,
        palette=custom_palette,
        inner='quartile',
        bw=0.1,
        cut=0,
        order=groups  # 新增：按传入的groups列表顺序显示
    )
    #'Open Weight small', 'Open Weight medium', 'Both large', 'Both whole'
    ax = plt.gca()
    ax.set_xticklabels(
        ['Small' if group == 'Open Weight small' else 'Medium' if group == 'Open Weight medium' else
            'Large' if group == 'Both large' else 'Whole' if group == 'Both whole' else

        group
         for group in groups],  # 自定义映射逻辑
        rotation=0,  # 旋转15度防止重叠
        ha='right'  # 对齐方式
    )

    # 加粗0和100的水平参考线
    ax.axhline(0, color='black', linewidth=1, linestyle='-', zorder=0)
    ax.axhline(100, color='black', linewidth=1, linestyle='-', zorder=0)

    # 重点修改：过滤y轴刻度 --------------------------------------------------
    # 保留0到100之间的刻度，移除其他刻度
    ax.set_yticks([tick for tick in ax.get_yticks() if 0 <= tick <= 100])

    # 保持y轴范围不变（允许显示超出区域的数据）
    ax.set_ylim(combined["pi_Q"].min(), combined["pi_Q"].max())  # +-5的缓冲

    # 其他样式设置
    plt.xlabel('Model Group by Size', fontsize=20)
    plt.ylabel('RankLLM Difficulty', fontsize=20)
    # 如果要全局修改字体（影响所有文本）

    plt.grid(True, alpha=0.3)
    plt.show()
    # 检查最终字体是否生效
    print("当前x轴刻度字体大小:", ax.xaxis.get_ticklabels()[0].get_fontsize())  # 应输出18
    print("当前y轴标签字体大小:", ax.yaxis.label.get_size())  # 应输出20
    """plt.savefig('difficulty_distribution_by_group.pdf',dpi=300,  # 将DPI从默认100提高到300
            bbox_inches='tight',  # 去除多余的白边
            pad_inches=0.1)"""
def generate_analysis_tables(group_difficulty):
    """生成统计摘要表格"""
    # 初始化结果容器
    correlation_results = []
    distribution_stats = []

    # 扩展组别列表包含完整数据集
    groups = ['Proprietary whole', 'Open Weight large', 'Open Weight small', 'Open Weight medium', 'Both large', 'Both whole', 'Open Weight whole']

    # 计算组间相关性（包含完整数据集）
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            group1 = groups[i]
            group2 = groups[j]

            # 确保两个组都存在数据
            if group1 not in group_difficulty or group2 not in group_difficulty:
                continue

            merged = pd.merge(
                group_difficulty[group1],
                group_difficulty[group2],
                on=['metabench_id', 'original_id'],
                suffixes=('_1', '_2')
            )

            if not merged.empty:
                spearman = stats.spearmanr(merged.pi_Q_1, merged.pi_Q_2)
                pearson = stats.pearsonr(merged.pi_Q_1, merged.pi_Q_2)
                kendall = stats.kendalltau(merged.pi_Q_1, merged.pi_Q_2)
                correlation_results.append({
                    'Group 1': group1,
                    'Group 2': group2,
                    'Spearman ρ': spearman.correlation,
                    'Pearson r': pearson[0],
                    'Kendall τ': kendall.correlation,
                    'Common Questions': len(merged)
                })

    # 计算分布统计量
    for group, df in group_difficulty.items():
        distribution_stats.append({
            'Group': group,
            'Median Difficulty': df.pi_Q.median(),
            'IQR': df.pi_Q.quantile(0.75) - df.pi_Q.quantile(0.25),
            'Skewness': stats.skew(df.pi_Q),
            'Kurtosis': stats.kurtosis(df.pi_Q),
            'N': len(df)
        })

    return pd.DataFrame(correlation_results), pd.DataFrame(distribution_stats)


def plot_group_comparisons(corr_df, stats_df):
    """生成组合可视化图表"""
    # 明确定义要展示的组别顺序
    groups = ['Proprietary whole', 'Open Weight large', 'Open Weight small', 'Open Weight medium', 'Both large', 'Both whole', 'Open Weight whole']

    plt.figure(figsize=(18, 12))

    # 相关性矩阵热力图
    plt.subplot(2, 2, 1)
    pivot_table = corr_df.pivot(index='Group 1', columns='Group 2', values='Spearman ρ')
    sns.heatmap(pivot_table, annot=True, fmt=".2f", cmap="coolwarm", center=0.6)
    #plt.title('Inter-group Difficulty Correlation (Spearman ρ)')

    # 分布统计雷达图
    plt.subplot(2, 2, 2, polar=True)
    categories = ['Median', 'IQR', 'Skewness', 'Kurtosis']
    stats_normalized = stats_df[['Median Difficulty', 'IQR', 'Skewness', 'Kurtosis']].apply(
        lambda x: (x - x.min()) / (x.max() - x.min())
    )

    for idx, row in stats_normalized.iterrows():
        values = row.values.tolist()
        values += values[:1]  # 闭合雷达图
        angles = [n / float(len(categories)) * 2 * np.pi for n in range(len(categories))]
        angles += angles[:1]
        plt.plot(angles, values, label=stats_df.loc[idx, 'Group'])

    plt.xticks(angles[:-1], categories)
    #plt.title('Normalized Distribution Characteristics')
    plt.legend(bbox_to_anchor=(1.2, 1))

    # 组间差异箱线图（修复此处）
    plt.subplot(2, 2, 3)
    combined = pd.concat([
        group_df.assign(Group=group)
        for group, group_df in group_difficulty.items()
        if group in groups  # 使用明确定义的groups变量
    ])
    sns.boxplot(
        x='Group',
        y='pi_Q',
        data=combined,
        order=groups  # 使用定义好的顺序
    )
    plt.xticks(rotation=45)
    #plt.title('Difficulty Distribution Comparison')
    # 统计显著性标注（修正版）
    plt.subplot(2, 2, 4)

    # 获取所有包含'Both whole'的组间比较
    mask = (corr_df['Group 1'] == 'Both whole') | (corr_df['Group 2'] == 'Both whole')
    sig_df = corr_df[mask].copy()

    # 创建统一比较组标签
    sig_df['Comparison Group'] = sig_df.apply(
        lambda row: row['Group 2'] if row['Group 1'] == 'Both whole' else row['Group 1'],
        axis=1
    )

    # 去重（如果存在双向记录）
    sig_df = sig_df.drop_duplicates(subset=['Comparison Group'])

    # 排序并绘制
    sig_df = sig_df.sort_values('Spearman ρ')
    sns.barplot(x='Spearman ρ', y='Comparison Group', data=sig_df, palette='viridis')
    #plt.title('Correlation with Whole Benchmark')
    plt.xlabel('Spearman Correlation Coefficient')
    plt.ylabel('Comparison Group')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    from experiments.common import RESPONSE_MATRIX
    df = pd.read_json(str(RESPONSE_MATRIX), lines=True)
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
    print(f"Open source large models: {open_source_large_models}")
    open_source_models = [m for m, info in matched_models.items() if info["open_source"]]
    whole_models = [m for m, info in matched_models.items()]
    close_source_models = [m for m, info in matched_models.items() if not info["open_source"]]
    small_models = [m for m, info in matched_models.items() if info["size"] == "S"]
    medium_models = [m for m, info in matched_models.items() if info["size"] == "M"]
    large_models = [m for m, info in matched_models.items() if info["size"] == "L"]


    # 定义模型分组（复用你的原始代码）
    model_groups = {
        "Both whole": whole_models,
        "Open Weight whole": open_source_models,
        "Open Weight large": open_source_large_models,
        "Proprietary whole": close_source_models,
        "Open Weight small": small_models,
        "Open Weight medium": medium_models,
        "Both large": large_models
    }
    #groups = ['Proprietary whole', 'Open Weight large', 'Open Weight small', 'Open Weight medium', 'Both large', 'Both whole', 'Open Weight whole']
    # 步骤1：计算各组的难度分布
    group_difficulty = calculate_group_difficulty(df, model_groups, short_to_column)
    corr_df, stats_df = generate_analysis_tables(group_difficulty)

    # 打印表格
    print("\n=== 组间相关性分析 ===")
    print(corr_df.round(3).to_markdown(index=False))

    print("\n=== 分布特征统计 ===")
    print(stats_df.round(3).to_markdown(index=False))

    # 生成组合图表
    plot_group_comparisons(corr_df, stats_df)
    # 步骤2：保存所有组的难度数据
    all_difficulty = pd.concat(group_difficulty.values())
    #all_difficulty.to_csv('group_difficulty_comparison.csv', index=False)

    # 步骤3：可视化开源 vs 闭源
    print("\nVisualizing Open Source vs Closed Source Correlation")
    #plot_correlation(all_difficulty, 'Open Weight large', 'Proprietary whole')
    print("\nVisualizing Open Source (Medium+Large) vs Whole Correlation")
    #plot_correlation(all_difficulty, 'Open Weight large', 'Both whole')
    print("\nVisualizing Open Source vs Whole Correlation")
    #plot_correlation(all_difficulty, 'Open Weight whole', 'Both whole')
    # 步骤4：可视化不同规模模型
    #print("\nVisualizing Model Size Groups Correlation")
    #plot_correlation(all_difficulty, 'small', 'medium')
   # plot_correlation(all_difficulty, 'medium', 'large')
    #plot_correlation(all_difficulty, 'small', 'large')

    # 步骤5：绘制难度分布对比图
    print("\nVisualizing Difficulty Distributions")
    #plot_difficulty_distribution(group_difficulty, ['Open Weight whole', 'Proprietary whole', 'Both whole'])
    plot_difficulty_distribution(group_difficulty, ['Open Weight small', 'Open Weight medium', 'Both large', 'Both whole']) #大中小模型生成的难度分布对比
    #Open Weight whole, Open Weight large, Open Weight small, Open Weight medium, Both large, Both whole, Open Weight whole