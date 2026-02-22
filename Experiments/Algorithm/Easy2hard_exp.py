import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import cohen_kappa_score

def calculate_correlation_and_kappa(data_path, bins=4, binning_method='quantile'):
    """
    计算easy2hard_ranking和RankLLM_Ranking的相关性，并进行分箱，计算分箱后的Cohen's Kappa系数，并生成表格和可视化结果。

    Args:
        data_path: 包含匹配数据的JSON文件路径。
        bins: 分箱数量，默认为4。
        binning_method: 分箱方法，'quantile' (默认) 表示按分位数分箱，'equal_width' 表示按等宽分箱。
    """

    # 加载数据
    with open(data_path, 'r') as f:
        data = json.load(f)

    # 提取排名数据
    df = pd.DataFrame(data)
    df = df.dropna(subset=['easy2hard_ranking', 'RankLLM_Ranking'])  # 删除含有空值的行

    # 计算相关性
    spearman_corr, spearman_p = spearmanr(df['easy2hard_ranking'], df['RankLLM_Ranking'])
    kendall_corr, kendall_p = kendalltau(df['easy2hard_ranking'], df['RankLLM_Ranking'])

    # 创建表格
    correlation_table = pd.DataFrame({
        'Correlation Method': ['Spearman', 'Kendall'],
        'Correlation Coefficient': [spearman_corr, kendall_corr],
        'P-value': [spearman_p, kendall_p]
    })

    print("Correlation Table:")
    print(correlation_table)

    # 分箱
    if binning_method == 'quantile':
        df['easy2hard_bin'] = pd.qcut(df['easy2hard_ranking'], q=bins, labels=False, duplicates='drop')
        df['RankLLM_bin'] = pd.qcut(df['RankLLM_Ranking'], q=bins, labels=False, duplicates='drop')
    elif binning_method == 'equal_width':
        df['easy2hard_bin'] = pd.cut(df['easy2hard_ranking'], bins=bins, labels=False)
        df['RankLLM_bin'] = pd.cut(df['RankLLM_Ranking'], bins=bins, labels=False)
    else:
        raise ValueError("Invalid binning_method. Choose 'quantile' or 'equal_width'.")

    # 计算 Cohen's Kappa
    kappa = cohen_kappa_score(df['easy2hard_bin'], df['RankLLM_bin'])
    print(f"\nCohen's Kappa (bins={bins}, method={binning_method}): {kappa:.4f}")

    # 绘制散点图和回归线
    plt.figure(figsize=(8, 6))
    sns.regplot(x='easy2hard_ranking', y='RankLLM_Ranking', data=df,
                scatter_kws={'s': 10}, line_kws={'color': 'red'})
    plt.xlabel('Easy2Hard Ranking')
    plt.ylabel('RankLLM Ranking')
    plt.title('Correlation between Easy2Hard and RankLLM Rankings')
    plt.show()

    # 绘制联合分布图
    sns.jointplot(x='easy2hard_ranking', y='RankLLM_Ranking', data=df, kind='reg')
    plt.show()

    # 绘制分箱后的散点图
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='easy2hard_ranking', y='RankLLM_Ranking', data=df,
                    hue='easy2hard_bin', palette='viridis', s=50)
    plt.xlabel('Easy2Hard Ranking')
    plt.ylabel('RankLLM Ranking')
    plt.title(f'Binned Scatter Plot (bins={bins}, method={binning_method})')
    plt.show()

if __name__ == "__main__":
    data_path = "matched_questions.json"  # 数据文件路径
    calculate_correlation_and_kappa(data_path, bins=10, binning_method='quantile')