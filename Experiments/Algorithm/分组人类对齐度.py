import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import cohen_kappa_score, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.inter_rater import fleiss_kappa


class DifficultyAnalyzer:
    def __init__(self, model_path, human_path):
        self.model_df = self._load_model_data(model_path)
        self.human_df = self._load_human_data(human_path)
        self.groups = [
            "Open Weight small",
            "Open Weight medium",
            "Both large",
            "Open Weight whole",
            "Proprietary whole",
        ]

    @staticmethod
    def _load_model_data(path):
        """加载模型难度数据并进行验证"""
        df = pd.read_csv(path)
        assert {'metabench_id', 'original_id', 'pi_Q', 'group'}.issubset(df.columns)
        return df[["metabench_id", "original_id", "pi_Q", "group"]]

    @staticmethod
    def _load_human_data(path):
        """加载人类评估数据并进行标准化处理"""
        df = pd.read_excel(path)

        # 数据标准化：将人类评估转换为问题难度评分
        human_ratings = pd.melt(
            df,
            id_vars=['group_id'],
            value_vars=[f'V{i}' for i in range(1, 11)],
            var_name='annotator',
            value_name='difficulty'
        )

        # 计算每个问题的平均难度评分
        human_difficulty = human_ratings.groupby('group_id')['difficulty'].agg(
            ['mean', 'std', lambda x: fleiss_kappa(pd.crosstab(x.index, x))]
        ).rename(columns={'<lambda>': 'fleiss_kappa'})

        return human_difficulty.reset_index().rename(columns={'group_id': 'original_id'})

    def calculate_alignment_metrics(self, group):
        """核心指标计算函数"""
        # 数据对齐
        merged_df = pd.merge(
            self.model_df[self.model_df.group == group],
            self.human_df,
            on='original_id',
            how='inner'
        )

        # 基础指标
        accuracy = (merged_df['pi_Q'].rank() == merged_df['mean'].rank()).mean()
        kappa = cohen_kappa_score(
            pd.qcut(merged_df['pi_Q'], 5, labels=False),
            pd.qcut(merged_df['mean'], 5, labels=False)
        )

        # 统计检验
        pearson_r, p_pearson = stats.pearsonr(merged_df['pi_Q'], merged_df['mean'])
        spearman_rho, p_spearman = stats.spearmanr(merged_df['pi_Q'], merged_df['mean'])

        # 方差分析
        levene_stat, p_levene = stats.levene(
            merged_df['pi_Q'],
            merged_df['mean']
        )

        return {
            'group': group,
            'sample_size': len(merged_df),
            'accuracy': accuracy,
            'cohen_kappa': kappa,
            'r_squared': r2_score(merged_df['mean'], merged_df['pi_Q']),
            'pearson_r': pearson_r,
            'spearman_rho': spearman_rho,
            'levene_p': p_levene,
            'human_fleiss_kappa': merged_df['fleiss_kappa'].mean()
        }

    def visualize_results(self, results_df):
        """可视化模块"""
        plt.figure(figsize=(12, 8))

        # 主坐标轴
        ax = sns.barplot(
            x='group',
            y='r_squared',
            data=results_df,
            palette="viridis",
            edgecolor="black"
        )

        # 次坐标轴
        ax2 = ax.twinx()
        sns.lineplot(
            x=range(len(results_df)),
            y='human_fleiss_kappa',
            data=results_df,
            color='darkred',
            marker='o',
            ax=ax2
        )

        # 标注统计信息
        for i, row in results_df.iterrows():
            ax.text(
                i, row['r_squared'] + 0.03,
                f"κ={row['cohen_kappa']:.2f}\nρ={row['spearman_rho']:.2f}",
                ha='center',
                fontsize=8
            )

        # 格式设置
        ax.set_title("Human-Model Alignment Analysis")
        ax.set_xlabel("Model Group")
        ax.set_ylabel("R² (Bars)")
        ax2.set_ylabel("Fleiss' κ (Line)", color='darkred')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', linestyle='--')

        plt.tight_layout()
        plt.show()

    def generate_report(self, results_df):
        """生成ICML格式的统计报告"""
        report = [
            "\\begin{table}[ht]",
            "\\centering",
            "\\caption{Human-Model Alignment Analysis by Group}",
            "\\label{tab:alignment_results}",
            "\\begin{tabular}{@{}lccccc@{}}",
            "\\toprule",
            "Group & R² & Spearman's ρ & Cohen's κ & Fleiss' κ & N \\\\",
            "\\midrule"
        ]

        for _, row in results_df.iterrows():
            report.append(
                f"{row['group']} & {row['r_squared']:.2f} & {row['spearman_rho']:.2f} & "
                f"{row['cohen_kappa']:.2f} & {row['human_fleiss_kappa']:.2f} & {row['sample_size']} \\\\"
            )

        report.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}"
        ])

        return "\n".join(report)


if __name__ == '__main__':
    analyzer = DifficultyAnalyzer(
        model_path="/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/M_M_Align/group_difficulty_comparison.csv",
        human_path="/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/human_evaluation_data.xlsx"
    )

    # 计算各组的对齐指标
    results = [analyzer.calculate_alignment_metrics(group) for group in analyzer.groups]
    results_df = pd.DataFrame(results).sort_values('r_squared', ascending=False)

    # 生成可视化与报告
    analyzer.visualize_results(results_df)
    print(analyzer.generate_report(results_df))

    # 输出统计显著性
    print("\nStatistical Significance:")
    print(f"Levene's Test (Variance Homogeneity): p={results_df['levene_p'].mean():.3f}")
    print(f"Pearson Correlation Range: [{results_df['pearson_r'].min():.2f}, {results_df['pearson_r'].max():.2f}]")
