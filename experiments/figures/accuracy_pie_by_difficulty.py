import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import itertools
import re

# 阈值设置
RANK_DIFF_THRESHOLD = 0.05  #  Rank Score差异阈值
ACCURACY_CLOSE_THRESHOLD = 0.05  #  Accuracy相近阈值

ACCURACY_DIFF_THRESHOLD = 0.05  #  Accuracy差异阈值
RANK_CLOSE_THRESHOLD = 0.05  #  Rank Score相近阈值


# 新增难度差异阈值
EASY_DIFF_THRESHOLD = 0.10 # Easy准确率差异阈值（10%）
MID_DIFF_THRESHOLD = 0.001  # Mid准确率差异阈值
HARD_DIFF_THRESHOLD = 0.001  # Hard准确率差异阈值

# 定义颜色方案
COLORS = ['#90E0EF', '#00B4D8', '#0077B6']


def get_family(model_name):
    """改进后的家族识别函数"""
    model_lower = model_name.lower()

    # 预处理：移除版本号和尺寸信息
    clean_name = re.sub(r'[\d\._\-]+[a-z]*(b|b\-instruct|instruct)?$', '', model_lower)

    family_patterns = {
        'Qwen': r'qwen',
        'Llama': r'llama',
        'Gemini': r'gemini',
        'Phi': r'phi',
        'Yi': r'yi',
        'Gemma': r'gemma',
        'Mistral': r'mistral',
        'DeepSeek': r'deepseek|deep_seek',
        'GPT': r'gpt'
    }

    for family, pattern in family_patterns.items():
        print()
        # 匹配模型名称开头或包含在分隔符中
        if re.search(rf'(^|[\W_]){pattern}($|[\W_\d])', clean_name):
            return family

    return 'Other'


def extract_model_size(model_name):
    """改进后的模型规模提取函数，添加特殊家族处理"""
    # 优先检查特殊家族
    model_lower = model_name.lower()

    # Phi系列排序：mini < small < medium
    if 'phi' in model_lower:
        size_order = {'mini': 1, 'small': 2, 'medium': 3}
        for key in size_order:
            if re.search(rf'\b{key}\b', model_lower):
                return size_order[key]
        return 0

    # DeepSeek系列排序：lite < v3
    if 'deepseek' in model_lower or 'deep_seek' in model_lower:
        size_order = {'lite': 1, 'v3': 2}
        for key in size_order:
            if re.search(rf'\b{key}\b', model_lower):
                return size_order[key]
        return 0

    # 通用数字+B格式处理
    size_match = re.search(r'(\d+)(B|b)(?!.*\d)', model_name)
    return int(size_match.group(1)) if size_match else 0
def plot_pie_chart(models_data, group_name):
    """绘制饼状图组（优化间距版）"""
    n = len(models_data)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols*12, rows*15), constrained_layout=True)
    axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    legend_labels = ['Easy', 'Mid', 'Hard']
    legend_colors = COLORS

    for idx, (model_name, data) in enumerate(models_data):
        ax = axes[idx]

        sizes = [
            data['Easy (0-39) Correct %'],
            data['Mid (40-79) Correct %'],
            data['Hard (80-100) Correct %']
        ]

        ax.pie(
            sizes,
            autopct='%1.1f%%',
            startangle=90,
            colors=legend_colors,
            wedgeprops={'linewidth': 0.5, 'edgecolor': 'white'},
            textprops={'fontsize': 40, 'color': 'white', 'weight': 'bold'},
        )

        ax.set_title(
            f"{model_name}\nAccuracy:{data['Global Accuracy']*100:.1f}\nRankLLM Score:{data['Global Rank Score']*100:.1f}",
            fontsize=45,
            pad=2,
            y=0.94,
        )

    for j in range(n, len(axes)):
        axes[j].axis('off')

    plt.setp(axes, aspect=1.0)
    fig.set_constrained_layout_pads(
        w_pad=0.2,
        h_pad=0.3,
        hspace=0.02,
        wspace=0.05
    )
    plt.show()

    #plt.savefig(f"/Users/Leo/Documents/GitHub/Metabench/Experiments/Images/Pie/{group_name}.png", bbox_inches='tight', dpi=150)
    #plt.close()


def check_diff_condition(d1, d2):
    """检查是否满足难度差异条件（仅检查EASY差异）"""
    easy_diff = abs(d1['Easy (0-39) Accuracy'] - d2['Easy (0-39) Accuracy'])
    medium_diff = abs(d1['Mid (40-79) Accuracy'] - d2['Mid (40-79) Accuracy'])
    hard_diff = abs(d1['Hard (80-100) Accuracy'] - d2['Hard (80-100) Accuracy'])

    return easy_diff > EASY_DIFF_THRESHOLD and medium_diff > MID_DIFF_THRESHOLD and hard_diff > HARD_DIFF_THRESHOLD


def process_data(df):
    # 处理同模型Math版和原版（保留原有逻辑）
    math_pairs = []
    math_models = df[df['Model'].str.contains(r'\bmath\b', case=False)]
    for _, math_row in math_models.iterrows():
        base_name = re.sub(r'-?math-?', '', math_row['Model'], flags=re.IGNORECASE)
        base_candidates = df[df['Model'].str.contains(re.escape(base_name), case=False)]
        if not base_candidates.empty:
            math_pairs.append((base_candidates.iloc[0]['Model'], math_row['Model']))

    # 处理同家族模型（保留原有逻辑）
    df['Family'] = df['Model'].apply(get_family)

    # 添加模型规模列
    df['Model_Size'] = df['Model'].apply(extract_model_size)

    # 改进后的对比组生成逻辑

    def generate_comparison_pairs(condition_func):
        """生成对比组的改进版本"""
        pairs = []
        for m1, m2 in itertools.combinations(df['Model'], 2):
            d1 = df[df['Model'] == m1].iloc[0]
            d2 = df[df['Model'] == m2].iloc[0]

            # 同时满足两个条件才加入列表
            if condition_func(d1, d2) and check_diff_condition(d1, d2):
                print(f"✅ 符合条件的对比组: {m1} vs {m2}")
                print(f"   Global Rank Score差异: {abs(d1['Global Rank Score'] - d2['Global Rank Score']):.1f}")
                print(f"   Global Accuracy差异: {abs(d1['Global Accuracy'] - d2['Global Accuracy']):.3f}")
                print(f"   Easy Accuracy差异: {abs(d1['Easy (0-39) Accuracy'] - d2['Easy (0-39) Accuracy']):.3f}\n")
                pairs.append((m1, m2))
            else:
                print(f"❌ 未通过筛选: {m1} vs {m2}")
        return pairs

    # 修改调用方式（移除check_diff参数）
    rank_close_pairs = generate_comparison_pairs(
        lambda d1, d2: (
                abs(d1['Global Rank Score'] - d2['Global Rank Score']) < RANK_CLOSE_THRESHOLD and
                abs(d1['Global Accuracy'] - d2['Global Accuracy']) > ACCURACY_DIFF_THRESHOLD
        )
    )

    accuracy_close_pairs = generate_comparison_pairs(
        lambda d1, d2: (
                abs(d1['Global Accuracy'] - d2['Global Accuracy']) < ACCURACY_CLOSE_THRESHOLD and
                abs(d1['Global Rank Score'] - d2['Global Rank Score']) > RANK_DIFF_THRESHOLD
        )
    )

    families = []
    for family_name, group in df.groupby('Family'):
        # 统一排序逻辑：大模型在左边（Model_Size降序）
        if family_name in ['Phi', 'DeepSeek']:
            # 特殊家族保持自定义size值，但改为降序排列
            sorted_group = group.sort_values(
                by=['Model_Size', 'Global Accuracy'],
                ascending=[False, False]  # 修改为降序
            )
        else:
            # 其他家族保持原有排序逻辑
            sorted_group = group.sort_values(
                by=['Model_Size', 'Global Accuracy'],
                ascending=[False, False]
            )
        families.append((family_name, sorted_group))

    return {
        'math_pairs': math_pairs,
        'families': families,
        'rank_close_pairs': rank_close_pairs,
        'accuracy_close_pairs': accuracy_close_pairs
    }


# main函数保持不变...

def main(file_path):
    df = pd.read_excel(file_path)
    groups = process_data(df)
    print(groups)
    #绘制同家族模型
    for family, group in groups['families']:
        models_data = [(row['Model'], row) for _, row in group.iterrows()]
        print("family:",family, models_data)
        plot_pie_chart(models_data, f"Family_{family}")

    # 绘制同模型Math版和原版对比


    for base_model, math_model in groups['math_pairs']:
        base_data = df[df['Model'] == base_model].iloc[0]
        math_data = df[df['Model'] == math_model].iloc[0]
        plot_pie_chart(
            [(base_model, base_data), (math_model, math_data)],
            f"Math_Comparison_{base_model}_vs_{math_model}"
        )
    """# 绘制Global Rank Score相近但Accuracy差距大的对比
    for idx, (m1, m2) in enumerate(groups['rank_close_pairs']):
        d1 = df[df['Model'] == m1].iloc[0]
        d2 = df[df['Model'] == m2].iloc[0]
        plot_pie_chart(
            [(m1, d1), (m2, d2)],
            f"Rank_Close_{m1}_vs_{m2}"
        )

    # 绘制Global Accuracy相近但Rank Score差距大的对比
    for idx, (m1, m2) in enumerate(groups['accuracy_close_pairs']):
        d1 = df[df['Model'] == m1].iloc[0]
        d2 = df[df['Model'] == m2].iloc[0]
        plot_pie_chart(
            [(m1, d1), (m2, d2)],
            f"Accuracy_Close_{m1}_vs_{m2}"
        )
"""


if __name__ == "__main__":
    from pathlib import Path
    from experiments.common import DATA_DIR
    default_xlsx = DATA_DIR / "detailed_analysis.xlsx"
    main(str(default_xlsx) if default_xlsx.exists() else "detailed_analysis.xlsx")