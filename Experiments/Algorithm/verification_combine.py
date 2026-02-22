from collections import Counter

import numpy as np

from RankLLM import compute_stationary_distributions_bipartite
from simple_rank import calculate_question_difficulty, format_ranked_questions
import json
import pandas as pd
from scipy import stats
from config.utils import json_loader
from util import import_metabench
# 加载三个数据源

def mark_perfect_questions(verification_qids):

    """根据模型回答情况标记全对/全错问题"""
    # 直接加载原始数据
    df = pd.read_json("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json", lines=True)

    # 定义元数据列
    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]

    # 处理数据转换
    model_columns = [col for col in df.columns if col not in metadata_cols]
    df[model_columns] = df[model_columns].replace("null", np.nan).astype(float)
    df[model_columns] = df[model_columns].fillna(0)

    # 构建metabench_id到行的映射
    # 构建metabench_id到行的映射（统一为字符串）
    id_to_idx = {str(row["metabench_id"]): idx for idx, row in df.iterrows()}

    # 确保传入的qid是字符串
    verification_qids = {str(qid) for qid in verification_qids}

    difficulty_override = {}

    for qid in verification_qids:
        if qid not in id_to_idx:
            raise ValueError(f"未找到验证问题ID {qid}")

        idx = id_to_idx[qid]
        responses = df.iloc[idx][model_columns].values

        # 判断全对（所有模型正确）或全错（所有模型错误）
        if np.all(responses == 1):
            difficulty_override[qid] = -1
        elif np.all(responses == 0):
            difficulty_override[qid] = 101
    perfect_count = 0
    failed_count = 0

    for qid in verification_qids:
        if qid not in id_to_idx:
            print(f"⚠️ 警告：问题ID {qid} 在MAIN_0121.json中不存在")
            continue

        idx = id_to_idx[qid]
        responses = df.iloc[idx][model_columns].values

        # 添加详细输出
        print(f"\n问题ID {qid} 的模型回答统计：")
        print(f"正确数: {sum(responses == 1)}/{len(responses)}")
        print(f"错误数: {sum(responses == 0)}/{len(responses)}")

        if np.all(responses == 1):
            difficulty_override[qid] = -1
            perfect_count += 1
            print(f"标记为全对问题（难度-1）")
        elif np.all(responses == 0):
            difficulty_override[qid] = 101
            failed_count += 1
            print(f"标记为全错问题（难度101）")
        else:
            print("未达到全对/全错标准")

    print(f"\n标记统计：全对问题 {perfect_count} 个，全错问题 {failed_count} 个")
    return difficulty_override


# 修改后的load_data函数
def load_data():
    # 加载人类实验数据
    with open("verification_result.json") as f:
        human_data = json.load(f)

    # 收集所有验证用的问题ID
    verification_qids = set()
    for group in human_data:
        for q in group['questions']:
            qid = str(q.get('metabench_id') or q.get('q_id'))  # 强制转为字符串
            if qid:
                verification_qids.add(qid)

    # 标记特殊问题
    difficulty_override = mark_perfect_questions(verification_qids)
    # 加载方法数据并应用覆盖
    def load_method_data(path):
        data = json_loader(path)
        result = {}
        override_count = 0
        missing_count = 0

        # 将方法数据的ID统一转为字符串
        original_ids = {str(item["metabench_id"]) for item in data}

        for qid in difficulty_override:
            str_qid = str(qid)
            if str_qid not in original_ids:
                result[str_qid] = difficulty_override[qid]
                print(f"插入新问题 {str_qid}，难度值: {difficulty_override[qid]}")
                override_count += 1
                missing_count += 1

        for item in data:
            str_id = str(item["metabench_id"])
            original_diff = item["difficulty"]
            new_diff = difficulty_override.get(str_id, original_diff)

            if new_diff != original_diff:
                print(f"覆盖问题 {str_id} 的难度: {original_diff} → {new_diff}")
                override_count += 1

            result[str_id] = new_diff

        print(f"共处理：覆盖{override_count}项，其中补充缺失问题{missing_count}个")
        return result

    simple_rank = load_method_data("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/Ranked_question/simple_ranked.json")
    rankllm = load_method_data("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/Ranked_question/RankLLM_question_difficulty.json")
    # 收集所有验证用的问题ID
    verification_qids = set()
    for group in human_data:
        for q in group['questions']:
            qid = q.get('metabench_id') or q.get('q_id')
            if qid is not None:
                verification_qids.add(int(qid))

    print(f"收集到验证问题ID数量: {len(verification_qids)}")
    print(f"前5个验证问题ID示例: {sorted(verification_qids)[:5]}")
    return human_data, simple_rank, rankllm


def parse_volunteer_judges(group):
    """解析志愿者数据，返回人类判断结果及原始回答"""
    # 识别志愿者列（排除已知的非志愿者列）
    non_volunteer_cols = {'group_id', 'q1_score', 'q2_score', 'diff', 'higher_score'}
    volunteer_cols = sorted([col for col in group
                             if col not in non_volunteer_cols
                             and isinstance(group[col], (int, float))])

    # 收集所有原始回答
    raw_judgments = {}
    for col in volunteer_cols:
        value = group[col]
        raw_judgments[col] = value if not pd.isna(value) else None

    # 统计有效判断（忽略0值）
    valid_judges = [int(group[col]) for col in volunteer_cols
                    if not pd.isna(group[col]) and group[col] in {0, 1, 2}]

    if not valid_judges:
        return 0, raw_judgments  # 所有志愿者都无法判断

    # 计算多数投票
    counter = Counter(valid_judges)
    [(most_common, count)] = counter.most_common(1)

    # 处理平票情况
    if len(counter) > 1 and count == counter.most_common()[1][1]:
        return 0, raw_judgments
    return most_common, raw_judgments


def build_comparison_df(human_data, method1, method2):
    """构建包含三方比对的DataFrame"""
    records = []

    # 定义备用ID字段优先级
    ID_FIELDS = ['metabench_id','q_id', 'q_id_internal', ]  # 按优先级排序

    for group in human_data:
        # 解析人类判断（基于志愿者数据）
        human_judge, raw_judgments = parse_volunteer_judges(group)

        # 获取问题ID
        try:
            q1_meta = group['questions'][0]
            q2_meta = group['questions'][1]
            q1_id = str(q1_meta.get('metabench_id', q1_meta.get('q_id')))  # 转为字符串
            q2_id = str(q2_meta.get('metabench_id', q2_meta.get('q_id')))
        except (KeyError, IndexError):
            print(f"Invalid question structure in group {group.get('group_id', 'unknown')}")
            continue

        record = {
            'group_id': group.get('group_id', -1),
            'q1_id': q1_id,
            'q2_id': q2_id,
            'human': human_judge,
            **raw_judgments  # 添加所有志愿者原始回答
        }

        # 获取方法预测
        for method_name, method_data in [('simple', method1), ('rankllm', method2)]:
            # 第一轮获取
            q1_score = method_data.get(q1_id, None)
            q2_score = method_data.get(q2_id, None)

            # 二次索引逻辑
            def get_score(q_meta):
                """多级索引获取分数"""
                # 尝试所有可能的ID字段
                for field in ID_FIELDS:
                    if field in q_meta:
                        score = method_data.get(str(q_meta[field]), None)  # 统一为字符串类型
                        if score is not None:
                            return score
                return None

            # 如果第一轮失败，尝试备用字段
            if q1_score is None:
                q1_score = get_score(q1_meta)
            if q2_score is None:
                q2_score = get_score(q2_meta)

            # 强制类型转换
            try:
                q1_score = float(q1_score) if q1_score is not None else None
                q2_score = float(q2_score) if q2_score is not None else None
            except (TypeError, ValueError):
                q1_score = q2_score = None

            # 最终校验
            if q1_score is None or q2_score is None:
                print(f"警告：group_id {group['group_id']} 的 {method_name} 方法分数缺失")
                pred = None
            else:
                if q1_score > q2_score:
                    pred = 1
                elif q2_score > q1_score:
                    pred = 2
                else:
                    pred = 0

            record.update({
                f'{method_name}_q1_score': q1_score,
                f'{method_name}_q2_score': q2_score,
                f'{method_name}_pred': pred
            })

        records.append(record)

    return pd.DataFrame(records)


def analyze_correlation(df):
    """执行相关性分析，新增直接匹配度指标"""
    results = {}

    # 严格过滤条件
    valid_df = df[
        (df['human'].isin([1, 2])) &
        (df['simple_pred'].isin([1, 2])) &
        (df['rankllm_pred'].isin([1, 2])) &
        (df['simple_pred'].notna()) &
        (df['rankllm_pred'].notna())
        ].copy()

    # 转换数据类型
    valid_df['human'] = valid_df['human'].astype(int)
    print(f"\n有效数据量: {len(valid_df)}组")

    for method in ['simple', 'rankllm']:
        method_df = valid_df[[f'{method}_pred', 'human']].dropna()

        if len(method_df) < 3:
            print(f"警告：{method}方法有效数据不足（{len(method_df)}组），跳过分析")
            continue

        # 基础数据准备
        x = method_df[f'{method}_pred']
        y = method_df['human']

        # ========== 新增匹配度指标 ==========
        # 总体匹配率
        total_match = sum(x == y)
        accuracy = total_match / len(method_df)

        # 特定值匹配（当人类判断为2时的匹配率）
        condition_2 = (y == 2)
        match_2 = sum(x[condition_2] == 2) / sum(condition_2) if sum(condition_2) > 0 else np.nan

        # 生成报告指标
        results[method] = {
            # 原有相关系数
            'pearson': stats.pearsonr(x, y),
            'spearman': stats.spearmanr(x, y),
            'kendalltau': stats.kendalltau(x, y),

            # 新增匹配度指标
            'accuracy': (accuracy, np.nan),  # 保持与scipy返回格式一致
            'match_when_human2': (match_2, np.nan)
        }

    return results

# 主流程

def verification_combine(comparison_df):
    """使用新生成的DataFrame合并数据到JSON结构"""
    # 加载原始JSON数据
    with open("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/selected_questions.json", "r") as f:
        json_data = json.load(f)

    # 构建group_id到DataFrame行的映射
    df_dict = comparison_df.set_index("group_id").to_dict(orient="index")

    for group in json_data:
        group_id = group["group_id"]

        if group_id not in df_dict:
            print(f"Warning: group_id {group_id} not found in DataFrame")
            continue

        df_row = df_dict[group_id]

        # 添加q1/q2评分到对应问题
        questions = group["questions"]
        for i in [0, 1]:
            if i < len(questions):
                questions[i]["score"] = df_row.get(f"q{i + 1}_score", None)

        # 添加核心字段
        group.update({
            "diff": df_row.get("diff", None),
            "higher_score": df_row.get("higher_score", None)
        })

        # 添加所有志愿者列（排除已存在的列）
        existing_cols = set(group.keys())
        for col in comparison_df.columns:
            if col not in existing_cols and col.startswith("volunteer"):
                group[col] = df_row.get(col, None)

    # 保存整合后的数据
    with open("verification_result.json", "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"数据整合完成，共处理{len(json_data)}组数据")
if __name__ == '__main__':
    human_data, simple_rank, rankllm = load_data()

    # 打印标记情况
    print(f"特殊问题标记数量（全对/全错）：")
    print(f"SimpleRank: {len([v for v in simple_rank.values() if v in {-1, 101}])}")
    print(f"RankLLM: {len([v for v in rankllm.values() if v in {-1, 101}])}")

    # 执行原有流程
    comparison_df = build_comparison_df(human_data, simple_rank, rankllm)
    to_excel = comparison_df.to_excel("verification_comparison.xlsx", index=False)
    print("\n处理后预测值缺失情况：")
    print(comparison_df[['simple_pred', 'rankllm_pred']].isna().sum())
    correlation_results = analyze_correlation(comparison_df)

    # 打印样本数据
    print("\n前5组比对数据：")
    print(comparison_df[['group_id', 'q1_id', 'q2_id', 'human',
                         'simple_pred', 'rankllm_pred']].to_markdown(index=False))
    #verification_combine(comparison_df)
    # 输出结果示例
    print("\n相关系数分析：")
    for method, res in correlation_results.items():
        print(f"\n方法：{method.upper()}")
        print(f"{'指标':<15} | {'值':>8} | {'p值':>8}")
        print("-" * 35)

        # 原有相关分析
        print("--- 相关分析 ---")
        for metric in ['pearson', 'spearman', 'kendalltau']:
            coeff, pval = res[metric]
            print(f"{metric:<15} | {coeff:>8.3f} | {pval:>8.4f}")

        # 新增匹配度分析
        print("\n--- 匹配度分析 ---")
        print(f"{'总体准确率':<15} | {res['accuracy'][0]:>8.2%} | {'N/A':>8}")