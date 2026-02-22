import json

from Benchmark.Metabench.config.test_result_collection import write_jsonl

from util import *
import os
# Load JSON data from the file


import numpy as np


def calculate_question_difficulty(data, model_names):
    """
    计算并归一化问题难度，最难题难度设为100
    :param data: 问题矩阵，形状为（问题数 × 模型数）
    :param model_names: 模型名称列表
    :return: 按难度降序排列的元组列表（原索引，难度分数）
    """

    sum_wrong = (data == 0).sum(axis=1)
    all_correct = (sum_wrong == 0)

    all_wrong = (sum_wrong == len(model_names))

    mask = ~(all_correct | all_wrong)

    remaining_indices = np.where(mask)[0]
    sum_wrong_filtered = sum_wrong[mask]

    total_models = len(model_names)

    if len(sum_wrong_filtered) == 0:
        return []

    error_rates = sum_wrong_filtered / total_models
    max_error_rate = error_rates.max()
    normalized_scores = (error_rates / max_error_rate) * 100  # 最难题设为100

    # 组合原索引和分数
    indexed_difficulty = list(zip(remaining_indices.tolist(), normalized_scores.tolist()))

    # 按难度降序排序
    sorted_difficulty = sorted(indexed_difficulty, key=lambda x: x[1], reverse=True)

    return sorted_difficulty


def format_ranked_questions(original_df, difficulty_scores):
    """
    Format the ranking results.
    :param original_df: Original DataFrame containing metadata
    :param difficulty_scores: Sorted list of difficulty scores
    :return: Serializable list of dictionaries
    """
    ranked = []
    for idx, score in difficulty_scores:
        record = {
            "metabench_id": int(original_df.iloc[idx]["metabench_id"]),  # Convert to native Python int
            "original_benchmark": original_df.iloc[idx]["original_benchmark"],
            "original_id": int(original_df.iloc[idx]["original_id"]),  # Convert to native Python int
            "difficulty": round(float(score), 2),  # Convert to native Python float
            "rank_position": len(ranked) + 1
        }
        ranked.append(record)
    return ranked


# 使用示例
if __name__ == "__main__":
    # 加载数据
    data, model_names = import_metabench()
    original_df = pd.read_json("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json", lines=True)
    # 假设已经调用过 calculate_question_difficulty
    sorted_difficulty = calculate_question_difficulty(data, model_names)

    # 计算全对和全错的索引
    sum_wrong = (data == 0).sum(axis=1)
    correct_indices = np.where(sum_wrong == 0)[0].tolist()  # 全对
    wrong_indices = np.where(sum_wrong == len(model_names))[0].tolist()  # 全错

    # 打印结果
    print("全对的问题索引:", correct_indices)
    print("全错的问题索引:", wrong_indices)
    # 计算难度
    difficulty_scores = calculate_question_difficulty(data, model_names)

    # 格式化结果
    ranked_questions = format_ranked_questions(original_df, difficulty_scores)
    print(type(ranked_questions))
    # 输出结果
    write_jsonl(ranked_questions,
                "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/Ranked_question/simple_ranked.json")