from datasets import load_dataset
import json
import re
from tqdm import tqdm
import pandas as pd

from config.utils import json_loader


def clean_question(text):
    """清洗问题文本以提高匹配成功率"""
    text = text.strip().lower()
    text = re.sub(r'[^\w\s]', '', text)  # 移除所有标点符号
    text = re.sub(r'\s+', ' ', text)  # 合并多个空格
    return text


# 加载Metabench数据并预处理
def load_metabench(path):
    data = json_loader(path)
    metabench = {}
    for item in data:
        if item["dataset"] == "GSM8K":
            clean_q = clean_question(item["question"])
            if clean_q in metabench:
                print(f"警告：Metabench中存在重复问题: {item['question']}")
            metabench[clean_q] = {
                "q_id": item["q_id"],
                "q_id_internal": item["q_id_internal"]
            }
    return metabench


def load_rankllm_data(path):
    """加载RankLLM数据并筛选GSM8K数据"""
    df = pd.read_excel(path)
    gsm8k_data = df[df['benchmark'] == 'GSM8K']
    rankllm_ranking = {}
    for index, row in gsm8k_data.iterrows():
        rankllm_ranking[row['Question_ID']] = row['Score']
    return rankllm_ranking


# 主处理流程
def main():
    # 加载Easy2Hard-Bench数据集
    easy = load_dataset("furonghuang-lab/Easy2Hard-Bench", "E2H-GSM8K")["eval"]

    # 加载并预处理Metabench数据
    metabench = load_metabench("/Users/Leo/Documents/GitHub/Metabench/Benchmark/Metabench/data/MetaBench_test.json")

    # 加载RankLLM数据
    rankllm_ranking = load_rankllm_data(
        "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/Ranked_question/RankLLM_results_0125(1).xlsx")

    # 存储匹配结果
    matched_pairs = []
    unmatched_count = 0

    # 构建Easy2Hard排名
    easy2hard_ranking = {}
    for item in easy:
        easy2hard_ranking[item["question"]] = item["rating"]

    # 按rating排序Easy2Hard排名
    easy2hard_ranking = dict(sorted(easy2hard_ranking.items(), key=lambda item: item[1]))

    # 遍历Easy2Hard数据
    for easy_item in tqdm(easy, desc="匹配问题"):
        # 清洗问题文本
        clean_q = clean_question(easy_item["question"])

        # 在Metabench中查找匹配项
        if clean_q in metabench:
            metabench_id = metabench[clean_q]["q_id"]
            rankllm_score = rankllm_ranking.get(metabench_id)

            matched_pairs.append({
                "easy_question": easy_item["question"],
                "metabench_id": metabench_id,
                "metabench_id_internal": metabench[clean_q]["q_id_internal"],
                "rating": easy_item["rating"],
                "rating_std": easy_item["rating_std"],
                "easy2hard_ranking": list(easy2hard_ranking.keys()).index(easy_item["question"]) + 1,  # 添加排名
                "RankLLM_Score": rankllm_score,
                "RankLLM_Ranking":     rankllm_score
            })
        else:
            unmatched_count += 1

    # 对RankLLM排名进行排序
    rankllm_ranking_sorted = dict(sorted(rankllm_ranking.items(), key=lambda item: item[1], reverse=True))

    # 更新matched_pairs中的RankLLM_Ranking为排序后的排名
    for item in matched_pairs:
        if item["RankLLM_Ranking"] is not None:
            item["RankLLM_Ranking"] = list(rankllm_ranking_sorted.keys()).index(item["metabench_id"]) + 1

    # 输出统计信息
    print(f"\n匹配完成：")
    print(f"成功匹配数量: {len(matched_pairs)}")
    print(f"未匹配数量: {unmatched_count}")
    print(f"匹配率: {len(matched_pairs) / len(easy) * 100:.2f}%")

    # 保存结果到JSON文件
    with open("matched_questions.json", "w") as f:
        json.dump(matched_pairs, f, indent=2)

    print("结果已保存到 matched_questions.json")


if __name__ == "__main__":
    main()