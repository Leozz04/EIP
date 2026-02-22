import json

import pandas as pd
from RankLLM import compute_stationary_distributions_bipartite
from simple_rank import calculate_question_difficulty, format_ranked_questions
def verification_combine():
    # 加载原始JSON数据
    with open("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/selected_questions.json", "r") as f:
        json_data = json.load(f)

    # 加载Excel实验数据
    xlsx_df = pd.read_excel(
        "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/results_analysis003计算差距.xlsx")

    # 构建group_id到Excel行的映射字典
    excel_dict = xlsx_df.set_index("group_id").to_dict(orient="index")

    # 定义需要特殊处理的固定列名
    FIXED_COLUMNS = {"group_id", "q1_score", "q1", "q2_score", "q2", "diff", "higher_score"}

    # 执行数据整合
    for group in json_data:
        group_id = group["group_id"]

        if group_id not in excel_dict:  # 处理缺失的group_id
            print(f"Warning: group_id {group_id} not found in Excel")
            continue

        excel_row = excel_dict[group_id]

        # 添加q1/q2评分到对应问题
        questions = group["questions"]
        if len(questions) >= 1:
            questions[0]["score"] = excel_row["q1_score"]
        if len(questions) >= 2:
            questions[1]["score"] = excel_row["q2_score"]

        # 添加diff和higher_score
        group.update({
            "diff": excel_row["diff"],
            "higher_score": excel_row["higher_score"]
        })

        # 添加动态志愿者列（排除固定列）
        for col_name in xlsx_df.columns:
            if col_name not in FIXED_COLUMNS:
                group[col_name] = excel_row[col_name]

    # 保存整合后的数据（可选）
    with open("merged_data.json", "w") as f:
        json.dump(json_data, f, indent=2)
    print("数据整合完成，共处理{}组数据".format(len(json_data)))