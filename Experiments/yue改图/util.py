from pathlib import Path

import numpy as np
import pandas as pd

model_info = {
    #S <10B, M 10B~50B, L >50B
    "Deepseek_Chat_V3": {
        "size": "L",      # 未知确切参数量，假设 10B~50B
        "open_source": True
    },
    "gemini_1.5_pro_002": {
        "size": "L",      # Gemini 系列传闻有超大规模，>50B
        "open_source": False
    },
    "gpt4o": {
        "size": "L",      # GPT-4 推测>50B
        "open_source": False
    },
    "gpt4o_mini": {
        "size": "L",      # GPT-4 推测>50B
        "open_source": False
    },
    "gemini_1.5_flash_002": {
        "size": "L",      # 同 Gemini 系列，推测>50B
        "open_source": False
    },
    "gemma-2-27b": {
        "size": "M",      # 27B => 10B~50B
        "open_source": True
    },
    "Yi-1.5-34B": {
        "size": "M",      # 34B => 10B~50B
        "open_source": True
    },
    "Qwen2.5-7B-Instruct": {
        "size": "S",      # 7B => <10B
        "open_source": True
    },
    "Phi-3-medium-128k": {
        "size": "M",      # 名称推测 ~3B
        "open_source": True
    },
    "Phi-3-small-128k": {
        "size": "S",      # 名称推测 ~3B
        "open_source": True
    },
    "Qwen2-7B": {
        "size": "S",      # 7B => <10B
        "open_source": True
    },
    "DeepSeek-Coder-V2-Lite-Instruct": {
        "size": "M",      # 未知确切参数量，假设 <10B
        "open_source": True
    },
    "Phi-3.5-Mini": {
        "size": "S",      # 名称推测 ~3-4B
        "open_source": True
    },
    "Llama-3.1-8B": {
        "size": "S",      # 8B => <10B
        "open_source": True
    },
    "Qwen2.5-3B-Instruct": {
        "size": "S",      # 3B => <10B
        "open_source": True
    },
    "Qwen2-Math-7B": {
        "size": "S",
        "open_source": True
    },
    "Qwen2-Math-1.5B": {
        "size": "S",
        "open_source": True
    },
    "Yi-1.5-9B": {
        "size": "S",      # 9B => <10B
        "open_source": True
    },
    "Qwen2.5-1.5B-Instruct": {
        "size": "S",
        "open_source": True
    },
    "gemma-2-9b": {
        "size": "S",      # 9B => <10B
        "open_source": True
    },
    "Yi-1.5-6B": {
        "size": "S",      # 6B => <10B
        "open_source": True
    },
    "Mistral-7B-Instruct-v0.3": {
        "size": "S",      # 7B => <10B
        "open_source": True
    },
    "DeepSeek-V2-Lite-Chat": {
        "size": "M",      # 未知确切参数量，假设 <10B
        "open_source": True
    },
    "Qwen2-0.5B": {
        "size": "S",      # 0.5B => <10B
        "open_source": True
    },
    "Qwen2-1.5B": {
        "size": "S",      # 1.5B => <10B
        "open_source": True
    },
    "Qwen2.5-0.5B-Instruct": {
        "size": "S",
        "open_source": True
    },
    "Llama-3.2-3B-Instruct": {
        "size": "S",      # 3B => <10B
        "open_source": True
    },
    "gemma-2-2b": {
        "size": "S",      # 2B => <10B
        "open_source": True
    },
    "Llama-3.2-1B-Instruct": {
        "size": "S",      # 1B => <10B
        "open_source": True
    },
    'Qwen2.5-Math-1.5B-Instruct': {
        "size": "S",
        "open_source": True
    },
}


def import_metabench():
    file_path = str(Path(__file__).resolve().parent / ".." / "ICLR2025" / "MAIN_0125.json")
    df = pd.read_json(file_path, lines=True)

    metadata_cols = ["metabench_id", "original_benchmark", "original_id"]
    original_model_columns = [c for c in df.columns if c not in metadata_cols]

    def short_model_name(c):
        return c.replace("MetaBench_", "").replace("-5-shot-CoT", "")

    # 处理数据转换和填充
    df[original_model_columns] = df[original_model_columns].replace("null", np.nan).astype(float)
    df[original_model_columns] = df[original_model_columns].fillna(0)

    # 生成列名映射并重命名列
    column_to_short = {col: short_model_name(col) for col in original_model_columns}
    df.rename(columns=column_to_short, inplace=True)

    # 获取缩短后的模型列名
    model_columns = [c for c in df.columns if c not in metadata_cols]

    models_to_exclude = []  # 在此处填写要剔除的模型名称

    # 匹配模型信息（使用缩短后的列名）
    matched_models = {m: model_info[m] for m in model_columns if m in model_info}

    # 过滤模型并保留原始顺序
    filtered_model_columns = [m for m in model_columns
                              if m in matched_models and m not in models_to_exclude]

    print(f"有效模型数量：{len(filtered_model_columns)}")

    # 选择过滤后的列
    filtered_data = df[filtered_model_columns]

    # 将 DataFrame 转换为 NumPy 数组
    data = filtered_data.to_numpy()
    return data, filtered_model_columns
if __name__ == '__main__':
    import_metabench()