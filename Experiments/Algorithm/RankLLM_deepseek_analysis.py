import numpy as np
from scipy import stats
from RankLLM import import_metabench, compute_stationary_distributions_bipartite
import matplotlib.pyplot as plt
import seaborn as sns

# 从 util 中导入模型信息（用于判断模型大小）
from util import model_info

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # 支持中文字体
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

def filter_data(data):
    """
    过滤掉全对或全错的题目，返回过滤后的数据和这些题目的行索引。
    """
    valid_indices = np.where((data.sum(axis=1) != 0) & (data.sum(axis=1) != data.shape[1]))[0]
    return data[valid_indices], valid_indices

def main():
    # 导入整体数据与模型名称
    data, model_names = import_metabench()
    
    # -------------------------------
    # 筛选模型子集
    # -------------------------------
    # 组1：中模型和小模型（包含 qwen），依据 util 中的 model_info 判断模型大小（M 和 S）
    size = ["M", "S"]
    ms_indices = [i for i, name in enumerate(model_names)
                  if name in model_info and model_info[name]['size'] in size ]
    print("总集")
    for i in ms_indices:
        print(model_names[i])
    
    if not ms_indices:
        print(f"没有找到{size}模型，请检查模型信息。")
        return
    
    print("家族")
    family_name = "gemma"
    # 组2：Qwen 家族模型（名称中包含 "qwen"，不区分大小写）
    qwen_indices = [i for i, name in enumerate(model_names)
                    if name in model_info and family_name in name.lower()]
    if not qwen_indices:
        print(f"没有找到{family_name}家族模型，请检查模型名称。")
        return
    for i in qwen_indices:
        print(model_names[i])

    print(f"中模型和小模型数量: {len(ms_indices)}")
    print(f"Qwen 家族模型数量: {len(qwen_indices)}")
    
    # -------------------------------
    # 分别构造数据子集，并计算题目难度
    # -------------------------------
    # 对组1（中模型和小模型）的数据子集
    data_ms = data[:, ms_indices]
    ms_valid_data, ms_valid_indices = filter_data(data_ms)
    ms_pi_Q, ms_pi_M = compute_stationary_distributions_bipartite(ms_valid_data)
    
    # 对组2（Qwen 家族）的数据子集
    data_qwen = data[:, qwen_indices]
    qwen_valid_data, qwen_valid_indices = filter_data(data_qwen)
    qwen_pi_Q, qwen_pi_M = compute_stationary_distributions_bipartite(qwen_valid_data)
    
    # -------------------------------
    # 计算两个子集在公共有效题目上的题目难度相关性
    # -------------------------------
    # 注意：由于不同子集过滤后的有效题目索引可能不完全一致，先取交集
    common_valid_indices = np.intersect1d(ms_valid_indices, qwen_valid_indices)
    if common_valid_indices.size == 0:
        print("没有共同的有效题目，无法进行题目难度相关性比较。")
    else:
        # 找出两个子集中公共题目的在各自数组中的位置
        ms_positions = [np.where(ms_valid_indices == idx)[0][0] for idx in common_valid_indices]
        qwen_positions = [np.where(qwen_valid_indices == idx)[0][0] for idx in common_valid_indices]
        
        ms_pi_common = ms_pi_Q[ms_positions]
        qwen_pi_common = qwen_pi_Q[qwen_positions]
        
        # 计算 Spearman 相关性
        question_corr = stats.spearmanr(ms_pi_common, qwen_pi_common)[0]
        print(f"在共同题目上，{size}模型与 {family_name} 家族的问题难度相关性: {question_corr:.4f}")
    
    # -------------------------------
    # 绘制散点图对比
    # -------------------------------
    plt.figure(figsize=(6, 5))
    
    if common_valid_indices.size > 0:
        plt.scatter(ms_pi_common, qwen_pi_common, color='purple', alpha=0.7)
        plt.xlabel("中模型和小模型题目难度")
        plt.ylabel(f"{family_name} 家族题目难度")
        plt.title(f"题目难度相关性: {question_corr:.4f}")
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/RankLLM_deepseek_analysis_modified.png",
                bbox_inches='tight', dpi=300)
    plt.close()

if __name__ == "__main__":
    main() 