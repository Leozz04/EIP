import numpy as np
from scipy import stats
from RankLLM import import_metabench, compute_stationary_distributions_bipartite
import matplotlib.pyplot as plt
import seaborn as sns
import random
from tqdm import tqdm
import time

# Set global matplotlib parameters for consistent style
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 17
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.6
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['legend.fontsize'] = 15
plt.rcParams['xtick.labelsize'] = 15
plt.rcParams['ytick.labelsize'] = 15

def filter_data(data):
    """过滤掉全对或全错的题目"""
    valid_indices = np.where((data.sum(axis=1) != 0) & (data.sum(axis=1) != data.shape[1]))[0]
    return data[valid_indices]

def compute_scores(data):
    """计算完整数据集的分数"""
    filtered_data = filter_data(data)
    start_time = time.perf_counter()
    pi_Q, pi_M = compute_stationary_distributions_bipartite(filtered_data)
    total_time = time.perf_counter() - start_time
    return pi_Q, pi_M, filtered_data, total_time

def random_remove_validation(data, model_names, n_remove, n_trials=50):
    """随机移除n个模型进行验证"""
    n_models = len(model_names)
    all_question_correlations = []
    all_model_correlations = []
    all_iteration_times = []
    
    # 计算完整数据集的基准分数
    filtered_data = filter_data(data)
    base_pi_Q, base_pi_M, base_time = compute_stationary_distributions_bipartite(filtered_data)
    base_question_indices = np.where((data.sum(axis=1) != 0) & (data.sum(axis=1) != data.shape[1]))[0]
    
    for _ in tqdm(range(n_trials), desc=f"Removing {n_remove} models"):
        # 随机选择要移除的模型
        remove_indices = random.sample(range(n_models), n_remove)
        mask = np.ones(n_models, dtype=bool)
        mask[remove_indices] = False
        reduced_data = data[:, mask]
        
        try:
            # 对减少后的数据集进行过滤和计算
            filtered_reduced_data = filter_data(reduced_data)
            pi_Q_reduced, pi_M_reduced, iter_time = compute_stationary_distributions_bipartite(filtered_reduced_data)
            all_iteration_times.append(iter_time)
            
            # 找出在两个数据集中都存在的问题的索引
            reduced_question_indices = np.where((reduced_data.sum(axis=1) != 0) & 
                                              (reduced_data.sum(axis=1) != reduced_data.shape[1]))[0]
            common_questions = np.intersect1d(base_question_indices, reduced_question_indices)
            
            # 只对共同存在的问题计算相关性
            base_scores = base_pi_Q[np.isin(base_question_indices, common_questions)]
            reduced_scores = pi_Q_reduced[np.isin(reduced_question_indices, common_questions)]
            
            question_corr = stats.spearmanr(base_scores, reduced_scores)[0]
            all_question_correlations.append(question_corr)
            
            # 计算模型能力的相关性（排除被移除的模型）
            model_scores_base = base_pi_M[mask]
            model_corr = stats.spearmanr(model_scores_base, pi_M_reduced)[0]
            all_model_correlations.append(model_corr)
            
        except ValueError as e:
            print(f"实验出错: {str(e)}")
            continue
    
    return all_question_correlations, all_model_correlations, all_iteration_times, base_time

def analyze_removal_impact(data, model_names, max_remove=15, n_trials=50):
    """分析不同数量模型移除的影响"""
    n_remove_range = range(1, max_remove + 1)
    question_means = []
    question_stds = []
    model_means = []
    model_stds = []
    time_means = []
    time_stds = []
    base_time = None
    
    for n_remove in n_remove_range:
        question_correlations, model_correlations, iteration_times, base_iter_time = random_remove_validation(
            data, model_names, n_remove, n_trials)
        
        if base_time is None:
            base_time = base_iter_time
        
        if question_correlations and model_correlations:
            question_means.append(np.mean(question_correlations))
            question_stds.append(np.std(question_correlations))
            model_means.append(np.mean(model_correlations))
            model_stds.append(np.std(model_correlations))
            # 直接使用迭代时间，不做额外处理
            time_means.append(np.mean(iteration_times))
            time_stds.append(np.std(iteration_times))
        else:
            print(f"Warning: No valid correlations for n_remove={n_remove}")
            break
    
    return n_remove_range, question_means, question_stds, model_means, model_stds, time_means, time_stds, base_time

def plot_removal_impact(n_remove_range, question_means, question_stds, model_means, model_stds):
    """绘制移除模型数量的影响分析图"""
    plt.figure(figsize=(12, 10))
    
    # 问题难度相关性
    plt.subplot(2, 1, 1)
    plt.errorbar(n_remove_range, question_means, yerr=question_stds, 
                fmt='o-', capsize=5, markersize=8, linewidth=2,
                color='#0068A8', label='Question Difficulty Correlation',
                alpha=0.8)
    plt.ylabel("Spearman Correlation", fontsize=15)
    plt.grid(True, axis='y')
    plt.legend(loc='lower left', fontsize=15)
    plt.margins(x=0.02)
    
    # 模型能力相关性
    plt.subplot(2, 1, 2)
    plt.errorbar(n_remove_range, model_means, yerr=model_stds, 
                fmt='o-', capsize=5, markersize=8, linewidth=2,
                color='#0068A8', label='Model Performance Correlation',
                alpha=0.8)
    plt.xlabel("Number of Models Removed", fontsize=15)
    plt.ylabel("Spearman Correlation", fontsize=15)
    plt.gca().yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    plt.grid(True, axis='y')
    plt.legend(loc='lower left', fontsize=15)
    plt.margins(x=0.02)
    
    # 调整子图之间的间距和边距
    plt.subplots_adjust(hspace=0.2)
    
    # 保存图片
    plt.savefig("Experiments/Algorithm/rankllm_removal_impact.pdf", 
                dpi=600, bbox_inches='tight')
    plt.close()

def print_removal_statistics(n_remove_range, question_means, question_stds, model_means, model_stds, time_means, time_stds, base_time):
    """打印移除模型数量的影响统计信息"""
    print("\n=== 模型移除影响分析 ===")
    print("\n问题难度相关性:")
    for n, mean, std in zip(n_remove_range, question_means, question_stds):
        print(f"移除 {n} 个模型: 均值={mean:.4f}, 标准差={std:.4f}")
    
    print("\n模型能力相关性:")
    for n, mean, std in zip(n_remove_range, model_means, model_stds):
        print(f"移除 {n} 个模型: 均值={mean:.4f}, 标准差={std:.4f}")
    
    print("\n计算时间分析:")
    print(f"基准数据集计算时间: {base_time:.6f}秒")
    for n, mean, std in zip(n_remove_range, time_means, time_stds):
        print(f"移除 {n} 个模型: 平均计算时间={mean:.6f}秒, 标准差={std:.6f}秒")
        print(f"  时间减少比例: {((base_time - mean) / base_time * 100):.2f}%")
    
    # 计算相关性下降速率
    question_slope = np.polyfit(n_remove_range, question_means, 1)[0]
    model_slope = np.polyfit(n_remove_range, model_means, 1)[0]
    time_slope = np.polyfit(n_remove_range, time_means, 1)[0]
    
    print("\n相关性和时间变化速率:")
    print(f"问题难度相关性: {question_slope:.4f} (每移除一个模型)")
    print(f"问题难度相关性均值: {np.mean(question_means):.4f}")
    print(f"模型能力相关性: {model_slope:.4f} (每移除一个模型)")
    print(f"模型能力相关性均值: {np.mean(model_means):.4f}")
    print(f"计算时间变化: {time_slope:.6f}秒 (每移除一个模型)")
    print(f"计算时间均值: {np.mean(time_means):.6f}秒")

def main():
    # 导入数据
    data, model_names = import_metabench()
    
    # 分析不同数量模型移除的影响
    results = analyze_removal_impact(data, model_names, max_remove=15, n_trials=50)
    
    # 打印统计信息
    print_removal_statistics(*results)
    
    # 绘制结果
    n_remove_range, question_means, question_stds, model_means, model_stds = results[:5]
    plot_removal_impact(n_remove_range, question_means, question_stds, model_means, model_stds)

if __name__ == "__main__":
    main() 