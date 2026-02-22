import numpy as np
from scipy import stats
from RankLLM import import_metabench, compute_stationary_distributions_bipartite
import matplotlib.pyplot as plt
import seaborn as sns
import random
import time
from tqdm import tqdm
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # 设置支持中文的字体
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def filter_data(data):
    """过滤掉全对或全错的题目"""
    # 找出非全对非全错的题目索引
    valid_indices = np.where((data.sum(axis=1) != 0) & (data.sum(axis=1) != data.shape[1]))[0]
    return data[valid_indices]

def compute_scores(data):
    """计算完整数据集的分数"""
    filtered_data = filter_data(data)
    start_time = time.perf_counter()
    pi_Q, pi_M = compute_stationary_distributions_bipartite(filtered_data)
    computation_time = time.perf_counter() - start_time
    return pi_Q, pi_M, filtered_data, computation_time

def random_remove_validation(data, model_names, n_remove, n_trials=10):
    """随机移除n个模型进行验证"""
    n_models = len(model_names)
    all_question_correlations = []
    all_model_correlations = []
    all_iteration_times = []
    
    # 计算完整数据集的基准分数
    base_pi_Q, base_pi_M, base_filtered_data, base_time = compute_scores(data)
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
            start_time = time.perf_counter()
            pi_Q_reduced, pi_M_reduced = compute_stationary_distributions_bipartite(filtered_reduced_data)
            iter_time = time.perf_counter() - start_time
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

def leave_one_out_validation(data, model_names):
    """执行留一法验证"""
    n_models = len(model_names)
    
    # 计算完整数据集的基准分数
    base_pi_Q, base_pi_M, base_filtered_data, base_time = compute_scores(data)
    base_question_indices = np.where((data.sum(axis=1) != 0) & (data.sum(axis=1) != data.shape[1]))[0]
    
    # 存储每次留一法的结果
    question_correlations = []
    model_correlations = []
    stability_info = []
    iteration_times = []
    
    for i in tqdm(range(n_models), desc="Leave-one-out validation"):
        # 创建移除一个模型后的数据集
        mask = np.ones(n_models, dtype=bool)
        mask[i] = False
        reduced_data = data[:, mask]
        
        try:
            # 对减少后的数据集进行过滤和计算
            filtered_reduced_data = filter_data(reduced_data)
            start_time = time.perf_counter()
            pi_Q_reduced, pi_M_reduced = compute_stationary_distributions_bipartite(filtered_reduced_data)
            iter_time = time.perf_counter() - start_time
            iteration_times.append(iter_time)
            
            # 找出在两个数据集中都存在的问题的索引
            reduced_question_indices = np.where((reduced_data.sum(axis=1) != 0) & 
                                              (reduced_data.sum(axis=1) != reduced_data.shape[1]))[0]
            common_questions = np.intersect1d(base_question_indices, reduced_question_indices)
            
            # 只对共同存在的问题计算相关性
            base_scores = base_pi_Q[np.isin(base_question_indices, common_questions)]
            reduced_scores = pi_Q_reduced[np.isin(reduced_question_indices, common_questions)]
            
            question_corr = stats.spearmanr(base_scores, reduced_scores)[0]
            question_correlations.append(question_corr)
            
            # 计算模型能力的相关性（排除被移除的模型）
            model_scores_base = base_pi_M[mask]
            model_corr = stats.spearmanr(model_scores_base, pi_M_reduced)[0]
            model_correlations.append(model_corr)
            
            stability_info.append({
                'model': model_names[i],
                'question_correlation': question_corr,
                'model_correlation': model_corr,
                'questions_before': len(base_question_indices),
                'questions_after': len(reduced_question_indices),
                'common_questions': len(common_questions)
            })
            
        except ValueError as e:
            print(f"移除模型 {model_names[i]} 时出错: {str(e)}")
            continue
    
    return question_correlations, model_correlations, stability_info, iteration_times, base_time

def plot_stability_results(question_correlations, model_correlations, stability_info, random_results=None):
    """绘制稳定性分析结果"""
    plt.figure(figsize=(15, 10))
    
    # 问题难度相关性分布
    plt.subplot(2, 2, 1)
    sns.histplot(question_correlations, bins=20, label='Leave-One-Out')
    if random_results:
        sns.histplot(random_results[0], bins=20, alpha=0.5, label='Random Remove')
    plt.title("Question Difficulty Correlation Distribution")
    plt.xlabel("Spearman Correlation")
    plt.ylabel("Frequency")
    plt.legend()
    
    # 模型能力相关性分布
    plt.subplot(2, 2, 2)
    sns.histplot(model_correlations, bins=20, label='Leave-One-Out')
    if random_results:
        sns.histplot(random_results[1], bins=20, alpha=0.5, label='Random Remove')
    plt.title("Model Performance Correlation Distribution")
    plt.xlabel("Spearman Correlation")
    plt.ylabel("Frequency")
    plt.legend()
    
    # 问题数量变化
    plt.subplot(2, 2, 3)
    questions_before = [info['questions_before'] for info in stability_info]
    questions_after = [info['questions_after'] for info in stability_info]
    common_questions = [info['common_questions'] for info in stability_info]
    
    x = np.arange(len(stability_info))
    width = 0.25
    
    plt.bar(x - width, questions_before, width, label='Original Questions')
    plt.bar(x, questions_after, width, label='After Removal')
    plt.bar(x + width, common_questions, width, label='Common Questions')
    
    plt.title("Question Count Changes")
    plt.xlabel("Experiment Index")
    plt.ylabel("Question Count")
    plt.legend()
    plt.xticks(x, rotation=45)
    
    # 添加相关性散点图
    plt.subplot(2, 2, 4)
    plt.scatter(question_correlations, model_correlations, label='Leave-One-Out')
    if random_results:
        plt.scatter(random_results[0], random_results[1], alpha=0.5, label='Random Remove')
    plt.xlabel("Question Difficulty Correlation")
    plt.ylabel("Model Performance Correlation")
    plt.title("Correlation Relationship")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/rankllm_stability_analysis.png", bbox_inches='tight', dpi=300)
    plt.close()

def print_detailed_model_summary(info_list, correlations, title):
    """打印每个模型/模型组合的详细信息"""
    print(f"\n=== {title}详细分析 ===")
    
    for i, info in enumerate(info_list):
        print("\n" + "-" * 80)
        if 'model' in info:  # 留一法验证
            print(f"移除模型: {info['model']}")
        else:  # 随机移除验证
            print(f"移除模型组合: {', '.join(info['removed_models'])}")
            
        print(f"问题难度相关性: {info['question_correlation']:.4f}")
        print(f"模型能力相关性: {info['model_correlation']:.4f}")
        print(f"问题数量变化: {info['questions_before']} -> {info['questions_after']} (减少 {info['questions_before'] - info['questions_after']} 题)")
        print(f"共同问题数量: {info['common_questions']} (保留率: {info['common_questions']/info['questions_before']:.2%})")
        
        # 计算该实验的影响程度
        question_impact = 1 - info['question_correlation']
        model_impact = 1 - info['model_correlation']
        question_reduction = (info['questions_before'] - info['questions_after']) / info['questions_before']
        
        impact_summary = []
        if question_impact > np.mean([1 - c for c in correlations]):
            impact_summary.append("问题难度相关性影响显著")
        if model_impact > 0.1:  # 可以根据需要调整阈值
            impact_summary.append("模型能力相关性影响显著")
        if question_reduction > 0.1:  # 可以根据需要调整阈值
            impact_summary.append("问题数量减少显著")
            
        if impact_summary:
            print("影响评估: " + ", ".join(impact_summary))

def print_statistics(correlations, reduction, questions_before, questions_after, common_questions, info_list, title):
    """打印统计信息"""
    print(f"\n{title}分析总结:")
    print(f"单次实验次数: {len(correlations)}")
    print(f"相关性: 均值={np.mean(correlations):.4f}, 标准差={np.std(correlations):.4f}")
    print(f"相关性减幅: 均值={np.mean(reduction):.4f}, 最大值={np.max(reduction):.4f}")
    print(f"原始问题数: {questions_before[0]}")
    print(f"移除后问题数: 均值={np.mean(questions_after):.1f}, 最小值={np.min(questions_after)}")
    print(f"问题减少数量: 均值={np.mean(questions_before - questions_after):.1f}, 最大值={np.max(questions_before - questions_after)}")
    print(f"问题减少比例: 均值={np.mean((questions_before - questions_after) / questions_before):.2%}, 最大值={np.max((questions_before - questions_after) / questions_before):.2%}")
    print(f"共同问题数: 均值={np.mean(common_questions):.1f}, 最小值={np.min(common_questions)}")
    
    # 打印每个模型/模型组合的详细信息
    print_detailed_model_summary(info_list, correlations, title)

def main():
    # 导入数据
    data, model_names = import_metabench()
    
    # 执行留一法验证
    print("\n=== 留一法验证 ===")
    question_correlations, model_correlations, stability_info, iteration_times, base_time = leave_one_out_validation(data, model_names)
    
    print(f"\n基准数据集计算时间: {base_time:.6f}秒")
    print(f"留一法平均计算时间: {np.mean(iteration_times):.6f}秒")
    print(f"留一法计算时间标准差: {np.std(iteration_times):.6f}秒")
    
    # 执行随机移除验证
    print("\n=== 随机移除5个模型验证 ===")
    random_question_correlations, random_model_correlations, random_iteration_times, random_base_time = random_remove_validation(data, model_names, n_remove=5, n_trials=10)
    
    print(f"\n随机移除基准计算时间: {random_base_time:.6f}秒")
    print(f"随机移除平均计算时间: {np.mean(random_iteration_times):.6f}秒")
    print(f"随机移除计算时间标准差: {np.std(random_iteration_times):.6f}秒")
    
    # 计算统计指标
    if question_correlations and random_question_correlations:
        # 留一法统计
        question_reduction = 1 - np.array(question_correlations)
        model_reduction = 1 - np.array(model_correlations)
        questions_before = np.array([info['questions_before'] for info in stability_info])
        questions_after = np.array([info['questions_after'] for info in stability_info])
        common_questions = np.array([info['common_questions'] for info in stability_info])
        
        print_statistics(question_correlations, question_reduction, questions_before, questions_after, 
                        common_questions, stability_info, "留一法验证")
        
        # 随机移除统计
        random_question_reduction = 1 - np.array(random_question_correlations)
        random_model_reduction = 1 - np.array(random_model_correlations)
        
        # 比较两种方法的结果
        print("\n=== 方法比较 ===")
        print(f"留一法 vs 随机移除:")
        print(f"问题难度相关性: {np.mean(question_correlations):.4f} vs {np.mean(random_question_correlations):.4f}")
        print(f"模型能力相关性: {np.mean(model_correlations):.4f} vs {np.mean(random_model_correlations):.4f}")
        
        # 找出影响最大的模型
        max_question_reduction_idx = np.argmax(question_reduction)
        max_model_reduction_idx = np.argmax(model_reduction)
        max_question_count_reduction_idx = np.argmax(questions_before - questions_after)
        
        print("\n影响最大的模型:")
        print(f"问题难度相关性影响最大: {stability_info[max_question_reduction_idx]['model']}, 减幅={question_reduction[max_question_reduction_idx]:.4f}")
        print(f"模型能力相关性影响最大: {stability_info[max_model_reduction_idx]['model']}, 减幅={model_reduction[max_model_reduction_idx]:.4f}")
        print(f"问题数量影响最大: {stability_info[max_question_count_reduction_idx]['model']}, 减少数量={questions_before[max_question_count_reduction_idx] - questions_after[max_question_count_reduction_idx]}")
    else:
        print("没有有效的相关性数据")
    
    # 绘制结果
    plot_stability_results(question_correlations, model_correlations, stability_info, 
                         (random_question_correlations, random_model_correlations) if random_question_correlations else None)

if __name__ == "__main__":
    main() 