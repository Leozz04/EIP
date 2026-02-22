import json
import numpy as np
from scipy import stats
from RankLLM import import_metabench, compute_stationary_distributions_bipartite
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def load_dataset_info():
    """加载原始数据集信息"""
    file_path = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    with open(file_path, 'r') as f:
        data = [json.loads(line) for line in f]
    
    # 创建数据集到问题ID的映射
    dataset_to_questions = {}
    for item in data:
        dataset = item['original_benchmark']
        if dataset not in dataset_to_questions:
            dataset_to_questions[dataset] = []
        dataset_to_questions[dataset].append(item['metabench_id'])
    
    return dataset_to_questions

def filter_data(data):
    """过滤掉全对或全错的题目"""
    valid_indices = np.where((data.sum(axis=1) != 0) & (data.sum(axis=1) != data.shape[1]))[0]
    return data[valid_indices], valid_indices

def compute_scores(data):
    """计算完整数据集的分数"""
    filtered_data, valid_indices = filter_data(data)
    pi_Q, pi_M = compute_stationary_distributions_bipartite(filtered_data)
    return pi_Q, pi_M, filtered_data, valid_indices

def analyze_dataset_removal(data, model_names, dataset_to_questions):
    """分析移除每个数据集的影响"""
    # 计算基准分数
    base_pi_Q, base_pi_M, base_filtered_data, base_valid_indices = compute_scores(data)
    
    results = []
    for dataset, question_ids in tqdm(dataset_to_questions.items(), desc="Analyzing datasets"):
        # 创建保留其他数据集的掩码
        mask = np.ones(data.shape[0], dtype=bool)
        mask[question_ids] = False
        reduced_data = data[mask]
        
        try:
            # 计算减少后的数据集的分数
            pi_Q_reduced, pi_M_reduced, _, reduced_valid_indices = compute_scores(reduced_data)
            
            # 计算模型能力的相关性
            model_corr = stats.spearmanr(base_pi_M, pi_M_reduced)[0]
            
            # 记录结果
            results.append({
                'dataset': dataset,
                'num_questions': len(question_ids),
                'model_correlation': model_corr,
            })
            
        except ValueError as e:
            print(f"分析数据集 {dataset} 时出错: {str(e)}")
            continue
    
    return results

def plot_dataset_impact(results):
    """绘制数据集移除影响的分析图"""
    # 按相关性排序结果
    sorted_results = sorted(results, key=lambda x: x['model_correlation'])
    
    datasets = [r['dataset'] for r in sorted_results]
    correlations = [r['model_correlation'] for r in sorted_results]
    question_counts = [r['num_questions'] for r in sorted_results]
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
    
    # 绘制相关性条形图
    bars = ax1.bar(datasets, correlations)
    ax1.set_xlabel('Removed Dataset')
    ax1.set_ylabel('Model Ranking Correlation')
    ax1.set_title('Impact of Dataset Removal on Model Rankings')
    ax1.tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom')
    
    # 绘制问题数量条形图
    bars = ax2.bar(datasets, question_counts)
    ax2.set_xlabel('Dataset')
    ax2.set_ylabel('Number of Questions')
    ax2.set_title('Number of Questions per Dataset')
    ax2.tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height}',
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/rankllm_dataset_impact.png", 
                bbox_inches='tight', dpi=300)
    plt.close()

def print_dataset_statistics(results):
    """打印数据集分析的统计信息"""
    print("\n=== 数据集移除影响分析 ===")
    
    # 按相关性排序
    sorted_results = sorted(results, key=lambda x: x['model_correlation'])
    
    print("\n各数据集移除后的模型排名相关性:")
    for result in sorted_results:
        print(f"数据集: {result['dataset']}")
        print(f"  问题数量: {result['num_questions']}")
        print(f"  模型排名相关性: {result['model_correlation']:.4f}")
    
    # 计算统计信息
    correlations = [r['model_correlation'] for r in sorted_results]
    print("\n统计信息:")
    print(f"平均相关性: {np.mean(correlations):.4f}")
    print(f"相关性标准差: {np.std(correlations):.4f}")
    print(f"最低相关性: {min(correlations):.4f} (数据集: {sorted_results[0]['dataset']})")
    print(f"最高相关性: {max(correlations):.4f} (数据集: {sorted_results[-1]['dataset']})")

def compute_dataset_scores(data, question_indices):
    """计算特定数据集上的模型得分"""
    dataset_data = data[question_indices]
    try:
        filtered_data, valid_indices = filter_data(dataset_data)
        _, pi_M = compute_stationary_distributions_bipartite(filtered_data)
        return pi_M
    except ValueError as e:
        print(f"计算数据集得分时出错: {str(e)}")
        return None

def analyze_dataset_correlations(data, model_names, dataset_to_questions):
    """分析不同数据集之间的模型排名相关性"""
    print("\n=== 数据集间模型排名相关性分析 ===")
    
    # 计算每个数据集的模型得分
    dataset_scores = {}
    for dataset, question_ids in dataset_to_questions.items():
        scores = compute_dataset_scores(data, question_ids)
        if scores is not None:
            dataset_scores[dataset] = scores
    
    # 计算全集的模型得分
    _, full_pi_M, _, _ = compute_scores(data)
    
    # 计算数据集两两之间的相关性
    print("\n1. 数据集两两之间的相关性:")
    datasets = list(dataset_scores.keys())
    n_datasets = len(datasets)
    correlation_matrix = np.zeros((n_datasets, n_datasets))
    
    for i in range(n_datasets):
        for j in range(i+1, n_datasets):
            dataset1 = datasets[i]
            dataset2 = datasets[j]
            correlation = stats.spearmanr(dataset_scores[dataset1], dataset_scores[dataset2])[0]
            correlation_matrix[i,j] = correlation
            correlation_matrix[j,i] = correlation
            print(f"\n{dataset1} vs {dataset2}:")
            print(f"Spearman相关性: {correlation:.4f}")
    
    # 计算每个数据集与全集的相关性
    print("\n2. 各数据集与全集的相关性:")
    full_set_correlations = {}
    for dataset, scores in dataset_scores.items():
        correlation = stats.spearmanr(scores, full_pi_M)[0]
        full_set_correlations[dataset] = correlation
        print(f"{dataset}: {correlation:.4f}")
    
    # 绘制相关性热力图
    plt.figure(figsize=(20, 15))
    
    # 设置字体大小
    plt.rcParams.update({
        'font.size': 28,
        'axes.titlesize': 28,
        'axes.labelsize': 28,
        'xtick.labelsize': 28,
        'ytick.labelsize': 28
    })
    
    # 绘制热力图
    sns.heatmap(correlation_matrix, 
                xticklabels=datasets,
                yticklabels=datasets,
                annot=True,
                fmt='.3f',
                cmap='RdYlBu_r',
                square=True,
                annot_kws={'size': 24})
    
    plt.title('Dataset-wise Model Ranking Correlations')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # 保存热力图
    plt.savefig("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/rankllm_dataset_correlations.png",
                bbox_inches='tight', dpi=500, pad_inches=0.5)
    plt.close()
    
    # 绘制与全集相关性的条形图
    plt.figure(figsize=(20, 10))
    
    # 按相关性排序
    sorted_correlations = sorted(full_set_correlations.items(), key=lambda x: x[1])
    datasets = [x[0] for x in sorted_correlations]
    correlations = [x[1] for x in sorted_correlations]
    
    bars = plt.bar(datasets, correlations)
    plt.xlabel('Dataset')
    plt.ylabel('Correlation with Full Dataset')
    plt.title('Dataset Correlations with Full Dataset')
    plt.xticks(rotation=45, ha='right')
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom',
                fontsize=24)
    
    plt.gca().yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    plt.grid(True, axis='y')
    
    # 保存条形图
    plt.savefig("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/rankllm_dataset_full_correlations.png",
                bbox_inches='tight', dpi=500, pad_inches=0.5)
    plt.close()
    
    return correlation_matrix, full_set_correlations

def main():
    # 导入数据
    data, model_names = import_metabench()
    dataset_to_questions = load_dataset_info()
    
    # 分析数据集移除的影响
    results = analyze_dataset_removal(data, model_names, dataset_to_questions)
    
    # 打印统计信息
    print_dataset_statistics(results)
    
    # 绘制结果
    plot_dataset_impact(results)
    
    # 新增：分析数据集间的相关性
    correlation_matrix, full_set_correlations = analyze_dataset_correlations(data, model_names, dataset_to_questions)
    
    # 输出额外的统计信息
    print("\n=== 数据集相关性统计 ===")
    print("\n数据集间相关性:")
    print(f"平均相关性: {np.mean(correlation_matrix[np.triu_indices(len(correlation_matrix), k=1)]):.4f}")
    print(f"最小相关性: {np.min(correlation_matrix[np.triu_indices(len(correlation_matrix), k=1)]):.4f}")
    print(f"最大相关性: {np.max(correlation_matrix[np.triu_indices(len(correlation_matrix), k=1)]):.4f}")
    
    print("\n与全集相关性:")
    print(f"平均相关性: {np.mean(list(full_set_correlations.values())):.4f}")
    print(f"最小相关性: {np.min(list(full_set_correlations.values())):.4f}")
    print(f"最大相关性: {np.max(list(full_set_correlations.values())):.4f}")

if __name__ == "__main__":
    main() 