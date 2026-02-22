import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit  # logistic function
import torch
import torch.nn as nn
import torch.optim as optim

from RankLLM import compute_stationary_distributions_bipartite

def create_dataset_splits(matrix, dataset_configs):
    """
    将题目按照配置分配到不同的数据集中
    
    Args:
        matrix: 原始的模型-题目矩阵
        dataset_configs: 数据集配置列表，每个配置是一个字典，包含:
            {
                'name': 数据集名称,
                'easy_ratio': 简单题目占比 (0-1),
                'medium_ratio': 中等题目占比 (0-1),
                'hard_ratio': 难题占比 (0-1)
            }
    
    Returns:
        tuple: (数据集矩阵字典, 数据集题目范围字典)
    """
    # 题目总数
    easy_total = 70    # 0-69: 70题
    medium_total = 21  # 70-90: 21题
    hard_total = 9     # 91-99: 9题
    
    datasets = {}
    dataset_ranges = {}
    easy_start = 0
    medium_start = 0
    hard_start = 0
    
    for config in dataset_configs:
        easy_count = int(easy_total * config['easy_ratio'])
        medium_count = int(medium_total * config['medium_ratio'])
        hard_count = int(hard_total * config['hard_ratio'])
        
        # 收集该数据集的题目
        dataset_questions = []
        question_ranges = []
        
        # 添加简单题
        if easy_count > 0:
            easy_range = list(range(easy_start, easy_start + easy_count))
            dataset_questions.extend(easy_range)
            question_ranges.append(f"简单题: {easy_start}-{easy_start + easy_count - 1}")
            easy_start += easy_count
            
        # 添加中等题
        if medium_count > 0:
            medium_range = list(range(70 + medium_start, 70 + medium_start + medium_count))
            dataset_questions.extend(medium_range)
            question_ranges.append(f"中等题: {70 + medium_start}-{70 + medium_start + medium_count - 1}")
            medium_start += medium_count
            
        # 添加难题
        if hard_count > 0:
            hard_range = list(range(91 + hard_start, min(91 + hard_start + hard_count, 100)))
            dataset_questions.extend(hard_range)
            question_ranges.append(f"难题: {91 + hard_start}-{min(91 + hard_start + hard_count - 1, 99)}")
            hard_start += hard_count
            
        # 创建该数据集的矩阵
        datasets[config['name']] = matrix[dataset_questions]
        dataset_ranges[config['name']] = question_ranges
        
    return datasets, dataset_ranges

def calculate_dataset_weighted_accuracy(matrix, dataset_configs):
    """
    计算数据集加权的模型准确率
    
    Args:
        matrix: 原始的模型-题目矩阵
        dataset_configs: 数据集配置列表
    
    Returns:
        tuple: (模型加权分数, 数据集权重, 数据集统计信息, 模型详细信息, 数据集题目范围)
    """
    # 分割数据集
    datasets, dataset_ranges = create_dataset_splits(matrix, dataset_configs)
    
    # 计算每个数据集的平均准确率和权重
    dataset_weights = {}
    dataset_stats = {}
    for name, dataset_matrix in datasets.items():
        avg_acc = dataset_matrix.mean()  # 每个模型在该数据集上的平均准确率
        dataset_avg = avg_acc.mean()     # 所有模型在该数据集上的平均准确率
        dataset_weights[name] = 1 - dataset_avg
        dataset_stats[name] = {
            'size': len(dataset_matrix),
            'avg_accuracy': dataset_avg
        }
    
    # 计算每个模型的加权分数
    model_scores = {}
    model_details = {}
    for model_idx in range(matrix.shape[1]):
        weighted_sum = 0
        total_weight = 0
        accuracies = {}
        
        for name, dataset_matrix in datasets.items():
            weight = dataset_weights[name]
            accuracy = dataset_matrix[:, model_idx].mean()
            accuracies[name] = accuracy
            
            weighted_sum += weight * accuracy
            total_weight += weight
        
        weighted_score = weighted_sum / total_weight
        model_scores[f"Model_{model_idx+1}"] = weighted_score
        model_details[f"Model_{model_idx+1}"] = {
            'weighted_score': weighted_score,
            'dataset_accuracies': accuracies
        }
    
    return model_scores, dataset_weights, dataset_stats, model_details, dataset_ranges

def fit_2pl_irt(response_matrix):
    """
    Fit a 2PL IRT model to get difficulty (beta) and discrimination (alpha) parameters
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models) with binary responses
        
    Returns:
        tuple: (abilities, difficulties, discriminations)
    """
    n_questions, n_models = response_matrix.shape
    
    # Initial parameter guesses
    initial_abilities = np.zeros(n_models)
    initial_difficulties = np.zeros(n_questions)
    initial_discriminations = np.ones(n_questions)
    
    def neg_log_likelihood(params):
        abilities = params[:n_models]
        difficulties = params[n_models:n_models+n_questions]
        discriminations = params[n_models+n_questions:]
        
        # Add L2 regularization to prevent extreme values
        reg_term = 0.01 * (np.sum(abilities**2) + np.sum(difficulties**2) + np.sum((discriminations-1)**2))
        
        # Calculate probabilities using 2PL model
        theta_matrix = abilities.reshape(1, -1)  # (1, n_models)
        beta_matrix = difficulties.reshape(-1, 1)  # (n_questions, 1)
        alpha_matrix = discriminations.reshape(-1, 1)  # (n_questions, 1)
        
        z = alpha_matrix * (theta_matrix - beta_matrix)
        p = expit(z)  # logistic function
        
        # Calculate log likelihood
        ll = np.sum(response_matrix * np.log(p + 1e-10) + 
                   (1 - response_matrix) * np.log(1 - p + 1e-10))
        
        return -(ll - reg_term)
    
    # Parameter bounds
    bounds = (
        # Ability bounds for models
        [(-5, 5)] * n_models +
        # Difficulty bounds for questions
        [(-5, 5)] * n_questions +
        # Discrimination bounds for questions (must be positive)
        [(0.1, 5)] * n_questions
    )
    
    # Combine all parameters
    initial_params = np.concatenate([
        initial_abilities,
        initial_difficulties,
        initial_discriminations
    ])
    
    # Optimize with bounds
    result = minimize(
        neg_log_likelihood,
        initial_params,
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 1000}
    )
    
    # Extract parameters
    params = result.x
    abilities = params[:n_models]
    difficulties = params[n_models:n_models+n_questions]
    discriminations = params[n_models+n_questions:]
    
    # Normalize scores to 0-100 range
    abilities = (abilities - abilities.min()) / (abilities.max() - abilities.min()) * 100
    difficulties = (difficulties - difficulties.min()) / (difficulties.max() - difficulties.min()) * 100
    
    return abilities, difficulties, discriminations

def fit_1pl_irt(response_matrix):
    """
    Fit a 1PL (Rasch) IRT model to get difficulty parameters
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models) with binary responses
        
    Returns:
        tuple: (abilities, difficulties)
    """
    n_questions, n_models = response_matrix.shape
    
    # Initial parameter guesses
    initial_abilities = np.zeros(n_models)
    initial_difficulties = np.zeros(n_questions)
    
    def neg_log_likelihood(params):
        abilities = params[:n_models]
        difficulties = params[n_models:]
        
        # Add L2 regularization
        reg_term = 0.01 * (np.sum(abilities**2) + np.sum(difficulties**2))
        
        # Calculate probabilities using 1PL model
        theta_matrix = abilities.reshape(1, -1)
        beta_matrix = difficulties.reshape(-1, 1)
        
        z = theta_matrix - beta_matrix
        p = expit(z)
        
        # Calculate log likelihood
        ll = np.sum(response_matrix * np.log(p + 1e-10) + 
                   (1 - response_matrix) * np.log(1 - p + 1e-10))
        
        return -(ll - reg_term)
    
    # Parameter bounds
    bounds = (
        [(-5, 5)] * n_models +  # abilities
        [(-5, 5)] * n_questions # difficulties
    )
    
    # Optimize
    initial_params = np.concatenate([initial_abilities, initial_difficulties])
    result = minimize(
        neg_log_likelihood,
        initial_params,
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 1000}
    )
    
    # Extract parameters
    params = result.x
    abilities = params[:n_models]
    difficulties = params[n_models:]
    
    # Normalize scores to 0-100 range
    abilities = (abilities - abilities.min()) / (abilities.max() - abilities.min()) * 100
    difficulties = (difficulties - difficulties.min()) / (difficulties.max() - difficulties.min()) * 100
    
    return abilities, difficulties

class MultidimensionalIRT(nn.Module):
    """
    Implementation of tinyBenchmarks' multidimensional IRT model
    """
    def __init__(self, n_questions, n_models, n_dims=3):
        super().__init__()
        self.n_dims = n_dims
        
        # Model parameters
        self.abilities = nn.Parameter(torch.randn(n_models, n_dims) * 0.01)
        self.discriminations = nn.Parameter(torch.randn(n_questions, n_dims) * 0.01)
        self.difficulties = nn.Parameter(torch.zeros(n_questions))
        
        # Prior parameters (for variational inference)
        self.ability_prior = torch.distributions.Normal(0, 1)
        self.discrimination_prior = torch.distributions.Normal(0, 1)
        self.difficulty_prior = torch.distributions.Normal(0, 1)
    
    def forward(self, responses):
        # Calculate IRT probabilities
        abilities_expanded = self.abilities.unsqueeze(0)  # (1, M, D)
        discriminations_expanded = self.discriminations.unsqueeze(1)  # (Q, 1, D)
        difficulties_expanded = self.difficulties.unsqueeze(1)  # (Q, 1)
        
        # Compute dot product for multidimensional abilities and discriminations
        z = torch.sum(discriminations_expanded * abilities_expanded, dim=-1) - difficulties_expanded
        probs = torch.sigmoid(z)
        
        # Compute log likelihood
        log_likelihood = torch.sum(
            responses * torch.log(probs + 1e-10) +
            (1 - responses) * torch.log(1 - probs + 1e-10)
        )
        
        # Add KL divergence terms for variational inference
        kl_abilities = torch.sum(torch.distributions.kl.kl_divergence(
            torch.distributions.Normal(self.abilities, 1),
            self.ability_prior
        ))
        kl_discriminations = torch.sum(torch.distributions.kl.kl_divergence(
            torch.distributions.Normal(self.discriminations, 1),
            self.discrimination_prior
        ))
        kl_difficulties = torch.sum(torch.distributions.kl.kl_divergence(
            torch.distributions.Normal(self.difficulties, 1),
            self.difficulty_prior
        ))
        
        # Evidence lower bound (ELBO)
        elbo = log_likelihood - (kl_abilities + kl_discriminations + kl_difficulties)
        return -elbo  # Return negative ELBO for minimization

def fit_multidim_irt(response_matrix, n_dims=3, n_epochs=1000):
    """
    Fit tinyBenchmarks' multidimensional IRT model
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models)
        n_dims: number of latent dimensions
        n_epochs: number of training epochs
        
    Returns:
        tuple: (abilities, difficulties, discriminations)
    """
    n_questions, n_models = response_matrix.shape
    responses = torch.FloatTensor(response_matrix)
    
    # Initialize model
    model = MultidimensionalIRT(n_questions, n_models, n_dims)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    # Train model
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        loss = model(responses)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(f'Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.4f}')
    
    # Extract parameters
    with torch.no_grad():
        abilities = model.abilities.numpy()
        difficulties = model.difficulties.numpy()
        discriminations = model.discriminations.numpy()
        
        # Compute overall ability scores (L2 norm across dimensions)
        ability_scores = np.linalg.norm(abilities, axis=1)
        ability_scores = (ability_scores - ability_scores.min()) / (ability_scores.max() - ability_scores.min()) * 100
        
        # Normalize difficulties to 0-100 range
        difficulties = (difficulties - difficulties.min()) / (difficulties.max() - difficulties.min()) * 100
    
    return ability_scores, difficulties, discriminations

if __name__ == '__main__':
    df = pd.read_excel(r"/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/model_performance_matrix.xlsx", usecols="B:F", skiprows=2, nrows=100)
    matrix = df.to_numpy()
    
    # 验证输出
    print("模型总正确题数:", matrix.sum(axis=0))
    print("\n详细验证:")
    print("简单题(0-69):")
    print("强模型正确:", matrix[:70, [0, 1]].sum(axis=0))
    print("弱模型正确:", matrix[:70, [2, 3, 4]].sum(axis=0))
    print("\n中等题(70-90):")
    print("强模型正确:", matrix[70:91, [0, 1]].sum(axis=0))
    print("弱模型正确:", matrix[70:91, [2, 3, 4]].sum(axis=0))
    print("\n难题(91-99):")
    print("强模型正确:", matrix[91:, [0, 1]].sum(axis=0))
    print("弱模型正确:", matrix[91:, [2, 3, 4]].sum(axis=0))
    
    # RankLLM排名
    pi_q, pi_m = compute_stationary_distributions_bipartite(matrix)
    print("\nRankLLM Model Scores:")
    for i, score in enumerate(pi_m):
        print(f"Model_{i+1}: {score:.4f}")
    
    # 添加RankLLM问题难度统计
    print("\nRankLLM Question Difficulties:")
    rankllm_difficulty_ranges = {
        'Easy (0-69)': pi_q[:70],
        'Medium (70-90)': pi_q[70:91],
        'Hard (91-99)': pi_q[91:]
    }
    
    for range_name, diff_range in rankllm_difficulty_ranges.items():
        if len(diff_range) > 0:  # Only print if range is not empty
            print(f"\n{range_name}:")
            print(f"  Average difficulty: {np.mean(diff_range):.4f}")
            print(f"  Min difficulty: {np.min(diff_range):.4f}")
            print(f"  Max difficulty: {np.max(diff_range):.4f}")
            print(f"  Std difficulty: {np.std(diff_range):.4f}")
    
    # 数据集加权排名
    # 示例：将题目分成两个数据集，一个偏简单，一个偏难
    dataset_configs = [
        {
            'name': 'Easy_Dataset',
            'easy_ratio': 0.8,    
            'medium_ratio': 0.3,
            'hard_ratio': 0.0
        },
        {
            'name': 'Hard_Dataset',
            'easy_ratio': 0.2,
            'medium_ratio': 0.7,  
            'hard_ratio': 1.0
        },
    ]
    
    model_scores, dataset_weights, dataset_stats, model_details, dataset_ranges = calculate_dataset_weighted_accuracy(matrix, dataset_configs)
    
    print("\nDataset Configurations:")
    for config in dataset_configs:
        print(f"\n{config['name']}:")
        print(f"  Easy ratio: {config['easy_ratio']}")
        print(f"  Medium ratio: {config['medium_ratio']}")
        print(f"  Hard ratio: {config['hard_ratio']}")
    
    print("\nDataset Question Ranges:")
    for name, ranges in dataset_ranges.items():
        print(f"\n{name}:")
        for range_info in ranges:
            print(f"  {range_info}")
    
    print("\nDataset Statistics:")
    for name, stats in dataset_stats.items():
        print(f"\n{name}:")
        print(f"  Size: {stats['size']} questions")
        print(f"  Average Accuracy: {stats['avg_accuracy']:.4f}")
        print(f"  Weight: {dataset_weights[name]:.4f}")
    
    print("\nDetailed Model Performance:")
    for model, details in model_details.items():
        print(f"\n{model}:")
        print(f"  Weighted Score: {details['weighted_score']:.4f}")
        print("  Dataset Accuracies:")
        for dataset, acc in details['dataset_accuracies'].items():
            print(f"    {dataset}: {acc:.4f}")
    
    print("\nFinal Ranking (Dataset-Weighted Scores):")
    for model, score in sorted(model_scores.items(), key=lambda x: x[1], reverse=True):
        print(f"{model}: {score:.4f}")
    
    # IRT-based evaluation
    print("\nIRT Model Results:")
    abilities, difficulties, discriminations = fit_2pl_irt(matrix)  # Remove transpose, matrix is already in correct shape
    
    print("\nModel Abilities (IRT):")
    for i, ability in enumerate(abilities):
        print(f"Model_{i+1}: {ability:.4f}")
    
    print("\nQuestion Difficulties (IRT):")
    difficulty_ranges = {
        'Easy (0-69)': difficulties[:70],
        'Medium (70-90)': difficulties[70:91],
        'Hard (91-99)': difficulties[91:]
    }
    
    for range_name, diff_range in difficulty_ranges.items():
        if len(diff_range) > 0:  # Only print if range is not empty
            print(f"\n{range_name}:")
            print(f"  Average difficulty: {np.mean(diff_range):.4f}")
            print(f"  Min difficulty: {np.min(diff_range):.4f}")
            print(f"  Max difficulty: {np.max(diff_range):.4f}")
    
    print("\nQuestion Discriminations (IRT):")
    for range_name, disc_range in {
        'Easy (0-69)': discriminations[:70],
        'Medium (70-90)': discriminations[70:91],
        'Hard (91-99)': discriminations[91:]
    }.items():
        if len(disc_range) > 0:  # Only print if range is not empty
            print(f"\n{range_name}:")
            print(f"  Average discrimination: {np.mean(disc_range):.4f}")
            print(f"  Min discrimination: {np.min(disc_range):.4f}")
            print(f"  Max discrimination: {np.max(disc_range):.4f}")
    
    # 1PL IRT evaluation
    print("\n1PL (Rasch) IRT Results:")
    rasch_abilities, rasch_difficulties = fit_1pl_irt(matrix)
    
    print("\nModel Abilities (1PL IRT):")
    for i, ability in enumerate(rasch_abilities):
        print(f"Model_{i+1}: {ability:.4f}")
    
    print("\nQuestion Difficulties (1PL IRT):")
    rasch_difficulty_ranges = {
        'Easy (0-69)': rasch_difficulties[:70],
        'Medium (70-90)': rasch_difficulties[70:91],
        'Hard (91-99)': rasch_difficulties[91:]
    }
    
    for range_name, diff_range in rasch_difficulty_ranges.items():
        if len(diff_range) > 0:
            print(f"\n{range_name}:")
            print(f"  Average difficulty: {np.mean(diff_range):.4f}")
            print(f"  Min difficulty: {np.min(diff_range):.4f}")
            print(f"  Max difficulty: {np.max(diff_range):.4f}")
            print(f"  Std difficulty: {np.std(diff_range):.4f}")
    
    # Multidimensional IRT (tinyBenchmarks) evaluation
    print("\nMultidimensional IRT Results:")
    multi_abilities, multi_difficulties, multi_discriminations = fit_multidim_irt(matrix)
    
    print("\nModel Abilities (Multidimensional IRT):")
    for i, ability in enumerate(multi_abilities):
        print(f"Model_{i+1}: {ability:.4f}")
    
    print("\nQuestion Difficulties (Multidimensional IRT):")
    multi_difficulty_ranges = {
        'Easy (0-69)': multi_difficulties[:70],
        'Medium (70-90)': multi_difficulties[70:91],
        'Hard (91-99)': multi_difficulties[91:]
    }
    
    for range_name, diff_range in multi_difficulty_ranges.items():
        if len(diff_range) > 0:
            print(f"\n{range_name}:")
            print(f"  Average difficulty: {np.mean(diff_range):.4f}")
            print(f"  Min difficulty: {np.min(diff_range):.4f}")
            print(f"  Max difficulty: {np.max(diff_range):.4f}")
            print(f"  Std difficulty: {np.std(diff_range):.4f}")
    
    # Update ranking comparison to include all methods
    methods = {
        'RankLLM': {f"Model_{i+1}": score for i, score in enumerate(pi_m)},
        'Dataset-Weighted': model_scores,
        '1PL-IRT': {f"Model_{i+1}": score for i, score in enumerate(rasch_abilities)},
        '2PL-IRT': {f"Model_{i+1}": score for i, score in enumerate(abilities)},
        'Multi-IRT': {f"Model_{i+1}": score for i, score in enumerate(multi_abilities)}
    }
    
    print("\nRanking Comparison (All Methods):")
    for method_name, scores in methods.items():
        print(f"\n{method_name} Ranking:")
        for model, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            print(f"{model}: {score:.4f}")
    
    # Calculate correlations between different methods
    print("\nCorrelations between Methods:")
    methods_array = np.array([list(scores.values()) for scores in methods.values()])
    method_names = list(methods.keys())
    correlations = np.corrcoef(methods_array)
    
    for i in range(len(method_names)):
        for j in range(i+1, len(method_names)):
            print(f"{method_names[i]} vs {method_names[j]}: {correlations[i,j]:.4f}")
