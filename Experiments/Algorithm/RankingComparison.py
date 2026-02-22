import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from RankLLM import compute_stationary_distributions_bipartite, filter_questions, import_metabench
import os
from collections import Counter
import matplotlib.pyplot as plt
from pingouin import intraclass_corr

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

def get_rankings(scores):
    """Convert scores to rankings (1-based). 
    Higher score = better rank (rank 1 is the highest score)"""
    return stats.rankdata(-scores)  # negative to make higher scores = better rank

def calculate_accuracy_rankings(data):
    """Calculate rankings based on accuracy for questions and models."""
    # Question difficulty ranking (lower accuracy = more difficult = rank 1)
    question_accuracies = np.mean(data, axis=1)
    question_ranks = get_rankings(-question_accuracies)  # negative because lower accuracy = more difficult
    
    # Model performance ranking (higher accuracy = better = rank 1)
    model_accuracies = np.mean(data, axis=0)
    model_ranks = get_rankings(model_accuracies)
    
    return question_ranks, model_ranks, question_accuracies, model_accuracies

def calculate_kendalls_w(rankings_matrix):
    """
    Calculate Kendall's W (Coefficient of Concordance) for multiple rankings.
    
    Args:
        rankings_matrix: numpy array where each row represents a ranking method
                        and each column represents an item being ranked
    
    Returns:
        float: Kendall's W value between 0 (no agreement) and 1 (complete agreement)
    """
    n = rankings_matrix.shape[1]  # number of items being ranked
    m = rankings_matrix.shape[0]  # number of ranking methods
    
    # Calculate mean rank for each item
    mean_ranks = np.mean(rankings_matrix, axis=0)
    
    # Calculate sum of squared deviations
    S = np.sum((rankings_matrix.sum(axis=0) - np.mean(rankings_matrix.sum(axis=0))) ** 2)
    
    # Calculate maximum possible S
    max_S = (m ** 2 * (n ** 3 - n)) / 12
    
    # Calculate W
    W = S / max_S if max_S != 0 else 0
    
    return float(W)

def calculate_icc(rankings_matrix):
    """
    Calculate Intraclass Correlation Coefficient (ICC) for ranking agreement.
    Uses pingouin's implementation which provides ICC1 (absolute agreement), 
    ICC2 (consistency), and ICC3 (consistency, fixed effects).
    
    Args:
        rankings_matrix: numpy array where each row represents a ranking method
                        and each column represents an item being ranked
    
    Returns:
        dict: Dictionary containing different ICC metrics
    """
    # Prepare data for pingouin's ICC calculation
    # Create a long-format DataFrame with proper column names
    data = []
    for i in range(rankings_matrix.shape[1]):  # for each item
        for j in range(rankings_matrix.shape[0]):  # for each rater/method
            data.append({
                'targets': i,  # item number
                'raters': f'method_{j+1}',  # rater/method ID
                'ratings': rankings_matrix[j, i]  # the rank
            })
    df_long = pd.DataFrame(data)
    
    # Calculate ICC using pingouin
    icc = intraclass_corr(data=df_long, targets='targets', raters='raters', ratings='ratings')
    
    return {
        'ICC1': float(icc.loc[icc['Type'] == 'ICC1']['ICC'].iloc[0]),
        'ICC2': float(icc.loc[icc['Type'] == 'ICC2']['ICC'].iloc[0]),
        'ICC3': float(icc.loc[icc['Type'] == 'ICC3']['ICC'].iloc[0])
    }

def calculate_rbo(rank1, rank2, p=0.9):
    """
    Calculate Rank-Biased Overlap (RBO) between two rankings.
    RBO measures similarity between two rankings with position bias.
    
    Args:
        rank1, rank2: numpy arrays of rankings
        p: persistence parameter (default 0.9) - weight for agreement at different depths
        
    Returns:
        float: RBO score between 0 (completely different) and 1 (identical)
    """
    n = len(rank1)
    
    # Get indices sorted by rank
    idx1 = np.argsort(rank1)
    idx2 = np.argsort(rank2)
    
    # Calculate overlap at each depth
    overlap = 0
    weight_sum = 0
    for d in range(1, n + 1):
        # Calculate overlap at depth d
        set1 = set(idx1[:d])
        set2 = set(idx2[:d])
        agreement = len(set1.intersection(set2)) / d
        
        # Apply geometric weight
        weight = p ** (d - 1)
        overlap += agreement * weight
        weight_sum += weight
    
    # Normalize by sum of weights
    rbo = overlap / weight_sum if weight_sum > 0 else 0
    return float(rbo)

def calculate_rank_clusters(rankings_matrix, n_clusters=3, method='ward'):
    """
    Perform hierarchical clustering on rankings to identify groups of similarly ranked items.
    
    Args:
        rankings_matrix: numpy array where each row represents a ranking method
                        and each column represents an item being ranked
        n_clusters: number of clusters to identify
        method: linkage method for hierarchical clustering
        
    Returns:
        dict: Dictionary containing cluster assignments and statistics
    """
    # Perform hierarchical clustering
    Z = linkage(rankings_matrix.T, method=method)
    clusters = fcluster(Z, n_clusters, criterion='maxclust')
    
    # Calculate cluster statistics
    cluster_stats = {}
    for i in range(1, n_clusters + 1):
        cluster_indices = np.where(clusters == i)[0]
        if len(cluster_indices) > 0:
            cluster_ranks = rankings_matrix[:, cluster_indices]
            cluster_stats[f'cluster_{i}'] = {
                'size': len(cluster_indices),
                'mean_rank': float(np.mean(cluster_ranks)),
                'std_rank': float(np.std(cluster_ranks)),
                'min_rank': float(np.min(cluster_ranks)),
                'max_rank': float(np.max(cluster_ranks))
            }
    
    return {
        'cluster_assignments': clusters.tolist(),
        'cluster_statistics': cluster_stats
    }

def calculate_rank_metrics(rank1, rank2, is_model=False):
    """Calculate various metrics for ranking comparison"""
    # Absolute rank changes
    rank_changes = np.abs(rank1 - rank2)
    
    # Mean absolute rank change
    mean_rank_change = np.mean(rank_changes)
    median_rank_change = np.median(rank_changes)
    max_rank_change = np.max(rank_changes)
    
    # Calculate percentiles of rank changes
    if not is_model:
        percentiles = [25, 50, 75, 90, 95, 99]
        rank_change_percentiles = np.percentile(rank_changes, percentiles)
        
        # Calculate distribution of rank changes
        thresholds = [100, 500, 1000, 5000, 10000]
        rank_change_distribution = {}
        for threshold in thresholds:
            count = np.sum(rank_changes > threshold)
            rank_change_distribution[f"changes_over_{threshold}"] = int(count)
    else:
        # For models, use smaller thresholds due to small sample size
        percentiles = [25, 50, 75, 90]
        rank_change_percentiles = np.percentile(rank_changes, percentiles)
        
        # For models, count changes in smaller increments
        thresholds = [0, 1, 2, 3, 4, 5]
        rank_change_distribution = {}
        for threshold in thresholds:
            count = np.sum(rank_changes == threshold)
            rank_change_distribution[f"changes of {threshold}"] = int(count)
    
    # Kendall's Tau correlation
    kendall_tau = stats.kendalltau(rank1, rank2)
    
    # Calculate overlap between top-k items
    def calculate_overlap(ranks1, ranks2, k):
        # Ensure k is not larger than the number of items
        k = min(k, len(ranks1))
        top_k1 = set(np.argsort(ranks1)[:k])
        top_k2 = set(np.argsort(ranks2)[:k])
        overlap = len(top_k1.intersection(top_k2))
        return overlap / k if k > 0 else 0

    # Adjust k values based on whether we're dealing with models or questions
    k_values = [1, 3, 5, 10, 15, 20, 30] if is_model else [100, 500, 1000, 5000] # Adjusted k for questions
    
    overlap_scores = {
        f"top_{k}_overlap": calculate_overlap(rank1, rank2, k)
        for k in k_values
    }
    
    # Calculate average rank displacement for top-k items
    def calculate_avg_displacement(ranks1, ranks2, k):
         # Ensure k is not larger than the number of items
        k = min(k, len(ranks1))
        top_k_indices = np.argsort(ranks1)[:k]
        rank_diffs = np.abs([np.where(np.argsort(ranks2) == idx)[0][0] - i 
                            for i, idx in enumerate(top_k_indices)])
        return float(np.mean(rank_diffs))

    displacement_scores = {
        f"top_{k}_avg_displacement": calculate_avg_displacement(rank1, rank2, k)
        for k in k_values
    }
    
    # Add new metrics
    # Create rankings matrix for multiple ranking methods
    rankings_matrix = np.vstack([rank1, rank2])
    
    # Calculate Kendall's W
    kendalls_w = calculate_kendalls_w(rankings_matrix)
    
    # Calculate ICC metrics
    icc_metrics = calculate_icc(rankings_matrix)
    
    # Calculate RBO
    rbo_score = calculate_rbo(rank1, rank2)
    
    # Calculate clustering metrics
    clustering_results = calculate_rank_clusters(rankings_matrix)
    
    return {
        "rank_changes": rank_changes, # Return raw changes for plotting
        "mean_absolute_rank_change": mean_rank_change,
        "median_rank_change": median_rank_change,
        "max_rank_change": max_rank_change,
        "kendall_tau_correlation": kendall_tau.correlation,
        "kendall_tau_pvalue": kendall_tau.pvalue,
        "rank_change_percentiles": {
            f"percentile_{p}": float(v)
            for p, v in zip(percentiles, rank_change_percentiles)
        },
        "rank_change_distribution": rank_change_distribution,
        "overlap_scores": overlap_scores,
        "displacement_scores": displacement_scores,
        "kendalls_w": kendalls_w,
        "icc_metrics": icc_metrics,
        "rbo_score": rbo_score,
        "clustering_analysis": clustering_results
    }

# Helper function to get the threshold for top difficulty questions
def get_difficulty_threshold(scores, percentile=75):
    """Gets the score threshold for a given difficulty percentile (e.g., 75th percentile for top 25%)."""
    # We use percentile=75 because higher score means harder question
    if len(scores) == 0:
        return np.inf # Or handle appropriately
    return np.percentile(scores, percentile)

# Modified function to calculate both metrics
def calculate_model_weakness_metrics(model_answers, question_scores, top_difficulty_threshold):
    """
    Calculate model weakness metrics:
    1. Average RankLLM difficulty score of incorrectly answered questions.
    2. Percentage of incorrect answers falling above the top difficulty threshold.
    """
    incorrect_indices = np.where(model_answers == 0)[0]
    num_incorrect = len(incorrect_indices)

    if num_incorrect == 0:
        return 0.0, 0.0  # Model answered all questions correctly

    incorrect_scores = question_scores[incorrect_indices]
    avg_score_incorrect = np.mean(incorrect_scores)

    # Calculate percentage of errors above the threshold
    num_errors_in_top_difficulty = np.sum(incorrect_scores >= top_difficulty_threshold)
    pct_errors_in_top = (num_errors_in_top_difficulty / num_incorrect) * 100 if num_incorrect > 0 else 0.0

    return float(avg_score_incorrect), float(pct_errors_in_top)

def calculate_windowed_rank_metrics(ranks_acc, ranks_llm, window_size, num_items):
    """
    Calculate windowed rank comparison metrics for models, including displacement and Kendall's Tau.
    Compares ranks_llm to ranks_acc within windows defined by ranks_acc.
    """
    window_metrics_list = []
    for i in range(0, num_items, window_size):
        window_start_rank_acc = i + 1
        window_end_rank_acc = min(i + window_size, num_items)

        # Find indices of models whose accuracy rank falls into the current window
        model_indices_in_window = np.where(
            (ranks_acc >= window_start_rank_acc) & (ranks_acc <= window_end_rank_acc)
        )[0]

        if len(model_indices_in_window) == 0:
            # Append a placeholder if no models fall into this window,
            # or simply skip if preferred. For completeness, let's add a placeholder.
            window_metrics_list.append({
                "window": f"{window_start_rank_acc}-{window_end_rank_acc}",
                "num_models_in_window": 0,
                "mean_displacement": np.nan,
                "median_displacement": np.nan,
                "std_displacement": np.nan,
                "max_displacement": np.nan,
                "kendall_tau_correlation": np.nan,
                "kendall_tau_pvalue": np.nan
            })
            continue

        # Get the ranks for these models
        acc_ranks_in_window = ranks_acc[model_indices_in_window]
        llm_ranks_in_window = ranks_llm[model_indices_in_window]

        # Calculate displacements: |RankLLM_rank - Accuracy_rank|
        displacements = np.abs(llm_ranks_in_window - acc_ranks_in_window)

        mean_displacement = np.mean(displacements)
        median_displacement = np.median(displacements)
        std_displacement = np.std(displacements)
        max_displacement = np.max(displacements) if len(displacements) > 0 else np.nan

        # Calculate local Kendall's Tau if enough models in window
        kendall_tau_corr = np.nan
        kendall_tau_p = np.nan
        if len(model_indices_in_window) >= 2:
            tau_result = stats.kendalltau(acc_ranks_in_window, llm_ranks_in_window)
            kendall_tau_corr = tau_result.correlation
            kendall_tau_p = tau_result.pvalue

        window_metrics_list.append({
            "window": f"{window_start_rank_acc}-{window_end_rank_acc}",
            "num_models_in_window": len(model_indices_in_window),
            "mean_displacement": float(mean_displacement),
            "median_displacement": float(median_displacement),
            "std_displacement": float(std_displacement),
            "max_displacement": float(max_displacement),
            "kendall_tau_correlation": float(kendall_tau_corr),
            "kendall_tau_pvalue": float(kendall_tau_p)
        })
    return window_metrics_list

def plot_rank_difference_histogram(rank_changes, output_dir):
    """Plots and saves a histogram of the rank differences."""
    plt.figure(figsize=(10, 6))
    plt.hist(rank_changes, bins=100, log=True, color='#0068A8', alpha=0.8)
    plt.xlabel('Absolute Rank Difference', fontsize=15)
    plt.ylabel('Number of Questions (Log Scale)', fontsize=15)
    plt.grid(True, axis='y')
    plt.margins(x=0.02)
    plt.tight_layout()
    output_path = os.path.join(output_dir, "question_rank_difference.pdf")
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"\nHistogram of question rank differences saved to: {output_path}")

def plot_model_rank_difference_histogram(rank_changes, output_dir, num_models):
    """Plots and saves a histogram of the model rank differences."""
    plt.figure(figsize=(8, 5))
    max_change = np.max(rank_changes)
    max_change = max(max_change, 0)
    bins = np.arange(0, max_change + 2) - 0.5
    plt.hist(rank_changes, bins=bins, align='mid', color='#0068A8', alpha=0.8)
    plt.xlabel('Absolute Rank Difference', fontsize=15)
    plt.ylabel('Number of Models', fontsize=15)
    plt.xticks(np.arange(0, max_change + 1))
    plt.grid(True, axis='y')
    plt.margins(x=0.02)
    plt.tight_layout()
    output_path = os.path.join(output_dir, "model_rank_difference.pdf")
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Histogram of model rank differences saved to: {output_path}")

def plot_model_weakness_scatter(model_rankings_data, output_dir):
    """Plots a scatter plot of model weakness metrics."""
    if not model_rankings_data:
        print("No model data to plot for weakness scatter.")
        return

    avg_diff_scores = [m['avg_difficulty_score_incorrect'] for m in model_rankings_data]
    pct_top_errors = [m['pct_errors_in_top25_difficulty'] for m in model_rankings_data]
    rank_changes = [m['rank_change'] for m in model_rankings_data]

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(avg_diff_scores, pct_top_errors, 
                         c=rank_changes, cmap='RdYlBu_r', 
                         s=100, alpha=0.8)
    
    plt.xlabel('Average RankLLM Difficulty Score of Incorrect Answers', fontsize=15)
    plt.ylabel('% Errors in Top 25% Difficulty Questions', fontsize=15)
    plt.grid(True, axis='both')
    
    # Add a colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('Absolute Rank Change', fontsize=15)
    
    plt.margins(x=0.02)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, "model_weakness_scatter.pdf")
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Model weakness scatter plot saved to: {output_path}")

def plot_windowed_metrics_trends(windowed_metrics, window_size, output_dir):
    """Creates line plots showing the trends of displacement metrics across windows."""
    windows = [m['window'] for m in windowed_metrics]
    mean_displacements = [m['mean_displacement'] for m in windowed_metrics]
    max_displacements = [m['max_displacement'] for m in windowed_metrics]
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()
    
    # Plot mean displacement
    line1 = ax1.plot(range(len(windows)), mean_displacements, '-o', 
                     color='#0068A8', label='Mean Displacement', alpha=0.8)
    ax1.set_xlabel('Rank Windows', fontsize=15)
    ax1.set_ylabel('Mean Displacement', color='#0068A8', fontsize=15)
    ax1.tick_params(axis='y', labelcolor='#0068A8')
    
    # Plot max displacement
    line2 = ax2.plot(range(len(windows)), max_displacements, '-o', 
                     color='#88C2F1', label='Max Displacement', alpha=0.8)
    ax2.set_ylabel('Max Displacement', color='#88C2F1', fontsize=15)
    ax2.tick_params(axis='y', labelcolor='#88C2F1')
    
    # Set x-axis ticks with rotated labels
    ax1.set_xticks(range(len(windows)))
    ax1.set_xticklabels(windows, rotation=45, ha='right', rotation_mode='anchor')
    
    # Add legend with adjusted position
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', bbox_to_anchor=(0.02, 0.98), fontsize=15)
    
    plt.grid(True, axis='y')
    plt.margins(x=0.02)
    # Adjust bottom margin to prevent label cutoff
    plt.subplots_adjust(bottom=0.2)
    
    output_path = os.path.join(output_dir, f"rank_displacement_trends_w{window_size}.pdf")
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Rank displacement trends plot (window size {window_size}) saved to: {output_path}")

def calculate_combined_correlation(ranks1, ranks2, window_size):
    """
    Calculate a combined correlation metric that considers both global correlation
    and local displacements within windows.
    
    Args:
        ranks1, ranks2: numpy arrays of rankings
        window_size: size of windows for local analysis
        
    Returns:
        float: Combined correlation score between -1 and 1
    """
    n = len(ranks1)
    
    # Calculate global Kendall's Tau
    global_tau = stats.kendalltau(ranks1, ranks2).correlation
    
    # Calculate local displacement penalties
    total_local_penalty = 0
    num_windows = 0
    
    for i in range(0, n, window_size):
        window_end = min(i + window_size, n)
        window_indices = np.arange(i, window_end)
        
        if len(window_indices) < 2:  # Skip windows too small for meaningful analysis
            continue
            
        # Get ranks in this window based on ranks1
        window_items = np.argsort(ranks1[window_indices])
        
        # Calculate average displacement in ranks2 for these items
        original_positions = np.arange(len(window_items))
        new_positions = np.argsort(ranks2[window_indices][window_items])
        
        # Calculate mean absolute displacement within window
        local_displacements = np.abs(original_positions - new_positions)
        avg_local_displacement = np.mean(local_displacements)
        
        # Normalize by window size
        normalized_displacement = avg_local_displacement / (window_size - 1) if window_size > 1 else 0
        total_local_penalty += normalized_displacement
        num_windows += 1
    
    # Calculate average normalized local penalty
    avg_local_penalty = total_local_penalty / num_windows if num_windows > 0 else 0
    
    # Combine global correlation with local penalty
    # The final score will be in [-1, 1] where:
    # 1 means perfect correlation with no local displacements
    # -1 means perfect negative correlation
    combined_score = global_tau * (1 - avg_local_penalty)
    
    return float(combined_score)

def compare_rankings():
    # Import data using the existing function from RankLLM
    data, model_names = import_metabench()
    
    # Calculate accuracy-based rankings
    accuracy_q_ranks, accuracy_m_ranks, q_accuracies, m_accuracies = calculate_accuracy_rankings(data)
    
    # Calculate RankLLM scores and convert to rankings
    all_correct_questions, all_incorrect_questions, filtered_data, _, _ = filter_questions(data)
    pi_Q, pi_M = compute_stationary_distributions_bipartite(filtered_data)
    
    # Get indices of questions used in RankLLM (excluding all correct/incorrect)
    remaining_indices = np.setdiff1d(np.arange(data.shape[0]), 
                                   np.concatenate((all_correct_questions, all_incorrect_questions)))
    
    # Extend RankLLM scores to include all questions
    rankllm_scores = np.zeros(data.shape[0])
    rankllm_scores[remaining_indices] = pi_Q
    rankllm_scores[all_correct_questions] = -20  # min_score (easiest)
    rankllm_scores[all_incorrect_questions] = 120  # max_score (hardest)
    
    # Convert scores to rankings
    rankllm_q_ranks = get_rankings(rankllm_scores)  # higher score = harder = rank 1
    rankllm_m_ranks = get_rankings(pi_M)  # higher score = better = rank 1
    
    # Calculate comprehensive ranking metrics
    question_metrics = calculate_rank_metrics(rankllm_q_ranks, accuracy_q_ranks, is_model=False)
    model_metrics = calculate_rank_metrics(rankllm_m_ranks, accuracy_m_ranks, is_model=True)
    
    # Calculate combined correlation metrics with different window sizes
    window_sizes_to_test = [3, 5, 10]  # Define window sizes to analyze
    combined_correlations = {}
    for w_size in window_sizes_to_test:
        # For models
        combined_corr_models = calculate_combined_correlation(
            rankllm_m_ranks, accuracy_m_ranks, window_size=w_size
        )
        # For questions
        combined_corr_questions = calculate_combined_correlation(
            rankllm_q_ranks, accuracy_q_ranks, window_size=w_size
        )
        combined_correlations[w_size] = {
            'models': combined_corr_models,
            'questions': combined_corr_questions
        }

    # Calculate windowed displacement metrics for models
    num_models = len(model_names)
    window_sizes_to_test = [1,3, 5, 10] # Define window sizes to analyze
    all_windowed_model_metrics = {}
    for w_size in window_sizes_to_test:
        windowed_metrics = calculate_windowed_rank_metrics(
            accuracy_m_ranks,  # Original ranks (r_acc)
            rankllm_m_ranks,   # New ranks (r_llm)
            window_size=w_size,
            num_items=num_models
        )
        all_windowed_model_metrics[f"window_size_{w_size}"] = windowed_metrics
        
    # Determine the difficulty threshold for top 25% hardest questions
    top_25_percentile_threshold = get_difficulty_threshold(rankllm_scores, 75)
    print(f"\nRankLLM Difficulty Threshold for Top 25% Hardest Questions: {top_25_percentile_threshold:.2f}")
    
    # Create output directory
    output_dir = "Experiments/Algorithm/acc_comparison_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save detailed rankings for both methods, including model weakness metric
    question_rankings = []
    q_rank_changes = question_metrics['rank_changes']
    for idx in range(len(rankllm_scores)):
        question_rankings.append({
            "question_id": idx,
            "rankllm_rank": int(rankllm_q_ranks[idx]),
            "accuracy_rank": int(accuracy_q_ranks[idx]),
            "rank_change": int(q_rank_changes[idx]),
            "accuracy_score": float(q_accuracies[idx]),
            "rankllm_score": float(rankllm_scores[idx]),
            "category": "mixed" if idx in remaining_indices else 
                       "all_correct" if idx in all_correct_questions else 
                       "all_incorrect"
        })
    
    model_rankings = []
    m_rank_changes = model_metrics['rank_changes']
    for idx, model_name in enumerate(model_names):
        model_answers = data[:, idx] # Get answers for this model
        avg_difficulty_incorrect, pct_errors_top25 = calculate_model_weakness_metrics(
            model_answers, rankllm_scores, top_25_percentile_threshold
        )
        model_rankings.append({
            "model_name": model_name,
            "rankllm_rank": int(rankllm_m_ranks[idx]),
            "accuracy_rank": int(accuracy_m_ranks[idx]),
            "rank_change": int(m_rank_changes[idx]),
            "avg_difficulty_score_incorrect": avg_difficulty_incorrect,
            "pct_errors_in_top25_difficulty": pct_errors_top25,
            "accuracy_score": float(m_accuracies[idx]),
            "rankllm_score": float(pi_M[idx])
        })
    
    # Sort rankings
    question_rankings.sort(key=lambda x: x["rank_change"], reverse=True)
    model_rankings_sorted_for_json = sorted(model_rankings, key=lambda x: x["rank_change"], reverse=True)
    
    # --- Plotting --- 
    plot_rank_difference_histogram(question_metrics['rank_changes'], output_dir)
    plot_model_rank_difference_histogram(model_metrics['rank_changes'], output_dir, len(model_names))
    plot_model_weakness_scatter(model_rankings, output_dir)
    
    # Plot windowed metrics trends for each window size
    for w_size, metrics in all_windowed_model_metrics.items():
        window_size = int(w_size.split('_')[-1])
        plot_windowed_metrics_trends(metrics, window_size, output_dir)
    # --- End Plotting ---
    
    # Prepare results for JSON
    results = {
        "question_ranking_metrics": {k: v for k, v in question_metrics.items() if k != 'rank_changes'},
        "model_ranking_metrics": {
            **{k: v for k, v in model_metrics.items() if k != 'rank_changes'},
            "windowed_rank_metrics": all_windowed_model_metrics
        },
        "statistics": {
            "total_questions": len(rankllm_scores),
            "questions_all_correct": len(all_correct_questions),
            "questions_all_incorrect": len(all_incorrect_questions),
            "questions_with_mixed_results": len(remaining_indices),
            "total_models": len(model_names)
        },
        "combined_correlations": {
            str(w_size): {
                'models': metrics['models'],
                'questions': metrics['questions']
            }
            for w_size, metrics in combined_correlations.items()
        }
    }
    
    # Save results to files
    with open(f"{output_dir}/ranking_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    
    with open(f"{output_dir}/question_rankings_comparison.json", "w") as f:
        json.dump(question_rankings, f, indent=2)
        
    with open(f"{output_dir}/model_rankings_comparison.json", "w") as f:
        json.dump(model_rankings_sorted_for_json, f, indent=2)
    
    # Print summary
    print("\nRanking Comparison Metrics:")
    
    print("\nQuestion Rankings:")
    print(f"Mean Absolute Rank Change: {question_metrics['mean_absolute_rank_change']:.2f}")
    print(f"Median Rank Change: {question_metrics['median_rank_change']:.2f}")
    print(f"Max Rank Change: {question_metrics['max_rank_change']:.2f}")
    print(f"Kendall's Tau: {question_metrics['kendall_tau_correlation']:.4f} (p={question_metrics['kendall_tau_pvalue']:.4e})")
    print(f"Kendall's W: {question_metrics['kendalls_w']:.4f}")
    print(f"Rank-Biased Overlap: {question_metrics['rbo_score']:.4f}")
    
    print("\nICC Metrics (Questions):")
    for icc_type, value in question_metrics['icc_metrics'].items():
        print(f"{icc_type}: {value:.4f}")
    
    print("\nClustering Analysis (Questions):")
    for cluster_id, stats in question_metrics['clustering_analysis']['cluster_statistics'].items():
        print(f"\n{cluster_id}:")
        print(f"  Size: {stats['size']} questions")
        print(f"  Mean Rank: {stats['mean_rank']:.2f}")
        print(f"  Std Rank: {stats['std_rank']:.2f}")
        print(f"  Rank Range: {stats['min_rank']:.0f} - {stats['max_rank']:.0f}")
    
    print("\nRank Change Distribution (Questions):")
    for threshold, count in question_metrics['rank_change_distribution'].items():
        print(f"{threshold}: {count} questions")
    
    print("\nTop-k Overlap Scores (Questions):")
    for k, score in question_metrics['overlap_scores'].items():
        print(f"{k}: {score:.4f}")
        
    print("\nTop-k Average Displacement (Questions):")
    for k, score in question_metrics['displacement_scores'].items():
        print(f"{k}: {score:.2f}")
    
    print("\nModel Rankings:")
    print(f"Mean Absolute Rank Change: {model_metrics['mean_absolute_rank_change']:.2f}")
    print(f"Median Rank Change: {model_metrics['median_rank_change']:.2f}")
    print(f"Max Rank Change: {model_metrics['max_rank_change']:.2f}")
    print(f"Kendall's Tau: {model_metrics['kendall_tau_correlation']:.4f} (p={model_metrics['kendall_tau_pvalue']:.4e})")
    print(f"Kendall's W: {model_metrics['kendalls_w']:.4f}")
    print(f"Rank-Biased Overlap: {model_metrics['rbo_score']:.4f}")
    
    print("\nICC Metrics (Models):")
    for icc_type, value in model_metrics['icc_metrics'].items():
        print(f"{icc_type}: {value:.4f}")
    
    print("\nClustering Analysis (Models):")
    for cluster_id, stats in model_metrics['clustering_analysis']['cluster_statistics'].items():
        print(f"\n{cluster_id}:")
        print(f"  Size: {stats['size']} models")
        print(f"  Mean Rank: {stats['mean_rank']:.2f}")
        print(f"  Std Rank: {stats['std_rank']:.2f}")
        print(f"  Rank Range: {stats['min_rank']:.0f} - {stats['max_rank']:.0f}")
    
    print("\nRank Change Distribution (Models):")
    for threshold, count in model_metrics['rank_change_distribution'].items():
        percent = (count / len(model_rankings)) * 100
        print(f"{threshold}: {count} models ({percent:.1f}%)")
    
    print("\nTop-k Average Displacement Change (Models):")
    for k, score in model_metrics['displacement_scores'].items():
        print(f"{k}: {score:.2f}")
    
    print("\nWindowed Rank Metrics (Models, based on Accuracy Rank windows):")
    if "windowed_rank_metrics" in results["model_ranking_metrics"]:
        for w_size_key, metrics_list in results["model_ranking_metrics"]["windowed_rank_metrics"].items():
            window_size_val = w_size_key.split('_')[-1]
            print(f"  Window Size: {window_size_val} models")
            for metric_item in metrics_list:
                if metric_item['num_models_in_window'] > 0:
                    # Format Kendall's Tau, handling potential NaN
                    tau_str = f"Tau={metric_item['kendall_tau_correlation']:.2f}" \
                              if not np.isnan(metric_item['kendall_tau_correlation']) else "Tau=N/A"
                    p_str = f"p={metric_item['kendall_tau_pvalue']:.2e}" \
                            if not np.isnan(metric_item['kendall_tau_pvalue']) else "p=N/A"
                    print(f"    Window {metric_item['window']} ({metric_item['num_models_in_window']} models): "
                          f"MeanΔ={metric_item['mean_displacement']:.2f}, "
                          f"MedianΔ={metric_item['median_displacement']:.2f}, "
                          f"StdΔ={metric_item['std_displacement']:.2f}, "
                          f"MaxΔ={metric_item['max_displacement']:.2f}, "
                          f"{tau_str} ({p_str})")
                else:
                    print(f"    Window {metric_item['window']} ({metric_item['num_models_in_window']} models): No models in this accuracy rank window.")

    print("\nTop Models with Largest Rank Changes:")
    models_sorted_by_change = sorted(model_rankings, key=lambda x: x["rank_change"], reverse=True)
    for model in models_sorted_by_change[:5]:
        print(f"Model: {model['model_name']}")
        print(f"  RankLLM Rank: {model['rankllm_rank']} / {len(model_rankings)}")
        print(f"  Accuracy Rank: {model['accuracy_rank']} / {len(model_rankings)}")
        print(f"  Rank Change: {model['rank_change']}")
        print(f"  Avg Difficulty Score of Incorrect Answers: {model['avg_difficulty_score_incorrect']:.2f}")
        print(f"  % Errors in Top 25% Difficulty Questions: {model['pct_errors_in_top25_difficulty']:.1f}%")
        print(f"  Accuracy Score: {model['accuracy_score']:.4f}")
        print(f"  RankLLM Score: {model['rankllm_score']:.4f}")
        print()
    
    print("\nDataset Statistics:")
    print(f"Total Questions: {results['statistics']['total_questions']}")
    print(f"Questions All Correct: {results['statistics']['questions_all_correct']}")
    print(f"Questions All Incorrect: {results['statistics']['questions_all_incorrect']}")
    print(f"Questions with Mixed Results: {results['statistics']['questions_with_mixed_results']}")
    print(f"Total Models: {results['statistics']['total_models']}")

    print("\nCombined Correlation Metrics (considering local displacements):")
    for window_size, metrics in combined_correlations.items():
        print(f"\nWindow Size: {window_size}")
        print(f"  Models: {metrics['models']:.4f}")
        print(f"  Questions: {metrics['questions']:.4f}")

if __name__ == "__main__":
    compare_rankings() 