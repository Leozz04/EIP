import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def plot_score_distribution(file_path):
    # Load the data
    data = pd.read_excel(file_path, sheet_name='Question_Scores')

    # Define bins for the score ranges (25 bins)
    bins = np.linspace(data['Score'].min(), data['Score'].max(), 50)

    # Group data by benchmark and count questions in each bin
    benchmarks = data['benchmark'].unique()
    benchmark_colors = plt.cm.tab20.colors[:len(benchmarks)]  # Color palette for benchmarks

    binned_data = {}
    for benchmark in benchmarks:
        scores = data[data['benchmark'] == benchmark]['Score']
        binned_data[benchmark], _ = np.histogram(scores, bins=bins)

    # Prepare the bar plot
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    width = bins[1] - bins[0]

    plt.figure(figsize=(12, 8))

    bottom = np.zeros(len(bin_centers))
    for i, benchmark in enumerate(benchmarks):
        plt.bar(bin_centers, binned_data[benchmark], width=width, label=benchmark, color=benchmark_colors[i], bottom=bottom)
        bottom += binned_data[benchmark]

    # Add labels and legend
    plt.xlabel('Score Range', fontsize=14)
    plt.ylabel('Number of Questions', fontsize=14)
    plt.title('Score Distribution by Benchmark', fontsize=16)
    plt.legend(title='Benchmark', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Show the plot
    plt.tight_layout()
    plt.show()

def plot_score_distribution_as_area(file_path):
    # Load the data
    data = pd.read_excel(file_path, sheet_name='Question_Scores')

    # Define bins for the score ranges (50 bins)
    bins = np.linspace(data['Score'].min(), data['Score'].max(), 50)

    # Group data by benchmark and count questions in each bin
    benchmarks = data['benchmark'].unique()
    benchmark_colors = plt.cm.tab20.colors[:len(benchmarks)]  # Color palette for benchmarks

    binned_data = {}
    for benchmark in benchmarks:
        scores = data[data['benchmark'] == benchmark]['Score']
        binned_data[benchmark], _ = np.histogram(scores, bins=bins)

    # Prepare the data for stackplot
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    stacked_data = np.array([binned_data[benchmark] for benchmark in benchmarks])

    # Normalize to calculate percentages
    total_questions = stacked_data.sum(axis=0)
    stacked_data_normalized = stacked_data / total_questions

    # Plot the stackplot
    plt.figure(figsize=(12, 8))
    plt.stackplot(bin_centers, stacked_data_normalized, labels=benchmarks, colors=benchmark_colors, alpha=0.8)

    # Add labels, legend, and grid
    plt.xlabel('Score Range', fontsize=14)
    plt.ylabel('Percentage (%)', fontsize=14)
    plt.title('Benchmark Difficulty Distribution (Normalized)', fontsize=16)
    plt.legend(title='Benchmark', fontsize=12, loc='upper right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Show the plot
    plt.tight_layout()
    plt.show()

def plot_score_distribution_with_kde(file_path):
    # Load the data
    data = pd.read_excel(file_path, sheet_name='Question_Scores')

    # Initialize the plot
    plt.figure(figsize=(12, 8))

    # Plot KDE for each benchmark with normalization
    benchmarks = data['benchmark'].unique()
    benchmarks = [b for b in data['benchmark'].unique() if b != 'GSM8K']
    benchmark_colors = sns.color_palette('tab10', len(benchmarks))

    for i, benchmark in enumerate(benchmarks):
        subset = data[data['benchmark'] == benchmark]['Score']
        sns.kdeplot(
            subset,
            label=benchmark,
            color=benchmark_colors[i],
            fill=True,
            alpha=0.5,
            bw_adjust=1.0,
            common_norm=False  # Ensure each benchmark is normalized independently
        )

    # Add labels, legend, and grid
    plt.xlabel('Score', fontsize=14)
    plt.ylabel('Density (Normalized)', fontsize=14)
    plt.title('Normalized Score Distribution by Benchmark (KDE)', fontsize=16)
    plt.legend(title='Benchmark', fontsize=12, loc='upper right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Show the plot
    plt.tight_layout()
    plt.show()

# Use the function with the uploaded file
file_path = r"/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/graph/RankLLM_results.xlsx"
plot_score_distribution_with_kde(file_path)
