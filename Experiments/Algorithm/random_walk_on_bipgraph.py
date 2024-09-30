import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


def compute_stationary_distributions(A, pi_model_init=None, max_iter=1000, tol=1e-8, damping_factor=None):
    """
    Computes the stationary probability distributions for models and questions
    in a bipartite graph based on the corrected definitions.

    Parameters
    ----------
    A : numpy.ndarray
        Binary adjacency matrix of size (|M| x |Q|), where |M| is the number of models
        and |Q| is the number of questions.
        A[i, j] = 1 if model i answered question j incorrectly (edge from model to question).
        A[i, j] = 0 if model i answered question j correctly (no edge from model to question).

    pi_model_init : numpy.ndarray, optional
        Initial probability distribution for models, shape (|M|,).
        If None, a uniform distribution is used. Must sum to 1 if provided.

    max_iter : int, optional
        Maximum number of iterations for the iterative convergence process.

    tol : float, optional
        Tolerance for convergence. The iterative process stops when the L1 norm
        of the change in pi_model is below this threshold.

    damping_factor : float, optional
        If provided, applies a damping factor to ensure aperiodicity and irreducibility.
        Should be between 0 and 1. Default is None, meaning no damping is applied.

    Returns
    -------
    pi_model : numpy.ndarray
        Stationary probability distribution over models, shape (|M|,).

    pi_question : numpy.ndarray
        Stationary probability distribution over questions, shape (|Q|,).

    Raises
    ------
    ValueError
        If the input matrix A is not binary, contains sink nodes (rows or columns with all zeros),
        or if normalization would involve division by zero.

    Example
    -------
    """

    # Validate input matrix A
    if not isinstance(A, np.ndarray):
        raise TypeError("Matrix A must be a numpy.ndarray.")

    if A.ndim != 2:
        raise ValueError("Matrix A must be two-dimensional (|M| x |Q|).")

    num_models, num_questions = A.shape

    # Ensure A is binary
    if not np.array_equal(A, A.astype(bool)):
        raise ValueError("Matrix A must be binary (containing only 0s and 1s).")

    # Check for sink nodes in models: each model must have at least one outgoing edge (either correct or incorrect)
    if np.all(A == 1, axis=1).any():
        raise ValueError("At least one model answered all questions incorrectly, leading to a sink node.")

    # Check for sink nodes in questions: each question must have at least one incoming edge (either correct or incorrect)
    if np.all(A == 1, axis=0).all():
        raise ValueError("At least one question was answered incorrectly by all models, leading to a sink node.")

    # Compute the complement matrix J - A
    J = np.ones_like(A)

    J_minus_A = J - A  # Represents correct answers (edges from questions to models in the transposed matrix)
    J_minus_A_T = J_minus_A.T  # Transpose to get edges from questions to models
    # Normalize matrices
    # For transitions from models to questions (incorrect answers)
    col_sums_A = A.sum(axis=0)
    if np.any(col_sums_A == 0):
        raise ValueError("At least one question was not answered incorrectly by any model.")
    norm_A = A / A.sum(axis=0, keepdims=True)  # Normalize rows
     # Normalize rows
    print(norm_A) # Shape: (|M| x |Q|)
    # For transitions from questions to models (correct answers)

    norm_J_minus_A_T = (J_minus_A_T) / (J_minus_A_T.sum(axis=0, keepdims=True))   # Shape: (|Q| x |M|)
    print(norm_J_minus_A_T)
    # Apply damping factor if provided
    if damping_factor is not None:
        if not (0 < damping_factor < 1):
            raise ValueError("Damping factor must be between 0 and 1.")

        # For norm_A
        E_A = np.ones_like(norm_A) / num_questions  # Uniform teleportation to questions
        norm_A = damping_factor * norm_A + (1 - damping_factor) * E_A

        # For norm_J_minus_A_T
        E_J_A_T = np.ones_like(norm_J_minus_A_T) / num_models  # Uniform teleportation to models
        norm_J_minus_A_T = damping_factor * norm_J_minus_A_T + (1 - damping_factor) * E_J_A_T
    print("norm_A", norm_A.shape)
    print("norm_J_minus_A_T", norm_J_minus_A_T.shape)
    # Initialize pi_model
    if pi_model_init is None:
        pi_model = np.full((num_models,), 1.0 / num_models)
    else:
        pi_model = np.array(pi_model_init, dtype=float)
        if pi_model.shape != (num_models,):
            raise ValueError(f"pi_model_init must be of shape ({num_models},), but got {pi_model.shape}.")
        if pi_model.sum() == 0:
            raise ValueError("Initial pi_model distribution sums to zero.")
        pi_model /= pi_model.sum()  # Normalize to ensure sum(pi_model) = 1
    # Iterative process to compute pi_model and pi_question
    for iteration in range(max_iter):
        print(f"Iteration {iteration + 1}")
        pi_model_new = norm_A @ (norm_J_minus_A_T @ pi_model)  # Shape: (|M|,)

        delta = np.linalg.norm(pi_model_new - pi_model, ord=1)
        print("delta:", delta)

        if delta < tol:
            pi_model = pi_model_new
            print(f"Converged after {iteration + 1} iterations.")
            break
        pi_model = pi_model_new
    else:
        print("Warning: Maximum iterations reached without convergence.")
    pi_question = norm_J_minus_A_T @ pi_model
    print("pi_question", pi_question.shape)
    return pi_model, pi_question

def import_metabench():
    file_path = "/Users/Leo/Documents/GitHub/Benchmarks/repo/stat/ML iteration/MAIN_0909_MMLU-Pro_BBH.json"
    df = pd.read_json(file_path, lines=True)

    # 提取模型的名称（假设模型名称是从第六列开始）
    model_columns = df.columns[5:]

    # 将所有 "null" 值替换为 NaN，并将数据类型转换为浮点数
    df[model_columns] = df[model_columns].replace("null", np.nan).astype(float)

    # 填充 NaN 值为 0，假设这些模型在这些题目上没有任何回答
    df[model_columns] = df[model_columns].fillna(0)

    # 指定要剔除的模型名称
    models_to_exclude = ['Llama-3-70B-Instruct', 'Llama-3.1-8B-Instruct', 'Mistral-Nemo-Instruct-2407',
                         'Phi-3-small-128k-instruct', 'Phi-3.5-mini-instruct', 'Qwen2-72B-Instruct',
                         'Qwen2-Math-72B-Instruct']  # 在此处填写要剔除的模型名称

    # 从模型列表中移除这些模型
    filtered_model_columns = [model for model in model_columns if model not in models_to_exclude]

    # 选择被过滤后的模型列，作为数据源
    filtered_data = df[filtered_model_columns]

    # 将 DataFrame 转换为 NumPy 数组
    data = filtered_data.to_numpy()
    return data,filtered_model_columns





def filter_questions(data, assign_scores=True):
    all_correct_questions = np.where(np.all(data == 1, axis=1))[0]
    all_incorrect_questions = np.where(np.all(data == 0, axis=1))[0]
    remaining_indices = np.setdiff1d(np.arange(data.shape[0]), np.concatenate((all_correct_questions, all_incorrect_questions)))
    filtered_data = data[remaining_indices]
    correct_scores = None
    incorrect_scores = None
    if assign_scores:
        correct_scores = np.zeros_like(all_correct_questions, dtype=float)
        incorrect_scores = np.full_like(all_incorrect_questions, np.nan, dtype=float)  # Set to NaN for now
    return all_correct_questions, all_incorrect_questions, filtered_data, correct_scores, incorrect_scores

def plot_question_score_distribution(pi_question):
    plt.figure(figsize=(10, 6))
    plt.hist(pi_question, bins=20, edgecolor='black')
    plt.title('Distribution of Question Scores')
    plt.xlabel('Score')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.show()
def plot_model_rank_by_performance(sorted_model):
    plt.figure(figsize=(12, 8))
    model_ids = list(sorted_model.keys())
    performances = list(sorted_model.values())
    plt.barh(model_ids, performances, color='skyblue')
    plt.xlabel('Performance')
    plt.ylabel('Model ID')
    plt.title('Model Rank by Performance')
    plt.gca().invert_yaxis()  # Highest performance at the top
    plt.grid(True)
    plt.show()

def plot_question_score_distribution_semi_log(pi_question):
    plt.figure(figsize=(10, 6))
    # Here, we use the semilogy function from matplotlib to make the y-axis logarithmic.
    plt.hist(pi_question, bins=20, edgecolor='black', log=True)
    plt.title('Semi-Logarithmic Distribution of Question Scores')
    plt.xlabel('Score')
    plt.ylabel('Log Frequency')  # Updating the label to reflect the logarithmic scale
    plt.grid(True)
    plt.show()
def plot_question_score_distribution_log_from_dict(sorted_question):
    # Extract scores from the dictionary
    scores = list(sorted_question.values())

    # Calculate histogram data
    counts, bin_edges = np.histogram(scores, bins=20)

    # Shift bin edges to bin centers for plotting
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Handle zeros in counts for log transformation
    counts = counts.astype(float)
    counts[counts == 0] = np.nan  # Replace 0 with NaN to avoid log(0)

    # Apply log transformation to counts and bin_centers
    log_counts = np.log(counts)
    log_scores = np.log(bin_centers)

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(log_scores, log_counts, marker='o', linestyle='-')  # Using line plot with markers
    plt.title('Log-Log Distribution of Sorted Question Scores')
    plt.xlabel('Log of Score')
    plt.ylabel('Log of Frequency')
    plt.grid(True)
    plt.show()


# Example Usage
# Example Usage
if __name__ == "__main__":
    data, model_name = import_metabench()
    all_correct_questions, all_incorrect_questions, filtered_data, correct_scores, incorrect_scores = filter_questions(data)
    print(len(all_correct_questions))
    print(len(all_incorrect_questions))
    try:
        pi_model, pi_question = compute_stationary_distributions(filtered_data.T)

        base_score = 10000 # Base score for all questions
        extended_pi_question = np.copy(pi_question)  # Copy the original scores
        max_score = pi_question.max() * 1.12*base_score if len(pi_question) > 0 else base_score
        min_score = 0  # minimum score for all-correct questions

        # Extend the pi_question array to include all questions
        extended_scores = np.zeros(data.shape[0])
        extended_scores[:] = np.nan  # Initialize with NaN

        # Fill in scores for questions that were analyzed
        remaining_indices = np.setdiff1d(np.arange(data.shape[0]), np.concatenate((all_correct_questions, all_incorrect_questions)))
        extended_scores[remaining_indices] = pi_question * base_score

        # Assign extreme scores to all-correct and all-incorrect questions
        extended_scores[all_correct_questions] = min_score
        extended_scores[all_incorrect_questions] = max_score

        # Sort questions based on scores
        sorted_indices = np.argsort(-extended_scores)  # Descending sort
        sorted_scores = extended_scores[sorted_indices]
        sorted_questions = dict(zip(sorted_indices, sorted_scores))

        # Display results
        for model_id, performance in sorted(zip(model_name, pi_model), key=lambda x: x[1], reverse=True):
            print(f"Model ID: {model_id}, Performance: {performance}")
        for question_id, score in sorted(sorted_questions.items(), key=lambda x: x[1], reverse=True):
            print(f"Question ID: {question_id+1}, Score: {score}")
        min_score_count = np.sum(sorted_scores == 0.019874261755969767)
        print(f"Number of occurrences of the minimum score in pi_question: {min_score_count}")
        # Plotting
        plot_question_score_distribution_log_from_dict(sorted_questions)
        plot_question_score_distribution(sorted_scores)
        plot_model_rank_by_performance(dict(sorted(zip(model_name, pi_model), key=lambda x: x[1], reverse=True)))

    except ValueError as e:
        print(f"Error: {e}")




