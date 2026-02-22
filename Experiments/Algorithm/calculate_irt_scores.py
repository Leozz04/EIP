import numpy as np
import json
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.optimize import minimize
from scipy.special import expit  # logistic function
import time

def load_json_data(file_path):
    """
    Load and process JSON data into a response matrix
    
    Args:
        file_path: Path to the JSON file
        
    Returns:
        tuple: (response_matrix, model_names, question_ids)
    """
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                data.append(item)
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping invalid JSON line: {e}")
                continue
    
    if not data:
        raise ValueError("No valid JSON data found in the file")
    
    # Extract model names (excluding 'metabench_id', 'original_benchmark', 'original_id')
    model_names = [key for key in data[0].keys() 
                  if key not in ['metabench_id', 'original_benchmark', 'original_id']]
    
    # Create response matrix
    n_questions = len(data)
    n_models = len(model_names)
    response_matrix = np.zeros((n_questions, n_models))
    question_ids = []
    
    for i, item in enumerate(data):
        question_ids.append(item['metabench_id'])
        for j, model in enumerate(model_names):
            response_matrix[i, j] = item[model]
    
    return response_matrix, model_names, question_ids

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
    Implementation of multidimensional IRT model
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

def get_device():
    """
    Get the best available device for computation
    Returns torch device (cuda, mps, or cpu)
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')

def fit_multidim_irt(response_matrix, n_dims=3, n_epochs=1000, device=None):
    """
    Fit multidimensional IRT model
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models)
        n_dims: number of latent dimensions
        n_epochs: number of training epochs
        device: torch device. If None, automatically detects the best device
        
    Returns:
        tuple: (abilities, difficulties, discriminations)
    """
    n_questions, n_models = response_matrix.shape
    
    # Determine device
    if device is None:
        device = get_device()
    
    print(f"Using device: {device}")
    responses = torch.FloatTensor(response_matrix).to(device)
    
    # Initialize model
    model = MultidimensionalIRT(n_questions, n_models, n_dims).to(device)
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
        abilities = model.abilities.cpu().numpy()
        difficulties = model.difficulties.cpu().numpy()
        discriminations = model.discriminations.cpu().numpy()
        
        # Compute overall ability scores (L2 norm across dimensions)
        ability_scores = np.linalg.norm(abilities, axis=1)
        ability_scores = (ability_scores - ability_scores.min()) / (ability_scores.max() - ability_scores.min()) * 100
        
        # Normalize difficulties to 0-100 range
        difficulties = (difficulties - difficulties.min()) / (difficulties.max() - difficulties.min()) * 100
    
    return ability_scores, difficulties, discriminations

def save_results(model_scores, question_difficulties, model_names, question_ids, output_file, timing_info):
    """
    Save results to a JSON file
    
    Args:
        model_scores: Dictionary of model scores
        question_difficulties: Dictionary of question difficulties
        model_names: List of model names
        question_ids: List of question IDs
        output_file: Path to save the results
        timing_info: Dictionary containing timing information for each model
    """
    results = {
        'model_scores': {
            '1PL_IRT': {model: float(score) for model, score in zip(model_names, model_scores['1PL'])},
            '2PL_IRT': {model: float(score) for model, score in zip(model_names, model_scores['2PL'])},
            'Multi_IRT': {model: float(score) for model, score in zip(model_names, model_scores['Multi'])}
        },
        'question_difficulties': {
            '1PL_IRT': {str(qid): float(diff) for qid, diff in zip(question_ids, question_difficulties['1PL'])},
            '2PL_IRT': {str(qid): float(diff) for qid, diff in zip(question_ids, question_difficulties['2PL'])},
            'Multi_IRT': {str(qid): float(diff) for qid, diff in zip(question_ids, question_difficulties['Multi'])}
        },
        'timing_info': timing_info
    }
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

def main():
    # Load data
    input_file = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    output_file = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/irt_scores.json"
    
    print("Loading data...")
    response_matrix, model_names, question_ids = load_json_data(input_file)
    
    timing_info = {}
    
    print("\nFitting 1PL IRT model...")
    start_time = time.time()
    abilities_1pl, difficulties_1pl = fit_1pl_irt(response_matrix)
    timing_info['1PL_IRT'] = time.time() - start_time
    print(f"1PL IRT completed in {timing_info['1PL_IRT']:.2f} seconds")
    
    print("\nFitting 2PL IRT model...")
    start_time = time.time()
    abilities_2pl, difficulties_2pl, _ = fit_2pl_irt(response_matrix)
    timing_info['2PL_IRT'] = time.time() - start_time
    print(f"2PL IRT completed in {timing_info['2PL_IRT']:.2f} seconds")
    
    print("\nFitting Multidimensional IRT model...")
    start_time = time.time()
    abilities_multi, difficulties_multi, _ = fit_multidim_irt(response_matrix)
    timing_info['Multi_IRT'] = time.time() - start_time
    print(f"Multidimensional IRT completed in {timing_info['Multi_IRT']:.2f} seconds")
    
    # Organize results
    model_scores = {
        '1PL': abilities_1pl,
        '2PL': abilities_2pl,
        'Multi': abilities_multi
    }
    
    question_difficulties = {
        '1PL': difficulties_1pl,
        '2PL': difficulties_2pl,
        'Multi': difficulties_multi
    }
    
    # Save results
    print("\nSaving results...")
    save_results(model_scores, question_difficulties, model_names, question_ids, output_file, timing_info)
    
    print(f"Results saved to {output_file}")
    
    # Print summary statistics
    print("\nModel Rankings (1PL IRT):")
    for model, score in sorted(zip(model_names, abilities_1pl), key=lambda x: x[1], reverse=True):
        print(f"{model}: {score:.4f}")
    
    print("\nQuestion Difficulty Statistics (1PL IRT):")
    print(f"Average difficulty: {np.mean(difficulties_1pl):.4f}")
    print(f"Min difficulty: {np.min(difficulties_1pl):.4f}")
    print(f"Max difficulty: {np.max(difficulties_1pl):.4f}")
    print(f"Std difficulty: {np.std(difficulties_1pl):.4f}")
    
    print("\nTiming Information:")
    for model, time_taken in timing_info.items():
        print(f"{model}: {time_taken:.2f} seconds")

if __name__ == '__main__':
    main() 