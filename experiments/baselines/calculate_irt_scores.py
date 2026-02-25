import numpy as np
import json
import torch
import torch.nn as nn
import torch.optim as optim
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

def fit_2pl_irt(response_matrix, device=None):
    """
    Fit a 2PL IRT model to get difficulty (beta) and discrimination (alpha) parameters
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models) with binary responses
        device: torch device. If None, automatically detects the best device
        
    Returns:
        tuple: (abilities, difficulties, discriminations)
    """
    n_questions, n_models = response_matrix.shape
    
    if device is None:
        device = get_device()
    
    responses = torch.FloatTensor(response_matrix).to(device)
    
    # Initialize parameters
    abilities = nn.Parameter(torch.zeros(n_models, device=device))
    difficulties = nn.Parameter(torch.zeros(n_questions, device=device))
    discriminations = nn.Parameter(torch.ones(n_questions, device=device))
    
    optimizer = optim.Adam([abilities, difficulties, discriminations], lr=0.1)
    
    # Training loop
    for epoch in range(500):
        optimizer.zero_grad()
        
        # Calculate probabilities using 2PL model
        theta_matrix = abilities.unsqueeze(0)  # (1, n_models)
        beta_matrix = difficulties.unsqueeze(1)  # (n_questions, 1)
        alpha_matrix = discriminations.unsqueeze(1)  # (n_questions, 1)
        
        z = alpha_matrix * (theta_matrix - beta_matrix)
        p = torch.sigmoid(z)
        
        # Clamp probabilities to avoid numerical issues
        p = torch.clamp(p, min=1e-10, max=1-1e-10)
        
        # Calculate log likelihood
        ll = torch.sum(responses * torch.log(p) + (1 - responses) * torch.log(1 - p))
        
        # Add L2 regularization
        reg_term = 0.01 * (torch.sum(abilities**2) + torch.sum(difficulties**2) + torch.sum((discriminations-1)**2))
        
        # Clamp discriminations to be positive
        discriminations.data = torch.clamp(discriminations.data, min=0.1, max=5.0)
        abilities.data = torch.clamp(abilities.data, min=-5.0, max=5.0)
        difficulties.data = torch.clamp(difficulties.data, min=-5.0, max=5.0)
        
        loss = -(ll - reg_term)
        loss.backward()
        optimizer.step()
    
    # Extract parameters
    with torch.no_grad():
        abilities_np = abilities.cpu().numpy()
        difficulties_np = difficulties.cpu().numpy()
        discriminations_np = discriminations.cpu().numpy()
    
    # Normalize scores to 0-100 range
    abilities_np = (abilities_np - abilities_np.min()) / (abilities_np.max() - abilities_np.min()) * 100
    difficulties_np = (difficulties_np - difficulties_np.min()) / (difficulties_np.max() - difficulties_np.min()) * 100
    
    return abilities_np, difficulties_np, discriminations_np

def fit_1pl_irt(response_matrix, device=None):
    """
    Fit a 1PL (Rasch) IRT model to get difficulty parameters
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models) with binary responses
        device: torch device. If None, automatically detects the best device
        
    Returns:
        tuple: (abilities, difficulties)
    """
    n_questions, n_models = response_matrix.shape
    
    if device is None:
        device = get_device()
    
    responses = torch.FloatTensor(response_matrix).to(device)
    
    # Initialize parameters
    abilities = nn.Parameter(torch.zeros(n_models, device=device))
    difficulties = nn.Parameter(torch.zeros(n_questions, device=device))
    
    optimizer = optim.Adam([abilities, difficulties], lr=0.1)
    
    # Training loop
    for epoch in range(500):
        optimizer.zero_grad()
        
        # Calculate probabilities using 1PL model
        theta_matrix = abilities.unsqueeze(0)  # (1, n_models)
        beta_matrix = difficulties.unsqueeze(1)  # (n_questions, 1)
        
        z = theta_matrix - beta_matrix
        p = torch.sigmoid(z)
        
        # Clamp probabilities to avoid numerical issues
        p = torch.clamp(p, min=1e-10, max=1-1e-10)
        
        # Calculate log likelihood
        ll = torch.sum(responses * torch.log(p) + (1 - responses) * torch.log(1 - p))
        
        # Add L2 regularization
        reg_term = 0.01 * (torch.sum(abilities**2) + torch.sum(difficulties**2))
        
        # Clamp parameters
        abilities.data = torch.clamp(abilities.data, min=-5.0, max=5.0)
        difficulties.data = torch.clamp(difficulties.data, min=-5.0, max=5.0)
        
        loss = -(ll - reg_term)
        loss.backward()
        optimizer.step()
    
    # Extract parameters
    with torch.no_grad():
        abilities_np = abilities.cpu().numpy()
        difficulties_np = difficulties.cpu().numpy()
    
    # Normalize scores to 0-100 range
    abilities_np = (abilities_np - abilities_np.min()) / (abilities_np.max() - abilities_np.min()) * 100
    difficulties_np = (difficulties_np - difficulties_np.min()) / (difficulties_np.max() - difficulties_np.min()) * 100
    
    return abilities_np, difficulties_np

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
        print("using gpu")
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("using gpu")
        return torch.device('mps')
    else:
        return torch.device('cpu')

def fit_multidim_irt(response_matrix, n_dims=3, n_epochs=500, device=None):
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
    
    responses = torch.FloatTensor(response_matrix).to(device)
    
    # Initialize model
    model = MultidimensionalIRT(n_questions, n_models, n_dims).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.1)
    
    # Train model
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        loss = model(responses)
        loss.backward()
        optimizer.step()
    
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
    from experiments.common import DATA_DIR, RESPONSE_MATRIX
    input_file = str(RESPONSE_MATRIX)
    output_file = str(DATA_DIR / "irt_scores.json")
    print("Loading data...")
    response_matrix, model_names, question_ids = load_json_data(input_file)
    
    # Get device once and reuse
    device = get_device()
    
    timing_info = {}
    
    print("\nFitting 1PL IRT model...")
    start_time = time.time()
    abilities_1pl, difficulties_1pl = fit_1pl_irt(response_matrix, device=device)
    timing_info['1PL_IRT'] = time.time() - start_time
    print(f"1PL IRT completed in {timing_info['1PL_IRT']:.2f} seconds")
    
    print("\nFitting 2PL IRT model...")
    start_time = time.time()
    abilities_2pl, difficulties_2pl, _ = fit_2pl_irt(response_matrix, device=device)
    timing_info['2PL_IRT'] = time.time() - start_time
    print(f"2PL IRT completed in {timing_info['2PL_IRT']:.2f} seconds")
    
    print("\nFitting Multidimensional IRT model...")
    start_time = time.time()
    abilities_multi, difficulties_multi, _ = fit_multidim_irt(response_matrix, device=device)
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