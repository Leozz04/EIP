import numpy as np
import json
import time
import torch
import pyro
from py_irt.models.one_param_logistic import OneParamLog
from py_irt.models.two_param_logistic import TwoParamLog

def get_device():
    """
    Get the best available device for computation
    Priority: MPS (Mac GPU) > CUDA > CPU
    """
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'

def map_device_for_pyirt(device):
    """
    Map PyTorch device string to py-irt accepted format.
    py-irt only accepts 'cpu' or 'gpu', but internally passes it to PyTorch.
    Since PyTorch doesn't recognize 'gpu', we need to:
    - Use 'cpu' for MPS (py-irt doesn't support MPS)
    - Use 'gpu' for CUDA (py-irt will convert it to 'cuda' internally)
    - Use 'cpu' for CPU
    
    Args:
        device: 'mps', 'cuda', or 'cpu'
        
    Returns:
        'gpu' for CUDA, 'cpu' for MPS and CPU
    """
    if device == 'cuda':
        return 'gpu'
    else:
        # MPS and CPU both use 'cpu' for py-irt
        return 'cpu'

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

def convert_to_long_format(response_matrix):
    """
    Convert response matrix to long format for py-irt
    py-irt expects: models (subject indices), items (item indices), responses (binary)
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models)
        
    Returns:
        tuple: (models, items, responses) as torch tensors
    """
    n_questions, n_models = response_matrix.shape
    models = []
    items = []
    responses = []
    
    for q_idx in range(n_questions):
        for m_idx in range(n_models):
            models.append(m_idx)
            items.append(q_idx)
            responses.append(int(response_matrix[q_idx, m_idx]))
    
    return torch.tensor(models, dtype=torch.long), torch.tensor(items, dtype=torch.long), torch.tensor(responses, dtype=torch.float32)

def fit_1pl_irt_pyirt(response_matrix, device=None):
    """
    Fit a 1PL IRT model using py-irt
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models) with binary responses
        device: 'mps', 'cuda', or 'cpu'. If None, automatically detects the best device
        
    Returns:
        tuple: (abilities, difficulties)
    """
    n_questions, n_models = response_matrix.shape
    
    # Determine device first
    if device is None:
        device = get_device()
    
    print(f"Using device: {device}")
    
    # Map device for py-irt (py-irt only accepts 'cpu' or 'gpu')
    # Note: py-irt internally passes device to PyTorch, so we need to use actual PyTorch devices
    pyirt_device = map_device_for_pyirt(device)
    
    # Convert PyTorch device for data tensors
    # If py-irt uses 'gpu', PyTorch needs 'cuda'; if 'cpu', use 'cpu'
    if pyirt_device == 'gpu':
        torch_device = torch.device('cuda')
    else:
        torch_device = torch.device('cpu')
    
    # Convert to long format
    models, items, responses = convert_to_long_format(response_matrix)
    
    # Move tensors to the correct device (must match py-irt device)
    models = models.to(torch_device)
    items = items.to(torch_device)
    responses = responses.to(torch_device)
    
    # Initialize and fit 1PL model
    model = OneParamLog(priors='hierarchical', device=pyirt_device, num_items=n_questions, num_models=n_models, verbose=True)
    
    print("Fitting 1PL model with py-irt...")
    model.fit(models, items, responses, num_epochs=1000)
    
    # Extract parameters from Pyro param store
    abilities = pyro.param("loc_ability").detach().cpu().numpy()
    difficulties = pyro.param("loc_diff").detach().cpu().numpy()
    
    # Normalize scores to 0-100 range
    abilities = (abilities - abilities.min()) / (abilities.max() - abilities.min() + 1e-10) * 100
    difficulties = (difficulties - difficulties.min()) / (difficulties.max() - difficulties.min() + 1e-10) * 100
    
    return abilities, difficulties

def fit_2pl_irt_pyirt(response_matrix, device=None):
    """
    Fit a 2PL IRT model using py-irt
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models) with binary responses
        device: 'mps', 'cuda', or 'cpu'. If None, automatically detects the best device
        
    Returns:
        tuple: (abilities, difficulties, discriminations)
    """
    n_questions, n_models = response_matrix.shape
    
    # Determine device first
    if device is None:
        device = get_device()
    
    print(f"Using device: {device}")
    
    # Map device for py-irt (py-irt only accepts 'cpu' or 'gpu')
    # Note: py-irt internally passes device to PyTorch, so we need to use actual PyTorch devices
    pyirt_device = map_device_for_pyirt(device)
    
    # Convert PyTorch device for data tensors
    # If py-irt uses 'gpu', PyTorch needs 'cuda'; if 'cpu', use 'cpu'
    if pyirt_device == 'gpu':
        torch_device = torch.device('cuda')
    else:
        torch_device = torch.device('cpu')
    
    # Convert to long format
    models, items, responses = convert_to_long_format(response_matrix)
    
    # Move tensors to the correct device (must match py-irt device)
    models = models.to(torch_device)
    items = items.to(torch_device)
    responses = responses.to(torch_device)
    
    # Initialize and fit 2PL model
    model = TwoParamLog(priors='hierarchical', device=pyirt_device, num_items=n_questions, num_models=n_models, verbose=True)
    
    print("Fitting 2PL model with py-irt...")
    model.fit_MCMC(models, items, responses, num_epochs=1000)
    
    # Extract parameters from Pyro param store
    abilities = pyro.param("loc_ability").detach().cpu().numpy()
    difficulties = pyro.param("loc_diff").detach().cpu().numpy()
    discriminations = pyro.param("loc_slope").detach().cpu().numpy()
    
    # Normalize scores to 0-100 range
    abilities = (abilities - abilities.min()) / (abilities.max() - abilities.min() + 1e-10) * 100
    difficulties = (difficulties - difficulties.min()) / (difficulties.max() - difficulties.min() + 1e-10) * 100
    
    return abilities, difficulties, discriminations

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
            '2PL_IRT': {model: float(score) for model, score in zip(model_names, model_scores['2PL'])}
        },
        'question_difficulties': {
            '1PL_IRT': {str(qid): float(diff) for qid, diff in zip(question_ids, question_difficulties['1PL'])},
            '2PL_IRT': {str(qid): float(diff) for qid, diff in zip(question_ids, question_difficulties['2PL'])}
        },
        'timing_info': timing_info
    }
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

def main():
    from experiments.common import DATA_DIR, RESPONSE_MATRIX
    input_file = str(RESPONSE_MATRIX)
    output_file = str(DATA_DIR / "irt_scores_pyirt.json")
    print("Loading data...")
    response_matrix, model_names, question_ids = load_json_data(input_file)
    print(f"Loaded {len(question_ids)} questions and {len(model_names)} models")
    
    timing_info = {}
    
    print("\nFitting 1PL IRT model using py-irt...")
    start_time = time.time()
    abilities_1pl, difficulties_1pl = fit_1pl_irt_pyirt(response_matrix)
    timing_info['1PL_IRT'] = time.time() - start_time
    print(f"1PL IRT completed in {timing_info['1PL_IRT']:.2f} seconds")
    
    print("\nFitting 2PL IRT model using py-irt...")
    start_time = time.time()
    abilities_2pl, difficulties_2pl, discriminations_2pl = fit_2pl_irt_pyirt(response_matrix)
    timing_info['2PL_IRT'] = time.time() - start_time
    print(f"2PL IRT completed in {timing_info['2PL_IRT']:.2f} seconds")
    
    # Organize results
    model_scores = {
        '1PL': abilities_1pl,
        '2PL': abilities_2pl
    }
    
    question_difficulties = {
        '1PL': difficulties_1pl,
        '2PL': difficulties_2pl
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

