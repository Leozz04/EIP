import numpy as np
import json
import tinyBenchmarks as tb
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

def evaluate_model_performance(response_matrix, model_names, benchmark):
    """
    Evaluate model performance using tinyBenchmarks
    
    Args:
        response_matrix: numpy array of shape (n_questions, n_models)
        model_names: list of model names
        benchmark: name of the benchmark ('hellaswag' or 'gsm8k')
        
    Returns:
        tuple: (model_scores, question_difficulties)
    """
    model_results = {}
    question_difficulties = {}
    
    # First, get question difficulties using all models' responses
    all_responses = response_matrix.mean(axis=1)  # Average across all models
    benchmark_scores = tb.evaluate(all_responses, benchmark)
    
    # Extract question difficulties from the benchmark scores
    if benchmark in benchmark_scores:
        benchmark_result = benchmark_scores[benchmark]
        if hasattr(benchmark_result, 'difficulties'):
            question_difficulties = benchmark_result.difficulties.tolist() if hasattr(benchmark_result.difficulties, 'tolist') else benchmark_result.difficulties
        elif isinstance(benchmark_result, dict) and 'difficulties' in benchmark_result:
            question_difficulties = benchmark_result['difficulties']
    
    # Then evaluate each model
    for i, model in enumerate(model_names):
        # Get responses for this model
        y = response_matrix[:, i]
        
        # Evaluate using tinyBenchmarks
        model_scores = tb.evaluate(y, benchmark)
        
        # Store results
        if benchmark in model_scores:
            model_results[model] = model_scores[benchmark]
    
    return model_results, question_difficulties

def save_results(results, output_file, timing_info):
    """
    Save results to a JSON file
    
    Args:
        results: Dictionary containing results for each benchmark
        output_file: Path to save the results
        timing_info: Dictionary containing timing information
    """
    output_data = {
        'model_scores': {
            benchmark: {
                'scores': benchmark_results[0],
                'question_difficulties': benchmark_results[1] if benchmark_results[1] else []
            }
            for benchmark, benchmark_results in results.items()
        },
        'timing_info': timing_info
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

def main():
    # Load data
    input_file = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    output_file = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/tinybenchmarks_scores.json"
    
    print("Loading data...")
    response_matrix, model_names, question_ids = load_json_data(input_file)
    
    # Define benchmarks
    benchmarks = ['hellaswag', 'gsm8k']
    results = {}
    timing_info = {}
    
    # Evaluate for each benchmark
    for benchmark in benchmarks:
        print(f"\nEvaluating {benchmark}...")
        start_time = time.time()
        
        benchmark_results = evaluate_model_performance(response_matrix, model_names, benchmark)
        results[benchmark] = benchmark_results
        
        timing_info[benchmark] = time.time() - start_time
        print(f"{benchmark} evaluation completed in {timing_info[benchmark]:.2f} seconds")
        
        # Print results for this benchmark
        print(f"\n{benchmark.upper()} Results:")
        print("Model Rankings (IRT):")
        for model, scores in sorted(benchmark_results[0].items(), key=lambda x: x[1]['irt'], reverse=True):
            print(f"{model}:")
            print(f"  IRT: {scores['irt']:.4f}")
            print(f"  p-IRT: {scores['pirt']:.4f}")
            print(f"  gp-IRT: {scores['gpirt']:.4f}")
        
        # Print question difficulty statistics
        if benchmark_results[1]:
            print("\nQuestion Difficulty Statistics:")
            print(f"Average difficulty: {np.mean(benchmark_results[1]):.4f}")
            print(f"Min difficulty: {np.min(benchmark_results[1]):.4f}")
            print(f"Max difficulty: {np.max(benchmark_results[1]):.4f}")
            print(f"Std difficulty: {np.std(benchmark_results[1]):.4f}")
        else:
            print("\nWarning: No question difficulties were calculated")
    
    # Save results
    print("\nSaving results...")
    save_results(results, output_file, timing_info)
    
    print(f"Results saved to {output_file}")
    
    # Print timing information
    print("\nTiming Information:")
    for benchmark, time_taken in timing_info.items():
        print(f"{benchmark}: {time_taken:.2f} seconds")

if __name__ == '__main__':
    main() 