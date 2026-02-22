import json
import pandas as pd
import numpy as np
from collections import defaultdict

def calculate_dataset_weights(df):
    """
    Calculate weights for each dataset based on average model accuracy.
    
    Args:
        df: DataFrame with columns ['original_benchmark', 'model1', 'model2', ...]
        
    Returns:
        dict: Mapping from dataset name to its weight
    """
    # Group by original_benchmark
    dataset_groups = df.groupby('original_benchmark')
    
    dataset_weights = {}
    for dataset, group in dataset_groups:
        # Get only the model columns (exclude metadata columns)
        model_cols = [col for col in group.columns 
                     if col not in ['metabench_id', 'original_benchmark', 'original_id']]
        
        # Calculate average accuracy for this dataset
        avg_acc = group[model_cols].mean().mean()
        # Weight is 1 - avg_acc
        dataset_weights[dataset] = 1 - avg_acc
        
    return dataset_weights

def calculate_weighted_accuracy(df):
    """
    Calculate dataset-difficulty-weighted accuracy for each model.
    
    Args:
        df: DataFrame with the evaluation results
        
    Returns:
        dict: Mapping from model name to its weighted accuracy score
    """
    # Get dataset weights
    dataset_weights = calculate_dataset_weights(df)
    
    # Get model columns
    model_cols = [col for col in df.columns 
                 if col not in ['metabench_id', 'original_benchmark', 'original_id']]
    
    # Calculate weighted accuracy for each model
    model_scores = {}
    for model in model_cols:
        weighted_sum = 0
        total_weight = 0
        
        # Calculate weighted accuracy per dataset
        for dataset, group in df.groupby('original_benchmark'):
            weight = dataset_weights[dataset]
            accuracy = group[model].mean()
            
            weighted_sum += weight * accuracy
            total_weight += weight
        
        # Calculate final weighted accuracy
        weighted_accuracy = weighted_sum / total_weight
        model_scores[model] = weighted_accuracy
    
    return model_scores

def format_results(model_scores):
    """
    Format the results for output.
    """
    results = []
    for model, score in sorted(model_scores.items(), key=lambda x: x[1], reverse=True):
        # Clean up model name if needed
        model_id = model.split("-5-shot-CoT")[0].split("MetaBench_")[-1].split(".processed")[0]
        results.append({
            "model_id": model_id,
            "weighted_accuracy": f"{score:.6f}"
        })
    return results

def main():
    # Read the data
    df = pd.read_json("/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json", lines=True)
    
    # Calculate weighted accuracies
    model_scores = calculate_weighted_accuracy(df)
    
    # Format results
    results = format_results(model_scores)
    
    # Save results
    output_path = "dataset_weighted_accuracy_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Print some statistics
    print("\nDataset Weights:")
    dataset_weights = calculate_dataset_weights(df)
    for dataset, weight in sorted(dataset_weights.items(), key=lambda x: x[1], reverse=True):
        print(f"{dataset}: {weight:.4f}")
    
    print("\nTop 5 Models by Weighted Accuracy:")
    for result in results[:5]:
        print(f"{result['model_id']}: {result['weighted_accuracy']}")

if __name__ == "__main__":
    main() 