import json
import os
# Load JSON data from the file
benchmark = "MMLU_Pro"
with open(f'/Users/Leo/Documents/GitHub/Benchmarks/repo/stat/ML iteration/Model_performance_{benchmark}.json', 'r') as file:
    data = json.load(file)

# Extract the correctness data
correctness_data = data['correctness_data']

# Calculate the number of models that failed each question
failed_counts = {}
for question_id, model_results in correctness_data.items():
    failed_count = model_results.count(0)  # Count the number of 0s (incorrect answers)
    failed_counts[question_id] = failed_count
max_failures = max(failed_counts.values())

# Normalize the failure counts between 0 and 1
normalized_scores = {question_id: count / max_failures for question_id, count in failed_counts.items()}

# Sort the questions by the number of models that failed them, in descending order
ranked_questions = dict(sorted(normalized_scores.items(), key=lambda x: x[1], reverse=True))

with open(f'/Users/Leo/Documents/GitHub/Benchmarks/repo/stat/ML iteration/simple_rank_{benchmark}.json', 'w') as file:
    json.dump(ranked_questions, file, indent=4)
