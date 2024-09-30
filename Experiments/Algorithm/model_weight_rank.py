import json
import os
import numpy as np

# Load JSON data from the file
benchmark = "BBH"
with open(f'/Users/Leo/Documents/GitHub/Benchmarks/repo/stat/ML iteration/Model_performance_{benchmark}.json', 'r') as file:
    data = json.load(file)

# Extract correctness data
correctness_data = data['correctness_data']
performance_matrix = np.array([correctness_data[key] for key in correctness_data.keys()])
num_questions, num_models = performance_matrix.shape
print(num_models)
# Calculate the total performance of each model
model_total_performance = np.sum(performance_matrix, axis=0)

# Calculate the overall accuracy rate for each model
model_accuracy_rate = model_total_performance / num_questions

# Calculate the difficulty for each question
question_difficulties = []
for i in range(num_questions):
    incorrect_models = performance_matrix[i] == 0  # Models that answered incorrectly
    question_difficulty = np.sum(model_accuracy_rate[incorrect_models])  # Sum of the accuracy rates of incorrect models
    question_difficulties.append({"question_id": i, "difficulty": question_difficulty})
    question_difficulties = sorted(question_difficulties, key=lambda x: x["difficulty"], reverse=True)

# Normalize the difficulty scores between 0 and 1
max_difficulty = max(question["difficulty"] for question in question_difficulties)
for question in question_difficulties:
    question["normalized_difficulty"] = question["difficulty"] / max_difficulty

# Save the normalized difficulty scores to a JSON file
output_file_path = f'/Users/Leo/Documents/GitHub/Benchmarks/repo/stat/ML iteration/weighted_rank_{benchmark}_comp.json'
with open(output_file_path, 'w') as output_file:
    json.dump(question_difficulties, output_file, indent=4)

print(f"Normalized question difficulties have been written to {output_file_path}")
