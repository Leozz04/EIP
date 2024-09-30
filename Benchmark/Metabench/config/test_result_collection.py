import json
import os
from collections import defaultdict

benchmark = "MMLU_Pro"
# Specify the directory containing the JSON files
json_directory = f'/Users/Leo/Documents/GitHub/Benchmarks/repo/stat/{benchmark}_stat/ana_result/All_model'  # Replace with the path to your directory

# Initialize a dictionary to store the correctness data
correctness_data = defaultdict(list)

# List all JSON files in the specified directory
json_files = [file for file in os.listdir(json_directory) if file.endswith('.json') and "equal" not in file]

# Initialize a dictionary to keep track of model names and their predictions
model_predictions = defaultdict(dict)

# Process each JSON file in the directory
for json_file in json_files:
    # Extract the model name from the file name (assuming file name is 'modelname.json')
    model_name = os.path.splitext(json_file)[0]  # Get the file name without extension
    chopped_model_name = model_name.replace('model_outputs_', "").replace('_res_analyzed', "").replace("_5shot",
                                                                                                       "").rstrip(
        '.json')

    # Open and read the JSON file
    with open(os.path.join(json_directory, json_file), 'r') as f:
        for line in f:
            # Load each line in the file as a JSON object
            entry = json.loads(line.strip())

            question_id = entry["question_id"]
            is_equal = entry["is_equal"]  # 1 if correct, 0 if incorrect

            # Store each model's prediction for each question
            model_predictions[chopped_model_name][question_id] = is_equal

# Extract all unique question IDs from the data
all_question_ids = set()
for predictions in model_predictions.values():
    all_question_ids.update(predictions.keys())

# Convert to correctness_data format
model_names = list(model_predictions.keys())  # List of all model names

# Add model names to the output dictionary
output_data = {"Model_name": model_names, "correctness_data": {}}

for question_id in all_question_ids:
    # Create a correctness list for each question
    correctness_list = [model_predictions[model_name].get(question_id, 0) for model_name in model_names]
    output_data["correctness_data"][question_id] = correctness_list


def write_jsonl(data, jsonl_file_path, mode="w"):
    # Check if directory exists, create if not
    if not os.path.exists(os.path.dirname(jsonl_file_path)):
        os.makedirs(os.path.dirname(jsonl_file_path))

    # Write data to JSONL file
    with open(jsonl_file_path, mode) as f:
        if type(data) == list:
            for item in data:
                f.write(json.dumps(item) + '\n')
        elif type(data) == dict:
            f.write(json.dumps(data))


# Save the output data to a JSON file
write_jsonl(output_data,
            f"/Users/Leo/Documents/GitHub/Benchmarks/repo/stat/ML iteration/Model_performance_{benchmark}.json", "w")

# Print the result to verify
print("Data saved successfully!")
