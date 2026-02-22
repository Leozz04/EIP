import pandas as pd
import matplotlib.pyplot as plt

# Load the Excel file and the specific sheet
file_path = 'RankLLM_results.xlsx'
model_data = pd.read_excel(file_path, sheet_name='Model_Performance')

# Normalize the accuracy column to the range 0-100
accuracy_min = model_data['accuracy'].min()
accuracy_max = model_data['accuracy'].max()
model_data['normalized_accuracy'] = 100 * (model_data['accuracy'] - accuracy_min) / (accuracy_max - accuracy_min)
print(model_data)
# Create the bar chart
plt.figure(figsize=(12, 6))

# Set positions for the bars
bar_width = 0.38
positions = range(len(model_data))

# Plot the first bar group for Performance
plt.bar([p - bar_width/2 for p in positions], model_data['Performance'],
        width=bar_width, label='RankLLM')

# Plot the second bar group for normalized accuracy
plt.bar([p + bar_width/2 for p in positions], model_data['normalized_accuracy'],
        width=bar_width, label='Normalized Accuracy', color='orange')

# Add labels and title
plt.xticks(ticks=positions, labels=model_data['Model_ID'], rotation=45, ha='right')
plt.xlabel('Model Name')
plt.ylabel('Scores')
plt.title('Performance and Normalized Accuracy of Models')
plt.legend()

# Save the plot to a file
plt.tight_layout()
#plt.savefig('model_normalized_comparison.png')

# Show the plot
plt.show()
