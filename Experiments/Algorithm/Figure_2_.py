import pandas as pd
import matplotlib.pyplot as plt

# Load the Excel file and the specific sheet
file_path = "RankLLM_results_0125_简称版.xlsx"
model_data = pd.read_excel(file_path, sheet_name='Model_Performance')

# 标准化数据，将每组数据转换为相对于其最大值的百分比
model_data['Performance_normalized'] = (model_data['Performance'] / model_data['Performance'].max()) * 100
model_data['accuracy_normalized'] = (model_data['accuracy'] / model_data['accuracy'].max()) * 100

plt.rcParams['font.family'] = 'Arial '
plt.rcParams['mathtext.fontset'] = 'stix'  # 数学字体也设置为相应的样式
plt.rcParams['font.size'] = 14  # 添加这行来设置基础字体大小

# Create the bar chart
plt.figure(figsize=(12, 4))

# 添加网格线
plt.grid(True, linestyle='--', alpha=0.6, axis='y')  # 只在y轴添加网格线，使用虚线样式
plt.yticks(range(0, 101, 10))  # 设置y轴刻度为0到100，每10个单位一个刻度
plt.ylim(10, 100)  
# Set positions for the bars
bar_width = 0.39
positions = range(len(model_data))

# Plot the first bar group for Performance
plt.bar([p - bar_width/2 for p in positions], model_data['Performance_normalized'], 
        width=bar_width, label='RankLLM', color='#0068A8')
#黄跃：164863
#united nations blue：4B92DB
#00589f         0072BB
#0072BB         0068A8

# Plot the second bar group for accuracy
plt.bar([p + bar_width/2 for p in positions], model_data['accuracy_normalized'], 
        width=bar_width, label='Accuracy', color='#88C2F1')
# 黄跃：7FC7D9
#Uranian Blue： AFDBF5
#6CB4EE         88C2F1


# Add labels and title
plt.xticks(ticks=positions, labels=model_data['Model_ID'], rotation=45, ha='right', fontsize=14)
plt.ylabel('Norm. RankLLM Scores & Acc.', fontsize=12)
plt.legend(fontsize=12)

# 调整图表边距，减少左右空白
plt.tight_layout()
plt.margins(x=0.02)  # 减少x轴方向的边距，值越小边距越小

# Save the plot to a file
plt.savefig('model_two_alg.pdf', dpi=300)

# Show the plot
plt.show()
