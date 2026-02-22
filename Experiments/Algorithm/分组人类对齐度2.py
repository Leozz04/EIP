import pandas as pd
from sklearn.metrics import cohen_kappa_score

# 示例数据（假设数据存储在CSV文件中）
data = pd.read_excel('bothwhole.xlsx')  # 替换为实际文件路径

# 提取human和rankllm_pred列
human = data['human']
machine = data['rankllm_pred']

# 计算Cohen's Kappa
kappa = cohen_kappa_score(human, machine)
print(f"Cohen's Kappa系数为: {kappa:.4f}")