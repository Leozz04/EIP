import json
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path
import random

def build_bipartite_graph_from_json(json_file, max_questions=10):
    """
    从给定的 JSON 文件中读取数据，构建一个有向二分图：
    - 左侧是问题节点（Qxxx）
    - 右侧是模型节点（对应 JSON 中的模型名称）
    - 如果回答正确，则从 问题->模型 建立蓝色边
    - 如果回答错误，则从 模型->问题 建立红色边
    
    参数:
    -------
    json_file: str 或 Path
        存储题目与模型回答结果的 JSON 文件，每行一个 dict
    max_questions: int
        为了可视化不至于过于拥挤，限制采样的题目数
    
    返回:
    -------
    G: nx.DiGraph
        构建好的有向二分图
    questions_list: list
        采样后实际使用的问题节点名称列表（左侧）
    models_list: list
        检测到的模型名称列表（右侧）
    """
    # 读取文件所有行
    with open(json_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 首先解析 JSON 数据
    data = [json.loads(line.strip()) for line in lines]
    
    # 所有可能的模型名（除去一些非模型的键，如 id 字段）
    ignore_keys = {"metabench_id", "original_benchmark", "original_id"}
    # 从第一条数据中获取模型名称，也可遍历所有行来汇总
    all_keys = list(data[0].keys())
    models_list = [k for k in all_keys if k not in ignore_keys]
    
    # 如果题目太多，这里可以做一个简单的随机采样(也可以基于某些统计指标进行筛选)
    if len(data) > max_questions:
        data = random.sample(data, max_questions)
    
    # 二分图：左侧问题节点、右侧模型节点
    G = nx.DiGraph()
    
    # 构造问题节点列表，用 Q + id 的形式命名也行
    questions_list = []
    for item in data:
        qname = f"Q{item['metabench_id']}"  # 例如 "Q67"
        questions_list.append(qname)
    
    # 向图中添加节点
    # bipartite 属性用于告知 networkx 哪一侧是哪一侧（可选，但便于 bipartite_layout 布局）
    #   - 这里将问题节点的一侧标为 0，模型节点的一侧标为 1
    G.add_nodes_from(questions_list, bipartite=0, ntype='question')
    G.add_nodes_from(models_list, bipartite=1, ntype='model')
    
    # 添加边：对于每条题目的记录，遍历所有模型字段
    for item in data:
        qname = f"Q{item['metabench_id']}"
        for model in models_list:
            # 如果值 == 1，表示回答正确：问题 -> 模型 (蓝色)
            if item[model] == 1:
                G.add_edge(qname, model, edge_type='correct')
            else:
                # 值 == 0，表示回答错误：模型 -> 问题 (红色)
                G.add_edge(model, qname, edge_type='fail')
    
    return G, questions_list, models_list


def draw_bipartite_graph(G, questions_list, models_list, outpath="bipartite_graph.png"):
    """
    使用 networkx 的 bipartite_layout 将问题节点排在左侧，模型节点排在右侧，
    并将正确回答的边（问题->模型）标蓝，错误回答的边（模型->问题）标红。
    """
    plt.figure(figsize=(12, 8))
    
    # 先获取布局
    # 注意：bipartite_layout 需要告知左侧节点有哪些
    pos = nx.bipartite_layout(G, questions_list, align='horizontal')
    
    # 分别把正确边和错误边提取出来，以便赋予不同颜色
    correct_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('edge_type') == 'correct']
    fail_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('edge_type') == 'fail']
    
    # 绘制节点
    # 问题节点用一种颜色
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=questions_list,
        node_color='#4ECDC4',   # 青绿色
        node_size=600,
        alpha=0.9,
        label="Questions"
    )
    # 模型节点用另一种颜色
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=models_list,
        node_color='#FF6B6B',   # 粉红色
        node_size=600,
        alpha=0.9,
        label="Models"
    )
    
    # 绘制边：正确回答(蓝色)
    nx.draw_networkx_edges(
        G, pos,
        edgelist=correct_edges,
        edge_color='blue',
        width=1.5,
        alpha=0.7
    )
    # 绘制边：错误回答(红色)
    nx.draw_networkx_edges(
        G, pos,
        edgelist=fail_edges,
        edge_color='red',
        width=1.5,
        alpha=0.7
    )
    
    # 如果想显示节点的文本标签，可以再画一次 label
    # 但通常两列很多节点时，文字会比较密集，论文里可能只保留节点圆形，不显示文字
    #nx.draw_networkx_labels(
       # G, pos,
       # font_size=8,
       # font_color='black'
    #)
    
    plt.axis('off')
    plt.title("Bipartite Graph: Questions (Left) → Models (Right)", fontsize=14)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Graph saved to {outpath}")


if __name__ == "__main__":
    # 假设你的 JSON 文件路径
    json_file = "/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/MAIN_0125.json"
    
    # 1. 构建二分图（仅采样 10 道题，以方便展示）
    G, questions_list, models_list = build_bipartite_graph_from_json(json_file, max_questions=5)
    
    # 2. 可视化并保存结果
    draw_bipartite_graph(G, questions_list, models_list, outpath="/Users/Leo/Documents/GitHub/Metabench/Experiments/Algorithm/bigraph_results/bipartite_graph.png")
