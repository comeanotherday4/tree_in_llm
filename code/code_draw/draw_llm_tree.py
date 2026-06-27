import pickle
import graphviz

# 定义一个空的占位类，用于加载 pickle 中的自定义类
class LLMEnhancedDecisionTree:
    pass

def build_graph(node, graph, parent_id=None, edge_label=''):
    """
    递归构建 Graphviz 图
    node: 树的节点（字典或叶子对象）
    graph: Digraph 实例
    parent_id: 父节点ID
    edge_label: 连接父节点的边标签
    """
    node_id = str(id(node))  # 用内存地址作唯一ID

    if node.get('type') == 'leaf':
        # 叶子节点：显示类别
        label = f"class {node.get('label', '?')}"
        shape = 'box'
    else:
        # 内部节点：显示问题
        label = node.get('question', '?')
        shape = 'ellipse'

    graph.node(node_id, label, shape=shape)

    if parent_id is not None:
        graph.edge(parent_id, node_id, label=edge_label)

    # 递归处理左右子节点
    left = node.get('left')
    right = node.get('right')
    if left is not None:
        build_graph(left, graph, node_id, 'False')   # 左分支对应条件不满足
    if right is not None:
        build_graph(right, graph, node_id, 'True')   # 右分支对应条件满足

def load_tree(pkl_path):
    """加载 pickle 文件并返回树结构"""
    with open(pkl_path, 'rb') as f:
        obj = pickle.load(f)
    # 假设对象是 LLMEnhancedDecisionTree，其 tree 属性是根节点字典
    if hasattr(obj, 'tree'):
        return obj.tree
    else:
        # 如果直接是字典，则返回它本身
        return obj

if __name__ == '__main__':
    pkl_file = 'llm_tree.pkl'
    try:
        tree_root = load_tree(pkl_file)
    except Exception as e:
        print(f"加载 pickle 文件失败: {e}")
        print("请确保文件存在且格式正确。")
        exit(1)

    # 创建 Graphviz 有向图
    dot = graphviz.Digraph(comment='LLM Decision Tree', format='png')

    # 递归构建
    build_graph(tree_root, dot)

    # 渲染并自动打开
    output_name = 'llm_tree'
    dot.render(output_name, view=True, cleanup=True)
    print(f"决策树已保存为 {output_name}.png")