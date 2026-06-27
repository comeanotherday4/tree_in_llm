import re
from graphviz import Digraph

class Node:
    """决策树节点"""
    def __init__(self, feature=None, operator=None, threshold=None, class_label=None):
        self.feature = feature          # 特征名（内部节点）
        self.operator = operator        # '<=' 或 '>'
        self.threshold = threshold      # 阈值
        self.class_label = class_label  # 类别（叶节点）
        self.left = None                # 左子（<= 分支）
        self.right = None               # 右子（> 分支）

def parse_line(line):
    """解析一行，返回 (深度, 内容)"""
    idx = line.find('|---')
    if idx == -1:
        return None, None
    indent = line[:idx]                # 缩进部分（如 '|   '）
    depth = indent.count('|')          # 通过 '|' 数量计算深度
    content = line[idx+4:].strip()     # 去掉 '|---' 和首尾空白
    return depth, content

def parse_content(content):
    """根据内容创建节点"""
    if content.startswith('class:'):
        # 叶节点
        parts = content.split(':')
        class_label = int(parts[1].strip())
        return Node(class_label=class_label)
    else:
        # 内部节点，格式如 'bad <= 0.50'
        parts = content.split()
        if len(parts) == 3 and parts[1] in ('<=', '>'):
            feature = parts[0]
            operator = parts[1]
            threshold = float(parts[2])
            return Node(feature=feature, operator=operator, threshold=threshold)
        raise ValueError(f"无法解析: {content}")

def build_tree(lines):
    """从行列表构建树"""
    root = None
    stack = []  # 当前路径上的内部节点
    for line in lines:
        line = line.rstrip('\n')
        if not line.strip():
            continue
        depth, content = parse_line(line)
        if depth is None:
            continue
        node = parse_content(content)

        if depth == 0:
            root = node
            stack = [root]
        else:
            # 调整栈到目标深度（父节点深度为 depth-1）
            while len(stack) > depth:
                stack.pop()
            # 如果栈为空（理论上不会），则跳过
            if not stack:
                continue
            parent = stack[-1]

            # 按顺序添加左右子（先左后右）
            if parent.left is None:
                parent.left = node
            else:
                parent.right = node

            # 只有内部节点才入栈（叶节点没有子节点）
            if node.class_label is None:
                stack.append(node)
    return root

def add_edges(dot, node, node_id=0):
    """递归添加节点和边"""
    if node is None:
        return node_id

    # 节点标签与形状
    if node.class_label is not None:
        label = f"class {node.class_label}"
        shape = 'box'
    else:
        label = f"{node.feature} {node.operator} {node.threshold}"
        shape = 'ellipse'

    dot.node(str(node_id), label, shape=shape)
    current_id = node_id
    next_id = node_id + 1

    if node.left is not None:
        dot.edge(str(current_id), str(next_id), label='<=')
        next_id = add_edges(dot, node.left, next_id)
    if node.right is not None:
        dot.edge(str(current_id), str(next_id), label='>')
        next_id = add_edges(dot, node.right, next_id)

    return next_id

def visualize(root, output_name='decision_tree'):
    """生成图像（PNG）并显示"""
    dot = Digraph(comment='Decision Tree', format='png')
    add_edges(dot, root)
    dot.render(output_name, view=True, cleanup=True)  # view=True 会自动打开图片

if __name__ == '__main__':
    # 读取规则文件
    with open('cart_rules.txt', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    tree_root = build_tree(lines)
    if tree_root:
        visualize(tree_root, 'cart_tree')
    else:
        print("未能解析出树结构，请检查文件格式。")