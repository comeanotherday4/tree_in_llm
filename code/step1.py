"""
Step 1: 训练并比较 CART、随机森林、LLM增强决策树
数据源: sst2_train_sample.csv, sst2_test_sample.csv
"""

import pandas as pd
import numpy as np
import re
import math
from collections import Counter
from typing import List, Dict, Tuple, Any
import time
import warnings
warnings.filterwarnings('ignore')

# -------------------- 1. 配置参数 --------------------
TRAIN_CSV = "sst2_train_sample.csv"
TEST_CSV = "sst2_test_sample.csv"
MAX_TRAIN_SAMPLES = 500   # 训练集采样数（可调大，但耗时增加）
MAX_TEST_SAMPLES = 200    # 测试集采样数
MAX_DEPTH = 5             # 决策树最大深度
MIN_SAMPLES_SPLIT = 5     # 节点最小样本数
RANDOM_STATE = 42

# -------------------- 2. 加载数据 --------------------
def load_data(csv_path, max_samples=None):
    df = pd.read_csv(csv_path)
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=RANDOM_STATE)
    # 处理缺失文本
    df['text_clean'] = df['text_clean'].fillna('')
    data = []
    for _, row in df.iterrows():
        text = str(row['text_clean'])
        label = int(row['label'])
        data.append({'text': text, 'label': label})
    return data

print("加载数据...")
train_data = load_data(TRAIN_CSV, MAX_TRAIN_SAMPLES)
test_data = load_data(TEST_CSV, MAX_TEST_SAMPLES)
print(f"训练集: {len(train_data)} 条, 测试集: {len(test_data)} 条")

# 提取文本和标签用于基线模型
X_train_texts = [d['text'] for d in train_data]
y_train = [d['label'] for d in train_data]
X_test_texts = [d['text'] for d in test_data]
y_test = [d['label'] for d in test_data]

# -------------------- 3. 特征提取（词袋）用于基线 --------------------
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

vectorizer = CountVectorizer(max_features=1000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train_texts).toarray()
X_test_vec = vectorizer.transform(X_test_texts).toarray()
feature_names = vectorizer.get_feature_names_out()

print("\n特征提取完成，词袋维度:", X_train_vec.shape[1])

# -------------------- 4. 基线模型训练 --------------------
print("\n===== 训练基线模型 =====")

# 4.1 CART
cart = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=RANDOM_STATE)
cart.fit(X_train_vec, y_train)
y_pred_cart = cart.predict(X_test_vec)
acc_cart = accuracy_score(y_test, y_pred_cart)
f1_cart = f1_score(y_test, y_pred_cart, average='weighted')
f1_cart_macro = f1_score(y_test, y_pred_cart, average='macro')
print(f"CART - Acc: {acc_cart:.4f}, F1_weighted: {f1_cart:.4f}, F1_macro: {f1_cart_macro:.4f}")

# 4.2 随机森林
rf = RandomForestClassifier(n_estimators=100, max_depth=MAX_DEPTH, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train_vec, y_train)
y_pred_rf = rf.predict(X_test_vec)
acc_rf = accuracy_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf, average='weighted')
f1_rf_macro = f1_score(y_test, y_pred_rf, average='macro')
print(f"Random Forest - Acc: {acc_rf:.4f}, F1_weighted: {f1_rf:.4f}, F1_macro: {f1_rf_macro:.4f}")

# -------------------- 5. LLM增强决策树（核心） --------------------
# 5.1 定义LLM调用接口（这里复用你原有的Qwen加载逻辑，但确保仅加载一次）
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "/root/autodl-tmp/model/Qwen2___5-7B-Instruct"  # 若本地有则用本地路径
print("\n加载Qwen模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)
print("模型加载完成。")

def call_llm(prompt: str, max_new_tokens=60, temperature=0.3) -> str:
    """调用本地Qwen生成回复（仅用于生成候选词）"""
    messages = [
        {"role": "system", "content": "You are a helpful assistant. You only output a list of keywords."},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "temperature": temperature if temperature > 0 else 1.0,
        "top_p": 0.9,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature == 0:
        generate_kwargs["do_sample"] = False
        generate_kwargs.pop("temperature", None)
        generate_kwargs.pop("top_p", None)
    generated_ids = model.generate(**inputs, **generate_kwargs)
    output = tokenizer.decode(generated_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return output.strip()

# 5.2 辅助函数
def compute_entropy(labels):
    total = len(labels)
    if total == 0:
        return 0.0
    counter = Counter(labels)
    ent = 0.0
    for c in counter.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent

def calc_info_gain(left_labels, right_labels):
    total = len(left_labels) + len(right_labels)
    all_labels = left_labels + right_labels
    gain = compute_entropy(all_labels) - (
        len(left_labels)/total * compute_entropy(left_labels) +
        len(right_labels)/total * compute_entropy(right_labels)
    )
    return gain

def split_by_keyword(data: List[Dict], keyword: str) -> Tuple[List[Dict], List[Dict]]:
    """
    按关键词分裂数据，避免否定词（not, n't）干扰。
    正则：关键词前不能有 not 或 n't（忽略大小写）。
    """
    left, right = [], []
    # 匹配关键词作为独立单词，且前面没有否定词
    pattern = r'(?<![a-zA-Z])(?<!not\s)(?<!n\'t\s)' + re.escape(keyword) + r'(?![a-zA-Z])'
    for item in data:
        text = item['text'].lower()
        if re.search(pattern, text):
            left.append(item)
        else:
            right.append(item)
    return left, right

def get_llm_candidates(data: List[Dict], depth: int) -> List[str]:
    """调用LLM生成5个候选关键词"""
    stats = get_data_stats(data)
    prompt = f"""
You are a sentiment analysis expert. Given a dataset of {stats['total']} texts with class distribution {stats['class_distribution']}, 
please suggest 5 keywords or short phrases (in English) that best distinguish positive (label 1) from negative (label 0) sentiment.
Output only the keywords separated by commas, e.g. good, excellent, terrible, bad, amazing.
No other text.
"""
    response = call_llm(prompt, max_new_tokens=50, temperature=0.3)
    # 清理提取
    candidates = [w.strip().lower() for w in re.split(r'[,，\s]+', response) if w.strip()]
    # 去重，保证最多5个
    seen = set()
    unique = []
    for w in candidates:
        if w not in seen and len(w) > 1:
            seen.add(w)
            unique.append(w)
            if len(unique) >= 5:
                break
    # 如果不够5个，补充常见词
    common = ['good', 'great', 'bad', 'worst', 'excellent', 'poor', 'nice', 'terrible', 'amazing', 'awful']
    for w in common:
        if len(unique) >= 5:
            break
        if w not in seen:
            unique.append(w)
            seen.add(w)
    return unique[:5]

def get_data_stats(data):
    labels = [d['label'] for d in data]
    return {
        'total': len(data),
        'class_distribution': dict(Counter(labels)),
        'sample_texts': [d['text'][:80] for d in data[:3]]
    }

# 5.3 LLM增强决策树类
class LLMEnhancedDecisionTree:
    def __init__(self, max_depth=5, min_samples_split=5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
        self.trace = []  # 记录每个节点的分裂信息

    def fit(self, data):
        self.trace = []
        self.tree = self._build_tree(data, depth=0)
        return self.tree

    def _build_tree(self, data, depth):
        labels = [d['label'] for d in data]
        # 停止条件
        if len(set(labels)) == 1 or depth >= self.max_depth or len(data) < self.min_samples_split:
            majority = max(set(labels), key=labels.count)
            return {'type': 'leaf', 'label': majority}

        # 1. LLM生成候选关键词
        candidates = get_llm_candidates(data, depth)
        # 2. 计算每个候选的信息增益，选最佳
        best_gain = -1.0
        best_split = None   # (question, left_data, right_data)
        for kw in candidates:
            left, right = split_by_keyword(data, kw)
            if not left or not right:
                continue
            gain = calc_info_gain([d['label'] for d in left], [d['label'] for d in right])
            if gain > best_gain:
                best_gain = gain
                best_split = (f"contains '{kw}'", left, right)
        # 3. 如果所有LLM候选都无效（或增益太低），退化为高频词贪心
        if best_split is None or best_gain < 0.01:
            # 统计高频词（排除停用词？这里简单取前30）
            word_counts = Counter()
            for item in data:
                word_counts.update(re.findall(r'[a-zA-Z]{2,}', item['text'].lower()))
            # 取出现次数最多的词，尝试分裂
            for word, _ in word_counts.most_common(30):
                left, right = split_by_keyword(data, word)
                if left and right:
                    gain = calc_info_gain([d['label'] for d in left], [d['label'] for d in right])
                    if gain > best_gain:
                        best_gain = gain
                        best_split = (f"contains '{word}'", left, right)
                    if best_gain > 0.1:  # 提前终止
                        break
        # 如果依然没有有效分裂，返回叶节点
        if best_split is None:
            majority = max(set(labels), key=labels.count)
            return {'type': 'leaf', 'label': majority}

        question, left_data, right_data = best_split
        self.trace.append({
            'depth': depth,
            'question': question,
            'gain': best_gain,
            'left_size': len(left_data),
            'right_size': len(right_data)
        })
        # 递归构建子树
        left_sub = self._build_tree(left_data, depth+1)
        right_sub = self._build_tree(right_data, depth+1)
        return {
            'type': 'internal',
            'question': question,
            'left': left_sub,
            'right': right_sub
        }

    def predict(self, text):
        node = self.tree
        while node['type'] != 'leaf':
            # 解析问题中的关键词
            kw_match = re.search(r"'([^']*)'", node['question'])
            if kw_match:
                keyword = kw_match.group(1)
                # 检查文本是否包含该关键词（同样处理否定）
                pattern = r'(?<![a-zA-Z])(?<!not\s)(?<!n\'t\s)' + re.escape(keyword) + r'(?![a-zA-Z])'
                if re.search(pattern, text.lower()):
                    node = node['left']
                else:
                    node = node['right']
            else:
                # 若无法解析，默认走左枝
                node = node['left']
        return node['label']

    def get_rules(self, node=None, prefix=[]):
        """递归获取所有规则路径"""
        if node is None:
            node = self.tree
        if node['type'] == 'leaf':
            return [{'conditions': prefix.copy(), 'label': node['label']}]
        else:
            rules = []
            left_conditions = prefix + [node['question']]
            right_conditions = prefix + [f"NOT ({node['question']})"]
            rules.extend(self.get_rules(node['left'], left_conditions))
            rules.extend(self.get_rules(node['right'], right_conditions))
            return rules

# 5.4 训练LLM增强树
print("\n===== 训练LLM增强决策树 =====")
llm_tree = LLMEnhancedDecisionTree(max_depth=MAX_DEPTH, min_samples_split=MIN_SAMPLES_SPLIT)
start_time = time.time()
llm_tree.fit(train_data)
elapsed = time.time() - start_time
print(f"LLM树构建耗时: {elapsed:.2f} 秒")

# 预测测试集
y_pred_llm = []
for text in X_test_texts:
    pred = llm_tree.predict(text)
    y_pred_llm.append(pred)

acc_llm = accuracy_score(y_test, y_pred_llm)
f1_llm = f1_score(y_test, y_pred_llm, average='weighted')
f1_llm_macro = f1_score(y_test, y_pred_llm, average='macro')
print(f"LLM增强树 - Acc: {acc_llm:.4f}, F1_weighted: {f1_llm:.4f}, F1_macro: {f1_llm_macro:.4f}")

# 输出详细分类报告
print("\n===== 分类报告（LLM增强树） =====")
print(classification_report(y_test, y_pred_llm, target_names=['negative', 'positive']))

# 输出部分规则
rules = llm_tree.get_rules()
print(f"\n总规则数: {len(rules)}")
print("前5条规则示例:")
for i, rule in enumerate(rules[:5]):
    cond_str = " AND ".join(rule['conditions'])
    print(f"规则{i+1}: IF {cond_str} THEN class {rule['label']}")

# -------------------- 6. 保存结果与最佳树 --------------------
# 计算各类F1（单独）
def per_class_f1(y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True)
    return {
        'class_0': report['0']['f1-score'],
        'class_1': report['1']['f1-score']
    }

results = {
    'CART': {
        'accuracy': acc_cart,
        'f1_weighted': f1_cart,
        'f1_macro': f1_cart_macro,
        'per_class_f1': per_class_f1(y_test, y_pred_cart)
    },
    'RandomForest': {
        'accuracy': acc_rf,
        'f1_weighted': f1_rf,
        'f1_macro': f1_rf_macro,
        'per_class_f1': per_class_f1(y_test, y_pred_rf)
    },
    'LLM_Enhanced': {
        'accuracy': acc_llm,
        'f1_weighted': f1_llm,
        'f1_macro': f1_llm_macro,
        'per_class_f1': per_class_f1(y_test, y_pred_llm)
    }
}

# 打印汇总表
print("\n===== 汇总性能对比 =====")
print("模型\t\tAcc\tF1(w)\tF1(m)\tF1(neg)\tF1(pos)")
for name, res in results.items():
    print(f"{name:12s}\t{res['accuracy']:.4f}\t{res['f1_weighted']:.4f}\t{res['f1_macro']:.4f}\t"
          f"{res['per_class_f1']['class_0']:.4f}\t{res['per_class_f1']['class_1']:.4f}")

# 选出最佳树（按准确率）
best_name = max(results, key=lambda x: results[x]['accuracy'])
best_tree = None
if best_name == 'CART':
    best_tree = cart
elif best_name == 'RandomForest':
    best_tree = rf
else:
    best_tree = llm_tree

print(f"\n最佳模型: {best_name}, 准确率: {results[best_name]['accuracy']:.4f}")

# 保存最佳树（如果是CART或RF，可保存模型；如果是LLM树，保存树结构）
import pickle
if best_name == 'CART':
    with open('best_tree_cart.pkl', 'wb') as f:
        pickle.dump(cart, f)
elif best_name == 'RandomForest':
    with open('best_tree_rf.pkl', 'wb') as f:
        pickle.dump(rf, f)
else:
    # 保存LLM树对象（包含tree和trace）
    with open('best_tree_llm.pkl', 'wb') as f:
        pickle.dump(llm_tree, f)

# 同时保存LLM树（供Step 2使用）
with open('llm_tree.pkl', 'wb') as f:
    pickle.dump(llm_tree, f)

print("\n所有模型已保存。")
print("Step 1 完成！")