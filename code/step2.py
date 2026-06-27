"""
Step 2: 树引导LLM推理 (Tree-Guided Reasoning)
使用 Step 1 中保存的 LLM 增强树，引导本地 Qwen2.5-7B 进行情感分类。
对比组: Zero-shot, CoT, Tree-Guided (共3组)
测试集规模: 50 条
"""

import pickle
import re
import time
import math
from collections import Counter
from typing import List, Dict

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==================== 0. 定义 LLMEnhancedDecisionTree 类（修正正则） ====================
class LLMEnhancedDecisionTree:
    def __init__(self, max_depth=5, min_samples_split=5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
        self.trace = []

    def fit(self, data):
        self.trace = []
        self.tree = self._build_tree(data, depth=0)
        return self.tree

    def _build_tree(self, data, depth):
        labels = [d['label'] for d in data]
        if len(set(labels)) == 1 or depth >= self.max_depth or len(data) < self.min_samples_split:
            majority = max(set(labels), key=labels.count)
            return {'type': 'leaf', 'label': majority}

        candidates = self._get_llm_candidates(data, depth)
        best_gain = -1.0
        best_split = None
        for kw in candidates:
            left, right = self._split_by_keyword(data, kw)
            if not left or not right:
                continue
            gain = self._calc_info_gain([d['label'] for d in left], [d['label'] for d in right])
            if gain > best_gain:
                best_gain = gain
                best_split = (f"contains '{kw}'", left, right)
        if best_split is None or best_gain < 0.01:
            word_counts = Counter()
            for item in data:
                word_counts.update(re.findall(r'[a-zA-Z]{2,}', item['text'].lower()))
            for word, _ in word_counts.most_common(30):
                left, right = self._split_by_keyword(data, word)
                if left and right:
                    gain = self._calc_info_gain([d['label'] for d in left], [d['label'] for d in right])
                    if gain > best_gain:
                        best_gain = gain
                        best_split = (f"contains '{word}'", left, right)
                    if best_gain > 0.1:
                        break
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
            kw_match = re.search(r"'([^']*)'", node['question'])
            if kw_match:
                keyword = kw_match.group(1)
                # 修正：去掉 (?i)，因为 text 已转为小写
                pattern = r'(?<![a-zA-Z])(?<!not\s)(?<!n\'t\s)' + re.escape(keyword) + r'(?![a-zA-Z])'
                if re.search(pattern, text.lower()):
                    node = node['left']
                else:
                    node = node['right']
            else:
                node = node['left']
        return node['label']

    def _split_by_keyword(self, data, keyword):
        left, right = [], []
        # 修正：去掉 (?i)
        pattern = r'(?<![a-zA-Z])(?<!not\s)(?<!n\'t\s)' + re.escape(keyword) + r'(?![a-zA-Z])'
        for item in data:
            text = item['text'].lower()
            if re.search(pattern, text):
                left.append(item)
            else:
                right.append(item)
        return left, right

    def _calc_info_gain(self, left_labels, right_labels):
        def entropy(labels):
            total = len(labels)
            if total == 0:
                return 0.0
            counter = Counter(labels)
            ent = 0.0
            for c in counter.values():
                p = c / total
                ent -= p * math.log2(p)
            return ent
        total = len(left_labels) + len(right_labels)
        all_labels = left_labels + right_labels
        gain = entropy(all_labels) - (
            len(left_labels)/total * entropy(left_labels) +
            len(right_labels)/total * entropy(right_labels)
        )
        return gain

    def _get_llm_candidates(self, data, depth):
        # 用于序列化兼容，Step 2 中不会调用
        return ['good', 'great', 'bad', 'worst', 'excellent']

# ==================== 固定配置 ====================
TEST_CSV = "sst2_test_sample.csv"
MODEL_NAME = "/root/autodl-tmp/model/Qwen2___5-7B-Instruct"
MAX_TEST_SAMPLES = 50
TREE_PKL = "llm_tree.pkl"

# ==================== 1. 加载数据 ====================
def load_subset(csv_path, max_samples):
    df = pd.read_csv(csv_path)
    if len(df) > max_samples:
        df = df.iloc[:max_samples]
    df['text_clean'] = df['text_clean'].fillna('')
    data = []
    for _, row in df.iterrows():
        data.append({
            'text': str(row['text_clean']),
            'label': int(row['label'])
        })
    return data

print("加载测试数据 (50条)...")
test_data = load_subset(TEST_CSV, MAX_TEST_SAMPLES)
y_true = [d['label'] for d in test_data]
print(f"测试集样本数: {len(test_data)}")
print(f"类别分布: {Counter(y_true)}")

# ==================== 2. 加载树 ====================
print("\n加载 Step 1 保存的 LLM 增强树...")
with open(TREE_PKL, 'rb') as f:
    llm_tree = pickle.load(f)
print("树加载完成。")

# ==================== 3. 加载 LLM ====================
print("\n加载 Qwen 模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)
print("模型加载完成。")

def call_llm(prompt: str, max_new_tokens: int = 250, temperature: float = 0.1) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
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

# ==================== 4. 决策路径提取（修正正则） ====================
def get_decision_path(tree, text: str) -> List[str]:
    path = []
    node = tree.tree
    while node['type'] != 'leaf':
        kw_match = re.search(r"'([^']*)'", node['question'])
        if kw_match:
            keyword = kw_match.group(1)
            # 修正：去掉 (?i)
            pattern = r'(?<![a-zA-Z])(?<!not\s)(?<!n\'t\s)' + re.escape(keyword) + r'(?![a-zA-Z])'
            if re.search(pattern, text.lower()):
                path.append(node['question'])
                node = node['left']
            else:
                path.append(f"NOT ({node['question']})")
                node = node['right']
        else:
            path.append(node['question'])
            node = node['left']
    return path

def tree_guided_prompt(text: str, tree) -> str:
    path = get_decision_path(tree, text)
    path_str = " -> ".join(path) if path else "无明确路径"
    prediction = tree.predict(text)
    label_map = {0: "负面", 1: "正面"}
    prompt = f"""【背景】你是一个文本情感分类助手。下面提供了一段文本，以及一棵决策树对该文本的推理路径。

【决策树的推理路径】
{path_str}
决策树预测结果：{label_map[prediction]} (数字表示为 {prediction})

【待分类文本】
{text}

【任务】
请参考上述决策树的推理路径，验证其是否合理，然后给出你的最终分类结果。
注意：你只需输出一个数字，0 表示负面，1 表示正面。不要输出其他内容。
最终答案："""
    return prompt

def zero_shot_prompt(text: str) -> str:
    return f"""请对以下文本进行情感分类，输出 0（负面）或 1（正面）。只输出数字，不要解释。

文本：{text}
分类结果："""

def cot_prompt(text: str) -> str:
    return f"""请对以下文本进行情感分类。请先逐步分析文本中的情感线索，然后给出最终结论。
注意：你只需在最后输出一个数字，0 表示负面，1 表示正面。

文本：{text}
分析过程："""

# ==================== 5. 评估函数 ====================
def evaluate_method(test_data, method_name, prompt_func, use_tree=False):
    predictions = []
    times = []
    print(f"\n>>> 开始评估: {method_name}")
    for i, sample in enumerate(test_data):
        text = sample['text']
        if use_tree:
            prompt = prompt_func(text, llm_tree)
        else:
            prompt = prompt_func(text)
        start = time.time()
        response = call_llm(prompt, max_new_tokens=250, temperature=0.1)
        elapsed = time.time() - start
        times.append(elapsed)
        # 解析输出
        match = re.search(r'\b([01])\b', response)
        if match:
            pred = int(match.group(1))
        else:
            if use_tree:
                pred = llm_tree.predict(text)
            else:
                if '正面' in response or 'positive' in response.lower():
                    pred = 1
                elif '负面' in response or 'negative' in response.lower():
                    pred = 0
                else:
                    pred = 0
        predictions.append(pred)
        if (i+1) % 10 == 0:
            print(f"  已处理 {i+1}/{len(test_data)} 条")
    return predictions, times

# ==================== 6. 主实验 ====================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("Step 2: 树引导LLM推理实验")
    print("="*50)

    results = {}
    pred_zs, time_zs = evaluate_method(test_data, "Zero-shot", zero_shot_prompt, use_tree=False)
    results['Zero-shot'] = {'pred': pred_zs, 'time': time_zs}
    pred_cot, time_cot = evaluate_method(test_data, "CoT", cot_prompt, use_tree=False)
    results['CoT'] = {'pred': pred_cot, 'time': time_cot}
    pred_tg, time_tg = evaluate_method(test_data, "Tree-Guided", tree_guided_prompt, use_tree=True)
    results['Tree-Guided'] = {'pred': pred_tg, 'time': time_tg}

    # 汇总
    print("\n" + "="*50)
    print("Step 2 性能对比结果")
    print("="*50)
    summary = []
    for name, res in results.items():
        y_pred = res['pred']
        acc = accuracy_score(y_true, y_pred)
        f1_w = f1_score(y_true, y_pred, average='weighted')
        f1_m = f1_score(y_true, y_pred, average='macro')
        avg_time = sum(res['time'])/len(res['time']) if res['time'] else 0
        summary.append({
            'Method': name,
            'Accuracy': acc,
            'F1 (weighted)': f1_w,
            'F1 (macro)': f1_m,
            'Avg Time (s)': avg_time
        })
        print(f"\n【{name}】")
        print(f"  准确率: {acc:.4f}")
        print(f"  加权F1: {f1_w:.4f}")
        print(f"  宏平均F1: {f1_m:.4f}")
        print(f"  平均耗时: {avg_time:.3f} 秒/条")

    df_summary = pd.DataFrame(summary)
    print("\n" + "-"*50)
    print("汇总表格:")
    print(df_summary.to_string(index=False))

    best = max(summary, key=lambda x: x['Accuracy'])
    print("\n" + "="*50)
    print(f"🏆 最佳推理方法: {best['Method']}")
    print(f"   准确率: {best['Accuracy']:.4f}")
    print(f"   加权F1: {best['F1 (weighted)']:.4f}")

    # 保存结果
    import json
    result_data = {
        'test_texts': [d['text'] for d in test_data],
        'true_labels': y_true,
        'predictions': {k: v['pred'] for k, v in results.items()},
        'best_method': best['Method'],
    }
    with open('step2_results.json', 'w') as f:
        json.dump(result_data, f, indent=2)
    print("\n结果已保存至 step2_results.json")

    # 若最佳是 Tree-Guided，保存输出供 Step3
    if best['Method'] == 'Tree-Guided':
        print("\n保存 Tree-Guided 原始推理输出 (供 Step 3 蒸馏)...")
        tg_prompts, tg_outputs = [], []
        for sample in test_data:
            prompt = tree_guided_prompt(sample['text'], llm_tree)
            tg_prompts.append(prompt)
            response = call_llm(prompt, max_new_tokens=250, temperature=0.1)
            tg_outputs.append(response)
        with open('step2_treeguided_outputs.json', 'w') as f:
            json.dump({
                'prompts': tg_prompts,
                'outputs': tg_outputs,
                'texts': [d['text'] for d in test_data],
                'labels': y_true
            }, f, indent=2)
        print("已保存。")
    else:
        print(f"\n保存 {best['Method']} 原始推理输出 (供 Step 3 蒸馏)...")
        best_prompts, best_outputs = [], []
        for sample in test_data:
            if best['Method'] == 'CoT':
                prompt = cot_prompt(sample['text'])
            else:
                prompt = zero_shot_prompt(sample['text'])
            best_prompts.append(prompt)
            response = call_llm(prompt, max_new_tokens=250, temperature=0.1)
            best_outputs.append(response)
        with open('step2_best_outputs.json', 'w') as f:
            json.dump({
                'prompts': best_prompts,
                'outputs': best_outputs,
                'texts': [d['text'] for d in test_data],
                'labels': y_true
            }, f, indent=2)
        print("已保存。")

    print("\nStep 2 全部完成！")