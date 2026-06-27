import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import cross_val_score
import numpy as np

# 读取数据
train_sample = pd.read_csv("sst2_train_sample.csv")
test_sample = pd.read_csv("sst2_test_sample.csv")

# 处理缺失值
train_sample['text_clean'] = train_sample['text_clean'].fillna('')
test_sample['text_clean'] = test_sample['text_clean'].fillna('')
# 特征提取（可调大 max_features）
vectorizer = CountVectorizer(max_features=1000, stop_words='english')
X_train = vectorizer.fit_transform(train_sample['text_clean']).toarray()
X_test = vectorizer.transform(test_sample['text_clean']).toarray()
y_train = train_sample['label'].values
y_test = test_sample['label'].values

# ==================== CART 决策树 ====================
cart = DecisionTreeClassifier(max_depth=5, random_state=42)
# 交叉验证
cv_scores = cross_val_score(cart, X_train, y_train, cv=5, scoring='accuracy')
print(f"CART 交叉验证准确率: {np.mean(cv_scores):.4f} (±{np.std(cv_scores):.4f})")

cart.fit(X_train, y_train)
y_pred_cart = cart.predict(X_test)
acc_cart = accuracy_score(y_test, y_pred_cart)
f1_cart = f1_score(y_test, y_pred_cart, average='weighted')
print(f"CART - Accuracy: {acc_cart:.4f}, F1: {f1_cart:.4f}")

# 输出决策规则到文件
tree_rules = export_text(cart, feature_names=list(vectorizer.get_feature_names_out()))
with open("cart_rules.txt", "w", encoding="utf-8") as f:
    f.write(tree_rules)
print("决策树规则已保存至 cart_rules.txt")

# ==================== 随机森林 ====================
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf, average='weighted')
print(f"Random Forest - Accuracy: {acc_rf:.4f}, F1: {f1_rf:.4f}")

# 输出特征重要性（Top 10）
importances = rf.feature_importances_
feature_names = vectorizer.get_feature_names_out()
sorted_idx = np.argsort(importances)[::-1][:10]
print("Top 10 important features:")
for i, idx in enumerate(sorted_idx):
    print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")

# 可选：完整分类报告
print("\n随机森林分类报告:")
print(classification_report(y_test, y_pred_rf, target_names=['negative', 'positive']))