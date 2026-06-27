import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# 数据（百分数）
models = ['CART', '随机森林', 'LLM增强树']
metrics = ['准确率', 'F1(加权)', 'F1(宏平均)', 'F1(负面)', 'F1(正面)']

data = {
    'CART': [64.0, 52.7, 45.8, 14.3, 77.2],
    '随机森林': [63.5, 51.7, 44.5, 12.1, 77.0],
    'LLM增强树': [67.0, 61.7, 57.1, 36.5, 77.7]
}

# 设置柱状图位置
x = np.arange(len(metrics))  # 指标位置
width = 0.25                 # 柱宽

fig, ax = plt.subplots(figsize=(10, 6))

# 绘制三个模型，分别设置不同填充图案
# hatch: '/' 左斜线, '\\' 右斜线, '' 空白
bars1 = ax.bar(x - width, data['CART'], width, label='CART', 
               hatch='/', edgecolor='black', fill=True, facecolor='white')
bars2 = ax.bar(x, data['随机森林'], width, label='随机森林', 
               hatch='\\', edgecolor='black', fill=True, facecolor='white')
bars3 = ax.bar(x + width, data['LLM增强树'], width, label='LLM增强树', 
               hatch='', edgecolor='black', fill=True, facecolor='white')

# 添加标签、标题和网格
ax.set_xlabel('评估指标', fontsize=12)
ax.set_ylabel('百分比 (%)', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=10)
ax.legend(loc='upper left', frameon=False)

# 设置y轴为百分比格式
ax.set_ylim(0, 100)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{int(y)}%'))

# 添加网格线（仅y方向，灰色虚线）
ax.yaxis.grid(True, linestyle='--', alpha=0.6)
ax.set_axisbelow(True)  # 网格线在柱状图下方

# 在柱子上方添加数值标签（可选）
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 偏移量
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()