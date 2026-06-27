import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# 数据
methods = ['Zero-shot', 'CoT', 'Tree-Guided']
metrics = ['准确率', 'F1(加权)', 'F1(宏平均)']
accuracy = [92.0, 46.0, 82.0]
f1_weighted = [91.96, 28.99, 81.85]
f1_macro = [91.88, 31.51, 81.64]
time_per_sample = [0.069, 2.544, 0.070]   # 秒/条

x = np.arange(len(methods))          # 方法的位置
width = 0.2                          # 柱宽（三个柱子并排）

fig, ax1 = plt.subplots(figsize=(10, 6))

# ----- 柱状图（性能指标）-----
# 为每个指标设计不同的填充图案（黑白打印友好）
hatches = ['/', '\\', '']   # 左斜线、右斜线、空白
colors = ['white', 'white', 'white']  # 均填充白色，仅靠hatch区分
edgecolors = ['black', 'black', 'black']

bars1 = ax1.bar(x - width, accuracy, width, label='准确率',
                hatch=hatches[0], edgecolor=edgecolors[0], fill=True, facecolor='white')
bars2 = ax1.bar(x, f1_weighted, width, label='F1(加权)',
                hatch=hatches[1], edgecolor=edgecolors[1], fill=True, facecolor='white')
bars3 = ax1.bar(x + width, f1_macro, width, label='F1(宏平均)',
                hatch=hatches[2], edgecolor=edgecolors[2], fill=True, facecolor='white')

ax1.set_xlabel('推理方法', fontsize=12)
ax1.set_ylabel('百分比 (%)', fontsize=12, color='black')
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=11)
ax1.set_ylim(0, 120)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{int(y)}%'))
ax1.tick_params(axis='y', labelcolor='black')

# 网格线
ax1.grid(axis='y', linestyle='--', alpha=0.5)
ax1.set_axisbelow(True)

# ----- 折线图（平均耗时）-----
ax2 = ax1.twinx()
ax2.plot(x, time_per_sample, color='black', marker='s', linewidth=2, markersize=8,
         label='平均耗时 (秒/条)')
ax2.set_ylabel('耗时 (秒/条)', fontsize=12, color='black')
ax2.tick_params(axis='y', labelcolor='black')
ax2.set_ylim(0, max(time_per_sample)*1.2)

# 在折线上添加数值标签
for i, v in enumerate(time_per_sample):
    ax2.annotate(f'{v:.3f}s', (x[i], v),
                 xytext=(0, 10), textcoords='offset points',
                 ha='center', va='bottom', fontsize=9)

# ----- 图例合并 -----
# 分别获取两个轴的图例元素
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', frameon=False)

# ----- 添加柱顶数值标签（可选）-----
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}%',
                     xy=(bar.get_x() + bar.get_width()/2, height),
                     xytext=(0, 3), textcoords='offset points',
                     ha='center', va='bottom', fontsize=8)

plt.title('LLM推理方法性能对比', fontsize=14)
plt.tight_layout()
plt.savefig('llm_inference_comparison.png', dpi=300, bbox_inches='tight')
plt.show()