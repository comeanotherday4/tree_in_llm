import pandas as pd
import re
import pyarrow as pa
import pyarrow.ipc as ipc

# ==================== 辅助函数：读取 AG News Arrow 文件 ====================
def read_arrow_to_pandas(file_path):
    """
    尝试以不同格式读取 Arrow 文件，返回 pandas DataFrame。
    """
    with open(file_path, "rb") as f:
        data = f.read()
    # 先尝试作为随机访问文件（Feather V2 格式）
    try:
        reader = ipc.open_file(pa.BufferReader(data))
        table = reader.read_all()
        return table.to_pandas()
    except pa.ArrowInvalid:
        # 再尝试作为流式格式
        try:
            reader = ipc.open_stream(pa.BufferReader(data))
            table = reader.read_all()
            return table.to_pandas()
        except pa.ArrowInvalid as e:
            raise RuntimeError(f"无法解析 Arrow 文件 {file_path}: {e}")

# ==================== 加载 SST-2 ====================
sst2_train = pd.read_parquet("dataset/sst2/data/train-00000-of-00001.parquet")
sst2_train.rename(columns={'sentence': 'text'}, inplace=True)

# 抽取子集
sst2_train_sample = sst2_train#.sample(n=1000, random_state=42)
sst2_test_sample  = sst2_train#.sample(n=500,  random_state=123)

# ==================== 加载 AG News ====================
ag_train = read_arrow_to_pandas("dataset/ag_news/dataset/train/data-00000-of-00001.arrow")

# 检查并统一文本列名
possible_text_cols = ['text', 'description', 'title']
found_col = None
for col in possible_text_cols:
    if col in ag_train.columns:
        found_col = col
        break
if found_col is None:
    raise KeyError("AG News 数据中未找到文本列，请检查实际列名。")
if found_col != 'text':
    ag_train.rename(columns={found_col: 'text'}, inplace=True)
# 确保标签列名为 'label'（通常已是 'label'）
if 'label' not in ag_train.columns:
    # 若存在 'class' 或其他名称，可在此添加映射
    pass

# 抽取子集
ag_train_sample = ag_train.sample(n=1000, random_state=42)
ag_test_sample  = ag_train.sample(n=500,  random_state=123)

# ==================== 文本清洗函数 ====================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ==================== 清洗并保存 SST-2 ====================
sst2_train_sample['text_clean'] = sst2_train_sample['text'].apply(clean_text)
sst2_test_sample['text_clean']  = sst2_test_sample['text'].apply(clean_text)

sst2_train_sample.to_csv("sst2_train_sample.csv", index=False)
sst2_test_sample.to_csv("sst2_test_sample.csv", index=False)

# ==================== 清洗并保存 AG News ====================
ag_train_sample['text_clean'] = ag_train_sample['text'].apply(clean_text)
ag_test_sample['text_clean']  = ag_test_sample['text'].apply(clean_text)

#ag_train_sample.to_csv("ag_news_train_sample.csv", index=False)
#ag_test_sample.to_csv("ag_news_test_sample.csv", index=False)

print("所有数据已保存至本地 CSV 文件。")