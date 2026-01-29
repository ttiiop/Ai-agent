import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
# 保持之前的修复，只导入需要的类
from transformers import AutoTokenizer, AutoModelForSequenceClassification
# 保持使用 PyTorch 原生优化器
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
import os

# ==========================================
# 1. 配置参数
# ==========================================
MODEL_NAME = 'bert-base-chinese'
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_LEN = 64

# 检测设备
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("🚀 使用 NVIDIA GPU 加速训练")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("🚀 使用 Mac M1/M2 GPU 加速训练")
else:
    device = torch.device("cpu")
    print("🐢 使用 CPU 训练 (速度会慢一些，请耐心等待)")


# ==========================================
# 2. 定义数据集类 (修复了 Tokenizer 调用方式)
# ==========================================
class SupportDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        # 🔴 修复点：将 encode_plus 改为直接调用 tokenizer (...)
        # 这是兼容所有版本的标准写法
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


# ==========================================
# 3. 数据加载与预处理
# ==========================================
print("📊 正在加载数据...")
if not os.path.exists('chinese_support_data.csv'):
    print("❌ 错误：找不到 chinese_support_data.csv 文件，请检查路径！")
    exit()

df = pd.read_csv('chinese_support_data.csv')

df_train, df_val = train_test_split(df, test_size=0.2, random_state=42)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_dataset = SupportDataset(
    df_train.text.to_numpy(),
    df_train.label.to_numpy(),
    tokenizer,
    MAX_LEN
)
val_dataset = SupportDataset(
    df_val.text.to_numpy(),
    df_val.label.to_numpy(),
    tokenizer,
    MAX_LEN
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# ==========================================
# 4. 初始化模型
# ==========================================
print("🧠 正在下载/加载 BERT 模型...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model = model.to(device)

optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)


# ==========================================
# 5. 训练循环 (Training Loop)
# ==========================================
def train_epoch(model, data_loader, optimizer, device, epoch_id):
    model.train()
    total_loss = 0

    print(f"🔄 Epoch {epoch_id + 1}/{EPOCHS} 正在训练...")

    for batch_idx, batch in enumerate(data_loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # 每10个 batch 打印一次，让你知道程序没卡死
        if batch_idx % 10 == 0:
            print(f"  > Batch {batch_idx} Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(data_loader)
    print(f"✅ Epoch {epoch_id + 1} 结束 | 平均 Loss: {avg_loss:.4f}")


# 开始训练
for epoch in range(EPOCHS):
    train_epoch(model, train_loader, optimizer, device, epoch)

# ==========================================
# 6. 保存模型
# ==========================================
save_path = "./saved_model"
if not os.path.exists(save_path):
    os.makedirs(save_path)

print(f"💾 正在保存模型到 {save_path} ...")
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print("🎉 模型保存成功！")


# ==========================================
# 7. 现场演示 (Inference Demo)
# ==========================================
def predict_sentiment(text):
    model.eval()
    encoding = tokenizer(
        text,
        add_special_tokens=True,
        max_length=MAX_LEN,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt',
    )

    input_ids = encoding['input_ids'].flatten().unsqueeze(0).to(device)
    attention_mask = encoding['attention_mask'].flatten().unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()

    return "😡 愤怒/高危" if prediction == 1 else "😐 普通/咨询"


print("\n-----------------------------")
print("🤖 模型测试时刻")
print("-----------------------------")
test_sentences = [
    "你好，请问怎么修改密码？",
    "你们这什么破烂系统，退钱！",
    "呵呵，真是谢谢你们全家了，完全没法用。"
]

for s in test_sentences:
    print(f"输入: {s}")
    print(f"预测: {predict_sentiment(s)}\n")