import os
import random
import re
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score
from ref.full import ClassificationHead, UpgradedMLPFeatureTransformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("当前设备:", device)

model_name = "dmis-lab/biobert-large-cased-v1.1"
checkpoint_path = "./best_finetuned_clinical_model.pth"
data_dir = "./data"
print("开始加载模型，需要等待几分钟。。。")
tokenizer = AutoTokenizer.from_pretrained(model_name)
biobert = AutoModel.from_pretrained(
    model_name,
    trust_remote_code=True,
    use_safetensors=True
).to(device)

hidden_size = biobert.config.hidden_size
print(f"✅ BioBERT hidden size: {hidden_size}")


for name, param in biobert.named_parameters():
    if "encoder.layer.23" in name or "encoder.layer.11" in name:
        param.requires_grad = True   #可训练（反向传播时会计算梯度并更新）
    else:
        param.requires_grad = False


class ClinicalTextDataset(Dataset):
    def __init__(self, data_root, tokenizer):
        self.samples = []
        self.tokenizer = tokenizer

        def shuffle_sentences(text):
            sentences = re.split(r'([。！？])', text)
            combined = [s + sentences[i+1] for i, s in enumerate(sentences[:-1:2])]
            if len(sentences) % 2 != 0:
                combined.append(sentences[-1])
            random.shuffle(combined)
            return "".join(combined)

        for label_name, label in [("难治病历", 1), ("非难治病历", 0)]:
            folder_path = os.path.join(data_root, label_name)
            if not os.path.exists(folder_path):
                print(f"⚠️ 未找到 {folder_path}")
                continue
            for fname in os.listdir(folder_path):
                if fname.endswith(".txt"):
                    file_path = os.path.join(folder_path, fname)
                    with open(file_path, "r", encoding="utf-8") as f:
                        text = f.read().strip()
                        if len(text) == 0:
                            continue

                        # 如果文件名包含“副本”，做语句乱序增强
                        if "副本" in fname:
                            text = shuffle_sentences(text)

                        self.samples.append((text, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=512
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        return inputs, torch.tensor(label, dtype=torch.long)

dataset = ClinicalTextDataset(data_dir, tokenizer)


feature_transformer = UpgradedMLPFeatureTransformer().to(device)
classifier = ClassificationHead().to(device)

num_non_hard = sum(1 for _, l in dataset.samples if l == 0)
num_hard = sum(1 for _, l in dataset.samples if l == 1)
p0, p1 = num_non_hard / (num_non_hard + num_hard), num_hard / (num_non_hard + num_hard)
classifier.fc.bias.data = torch.log(torch.tensor([p0 / p1, p1 / p0]))

class FullModel(nn.Module):
    def __init__(self, biobert, feature_transformer, classifier):
        super().__init__()
        self.biobert = biobert
        self.feature_transformer = feature_transformer
        self.classifier = classifier

    def forward(self, input_ids, attention_mask):
        outputs = self.biobert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        features = self.feature_transformer(cls_emb)
        return self.classifier(features)

model = FullModel(biobert, feature_transformer, classifier).to(device)

# 划分训练集和验证集
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)

train_labels = [train_dataset[i][1].item() for i in range(len(train_dataset))]
class_counts = [train_labels.count(0), train_labels.count(1)]
weights = [len(train_labels)/c for c in class_counts]
weights_tensor = torch.tensor(weights, dtype=torch.float).to(device)

criterion = nn.CrossEntropyLoss(weight=weights_tensor)
optimizer = AdamW(
    list(feature_transformer.parameters()) + list(classifier.parameters()) +
    [p for p in biobert.parameters() if p.requires_grad],
    lr=1e-5
)

# 学习率调度器（验证集准确率不提升时降低 LR）
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

num_epochs = 32
best_val_acc = 0.0
early_stop_patience = 5
no_improve_epochs = 0

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        inputs, labels = batch
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)

    # 验证
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            inputs, labels = batch
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            labels = labels.to(device)
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    val_acc = accuracy_score(all_labels, all_preds)

    print(f"Epoch {epoch+1}/{num_epochs} - 训练损失: {avg_loss:.4f} - 验证准确率: {val_acc:.4f}")

    # 学习率调度器 step
    scheduler.step(val_acc)

    # 保存最佳模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        no_improve_epochs = 0
        torch.save({
            "biobert": biobert.state_dict(),
            "feature_transformer": feature_transformer.state_dict(),
            "classifier": classifier.state_dict()
        }, checkpoint_path)
        print(f"💾 已保存最佳模型 checkpoint (val_acc={best_val_acc:.4f})")

print("✅ 训练结束，最佳模型已保存。")