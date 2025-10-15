import os
import csv
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, classification_report
from ref.full import ClassificationHead, UpgradedMLPFeatureTransformer

# -------------------
# 配置
# -------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("当前设备:", device)

model_name = "dmis-lab/biobert-large-cased-v1.1"
data_dir = "./data"  # 数据根目录
checkpoint_path = "./best_finetuned_clinical_model.pth"  # 训练保存的最佳模型
output_csv = "./prediction_results.csv"
error_csv = "./wrong_predictions.csv"

EXPECTED_FOLDERS = ["非难治病历", "难治病历"]
label_map = {EXPECTED_FOLDERS[0]: 0, EXPECTED_FOLDERS[1]: 1}
reverse_label_map = {v: k for k, v in label_map.items()}

# -------------------
# 加载 tokenizer 和 Biobert
# -------------------
print("加载 tokenizer 和 Biobert ...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
biobert = AutoModel.from_pretrained(model_name, trust_remote_code=True, use_safetensors=True).to(device)

# -------------------
# 初始化 FeatureTransformer 和 ClassificationHead
# -------------------
hidden_size = biobert.config.hidden_size  # large version: 1024
feature_transformer = UpgradedMLPFeatureTransformer(in_dim=hidden_size).to(device)
classifier = ClassificationHead().to(device)

# -------------------
# 加载 checkpoint 权重
# -------------------
print("加载模型参数 ...")
checkpoint = torch.load(checkpoint_path, map_location=device)

if "biobert" in checkpoint:
    biobert.load_state_dict(checkpoint["biobert"])
else:
    print("⚠️ 警告: checkpoint 中未包含 biobert 参数，将使用原始权重")

feature_transformer.load_state_dict(checkpoint["feature_transformer"])
classifier.load_state_dict(checkpoint["classifier"])

biobert.eval()
feature_transformer.eval()
classifier.eval()

# -------------------
# 预测函数
# -------------------
def predict(text: str):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = biobert(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        features = feature_transformer(cls_emb)
        logits = classifier(features)
        pred_id = int(torch.argmax(logits, dim=1).item())
    return pred_id

# -------------------
# 遍历数据并预测
# -------------------
results = []
true_labels, pred_labels = [], []

print("开始预测中...")
for folder_name in sorted(os.listdir(data_dir)):
    folder_path = os.path.join(data_dir, folder_name)
    if folder_name not in label_map or not os.path.isdir(folder_path):
        continue

    true_label_id = label_map[folder_name]
    for fname in sorted(os.listdir(folder_path)):
        if not fname.lower().endswith(".txt"):
            continue

        file_path = os.path.join(folder_path, fname)
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
            if not text:
                continue

        pred_id = predict(text)
        results.append((file_path, folder_name, reverse_label_map[pred_id]))
        true_labels.append(true_label_id)
        pred_labels.append(pred_id)

        print(f"{fname} -> 预测: {reverse_label_map[pred_id]} | 实际: {folder_name}")

# -------------------
# 计算并保存结果
# -------------------
acc = accuracy_score(true_labels, pred_labels)
print(f"\n✅ 总样本数: {len(true_labels)}")
print(f"✅ 总体准确率: {acc * 100:.2f}%")
print("\n详细分类报告:\n")
print(classification_report(
    true_labels,
    pred_labels,
    target_names=EXPECTED_FOLDERS,
    zero_division=0
))

# 保存所有预测结果
with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["file_path", "true_label", "pred_label"])
    writer.writerows(results)
print(f"💾 所有预测结果已保存至: {output_csv}")

# 保存错分样本
wrong_rows = [r for r in results if r[1] != r[2]]
with open(error_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["file_path", "true_label", "pred_label"])
    writer.writerows(wrong_rows)
print(f"💾 错分样本已保存至: {error_csv} (共 {len(wrong_rows)} 条)")
