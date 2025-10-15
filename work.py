import os

import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.cluster import KMeans

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("当前设备：", device)

model_name = "dmis-lab/biobert-large-cased-v1.1"

print("正在加载 Biobert 模型 可能需要几分钟...")
tokenzier = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device)
model.eval()
print("模型加载完成")

data_dir = "./现病史"
all_embeddings = []
file_names = []

for file_name in os.listdir(data_dir):
    if file_name.endswith(".txt"):
        file_path = os.path.join(data_dir,file_name)
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read().strip()
        if len(text) == 0:
            continue
        inputs = tokenzier(
            text,
            return_tensors = "pt",
            truncation = True,
            padding = True,
            max_length = 512
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        embedding = outputs.last_hidden_state[:,0,:].cpu()
        all_embeddings.append(embedding)
        file_names.append(file_name)
if len(all_embeddings) == 0:
    raise ValueError("未在目录中找到可用的数据文件")
embeddings = torch.cat(all_embeddings, dim = 0)
print(f"共提取到 {len(embeddings)} 条样本的特征，向量维度为 {embeddings.shape[1]}")
torch.save(embeddings, "现病史_Biobert_embeddings.pt")
print("已保存特征向量文件：现病史_Biobert_embeddings.pt")

print("正在进行KMeans聚类（0/1）...")
kmeans = KMeans(n_clusters = 2, random_state = 42)
kmeans.fit(embeddings)

labels = kmeans.labels_
print("\n聚类结果")
for fname, label in zip(file_names, labels):
    print(f"{fname}  ->  {label}")
with open("聚类结果.txt", "w", encoding="utf-8") as f:
    for fname, label in zip(file_names, labels):
        f.write(f"{fname}\t{label}\n")
print("\n已保存聚类结果到：聚类结果.txt")