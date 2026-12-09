import torch
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

df = pd.read_csv(r'C:\Users\ramaz\Desktop\diplom\data\id\language_id.csv')
# print(df.head())
# print(df["language"].value_counts())
df = df.dropna(subset=["text","language"]).copy()

df["text"] = df["text"].astype(str)
df["language"] = df["language"].astype(str)

df["text"] = df["text"].str.strip()
df["language"] = df["language"].str.strip()

df = df[
    (df["text"] != "") & 
    (df["language"] != "") 

]

df = df.drop_duplicates(subset = ["text","language"])

# print("dataset size after cleanin",len(df))
labels = sorted(df["language"].unique())

labeltoid = {label:i for i,label in enumerate(labels)}
idtolabel = {i:label for label,i in labeltoid.items()}
df["label_id"] = df["language"].map(labeltoid)
# print("Label mapping:", labeltoid)
# print(df[["text", "language", "label_id"]].head())

num_labels = len(labeltoid)
# print(num_labels)
model_name = "FacebookAI/xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)

class ldataset(Dataset):
    def __init__(self,texts,labels,tokenizer,max_length = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self,idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            truncation = True,
            padding = "max_length",
            max_length=self.max_length,
            return_tensors = "pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }



dataset = ldataset(
    texts=df["text"].tolist(),
    labels=df["label_id"].tolist(),
    tokenizer=tokenizer,
    max_length=128
)

train_loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)

print("Training examples:", len(dataset))
print("Batches per epoch:", len(train_loader))



model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    id2label=idtolabel,
    label2id=labeltoid
)

model.to(device)
print("Model device:", next(model.parameters()).device)

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(),lr = 2e-5) 

model.train()

for i in range(10):

    total_loss = 0
    counter = 0
    for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        att_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids = input_ids,
            attention_mask = att_mask
        )

        logits = outputs.logits
        loss = loss_fn(logits,labels)
        total_loss += loss.item()
    

        if counter % 50 == 0:
            print(f'Batch{counter};Loss:', loss.item())
        counter += 1

        loss.backward()

        optimizer.step()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {i + 1}/10, Loss: {avg_loss:.4f}")

test_sentences = [
    "озимиз тандаймызба оны",
    "Мен университетке барып келдім.",
    "Жаңа жыл мерекесі кезеңіндегі оқу үдерісінің кестесі",
    "Маған машиналық оқыту қызық.",
    "немесе сенің солай жазған",
    "бағаларымызды білсек бола ма дедім",
    "Сегодня погода очень хорошая.",
    "Я сегодня ходил в университет.",
    "Столица России — Москва.",
    "Мне интересно машинное обучение.",
    "Может она не будет успевать",
    "чтоб вместо окна у нас урок был",
    "Если ей удобно будет",
    "А вы все согласны поменять кэпстоун который в пятницу в 12?",
    "Что должно было прийти",
    "Я думал никто не придет"
]

model.eval()

for sentence in test_sentences:
    encoding = tokenizer(
        sentence,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(
            input_ids=encoding["input_ids"].to(device),
            attention_mask=encoding["attention_mask"].to(device)
        )

        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()
        predicted_language = idtolabel[prediction]

        probabilities = torch.softmax(logits, dim=1)
        confidence = probabilities[0][prediction].item()

    print(f"Text: {sentence}")
    print(f"Predicted language: {predicted_language}")
    print(f"Confidence: {confidence:.2%}")
    print("-" * 50)