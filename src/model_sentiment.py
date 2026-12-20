import torch
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,classification_report,ConfusionMatrixDisplay
import matplotlib.pyplot as plt

DATA_PATH = r'/kaggle/input/datasets/garrytheglorious/sentimentdataset/sentiment_dataset.csv'  # <-- change to your file
MODEL_NAME = "FacebookAI/xlm-roberta-base"
SAVE_DIR = "/kaggle/working/model"
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["text", "sentiment"]).copy()

df["text"] = df["text"].astype(str).str.strip()
df["sentiment"] = df["sentiment"].astype(str).str.strip()

df = df[(df["text"] != "") & (df["sentiment"] != "")]
df = df.drop_duplicates(subset=["text", "sentiment"])

print("Dataset size after cleaning:", len(df))
print(df["sentiment"].value_counts())

labels_list = sorted(df["sentiment"].unique())
label2id = {label: i for i, label in enumerate(labels_list)}
id2label = {i: label for label, i in label2id.items()}
df["label_id"] = df["sentiment"].map(label2id)

num_labels = len(label2id)
print("Label mapping:", label2id)

train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=SEED,
    stratify=df["label_id"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=SEED,
    stratify=temp_df["label_id"]
)

print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


def make_loader(frame, shuffle):
    ds = SentimentDataset(
        texts=frame["text"].tolist(),
        labels=frame["label_id"].tolist(),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH
    )
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


train_loader = make_loader(train_df, shuffle=True)
val_loader = make_loader(val_df, shuffle=False)
test_loader = make_loader(test_df, shuffle=False)

print("Batches per epoch:", len(train_loader))

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id
)

model.to(device)
print("Model device:", next(model.parameters()).device)

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps
)

def evaluate(loader):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            att_mask = batch["attention_mask"].to(device)
            batch_labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=att_mask)
            logits = outputs.logits

            total_loss += loss_fn(logits, batch_labels).item()
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch_labels.cpu().tolist())

    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision_macro": precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "recall_macro": recall_score(all_labels, all_preds, average="macro", zero_division=0),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
    }


def print_metrics(name, m):
    print(
        f"{name} | Loss: {m['loss']:.4f} | Acc: {m['accuracy']:.4f} | "
        f"Precision(macro): {m['precision_macro']:.4f} | "
        f"Recall(macro): {m['recall_macro']:.4f} | "
        f"F1(macro): {m['f1_macro']:.4f}"
    )
def detailed_evaluation(loader):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            att_mask = batch["attention_mask"].to(device)
            batch_labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=att_mask
            )

            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch_labels.cpu().tolist())

    # Classification report
    print("\n===== CLASSIFICATION REPORT =====")

    print(classification_report(
        all_labels,
        all_preds,
        labels=list(range(num_labels)),
        target_names=labels_list,
        digits=4,
        zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_preds,
        labels=list(range(num_labels))
    )

    print("\n===== CONFUSION MATRIX =====")
    print(cm)

    # Visualize confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels_list
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title("Sentiment Analysis - Confusion Matrix")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        att_mask = batch["attention_mask"].to(device)
        batch_labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(input_ids=input_ids, attention_mask=att_mask)
        loss = loss_fn(outputs.logits, batch_labels)
        total_loss += loss.item()

        if step % 50 == 0:
            print(f"Epoch {epoch + 1} | Batch {step} | Loss: {loss.item():.4f}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/{EPOCHS}, Train loss: {avg_loss:.4f}")

    val_metrics = evaluate(val_loader)
    print_metrics("Validation", val_metrics)

print("\n===== FINAL TEST RESULTS =====")
test_metrics = evaluate(test_loader)
print_metrics("Test", test_metrics)
detailed_evaluation(test_loader)
# model.save_pretrained(SAVE_DIR)
# tokenizer.save_pretrained(SAVE_DIR)
# print(f"\nModel and tokenizer saved to: {SAVE_DIR}")


test_sentences = [
    "болмай жатырго нау",
    "шыга бересын ау",
    "не сұрап жатыр ағай",
    "өте нашар жасалған сапасы",
    "келгеніме өкініп қалдым",
    "завтра смогу но не уверен насчет сегодняшнего",
    "как оги мне надоели",
    "скрипт очень плохо написан",
    "очень доволен,выпустите почащее",
    "неткен керемет көрініс",
]

model.eval()

for sentence in test_sentences:
    encoding = tokenizer(
        sentence,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(
            input_ids=encoding["input_ids"].to(device),
            attention_mask=encoding["attention_mask"].to(device)
        )

        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()
        predicted_sentiment = id2label[prediction]

        probabilities = torch.softmax(logits, dim=1)
        confidence = probabilities[0][prediction].item()

    print(f"Text: {sentence}")
    print(f"Predicted sentiment: {predicted_sentiment}")
    print(f"Confidence: {confidence:.2%}")
    print("-" * 50)