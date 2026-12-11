import json
import re
import random

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report


DATA_PATH = r"C:\Users\ramaz\Desktop\diplom\data\cs\codeswitch.jsonl"
MODEL_NAME = "FacebookAI/xlm-roberta-base"
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 5
LR = 2e-5
SEED = 42
SAVE_DIR = "xlmr_codeswitch_token"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    torch.cuda.manual_seed_all(SEED)
use_amp = device.type == "cuda"  # mixed precision only on GPU

samples = []
with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        tokens = [str(t).strip() for t in row.get("tokens", [])]
        tags = [str(t).strip() for t in row.get("tags", [])]

        if not tokens or len(tokens) != len(tags):
            continue
        pairs = [(tok, tag) for tok, tag in zip(tokens, tags) if tok and tag]
        if not pairs:
            continue
        tokens, tags = zip(*pairs)
        samples.append({"tokens": list(tokens), "tags": list(tags)})

print("Sentences loaded:", len(samples))

seen = set()
unique = []
for s in samples:
    key = (tuple(s["tokens"]), tuple(s["tags"]))
    if key not in seen:
        seen.add(key)
        unique.append(s)
samples = unique
print("Sentences after dedup:", len(samples))

labels = sorted({tag for s in samples for tag in s["tags"]})
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for l, i in label2id.items()}
num_labels = len(labels)
print("Tags:", label2id)

train_samples, val_samples = train_test_split(
    samples, test_size=0.1, random_state=SEED
)
print("Train:", len(train_samples), "| Val:", len(val_samples))

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class TokenDataset(Dataset):
    def __init__(self, samples, tokenizer, label2id, max_length=128):
        self.samples = samples
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        enc = self.tokenizer(
            s["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
        )

        word_ids = enc.word_ids()
        label_ids = []
        prev_word = None
        for w in word_ids:
            if w is None:
                label_ids.append(-100)              # special tokens
            elif w != prev_word:
                label_ids.append(self.label2id[s["tags"][w]])  # first subword
            else:
                label_ids.append(-100)              # other subwords
            prev_word = w

        enc["labels"] = label_ids
        return enc


train_ds = TokenDataset(train_samples, tokenizer, label2id, MAX_LENGTH)
val_ds = TokenDataset(val_samples, tokenizer, label2id, MAX_LENGTH)

collator = DataCollatorForTokenClassification(tokenizer)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator,
    pin_memory=(device.type == "cuda"),
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collator,
    pin_memory=(device.type == "cuda"),
)

print("Batches per epoch:", len(train_loader))

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
)
model.to(device)
print("Model device:", next(model.parameters()).device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps,
)
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

def evaluate(loader, report=False):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(**batch)
            total_loss += outputs.loss.item()

            preds = outputs.logits.argmax(dim=-1)
            mask = batch["labels"] != -100
            all_preds.extend(preds[mask].cpu().tolist())
            all_labels.extend(batch["labels"][mask].cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    if report:
        print(classification_report(
            all_labels, all_preds,
            labels=list(range(num_labels)),
            target_names=labels, digits=4, zero_division=0,
        ))
    return total_loss / len(loader), acc, f1

best_f1 = 0.0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for step, batch in enumerate(train_loader):
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(**batch)   # loss ignores -100 labels automatically
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        if step % 50 == 0:
            print(f"Epoch {epoch + 1} | Batch {step} | Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)
    val_loss, val_acc, val_f1 = evaluate(val_loader)
    print(
        f"Epoch {epoch + 1}/{EPOCHS} | train loss {avg_loss:.4f} | "
        f"val loss {val_loss:.4f} | val acc {val_acc:.4f} | val macro-F1 {val_f1:.4f}"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        model.save_pretrained(SAVE_DIR)
        tokenizer.save_pretrained(SAVE_DIR)
        print(f"  -> saved best model (macro-F1 {best_f1:.4f})")

model = AutoModelForTokenClassification.from_pretrained(SAVE_DIR).to(device)
print("\nFinal validation report (best checkpoint):")
evaluate(val_loader, report=True)

pure_kazakh = [
    "Мен университетке барып келдім.",
    "Маған машиналық оқыту қызық.",
    "Жаңа жыл мерекесі кезеңіндегі оқу үдерісінің кестесі",
    "бағаларымызды білсек бола ма дедім",
    "Қазақстанның астанасы — Астана.",
]

pure_russian = [
    "Сегодня погода очень хорошая.",
    "Я сегодня ходил в университет.",
    "Мне интересно машинное обучение.",
    "Может она не будет успевать",
    "Столица России — Москва.",
]

mixed_kk_ru = [
    "Мен бүгін университетке бардым, но лекция отменили болды.",
    "Ертең дедлайн, а я ещё ничего не жасадым.",
    "Сен кеше сообщение жібердің бе, я не увидел.",
    "Бізге этот проект керек, өйткені преподаватель так сказал.",
    "Капстоун жұмысын в пятницу тапсыру керек.",
    "Маған очень қызық машинное обучение.",
    "Қазір я домой барып жатырмын, потом позвоню.",
    "Группа чатына жаз, барлығы согласны ма?",
    "Сабақ закончился, енді кафеге барайық.",
    "Мен думаю, бұл тапсырманы бірге жасасақ жақсы болады.",
]

test_groups = [
    ("PURE KAZAKH", pure_kazakh),
    ("PURE RUSSIAN", pure_russian),
    ("MIXED KAZAKH/RUSSIAN", mixed_kk_ru),
]

word_pattern = re.compile(r"\w+(?:-\w+)*", re.UNICODE)  # words only, punctuation dropped


def predict_tokens(sentence):
    words = word_pattern.findall(sentence)
    if not words:
        return [], [], []

    enc = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    word_ids = enc.word_ids(batch_index=0)
    inputs = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(**inputs).logits

    probs = torch.softmax(logits.float(), dim=-1)[0]
    pred_ids = probs.argmax(dim=-1).tolist()

    tags, confs = [], []
    seen_words = set()
    for pos, w in enumerate(word_ids):
        if w is None or w in seen_words:
            continue
        seen_words.add(w)                      # first subword represents the word
        tags.append(id2label[pred_ids[pos]])
        confs.append(probs[pos, pred_ids[pos]].item())

    return words[:len(tags)], tags, confs


model.eval()

for group_name, sentences in test_groups:
    print("\n" + "=" * 60)
    print(group_name)
    print("=" * 60)

    for sentence in sentences:
        words, tags, confs = predict_tokens(sentence)

        print(f"Text: {sentence}")
        print("Tokens:", " ".join(f"{w}/{t}" for w, t in zip(words, tags)))
        print("Confidences:", " ".join(f"{c:.0%}" for c in confs))

        unique_tags = set(tags)
        if len(unique_tags) > 1:
            print(f"Code-switched sentence: {sorted(unique_tags)}")
        else:
            print(f"Monolingual sentence: {sorted(unique_tags)}")
        print("-" * 60)