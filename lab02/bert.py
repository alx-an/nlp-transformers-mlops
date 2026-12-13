"""Дообучение BERT для определения тональности отзыва."""

import argparse, json, random
from pathlib import Path
import pyarrow.parquet as pq
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data", type=Path, required=True, help="Папка с train, validation и test.parquet"
)
parser.add_argument("--model", default="google/bert_uncased_L-2_H-128_A-2")
args = parser.parse_args()
out = Path(__file__).parent
torch.manual_seed(32)
torch.set_num_threads(3)
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)


def sample(split, n):
    rows = pq.read_table(args.data / (split + ".parquet")).to_pylist()
    rng = random.Random(32)
    return sum(
        (rng.sample([r for r in rows if r["label"] == c], n // 2) for c in [0, 1]), []
    )


train = sample("train", 1200)
valid = sample("validation", 240)
test = sample("test", 400)


def encode(rows):
    return tokenizer(
        [r["text"] for r in rows],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=80,
    )


def metrics(rows):
    preds = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            preds.extend(model(**encode(rows[i : i + 32])).logits.argmax(1).tolist())
    labels = [r["label"] for r in rows]
    return dict(
        accuracy=accuracy_score(labels, preds),
        f1=f1_score(labels, preds),
        count=len(rows),
    )


optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
history = []
for epoch in range(4):
    model.train()
    random.Random(32 + epoch).shuffle(train)
    losses = []
    for i in range(0, len(train), 24):
        batch = train[i : i + 24]
        loss = model(
            **encode(batch), labels=torch.tensor([r["label"] for r in batch])
        ).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    history.append(
        dict(epoch=epoch + 1, loss=sum(losses) / len(losses), **metrics(valid))
    )
    if history[-1]["f1"] == max(r["f1"] for r in history):
        model.save_pretrained(out / "bert-model")
        tokenizer.save_pretrained(out / "bert-model")
    print(history[-1], flush=True)
model = AutoModelForSequenceClassification.from_pretrained(out / "bert-model").eval()
examples = [
    "The last scene made the whole film worth watching.",
    "The jokes fall flat and the story drags.",
    "Beautiful images barely hide a painfully dull story.",
    "A tender and surprisingly funny little adventure.",
]
with torch.no_grad():
    probs = (
        model(**tokenizer(examples, padding=True, return_tensors="pt"))
        .logits.softmax(1)[:, 1]
        .tolist()
    )
result = dict(
    model="google/bert_uncased_L-2_H-128_A-2",
    dataset="cornell-movie-review-data/rotten_tomatoes",
    train=len(train),
    history=history,
    test=metrics(test),
    examples=dict(zip(examples, probs)),
)
(out / "bert-results.json").write_text(json.dumps(result, indent=2), encoding="utf8")
