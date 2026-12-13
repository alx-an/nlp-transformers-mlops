from pathlib import Path
import random, sys, json
import pyarrow.parquet as pq
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

root = Path(__file__).resolve().parent
rows = pq.read_table(root / "reviews/test.parquet").to_pylist()
rg = random.Random(32)
rows = sum(
    (rg.sample([r for r in rows if r["label"] == label], 200) for label in [0, 1]), []
)
model = AutoModelForSequenceClassification.from_pretrained(root / "bert-model").eval()
tok = AutoTokenizer.from_pretrained(root / "bert-model")
torch.set_num_threads(3)
pred = []
with torch.no_grad():
    for i in range(0, 400, 32):
        enc = tok(
            [r["text"] for r in rows[i : i + 32]],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=80,
        )
        pred.extend(model(**enc).logits.argmax(1).tolist())
y = [r["label"] for r in rows]
accuracy = accuracy_score(y, pred)
f1 = f1_score(y, pred)
record = json.loads((root / "bert-results.json").read_text())
assert accuracy == record["test"]["accuracy"] and f1 == record["test"]["f1"]
print("BERT / Rotten Tomatoes")
print(f"Test size: {len(y)}")
print(f"Correct:   {sum(i==j for i,j in zip(pred,y))}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"F1 (pos):  {f1:.4f}")

from sklearn.metrics import confusion_matrix

print("Confusion matrix [neg, pos]:")
print(confusion_matrix(y, pred))
samples = {}
for split, n in [("train", 1200), ("validation", 240), ("test", 400)]:
    rows = pq.read_table(root / "reviews" / (split + ".parquet")).to_pylist()
    rng = random.Random(32)
    samples[split] = {
        r["text"]
        for c in (0, 1)
        for r in rng.sample([r for r in rows if r["label"] == c], n // 2)
    }
    print(split, "unique:", len(samples[split]))
    assert not samples[split].intersection(record["examples"])
for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    print(a, b, "exact duplicates:", len(samples[a] & samples[b]))
with torch.no_grad():
    inputs = tok(
        list(record["examples"]),
        padding=True,
        truncation=True,
        max_length=80,
        return_tensors="pt",
    )
    scores = model(**inputs).logits.softmax(1)[:, 1]
    torch.testing.assert_close(scores, torch.tensor(list(record["examples"].values())))
print("Examples OK; parameters:", sum(p.numel() for p in model.parameters()))
