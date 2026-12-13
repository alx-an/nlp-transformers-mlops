"""Три авторегрессионных эксперимента на одной части Tiny Shakespeare."""

import argparse
import json
import math
import platform
import time
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("--text", type=Path, default=Path(__file__).with_name("corpus.txt"))
parser.add_argument("--model", default="roneneldan/TinyStories-1M")
parser.add_argument(
    "--experiment", choices=["scratch", "bpe", "transfer"], required=True
)
parser.add_argument("--check", action="store_true", help="Оценить сохранённые веса")
parser.add_argument("--prompt", default="First Citizen:\n")
args = parser.parse_args()
out = Path(__file__).parent
torch.manual_seed(27)
torch.set_num_threads(3)
text = args.text.read_text(encoding="utf8")[:73728]
cut = text.rfind("\n\n", 0, int(len(text) * 0.9)) + 2
train_text, valid_text = text[:cut], text[cut:]
context = 64


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(0.1)
        )

    def forward(self, x, mask):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.ffn(self.norm2(x))


class LanguageModel(nn.Module):
    def __init__(self, vocab, d=96, depth=2, tie=False):
        super().__init__()
        self.token = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, vocab))
        if tie:
            nn.init.normal_(self.token.weight, std=0.02)
            nn.init.normal_(self.pos.weight, std=0.02)
            self.head[1].weight = self.token.weight
        self.register_buffer(
            "mask", torch.ones(context, context, dtype=torch.bool).triu(1)
        )

    def forward(self, x):
        length = x.size(1)
        h = self.token(x) + self.pos(torch.arange(length))
        for block in self.blocks:
            h = block(h, self.mask[:length, :length])
        return self.head(h)


transfer = args.experiment == "transfer"
if args.experiment != "scratch":
    if args.check and args.model == "roneneldan/TinyStories-1M":
        args.model = out / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def encode(t):
        return tokenizer.encode(t, add_special_tokens=False, verbose=False)

    def decode(ids):
        return tokenizer.decode(ids)


if transfer:
    if args.check:
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(args.model))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model)

    def logits(x):
        return model(x, use_cache=False).logits

    lr, batch, epochs = 8e-5, 8, 3
elif args.experiment == "bpe":
    vocab = tokenizer
    model = LanguageModel(len(vocab), d=64, depth=4, tie=True)

    def logits(x):
        return model(x)

    lr, batch, epochs = 0.002, 8, 7
else:
    vocab = ["�"] + sorted(set(train_text))
    ids = {v: i for i, v in enumerate(vocab)}

    def encode(t):
        return [ids.get(c, 0) for c in t]

    def decode(seq):
        return "".join(vocab[i] for i in seq)

    model = LanguageModel(len(vocab))

    def logits(x):
        return model(x)

    lr, batch, epochs = 0.002, 24, 7


def windows(t):
    seq = torch.LongTensor(encode(t))
    return seq.unfold(0, context + 1, context)


train, valid = windows(train_text), windows(valid_text)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, epochs, eta_min=lr * 0.1
)


@torch.no_grad()
def generate(prompt, strategy, seed, raw=False):
    rng = torch.Generator().manual_seed(seed)
    seq = encode(prompt)
    start = len(seq)
    for _ in range(52):
        z = logits(torch.LongTensor([seq[-context:]]))[0, -1]
        if strategy == "greedy":
            idx = z.argmax().item()
        else:
            prob = (z / 0.85).softmax(0)
            if strategy == "top-k":
                prob[prob < prob.topk(12).values[-1]] = 0
            if strategy == "top-p":
                values, order = prob.sort(descending=True)
                prob[order[(values.cumsum(0) - values) >= 0.9]] = 0
            idx = torch.multinomial(prob, 1, generator=rng).item()
        seq.append(idx)
    return seq[start:] if raw else decode(seq[start:])


def distinct(texts, n):
    grams = [
        tuple(words[i : i + n])
        for t in texts
        for words in [t.lower().split()]
        for i in range(len(words) - n + 1)
    ]
    return len(set(grams)) / max(len(grams), 1)


# Замена будущих токенов не должна влиять на предсказания префикса.
model.eval()
with torch.no_grad():
    probe = valid[:1, :context].clone()
    prefix = logits(probe)[:, :32].clone()
    probe[:, 32:] = (probe[:, 32:] + 1) % 61
    leak = (prefix - logits(probe)[:, :32]).abs().max().item()
    assert leak < 1e-5
history = []
prompt = "First Citizen:\n"


def evaluate():
    val_sum = 0
    model.eval()
    with torch.no_grad():
        for chunk in valid.split(batch):
            pred = logits(chunk[:, :-1])
            val_sum += F.cross_entropy(
                pred.flatten(0, 1), chunk[:, 1:].reshape(-1), reduction="sum"
            ).item()
    return val_sum


def peak_mib():
    import sys

    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w

        class Memory(c.Structure):
            _fields_ = [
                ("size", w.DWORD),
                ("faults", w.DWORD),
                ("peak", c.c_size_t),
                ("rest", c.c_size_t * 7),
            ]

        m = Memory()
        m.size = c.sizeof(m)
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(m), m.size):
            return m.peak / 2**20
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


if args.check:
    import sys

    metrics = json.loads((out / f"{args.experiment}.json").read_text())
    weights = torch.load(out / f"{args.experiment}-weights.pt", weights_only=True)
    model.load_state_dict(weights)
    loss = evaluate() / (len(valid) * context)
    target = metrics["history"][metrics["selected_epoch"] - 1]
    assert math.isclose(loss, target["valid"], abs_tol=1e-4)
    print(f"Validation loss = {loss:.5f}, PPL = {math.exp(loss):.3f}")
    for method in metrics["samples"]:
        print(method, generate(args.prompt, method, 19), sep="\n")
    sys.exit(0)

before = evaluate() / (len(valid) * context)
start = time.perf_counter()
pilot = None
for epoch in range(1, epochs + 1):
    model.train()
    total = 0
    for i, indices in enumerate(torch.randperm(len(train)).split(batch)):
        chunk = train[indices]
        pred = logits(chunk[:, :-1])
        loss = F.cross_entropy(pred.flatten(0, 1), chunk[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(indices)
        if epoch == 1 and i == 2:
            pilot = time.perf_counter() - start
    val_sum = evaluate()
    count = len(valid) * context
    loss = val_sum / count
    # Сколько байтов покрывают реально оценённые токены (без первого контекстного токена).
    evaluated_bytes = len(decode(encode(valid_text)[1 : count + 1]).encode("utf8"))
    row = dict(
        epoch=epoch,
        train=total / len(train),
        valid=loss,
        ppl=math.exp(loss),
        bits_byte=val_sum / (math.log(2) * evaluated_bytes),
        sample=generate(prompt, "top-k", 71),
    )
    history.append(row)
    if args.experiment == "bpe" and loss == min(r["valid"] for r in history):
        torch.save(model.state_dict(), out / "bpe-best.pt")
    schedule.step()
    if epoch in {1, (epochs + 1) // 2, epochs}:
        checkpoint = dict(
            epoch=epoch,
            weights=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=schedule.state_dict(),
            rng=torch.get_rng_state(),
        )
        filename = args.experiment + (
            f"-epoch-{epoch}.pt" if epoch < epochs else "-checkpoint.pt"
        )
        temporary = out / (filename + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(out / filename)
        (out / (args.experiment + "-history.json")).write_text(
            json.dumps(history, indent=2), encoding="utf8"
        )
    print(epoch, round(loss, 3), flush=True)
elapsed = time.perf_counter() - start
if args.experiment == "bpe":
    model.load_state_dict(torch.load(out / "bpe-best.pt", weights_only=True))
torch.save(model.state_dict(), out / f"{args.experiment}-weights.pt")
samples = {}
peak = peak_mib()
for strategy in ["greedy", "temperature", "top-k", "top-p"]:
    tokens = [
        generate(p, strategy, s, raw=True)
        for p in [prompt, "KING RICHARD:", "My lord, "]
        for s in [19, 37]
    ]
    outputs = [decode(ids_out) for ids_out in tokens]

    # Усредняем по продолжениям, чтобы повторный запуск greedy
    # не создавал искусственных повторов между разными текстами.
    def diversity(n):
        return sum(
            len(set(zip(*(seq[i:] for i in range(n))))) / (len(seq) - n + 1)
            for seq in tokens
        ) / len(tokens)

    samples[strategy] = dict(
        token_d1=diversity(1),
        token_d2=diversity(2),
        example=outputs[0],
        distinct1=distinct(outputs, 1),
        distinct2=distinct(outputs, 2),
        outputs=outputs,
    )
result = dict(
    peak_mib=peak,
    initial_ppl=math.exp(before),
    causal_delta=leak,
    selected_epoch=(
        min(history, key=lambda r: r["valid"])["epoch"]
        if args.experiment == "bpe"
        else epochs
    ),
    experiment=args.experiment,
    parameters=sum(p.numel() for p in model.parameters()),
    platform=platform.platform(),
    cpu=platform.processor(),
    threads=torch.get_num_threads(),
    torch=torch.__version__,
    pilot_seconds=pilot,
    seconds=elapsed,
    chars=[len(train_text), len(valid_text)],
    windows=[len(train), len(valid)],
    vocab=model.config.vocab_size if transfer else len(vocab),
    batch=batch,
    lr=lr,
    epochs=epochs,
    context=context,
    history=history,
    samples=samples,
    prompt=prompt,
)
(out / (args.experiment + ".json")).write_text(
    json.dumps(result, indent=2), encoding="utf8"
)
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.25), layout="constrained")
x = list(range(1, epochs + 1))
axes[0].plot(x, [r["train"] for r in history], "o-", label="Обучение")
axes[0].plot(x, [r["valid"] for r in history], "s-", label="Валидация")
axes[0].set(xlabel="Эпоха", ylabel="Перекрёстная энтропия")
axes[0].legend()
for axis in axes:
    axis.set_xticks(x)
axes[1].plot(x, [r["ppl"] for r in history], "o-", color="#9b4926")
axes[1].set(xlabel="Эпоха", ylabel="Перплексия на валидации")
fig.savefig(out / (args.experiment + ".png"), dpi=180)
