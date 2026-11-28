import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pt01.run import BPE, END_WORD, BigramModel, load_corpus, normalize_words, split_words, write_json

ARTIFACTS = HERE / "artifacts"
DEFAULT_BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
PROMPT = "князь андрей"
SEED = 42
LR = 0.001


class Tokenizer:
    def __init__(self, bpe, words):
        self.bpe = bpe
        self.tokens = bpe.vocabulary(words)
        self.ids = {token: index for index, token in enumerate(self.tokens)}

    def encode(self, words):
        encoded = {
            word: [self.ids[token] for token in self.bpe.encode_word(word)]
            for word in set(words)
        }
        return [index for word in words for index in encoded[word]]

    def decode(self, ids):
        return "".join(self.tokens[index] for index in ids).replace(END_WORD, " ").strip()

    def split_prompt(self, prompt):
        return normalize_words(prompt)


class CausalAttention(nn.Module):
    def __init__(self, width, heads, context):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.register_buffer("future", torch.ones(context, context, dtype=torch.bool).triu(1))

    def split_heads(self, projections):
        batch, steps, _ = projections.shape
        return projections.reshape(batch, steps, self.heads, self.head_width).transpose(1, 2)

    def forward(self, x):
        batch, steps, width = x.shape
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_width)
        scores = scores.masked_fill(self.future[:steps, :steps], float("-inf"))
        attended = F.softmax(scores, dim=-1) @ v
        combined = attended.transpose(1, 2).reshape(batch, steps, width)
        return self.output(combined)


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, context, ff_width):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = CausalAttention(width, heads, context)
        self.ff_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, ff_width),
            nn.GELU(approximate="tanh"),
            nn.Linear(ff_width, width),
        )

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.ff_norm(x))


class TinyDecoder(nn.Module):
    def __init__(self, vocab_size, width, layers, heads, context, ff_width):
        super().__init__()
        self.context = context
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(context, width)
        self.blocks = nn.Sequential(
            *(DecoderBlock(width, heads, context, ff_width) for _ in range(layers))
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        return self.head(self.norm(self.blocks(x)))


class Generator:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, temperature=1.0, top_p=None):
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Температура должна быть конечной и неотрицательной")
        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError("top_p должен быть в диапазоне (0, 1]")
        words = self.tokenizer.split_prompt(prompt)
        if not words:
            raise ValueError("Затравка должна содержать хотя бы одно слово")

        ids = self.tokenizer.encode(words)
        prompt_length = len(ids)
        rng = torch.Generator(device=self.device).manual_seed(SEED + 2)
        for _ in range(max_new_tokens):
            window = torch.tensor([ids[-self.model.context:]], device=self.device)
            logits = self.model(window)[0, -1]
            if temperature == 0:
                index = logits.argmax()
            else:
                scaled = logits / temperature
                if top_p is None or top_p == 1:
                    index = torch.multinomial(scaled.softmax(dim=-1), 1, generator=rng)
                else:
                    sorted_logits, sorted_ids = scaled.sort(descending=True)
                    probs = sorted_logits.softmax(dim=-1)
                    mass_before = probs.cumsum(dim=-1) - probs
                    keep = mass_before < top_p
                    index = sorted_ids[torch.multinomial(probs * keep, 1, generator=rng)]
            ids.append(index.item())
        new_ids = ids[prompt_length:]
        return self.tokenizer.decode(new_ids), new_ids


def choose_windows(tokens, count, context, rng):
    starts = torch.randint(tokens.numel() - context, (count,), generator=rng)
    offsets = torch.arange(context + 1, device=tokens.device)
    windows = tokens[starts.to(tokens.device)[:, None] + offsets]
    return windows[:, :-1], windows[:, 1:]


def window_loss(model, batch):
    inputs, targets = batch
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


@torch.inference_mode()
def measure_loss(model, windows, batch_size):
    model.eval()
    inputs, targets = windows
    total = 0.0
    for x, y in zip(inputs.split(batch_size), targets.split(batch_size)):
        total += window_loss(model, (x, y)).item() * len(x)
    return total / len(inputs)


def train(model, generator, train_ids, val_ids, steps, batch_size, interval, sample_steps, prompt=PROMPT):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    train_rng = torch.Generator().manual_seed(SEED)
    eval_rng = torch.Generator().manual_seed(SEED + 1)
    train_windows = choose_windows(train_ids, 20, model.context, eval_rng)
    val_windows = choose_windows(val_ids, 20, model.context, eval_rng)
    curve = []
    samples = []

    def record(step, train_loss):
        val_loss = measure_loss(model, val_windows, batch_size)
        curve.append({"step": step, "train_loss": train_loss, "val_loss": val_loss})
        print(f"step {step:4d}/{steps}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}", flush=True)

    def sample(step):
        text, _ = generator.generate(prompt, 60, temperature=0.8)
        separator = "" if prompt[-1].isspace() else " "
        samples.append({"step": step, "text": f"{prompt}{separator}{text}".rstrip()})

    start = perf_counter()
    record(0, measure_loss(model, train_windows, batch_size))
    if 0 in sample_steps:
        sample(0)
    recent_losses = []
    for step in range(1, steps + 1):
        model.train()
        batch = choose_windows(train_ids, batch_size, model.context, train_rng)
        optimizer.zero_grad(set_to_none=True)
        loss = window_loss(model, batch)
        loss.backward()
        optimizer.step()
        recent_losses.append(loss.detach())
        if step % interval == 0 or step == steps:
            record(step, torch.stack(recent_losses).mean().item())
            recent_losses.clear()
        if step in sample_steps:
            sample(step)
    return curve, samples, (perf_counter() - start) / 60


def write_curve(path, curve):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=("step", "train_loss", "val_loss"))
        writer.writeheader()
        writer.writerows(curve)


def first_repeated_fourgram(ids):
    seen = set()
    for start in range(len(ids) - 3):
        group = tuple(ids[start:start + 4])
        if group in seen:
            return start
        seen.add(group)
    return None


def generation_results(generator, length):
    runs = []
    for name, temperature, top_p in (
        ("greedy", 0.0, None), ("t0.7", 0.7, None), ("t1.5", 1.5, None), ("top_p0.9", 1.0, 0.9),
    ):
        text, ids = generator.generate(PROMPT, length, temperature, top_p)
        run = {
            "name": name, "temperature": temperature, "top_p": top_p,
            "text": text, "ids": ids, "n_tokens": len(ids),
        }
        if temperature == 0:
            run["loop_start"] = first_repeated_fourgram(ids)
        runs.append(run)
    return {"model": "tiny", "prompt": PROMPT, "max_new_tokens": length, "runs": runs}


@torch.inference_mode()
def decoder_nats(model, ids):
    model.eval()
    nats = 0.0
    stride = model.context // 2
    for start in range(1, len(ids), stride):
        stop = min(start + stride, len(ids))
        left = max(0, stop - 1 - model.context)
        logits = model(ids[left:stop - 1][None, :])[0, start - 1 - left:]
        nats += F.cross_entropy(logits, ids[start:stop], reduction="sum").item()
    return nats


def evaluation_results(model, train_words, val_words, val_ids):
    def summarize(nats, tokens):
        nats_per_word = nats / len(val_words)
        return {
            "tokens": tokens, "nats_total": nats,
            "nats_per_word": nats_per_word, "ppl_per_word": math.exp(nats_per_word),
        }

    bigram = BigramModel()
    bigram.fit(train_words)
    alpha = 0.01
    return {
        "words": len(val_words),
        "bigram": {"alpha": alpha, **summarize(-bigram.logprob(val_words, alpha), len(val_words) - 1)},
        "tiny": summarize(decoder_nats(model, val_ids), len(val_ids) - 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Обучение трансформера на токенах BPE")
    parser.add_argument("--fast", action="store_true", help="200 шагов обучения для CI")
    parser.add_argument("--bpe", type=Path, default=DEFAULT_BPE, help="путь к bpe.json из pt01")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not args.bpe.is_file():
        parser.error(f"нет {args.bpe}; сначала запустите pt01/run.py")
    bpe = BPE(json.loads(args.bpe.read_text(encoding="utf-8"))["merges"])
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA недоступна в текущей сборке PyTorch и на этом компьютере")
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(SEED)

    words = load_corpus()
    train_words, val_words = split_words(words)
    tokenizer = Tokenizer(bpe, words)
    train_ids = torch.tensor(tokenizer.encode(train_words), device=device)
    val_ids = torch.tensor(tokenizer.encode(val_words), device=device)
    width, layers = (64, 2) if args.fast else (128, 4)
    heads, context, ff_width = 4, 128, width * 4
    steps, batch, interval = (200, 16, 25) if args.fast else (2000, 32, 100)
    model = TinyDecoder(len(tokenizer.tokens), width, layers, heads, context, ff_width).to(device)
    generator = Generator(model, tokenizer, device)
    print(f"Training on {device}: {steps} steps, batch={batch}, vocab={len(tokenizer.tokens)}.", flush=True)
    curve, samples, minutes = train(
        model, generator, train_ids, val_ids, steps, batch, interval,
        (0, 50, 100, steps) if args.fast else (0, 100, 500, steps),
    )
    val_excerpt = val_words[:300 if args.fast else 2000]
    excerpt_ids = torch.tensor(tokenizer.encode(val_excerpt), device=device)
    evaluation = evaluation_results(model, train_words, val_excerpt, excerpt_ids)
    generation = generation_results(generator, 40 if args.fast else 80)
    config = {
        "vocab_size": len(tokenizer.tokens), "d_model": width, "n_layers": layers,
        "n_heads": heads, "d_ff": ff_width, "context": context,
        "n_params": sum(p.numel() for p in model.parameters()),
        "steps": steps, "batch": batch, "lr": LR, "seed": SEED,
        "train_tokens": train_ids.numel(), "val_tokens": val_ids.numel(),
        "bpe_merges": len(bpe.merges), "train_minutes": minutes, "device": device,
    }

    ARTIFACTS.mkdir(exist_ok=True)
    write_json(ARTIFACTS / "tiny_config.json", config)
    write_curve(ARTIFACTS / "train_curve.csv", curve)
    write_json(ARTIFACTS / "samples.json", {"prompt": PROMPT, "temperature": 0.8, "samples": samples})
    write_json(ARTIFACTS / "generation.json", generation)
    write_json(ARTIFACTS / "eval.json", evaluation)
    print(f"Artifacts saved. Training and validation: {minutes:.2f} min.")


if __name__ == "__main__":
    main()
