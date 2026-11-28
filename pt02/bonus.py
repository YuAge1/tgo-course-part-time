import argparse
import csv
import io
import json
import math
import os
import re
import tarfile
from collections import Counter
from statistics import median
from time import perf_counter
from urllib.request import urlopen

import torch
from torch.nn import functional as F

from run import (
    ARTIFACTS, BPE, DEFAULT_BPE, END_WORD, SEED, Generator, TinyDecoder,
    Tokenizer, load_corpus, split_words, train, write_curve, write_json,
)

OUT = ARTIFACTS / "bonus"
QWEN = "Qwen/Qwen3-0.6B-Base"
QWEN_PROMPT = "Князь Андрей вошел в комнату и"
PYTHON_URL = "https://www.python.org/ftp/python/3.12.7/Python-3.12.7.tgz"
PYTHON_RESULT = OUT / "python_corpus"


@torch.inference_mode()
def qwen_score(model, ids, context=128):
    nats = 0.0
    stride = context // 2
    for start in range(1, ids.size(1), stride):
        stop = min(start + stride, ids.size(1))
        left = max(0, stop - 1 - context)
        logits = model(
            input_ids=ids[:, left:stop - 1], use_cache=False, logits_to_keep=stop - start,
        ).logits[0]
        nats += F.cross_entropy(logits, ids[0, start:stop], reduction="sum").item()
    return nats


@torch.inference_mode()
def qwen_greedy(model, prompt, length, use_cache):
    full_ids = prompt
    input_ids = prompt
    past = None
    for _ in range(length):
        output = model(
            input_ids=input_ids, use_cache=use_cache, past_key_values=past, logits_to_keep=1,
        )
        next_id = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        full_ids = torch.cat([full_ids, next_id], dim=1)
        past = output.past_key_values
        input_ids = next_id if use_cache else full_ids
    return full_ids[0, prompt.size(1):].tolist()


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def greedy_benchmark(model, tokenizer, device):
    prompt = tokenizer(QWEN_PROMPT, return_tensors="pt").input_ids.to(device)
    with torch.inference_mode():
        output = model.generate(
            prompt, do_sample=False, max_new_tokens=30, pad_token_id=tokenizer.eos_token_id,
        )
    expected = output[0, prompt.size(1):].tolist()
    rows = []
    for mode, use_cache in (("cache", True), ("no_cache", False)):
        actual = qwen_greedy(model, prompt, len(expected), use_cache)
        if actual != expected:
            raise ValueError(f"Режим {mode} дал другие токены")
        durations = []
        for _ in range(3):
            synchronize(device)
            started = perf_counter()
            qwen_greedy(model, prompt, len(expected), use_cache)
            synchronize(device)
            durations.append(perf_counter() - started)
        seconds = median(durations)
        rows.append({
            "mode": mode, "new_tokens": len(expected), "seconds": seconds,
            "tokens_per_second": len(expected) / seconds,
        })
    return {
        "model": QWEN,
        "prompt": QWEN_PROMPT,
        "prompt_ids": prompt[0].tolist(),
        "ours_ids": actual,
        "hf_ids": expected,
        "match": True,
        "device": device,
    }, rows


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_qwen(device, eval_only):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    evaluation = json.loads((ARTIFACTS / "eval.json").read_text(encoding="utf-8"))
    _, val_words = split_words(load_corpus())
    text = " ".join(val_words[:evaluation["words"]])
    tokenizer = AutoTokenizer.from_pretrained(QWEN)
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32).to(device).eval()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    nats = qwen_score(model, ids)
    nats_per_word = nats / evaluation["words"]
    evaluation["qwen"] = {
        "model": QWEN, "tokens": ids.size(1) - 1, "nats_total": nats,
        "nats_per_word": nats_per_word, "ppl_per_word": math.exp(nats_per_word),
    }
    if not eval_only:
        greedy, speed = greedy_benchmark(model, tokenizer, device)
        write_json(ARTIFACTS / "greedy_check.json", greedy)
        write_table(ARTIFACTS / "speed.csv", speed)
    write_json(ARTIFACTS / "eval.json", evaluation)
    print(f"{QWEN}: {nats_per_word:.4f} нат/слово на {evaluation['words']} словах", flush=True)


def run_scaling(device, steps):
    words = load_corpus()
    train_words, val_words = split_words(words)
    bpe = BPE(json.loads(DEFAULT_BPE.read_text(encoding="utf-8"))["merges"])
    tokenizer = Tokenizer(bpe, words)
    train_ids = torch.tensor(tokenizer.encode(train_words), device=device)
    val_ids = torch.tensor(tokenizer.encode(val_words), device=device)
    rows = []
    for width in (64, 128, 256):
        torch.manual_seed(SEED)
        model = TinyDecoder(len(tokenizer.tokens), width, 4, 4, 128, width * 4).to(device)
        print(f"Ширина {width}", flush=True)
        curve, _, minutes = train(model, None, train_ids, val_ids, steps, 16, 50, ())
        write_curve(OUT / f"scaling_{width}.csv", curve)
        rows.append({
            "d_model": width, "n_params": sum(p.numel() for p in model.parameters()),
            "steps": steps, "train_loss": curve[-1]["train_loss"], "val_loss": curve[-1]["val_loss"],
            "train_minutes": minutes, "device": device,
        })
        del model
    write_json(OUT / "scaling_results.json", {"batch": 16, "context": 128, "runs": rows})
    write_table(OUT / "scaling_summary.csv", rows)


def code_pieces(text):
    return re.findall(r"\n|[^\S\n]+|\w+|[^\w\s]", text)


class CodeTokenizer(Tokenizer):
    def decode(self, ids):
        return "".join(self.tokens[index] for index in ids).replace(END_WORD, "")

    def split_prompt(self, prompt):
        return code_pieces(prompt)


def load_python_sources():
    with urlopen(PYTHON_URL, timeout=60) as response:
        archive = io.BytesIO(response.read())
    selected = []
    texts = []
    size = 0
    with tarfile.open(fileobj=archive, mode="r:gz") as source:
        for member in sorted(source.getmembers(), key=lambda item: item.name):
            if not member.isfile() or not member.name.startswith("Python-3.12.7/Lib/"):
                continue
            if not member.name.endswith(".py") or {"test", "tests", "idle_test"} & set(member.name.split("/")):
                continue
            if size + member.size > 3_000_000:
                break
            with source.extractfile(member) as file:
                text = file.read().decode("utf-8-sig")
            texts.append(text.replace("\r\n", "\n").replace("\r", "\n"))
            selected.append({"path": member.name, "bytes": member.size})
            size += member.size
    if size < 2_000_000:
        raise ValueError("Недостаточно исходных файлов CPython для корпуса")
    return "\n\n".join(texts), selected, size


def summarize_code(text):
    return {
        "newlines": text.count("\n"),
        "indented_lines": sum(line.startswith((" ", "\t")) for line in text.splitlines() if line.strip()),
        "parentheses_open": text.count("("),
        "parentheses_closed": text.count(")"),
        "identifiers": len(set(re.findall(r"\b[^\W\d]\w*\b", text))),
    }


def run_python(device, steps):
    text, files, size = load_python_sources()
    pieces = code_pieces(text)
    if "".join(pieces) != text:
        raise ValueError("Разбиение потеряло символы исходного текста")
    train_pieces, val_pieces = split_words(pieces)
    bpe = BPE.train(Counter(train_pieces), 1500)
    tokenizer = CodeTokenizer(bpe, pieces)
    train_ids = torch.tensor(tokenizer.encode(train_pieces), device=device)
    val_ids = torch.tensor(tokenizer.encode(val_pieces), device=device)
    torch.manual_seed(SEED)
    model = TinyDecoder(len(tokenizer.tokens), 128, 4, 4, 128, 512).to(device)
    generator = Generator(model, tokenizer, device)
    prompt = "def "
    curve, samples, minutes = train(
        model, generator, train_ids, val_ids, steps, 16, 50, (0, steps // 2, steps), prompt=prompt,
    )
    continuations = []
    for temperature in (0, 0.7, 1.5):
        suffix, ids = generator.generate(prompt, 80, temperature=temperature)
        generated = prompt + suffix
        continuations.append({
            "temperature": temperature, "text": generated, "ids": ids, **summarize_code(generated),
        })
    results = PYTHON_RESULT / "results"
    results.mkdir(parents=True, exist_ok=True)
    write_curve(results / "train_curve.csv", curve)
    write_json(results / "samples.json", {"prompt": prompt, "samples": samples})
    write_json(results / "python_generation.json", {"prompt": prompt, "runs": continuations})
    write_json(results / "tiny_config.json", {
        "n_params": sum(p.numel() for p in model.parameters()), "steps": steps, "batch": 16,
        "d_model": 128, "n_layers": 4, "n_heads": 4, "context": 128, "lr": 0.001,
        "vocab_size": len(tokenizer.tokens), "train_minutes": minutes, "device": device,
    })
    write_json(PYTHON_RESULT / "python_bpe.json", {"merges": bpe.merges, "vocab_size": len(tokenizer.tokens)})
    write_json(PYTHON_RESULT / "source_files.json", {"url": PYTHON_URL, "files": files})
    write_json(PYTHON_RESULT / "python_corpus_stats.json", {
        "source": "CPython 3.12.7, Lib", "bytes": size, "files": len(files), "pieces": len(pieces),
    })
    write_json(PYTHON_RESULT / "tokenization_stats.json", {
        "merges": len(bpe.merges), "train_tokens": train_ids.numel(), "val_tokens": val_ids.numel(),
        "tokens_per_piece": (train_ids.numel() + val_ids.numel()) / len(pieces),
    })
    rows = [{
        "temperature": row["temperature"], "newlines": row["newlines"],
        "indented_lines": row["indented_lines"], "parentheses_open": row["parentheses_open"],
        "parentheses_closed": row["parentheses_closed"], "identifiers": row["identifiers"],
    } for row in continuations]
    write_json(OUT / "python_comparison_summary.json", {
        "prompt": prompt, "start_val_loss": curve[0]["val_loss"], "final_val_loss": curve[-1]["val_loss"],
        "runs": rows,
    })
    write_table(OUT / "python_comparison_summary.csv", rows)


def make_plots():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    def save(fig, path):
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)

    def read_curve(path, key):
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        return [int(row["step"]) for row in rows], [float(row[key]) for row in rows]

    def loss_plot(path, lines, relative=False):
        fig, ax = plt.subplots(figsize=(6.8, 3.7))
        for source, key, label in lines:
            x, y = read_curve(source, key)
            if relative:
                y = [value / y[0] for value in y]
            ax.plot(x, y, label=label)
        ylabel = "Доля начальной кросс-энтропии" if relative else "Кросс-энтропия"
        ax.set(xlabel="Шаг обучения", ylabel=ylabel)
        ax.grid(alpha=0.22)
        ax.legend()
        save(fig, path)

    def bars(path, labels, values, ylabel):
        fig, ax = plt.subplots(figsize=(6.3, 3.6))
        items = ax.bar(labels, values, color="#4478aa", width=0.56)
        ax.bar_label(items, fmt="%.3g", padding=4)
        ax.set(ylabel=ylabel, ylim=(0, max(values) * 1.2))
        ax.spines[["top", "right"]].set_visible(False)
        save(fig, path)

    curve = ARTIFACTS / "train_curve.csv"
    loss_plot(ARTIFACTS / "train_curve.png", [(curve, "train_loss", "Обучение"), (curve, "val_loss", "Проверка")])
    evaluation = json.loads((ARTIFACTS / "eval.json").read_text(encoding="utf-8"))
    names = ("bigram", "tiny")
    labels = ["Биграммы", "Трансформер"]
    bars(ARTIFACTS / "eval_nats.png", labels, [evaluation[key]["nats_per_word"] for key in names], "Нат на слово")
    bars(ARTIFACTS / "eval_perplexity.png", labels, [evaluation[key]["ppl_per_word"] for key in names], "Перплексия на слово")
    if "qwen" in evaluation:
        names += ("qwen",)
        labels.append("Qwen3")
        bars(OUT / "qwen_nats.png", labels, [evaluation[key]["nats_per_word"] for key in names], "Нат на слово")
        bars(OUT / "qwen_perplexity.png", labels, [evaluation[key]["ppl_per_word"] for key in names], "Перплексия на слово")
    if (ARTIFACTS / "speed.csv").exists():
        with (ARTIFACTS / "speed.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        for key, name, unit in (
            ("tokens_per_second", "qwen_speed.png", "Токенов в секунду"),
            ("seconds", "qwen_time.png", "Секунд на продолжение"),
        ):
            bars(OUT / name, ["С KV-кэшем", "Без кэша"], [float(row[key]) for row in rows], unit)
    if (OUT / "scaling_results.json").exists():
        scaling = json.loads((OUT / "scaling_results.json").read_text(encoding="utf-8"))["runs"]
        widths = [str(row["d_model"]) for row in scaling]
        loss_plot(OUT / "scaling_val_loss.png", [
            (OUT / f"scaling_{width}.csv", "val_loss", f"Ширина {width}") for width in widths
        ])
        for key, name, ylabel in (
            ("val_loss", "scaling_final_loss.png", "Проверочная кросс-энтропия"),
            ("n_params", "scaling_parameters.png", "Число параметров"),
            ("train_minutes", "scaling_time.png", "Минут обучения"),
        ):
            bars(OUT / name, widths, [row[key] for row in scaling], ylabel)
    python_curve = PYTHON_RESULT / "results" / "train_curve.csv"
    if python_curve.exists():
        loss_plot(OUT / "python_train_curve.png", [
            (python_curve, "train_loss", "Обучение"), (python_curve, "val_loss", "Проверка"),
        ])
        literary_curve = OUT / "scaling_128.csv"
        if literary_curve.exists():
            loss_plot(OUT / "python_literature_comparison.png", [
                (literary_curve, "val_loss", "Война и мир"),
                (python_curve, "val_loss", "Исходники Python"),
            ], relative=True)
        rows = json.loads((OUT / "python_comparison_summary.json").read_text(encoding="utf-8"))["runs"]
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for index, (key, label) in enumerate((
            ("newlines", "Переводы строк"), ("indented_lines", "Строки с отступом"),
        )):
            ax.bar(
                [position + 0.22 * index for position in range(len(rows))],
                [row[key] for row in rows], width=0.22, label=label,
            )
        ax.set_xticks([position + 0.11 for position in range(len(rows))], [str(row["temperature"]) for row in rows])
        ax.set(xlabel="Температура", ylabel="Количество")
        ax.legend()
        save(fig, OUT / "python_generation_comparison.png")


def main():
    parser = argparse.ArgumentParser(description="Бонусные эксперименты второй работы")
    parser.add_argument("experiment", choices=("qwen", "scaling", "python", "plots"))
    parser.add_argument("--eval-only", action="store_true", help="для Qwen пересчитать только оценку")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=500, help="шаги для scaling и python")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and args.experiment != "qwen" else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA недоступна")
    if args.steps < 2:
        parser.error("Нужно не меньше двух шагов")
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.experiment == "qwen":
        run_qwen(device, args.eval_only)
    elif args.experiment == "scaling":
        run_scaling(device, args.steps)
    elif args.experiment == "python":
        run_python(device, args.steps)
    else:
        make_plots()


if __name__ == "__main__":
    main()
