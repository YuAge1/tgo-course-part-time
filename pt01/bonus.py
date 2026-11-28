import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from run import BPE, BigramModel, SEED, load_corpus, normalize_words, split_words, write_json

OUT = Path(__file__).resolve().parent / "bonus"
TOLSTOY = OUT.parent / "corpus.txt"
DOSTOEVSKY_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/CrimeAndPunishment.txt"
)


class TrigramModel:
    def __init__(self, words, discount=0.75):
        self.discount = discount
        self.bigram = BigramModel()
        self.bigram.fit(words)
        self.transitions = defaultdict(Counter)
        for a, b, c in zip(words, words[1:], words[2:]):
            self.transitions[a, b][c] += 1
        self.totals = {context: sum(row.values()) for context, row in self.transitions.items()}

    def prob(self, a, b, c):
        base = self.bigram.prob(b, c)
        row = self.transitions.get((a, b))
        if not row:
            return base
        count = self.totals[a, b]
        return (max(row.get(c, 0) - self.discount, 0) + self.discount * len(row) * base) / count

    def generate(self, start, length, temperature, rng):
        words = self.bigram.generate(start, 2, temperature, rng)
        power = 1 / temperature
        while len(words) < length:
            a, b = words[-2:]
            weights = [self.prob(a, b, w) ** power for w in self.bigram.vocabulary]
            words.append(rng.choices(self.bigram.vocabulary, weights=weights, k=1)[0])
        return " ".join(words)


def trigram_results(words):
    train, val = split_words(words)
    model = TrigramModel(train)
    n = len(val) - 2
    triples = list(zip(val, val[1:], val[2:]))
    logprob = math.fsum(math.log(model.prob(a, b, c)) for a, b, c in triples)
    missing = sum(c not in model.transitions.get((a, b), {}) for a, b, c in triples)
    bigram_ppl = math.exp(-model.bigram.logprob(val[1:]) / n)
    trigram_ppl = math.exp(-logprob / n)
    samples = []
    for temperature in (0.5, 1.0):
        samples.append({
            "temperature": temperature,
            "bigram": " ".join(model.bigram.generate("князь", 30, temperature, Random(SEED))),
            "trigram": model.generate("князь", 30, temperature, Random(SEED)),
        })
    return {
        "discount": model.discount,
        "evaluated_words": n,
        "bigram_perplexity": bigram_ppl,
        "trigram_perplexity": trigram_ppl,
        "unseen_trigrams": missing,
        "generation": samples,
    }


def compare_bpe(words):
    frequencies = Counter(words)
    trained = BPE.train(frequencies, 5000)
    examples = (
        "и", "князь", "наполеон", "андрей", "сказала", "неудовольствие",
        "лошадь", "фельдмаршала", "петербург", "государь",
        "мальчишку-барабанщика", "двадцатиградусном",
    )
    chars = sum(len(word) * count for word, count in frequencies.items())
    results = []
    for size in (300, 1500, 5000):
        tokenizer = BPE(trained.merges[:size])
        lengths = {word: len(tokenizer.encode_word(word)) for word in frequencies}
        total = sum(lengths[word] * count for word, count in frequencies.items())
        whole = sum(count for word, count in frequencies.items() if lengths[word] == 1)
        results.append({
            "merges": len(tokenizer.merges),
            "vocab_size": len(tokenizer.vocabulary(frequencies)),
            "tokens": total,
            "tokens_per_word": total / len(words),
            "compression_vs_chars": chars / total,
            "whole_word_rate": whole / len(words),
            "examples": {word: tokenizer.encode_word(word) for word in examples},
        })
    return {"words": len(words), "chars": chars, "runs": results}


def split_sentences(text):
    sentences = [normalize_words(part) for part in re.split(r"[.!?…]+", text)]
    sentences = [words for words in sentences if len(words) >= 5]
    split = len(sentences) * 9 // 10
    return sentences[:split], sentences[split:]


def classify_authors():
    with urlopen(DOSTOEVSKY_URL, timeout=60) as response:
        second = response.read().decode("utf-8-sig")
    authors = ("Толстой", "Достоевский")
    texts = (TOLSTOY.read_text(encoding="utf-8-sig"), second)
    splits = [split_sentences(text) for text in texts]
    counts = [Counter(word for sentence in training for word in sentence) for training, _ in splits]
    vocabulary = set(counts[0]) | set(counts[1])
    denominators = [math.log(count.total() + len(vocabulary) + 1) for count in counts]
    matrix = [[0, 0], [0, 0]]
    for actual, (_, val) in enumerate(splits):
        for sentence in val:
            scores = [
                sum(math.log(count[word] + 1) for word in sentence) - len(sentence) * log_total
                for count, log_total in zip(counts, denominators)
            ]
            prediction = max(range(len(authors)), key=scores.__getitem__)
            matrix[actual][prediction] += 1
    totals = [sum(row) for row in matrix]
    recall = [matrix[i][i] / totals[i] for i in range(len(authors))]
    total = sum(totals)
    return {
        "authors": authors,
        "corpora": ["Война и мир", "Преступление и наказание"],
        "source_dostoevsky": DOSTOEVSKY_URL,
        "min_sentence_words": 5,
        "train_sentences": [len(train) for train, _ in splits],
        "val_sentences": totals,
        "vocab_size": len(vocabulary),
        "alpha": 1,
        "confusion_matrix": matrix,
        "accuracy": sum(matrix[i][i] for i in range(len(authors))) / total,
        "balanced_accuracy": sum(recall) / len(recall),
        "majority_baseline": max(totals) / total,
        "recall": recall,
    }


def plot_bars(name, labels, values, ylabel, title):
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    bars = ax.bar(labels, values, color="#4275a5", width=0.6)
    ax.bar_label(bars, fmt="%g", padding=4)
    ax.set_ylim(0, max(values) * 1.18)
    ax.set(ylabel=ylabel, title=title)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


def plot_bpe(data):
    rows = data["runs"]
    labels = [str(row["merges"]) for row in rows]
    for name, key, scale, ylabel in (
        ("bpe_tokens_per_word.png", "tokens_per_word", 1, "Токенов на слово"),
        ("bpe_compression.png", "compression_vs_chars", 1, "Символов на токен"),
        ("bpe_vocab_size.png", "vocab_size", 1, "Размер словаря"),
        ("bpe_whole_words.png", "whole_word_rate", 100, "Целые слова, %"),
    ):
        plot_bars(name, labels, [round(scale * row[key], 3) for row in rows], ylabel, "Число слияний BPE")


def plot_authors(data):
    plot_bars(
        "nb_accuracy.png", ["По большинству", "Наивный Байес", "Сбалансированная"],
        [round(data[key] * 100, 1) for key in ("majority_baseline", "accuracy", "balanced_accuracy")],
        "Точность, %", "Определение автора предложения",
    )
    plot_bars(
        "nb_author_accuracy.png", data["authors"], [round(value * 100, 1) for value in data["recall"]],
        "Правильно определено, %", "Точность по авторам",
    )
    fig, ax = plt.subplots(figsize=(5, 3.8), layout="constrained")
    matrix = data["confusion_matrix"]
    ax.imshow(matrix, cmap="Blues")
    for row, values in enumerate(matrix):
        for column, value in enumerate(values):
            color = "white" if value > max(map(max, matrix)) / 2 else "black"
            ax.text(column, row, str(value), ha="center", va="center", color=color)
    ax.set_xticks(range(2), data["authors"])
    ax.set_yticks(range(2), data["authors"])
    ax.set(xlabel="Предсказанный автор", ylabel="Автор в корпусе")
    fig.savefig(OUT / "nb_confusion_matrix.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    words = load_corpus()
    trigram = trigram_results(words)
    write_json(OUT / "trigram.json", trigram)
    bpe = compare_bpe(words)
    write_json(OUT / "bpe_comparison.json", bpe)
    plot_bpe(bpe)
    authors = classify_authors()
    write_json(OUT / "naive_bayes.json", authors)
    plot_authors(authors)


if __name__ == "__main__":
    main()
