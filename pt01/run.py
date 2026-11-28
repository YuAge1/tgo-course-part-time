import argparse
from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
import json
import math
from pathlib import Path
from random import Random
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD = re.compile(r"[а-я]+(?:-[а-я]+)*")
END_WORD = "</w>"
SEED = 42


def normalize_words(text):
    return WORD.findall(text.lower().replace("ё", "е"))


def load_corpus():
    if not CORPUS.exists():
        with urlopen(CORPUS_URL, timeout=60) as response:
            raw = response.read()
        words = normalize_words(raw.decode("utf-8-sig"))
        if len(words) < 300_000:
            raise ValueError("Скачан неполный корпус «Война и мир»")
        with NamedTemporaryFile(dir=HERE, delete=False) as output:
            output.write(raw)
            staged = Path(output.name)
        try:
            staged.replace(CORPUS)
        finally:
            staged.unlink(missing_ok=True)
        return words
    return normalize_words(CORPUS.read_text(encoding="utf-8-sig"))


def split_words(words):
    cut = len(words) * 9 // 10
    return words[:cut], words[cut:]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class BigramModel:
    def fit(self, words):
        self.counts = Counter(words)
        self.vocabulary = tuple(sorted(self.counts))
        self.transitions = defaultdict(Counter)
        for previous, following in zip(words, words[1:]):
            self.transitions[previous][following] += 1
        self.context_counts = {word: sum(row.values()) for word, row in self.transitions.items()}

    def prob(self, previous, following, alpha=0.01):
        row = self.transitions.get(previous, {})
        vocab_size = len(self.vocabulary) + 1
        return (row.get(following, 0) + alpha) / (
            self.context_counts.get(previous, 0) + alpha * vocab_size
        )

    def logprob(self, words, alpha=0.01):
        return math.fsum(
            math.log(self.prob(previous, following, alpha))
            for previous, following in zip(words, words[1:])
        )

    def generate(self, start, length, temperature, rng, alpha=0.01):
        words = [start]
        power = 1 / temperature
        while len(words) < length:
            row = self.transitions.get(words[-1], {})
            unseen_weight = alpha ** power
            weights = [
                (row[word] + alpha) ** power if word in row else unseen_weight
                for word in self.vocabulary
            ]
            words.append(rng.choices(self.vocabulary, weights=weights, k=1)[0])
        return words


def adjacent_pairs(symbols):
    return zip(symbols, symbols[1:])


def merge_pair(symbols, pair):
    result = []
    index = 0
    while index < len(symbols):
        if index + 1 < len(symbols) and (symbols[index], symbols[index + 1]) == pair:
            result.append("".join(pair))
            index += 2
        else:
            result.append(symbols[index])
            index += 1
    return result


class BPE:
    def __init__(self, merges):
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {}
        for rank, pair in enumerate(self.merges):
            self.ranks.setdefault(pair, rank)

    def encode_word(self, word):
        symbols = [*word, END_WORD]
        while len(symbols) > 1:
            candidates = (
                (self.ranks[pair], i)
                for i, pair in enumerate(adjacent_pairs(symbols))
                if pair in self.ranks
            )
            best = min(candidates, default=None)
            if best is None:
                break
            _, i = best
            symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]
        return symbols

    def vocabulary(self, words):
        alphabet = {char for word in words for char in word}
        return sorted(alphabet | {END_WORD} | {"".join(pair) for pair in self.merges})

    @classmethod
    def train(cls, frequencies, num_merges, min_frequency=2):
        symbols_by_word = {
            word: [*word, END_WORD]
            for word, frequency in frequencies.items()
            if frequency >= min_frequency
        }
        pair_counts = Counter()
        words_by_pair = defaultdict(set)
        for word, symbols in symbols_by_word.items():
            for pair in adjacent_pairs(symbols):
                pair_counts[pair] += frequencies[word]
                words_by_pair[pair].add(word)

        queue = [(-count, pair) for pair, count in pair_counts.items()]
        heapify(queue)
        merges = []
        while queue and len(merges) < num_merges:
            neg_count, pair = heappop(queue)
            if -neg_count != pair_counts[pair]:
                continue
            merges.append(pair)
            affected = words_by_pair.pop(pair)
            changed = set()
            for word in affected:
                old_symbols = symbols_by_word[word]
                new_symbols = merge_pair(old_symbols, pair)
                symbols_by_word[word] = new_symbols
                old_pairs = Counter(adjacent_pairs(old_symbols))
                new_pairs = Counter(adjacent_pairs(new_symbols))
                for neighbor in old_pairs.keys() | new_pairs.keys():
                    delta = new_pairs[neighbor] - old_pairs[neighbor]
                    if not delta:
                        continue
                    pair_counts[neighbor] += frequencies[word] * delta
                    if neighbor not in new_pairs and neighbor != pair:
                        words_by_pair[neighbor].remove(word)
                    if neighbor not in old_pairs:
                        words_by_pair[neighbor].add(word)
                    changed.add(neighbor)
            for neighbor in changed:
                if pair_counts[neighbor] > 0:
                    heappush(queue, (-pair_counts[neighbor], neighbor))
        return cls(merges)


def bigram_results(words, frequencies):
    train, val = split_words(words)
    model = BigramModel()
    model.fit(train)
    rng = Random(SEED)
    sentence = val[:12]
    shuffled = sentence.copy()
    rng.shuffle(shuffled)
    return {
        "corpus": CORPUS_URL,
        "words": len(words),
        "train_words": len(train),
        "val_words": len(val),
        "vocab_size": len(model.vocabulary),
        "top20": frequencies.most_common(20),
        "perplexity": {
            str(alpha): math.exp(-model.logprob(val, float(alpha)) / (len(val) - 1))
            for alpha in (1, 0.1, 0.01)
        },
        "likelihood": {
            "sentence": " ".join(sentence),
            "shuffled": " ".join(shuffled),
            "alpha": 0.01,
            "logprob_sentence": model.logprob(sentence),
            "logprob_shuffled": model.logprob(shuffled),
            "unseen_pairs_in_sentence": sum(
                following not in model.transitions.get(previous, {})
                for previous, following in zip(sentence, sentence[1:])
            ),
        },
        "generation": [
            {"temperature": temperature, "start": start,
             "text": " ".join(model.generate(start, 30, temperature, rng))}
            for temperature in (0.5, 1.0, 2.0)
            for start in ("князь", "она")
        ],
    }


def bpe_results(frequencies, num_merges):
    tokenizer = BPE.train(frequencies, num_merges)
    chars = sum(len(word) * count for word, count in frequencies.items())
    word_count = frequencies.total()
    tokens = sum(
        len(tokenizer.encode_word(word)) * count for word, count in frequencies.items()
    )
    examples = {
        word: tokenizer.encode_word(word)
        for word in ("наполеон", "сказала", "неудовольствие")
    }
    return {
        "num_merges": len(tokenizer.merges),
        "vocab_size": len(tokenizer.vocabulary(frequencies)),
        "merges": tokenizer.merges,
        "stats": {
            "chars": chars,
            "words": word_count,
            "tokens_bpe": tokens,
            "tokens_per_word": tokens / word_count,
            "compression_vs_chars": chars / tokens,
            "examples": examples,
        },
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description="Биграммная модель и токенизатор BPE")
    parser.add_argument("--fast", action="store_true", help="200 слияний BPE для CI")
    args = parser.parse_args()
    words = load_corpus()
    frequencies = Counter(words)
    bigram = bigram_results(words, frequencies)
    bpe = bpe_results(frequencies, 200 if args.fast else 1500)
    ARTIFACTS.mkdir(exist_ok=True)
    write_json(ARTIFACTS / "bigram.json", bigram)
    write_json(ARTIFACTS / "bpe.json", bpe)
    print(f"Words: {len(words):,}. BPE merges: {bpe['num_merges']}. Artifacts saved.")


if __name__ == "__main__":
    main()
