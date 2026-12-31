"""Train all three on the same words and compare them at several vocabulary sizes."""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from .tokenizers import BPE, UNKNOWN, Unigram, WordPiece

DATA = Path(os.environ.get("DATA_DIR", "data"))
SIZES = (1000, 2000, 4000, 8000)
EXAMPLES = ["the", "playing", "unhappiness", "tokenization", "Shakespeare", "antidisestablishmentarianism"]


def word_counts(split):
    text = "\n".join(pd.read_parquet(DATA / f"wikitext_{split}.parquet")["text"])
    return Counter(w for w in text.split() if w.isalpha())


def measure(tok, test, seen):
    total = sum(test.values())
    start = time.time()
    split = {w: tok.encode(w) for w in test}
    seconds = time.time() - start
    new = [w for w in test if w not in seen]
    return {"vocab": len(tok.vocab), "pieces_per_word": round(sum(len(split[w]) * c for w, c in test.items()) / total, 3),
            "kept_whole": round(sum(c for w, c in test.items() if len(split[w]) == 1) / total, 3),
            "unknown_words": round(sum(c for w, c in test.items() if UNKNOWN in split[w]) / total, 5),
            "pieces_per_new_word": round(sum(len(split[w]) for w in new) / len(new), 2),
            "words_per_second": round(len(test) / seconds), "examples": {w: tok.encode(w) for w in EXAMPLES}}


def speed(size=1000, repeats=5):
    """How fast each method splits words it has already learned to split. One after another, so none gets in the way."""
    train = {w: c for w, c in word_counts("train").items() if c >= 3}
    words, out = list(word_counts("test")), {}
    for tok in (BPE(), WordPiece(), Unigram()):
        tok.train(train, size)
        tok.encode("warm")
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            for w in words:
                tok.encode(w)
            times.append(time.perf_counter() - start)
        out[tok.name] = round(len(words) / min(times))
    Path("results/speed.json").write_text(json.dumps({"vocabulary": size, "words_per_second": out}, indent=2))
    print(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["BPE", "WordPiece", "WordPiece-ratio", "Unigram", "speed"])
    a = p.parse_args()
    if a.method == "speed":
        return speed()
    train = {w: c for w, c in word_counts("train").items() if c >= 3}
    test = word_counts("test")
    out = {"train_words": len(train), "test_words": sum(test.values()), "sizes": {}}
    for size in SIZES:
        tok = {"BPE": BPE, "WordPiece": WordPiece, "WordPiece-ratio": lambda: WordPiece("ratio"), "Unigram": Unigram}[a.method]()
        t = time.time()
        tok.train(train, size)
        out["sizes"][size] = {"train_seconds": round(time.time() - t, 1), **measure(tok, test, train)}
        print(a.method, size, {k: v for k, v in out["sizes"][size].items() if k != "examples"}, flush=True)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{a.method.lower()}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
