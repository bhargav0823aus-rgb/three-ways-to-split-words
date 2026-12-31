"""Three ways to build a vocabulary of word pieces.

BPE        start from letters, keep joining the most common pair
WordPiece  start from letters, keep joining the pair that belongs together most
Unigram    start from many pieces, keep dropping the ones that matter least
"""
import math
from collections import Counter, defaultdict

UNKNOWN = "[?]"


def merge(pieces, pair, joined):
    out, i = [], 0
    while i < len(pieces):
        if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == pair:
            out.append(joined)
            i += 2
        else:
            out.append(pieces[i])
            i += 1
    return out


class _Joiner:
    """The part that BPE and WordPiece share: join the best pair, update the counts, repeat."""

    def train(self, counts, size):
        words = [self.letters(w) for w in counts]
        freq = list(counts.values())
        single = Counter()
        pairs, where = Counter(), defaultdict(set)
        for i, w in enumerate(words):
            for p in w:
                single[p] += freq[i]
            for pair in zip(w, w[1:]):
                pairs[pair] += freq[i]
                where[pair].add(i)
        self.total = sum(single.values())
        self.vocab, self.merges = [UNKNOWN] + sorted(single), []
        while len(self.vocab) < size and pairs:
            best = max(pairs, key=lambda p: (self.score(p, pairs, single), p))
            joined = self.join(*best)
            self.merges.append(best)
            if joined not in self.vocab_set():
                self.vocab.append(joined)
                self._known.add(joined)
            for i in list(where[best]):  # only words containing the pair change
                old, new = words[i], merge(words[i], best, joined)
                for pair in zip(old, old[1:]):
                    pairs[pair] -= freq[i]
                    where[pair].discard(i)
                    if pairs[pair] <= 0:
                        del pairs[pair]
                for p in old:
                    single[p] -= freq[i]
                for p in new:
                    single[p] += freq[i]
                for pair in zip(new, new[1:]):
                    pairs[pair] += freq[i]
                    where[pair].add(i)
                words[i] = new
        return self

    def vocab_set(self):
        if not hasattr(self, "_known"):
            self._known = set(self.vocab)
        return self._known


class BPE(_Joiner):
    """Byte-pair encoding (Sennrich et al., 2016), working on letters. "_" marks the start of a word."""

    name = "BPE"

    def letters(self, word):
        return list("_" + word)

    def join(self, a, b):
        return a + b

    def score(self, pair, pairs, single):
        return pairs[pair]

    def encode(self, word):
        if not hasattr(self, "rank"):
            self.rank = {p: i for i, p in enumerate(self.merges)}
        pieces = [c if c in self.vocab_set() else UNKNOWN for c in self.letters(word)]
        while len(pieces) > 1:  # replay the merges in the order they were learned
            pair = min(zip(pieces, pieces[1:]), key=lambda p: self.rank.get(p, math.inf))
            if pair not in self.rank:
                break
            pieces = merge(pieces, pair, self.join(*pair))
        return pieces


class WordPiece(_Joiner):
    """As used by BERT. "##" marks a piece that continues a word.

    The original paper (Schuster and Nakajima, 2012) joins the pair that makes the training text most
    likely. Google never published its training code. Many tutorials use a simpler ratio, which is
    here as scoring="ratio" so that the two can be compared.
    """

    name = "WordPiece"

    def __init__(self, scoring="likelihood"):
        self.scoring = scoring

    def letters(self, word):
        return [word[0]] + ["##" + c for c in word[1:]]

    def join(self, a, b):
        return a + b[2:]

    def score(self, pair, pairs, single):
        # How many times more often do the two pieces meet than they would by chance?
        ratio = pairs[pair] * self.total / (single[pair[0]] * single[pair[1]])
        return ratio if self.scoring == "ratio" else pairs[pair] * math.log(ratio)

    def encode(self, word):
        """Take the longest known piece from the left each time. If stuck, the whole word is unknown."""
        out, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = ("##" if start else "") + word[start:end]
                if piece in self.vocab_set():
                    out.append(piece)
                    start = end
                    break
            else:
                return [UNKNOWN]
        return out


class Unigram:
    """As used by SentencePiece (Kudo, 2018). Each piece has a probability, and the best split wins."""

    name = "Unigram"

    def __init__(self, longest=12, seed_size=30_000):
        self.longest, self.seed_size = longest, seed_size

    def train(self, counts, size, keep=0.75, rounds=2):
        counts = {"_" + w: c for w, c in counts.items()}
        pieces = Counter()
        for w, c in counts.items():
            for i in range(len(w)):
                for j in range(i + 1, min(len(w), i + self.longest) + 1):
                    pieces[w[i:j]] += c
        letters = {p for p in pieces if len(p) == 1}
        start = sorted((p for p in pieces if len(p) > 1), key=lambda p: (-pieces[p] * len(p), p))[:self.seed_size]
        self._set({p: pieces[p] for p in letters | set(start)})
        while True:
            for _ in range(rounds):  # split every word the best way, then recount how often each piece was used
                used = Counter()
                for w, c in counts.items():
                    for p in self.best_split(w):
                        used[p] += c
                self._set({p: used[p] + (0.1 if p in letters else 0) for p in set(used) | letters})
            if len(self.logp) + 1 <= size:
                break
            target = max(size - 1, int(len(self.logp) * keep))
            extra = sorted((p for p in self.logp if p not in letters), key=lambda p: (-self.loss_without(p, used[p]), p))
            self._set({p: used[p] + (0.1 if p in letters else 0) for p in list(letters) + extra[:target - len(letters)]})
        self.vocab = [UNKNOWN] + sorted(self.logp, key=lambda p: -self.logp[p])
        return self

    def _set(self, counts):
        total = sum(counts.values())
        self.logp = {p: math.log(c / total) for p, c in counts.items() if c > 0}
        self.unknown = min(self.logp.values()) - 10

    def loss_without(self, piece, count):
        """How much worse the text gets if this piece has to be spelled with others."""
        instead = self.best_split(piece, banned=piece)
        return count * (self.logp[piece] - sum(self.logp.get(p, self.unknown) for p in instead))

    def best_split(self, word, banned=None):
        """Viterbi: the best way to reach each position, building on the best way to reach earlier ones."""
        best = [0.0] + [-math.inf] * len(word)
        back = [0] * (len(word) + 1)
        for end in range(1, len(word) + 1):
            for start in range(max(0, end - self.longest), end):
                piece = word[start:end]
                logp = self.logp.get(piece) if piece != banned else None
                if logp is None:
                    if end - start > 1:
                        continue
                    logp = self.unknown
                if best[start] + logp > best[end]:
                    best[end], back[end] = best[start] + logp, start
        out, end = [], len(word)
        while end:
            out.append(word[back[end]:end])
            end = back[end]
        return out[::-1]

    def encode(self, word):
        return [p if p in self.logp else UNKNOWN for p in self.best_split("_" + word)]
