import math
from collections import Counter
from itertools import product

import pytest

from subwords.tokenizers import BPE, UNKNOWN, Unigram, WordPiece, merge

# The well-known example from the BPE paper
WORDS = {"low": 5, "lower": 2, "newest": 6, "widest": 3}


def joined(pieces):
    return "".join(p.removeprefix("##").replace("_", "") for p in pieces)


@pytest.mark.parametrize("cls", [BPE, WordPiece, Unigram])
def test_pieces_join_back_into_the_word(cls):
    tok = cls().train(WORDS, 30)
    for w in ["low", "lowest", "newer", "wide", "west"]:
        assert joined(tok.encode(w)) == w


@pytest.mark.parametrize("cls", [BPE, WordPiece, Unigram])
def test_size_limit_and_unknown_letters(cls):
    tok = cls().train(WORDS, 20)
    assert len(tok.vocab) <= 20
    assert UNKNOWN in tok.encode("zzz")


def test_bpe_joins_the_most_common_pair_first():
    assert BPE().train(WORDS, 100).merges[0] == max([("e", "s"), ("s", "t")])  # both appear 9 times, ties go to the later letter


def test_wordpiece_prefers_pairs_that_are_rarely_apart():
    # "a" and "b" meet more often than "q" and "u", but mostly appear with other letters.
    pairs, single = {("q", "##u"): 5, ("a", "##b"): 8}, {"q": 5, "##u": 5, "a": 48, "##b": 48}
    tok = WordPiece()
    tok.total = 106
    assert tok.score(("q", "##u"), pairs, single) > 0 > tok.score(("a", "##b"), pairs, single)
    assert BPE().score(("q", "##u"), pairs, single) < BPE().score(("a", "##b"), pairs, single)


def test_the_ratio_formula_joins_rare_pairs_first():
    words = {"th": 1000, "tx": 50, "zq": 1}
    assert WordPiece("ratio").train(words, 7).merges[0] == ("z", "##q")
    assert WordPiece().train(words, 7).merges[0] == ("t", "##h")


def test_unigram_finds_the_best_split():
    tok = Unigram()
    tok._set(Counter({"a": 4, "b": 4, "ab": 6, "ba": 3, "aba": 1}))
    word, best = "ababa", -math.inf
    for cuts in product([0, 1], repeat=len(word) - 1):  # try every possible split
        pieces, start = [], 0
        for i, cut in enumerate(cuts, 1):
            if cut:
                pieces.append(word[start:i])
                start = i
        pieces.append(word[start:])
        if all(p in tok.logp for p in pieces):
            best = max(best, sum(tok.logp[p] for p in pieces))
    assert sum(tok.logp[p] for p in tok.best_split(word)) == pytest.approx(best)


def test_merge():
    assert merge(["a", "a", "a"], ("a", "a"), "aa") == ["aa", "a"]
