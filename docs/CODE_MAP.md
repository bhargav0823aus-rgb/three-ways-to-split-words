# Code map: Tokenisation Using BPE, WordPiece and Unigram

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [tokenizers.py](../src/subwords/tokenizers.py) | The three methods: BPE, WordPiece and Unigram. | nothing else here |
| [compare.py](../src/subwords/compare.py) | Trains each method on the same words and measures it. | [tokenizers.py](#tokenizerspy) |
| [plots.py](../src/subwords/plots.py) | Draws the two charts. | nothing else here |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## tokenizers.py

The three methods: BPE, WordPiece and Unigram.

`BPE` and `WordPiece` are both built on `_Joiner`. It holds the training loop and asks the method in question for only three things: how to cut a word into letters, how to join two pieces, and how good a pair is. That is why the two classes are so short.

`Unigram` works the other way round, so it stands alone. It calls `best_split` in two places: while training, to count which pieces are really used, and afterwards, to split new words.

After training, all three offer the same two things: `vocab`, the list of pieces, and `encode(word)`.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`merge()`](../src/subwords/tokenizers.py#L13) | Joins one pair of pieces wherever it appears in a word<br>*Takes* `pieces`, `pair`, `joined` | Both joining methods do this thousands of times | `BPE.encode`, `_Joiner.train` |
| [`class _Joiner`](../src/subwords/tokenizers.py#L25) | The training loop that BPE and WordPiece share | They differ only in how they choose the next pair | `BPE`, `WordPiece` |
| [`.train()`](../src/subwords/tokenizers.py#L28) | Joins the best pair again and again until the vocabulary is full<br>*Takes* `counts`, `size` | Updates only the words that contain the pair, which keeps it fast | `main` in compare.py, `speed` in compare.py |
| [`.vocab_set()`](../src/subwords/tokenizers.py#L65) | Gives the vocabulary as a set | Checking "is this a known piece?" must be quick | `.train()`, `BPE.encode()`, `WordPiece.encode()` |
| [`class BPE`](../src/subwords/tokenizers.py#L71) | Byte-pair encoding: join the most common pair | The method behind GPT-2 | `main` in compare.py, `speed` in compare.py |
| [`.letters()`](../src/subwords/tokenizers.py#L76) | Cuts a word into single letters, with a mark for its start<br>*Takes* `word` | The starting point before any joining | `.encode()`, `_Joiner.train()` |
| [`.join()`](../src/subwords/tokenizers.py#L79) | Says what two joined pieces look like<br>*Takes* `a`, `b` | BPE simply puts them side by side | `.encode()`, `_Joiner.train()` |
| [`.score()`](../src/subwords/tokenizers.py#L82) | Scores a pair by how often it appears<br>*Takes* `pair`, `pairs`, `single` | This one line is what makes it BPE | `_Joiner.train()` |
| [`.encode()`](../src/subwords/tokenizers.py#L85) | Splits a new word by replaying the joins in the order they were learned<br>*Takes* `word` | Works on words that were never seen in training | `measure` in compare.py, `speed` in compare.py |
| [`class WordPiece`](../src/subwords/tokenizers.py#L97) | Join the pair that belongs together most | The method behind BERT | `main` in compare.py, `speed` in compare.py |
| [`.__init__()`](../src/subwords/tokenizers.py#L107) | Chooses between the original scoring and the one in many tutorials<br>*Takes* `scoring='likelihood'` | So that the two can be compared | runs when you create one |
| [`.letters()`](../src/subwords/tokenizers.py#L110) | Cuts a word into letters, marking those that continue it with ##<br>*Takes* `word` | BERT's way of showing which pieces belong to one word | `_Joiner.train()` |
| [`.join()`](../src/subwords/tokenizers.py#L113) | Joins two pieces and drops the inner ## mark<br>*Takes* `a`, `b` | Keeps the marks correct | `_Joiner.train()` |
| [`.score()`](../src/subwords/tokenizers.py#L116) | Scores a pair by how much it helps explain the whole text<br>*Takes* `pair`, `pairs`, `single` | Rewards pairs that meet more often than chance predicts | `_Joiner.train()` |
| [`.encode()`](../src/subwords/tokenizers.py#L121) | Takes the longest known piece from the left, again and again<br>*Takes* `word` | Simple and very fast | `measure` in compare.py, `speed` in compare.py |
| [`class Unigram`](../src/subwords/tokenizers.py#L136) | Start with many pieces and throw away the least useful | The method behind T5 | `main` in compare.py, `speed` in compare.py |
| [`.__init__()`](../src/subwords/tokenizers.py#L141) | Sets the longest piece and the number of starting candidates<br>*Takes* `longest=12`, `seed_size=30000` | Limits how much work training is | runs when you create one |
| [`.train()`](../src/subwords/tokenizers.py#L144) | Splits, counts and prunes until the vocabulary is small enough<br>*Takes* `counts`, `size`, `keep=0.75`, `rounds=2` | Each round keeps the pieces that the text really uses | `main` in compare.py, `speed` in compare.py |
| [`._set()`](../src/subwords/tokenizers.py#L169) | Turns counts into log probabilities<br>*Takes* `counts` | The best split is the one with the highest total | `.train()` |
| [`.loss_without()`](../src/subwords/tokenizers.py#L174) | Works out how much worse the text gets if a piece is removed<br>*Takes* `piece`, `count` | Decides which pieces to throw away | `.train()` |
| [`.best_split()`](../src/subwords/tokenizers.py#L179) | Finds the most likely split of a word with the Viterbi algorithm<br>*Takes* `word`, `banned=None` | Compares every possible split without listing them | `.train()`, `.loss_without()`, `.encode()` |
| [`.encode()`](../src/subwords/tokenizers.py#L199) | Splits a new word and marks unknown letters<br>*Takes* `word` | The function you call after training | `measure` in compare.py, `speed` in compare.py |

## compare.py

Trains each method on the same words and measures it.

Words that appear fewer than three times in the training text are left out, because they are mostly names and typing errors. The test words come from other articles, so the numbers show how a method copes with text that it has not learned from.

Each run trains one method at four vocabulary sizes. They are separate commands because WordPiece needs several minutes and the others do not.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`word_counts()`](../src/subwords/compare.py#L18) | Counts every word in one part of WikiText-2<br>*Takes* `split` | All three methods learn from the same counts | `main`, `speed` |
| [`measure()`](../src/subwords/compare.py#L23) | Works out pieces per word, words kept whole and more<br>*Takes* `tok`, `test`, `seen` | The numbers in the results table | `main` |
| [`speed()`](../src/subwords/compare.py#L36) | Times how fast each method splits words, one after another<br>*Takes* `size=1000`, `repeats=5` | Run separately so that nothing else slows it down | `main` |
| [`main()`](../src/subwords/compare.py#L54) | Trains one method at four vocabulary sizes and saves the results | You choose the method on the command line | you, from the command line |

## plots.py

Draws the two charts.

It reads the files that `compare.py` has saved, so all four of those runs have to come first.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/subwords/plots.py#L16) | Draws pieces per word by vocabulary size, and how three words are split | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L13) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_subwords.py](../tests/test_subwords.py)**

- Pieces join back into the word
- Size limit and unknown letters
- Bpe joins the most common pair first
- Wordpiece prefers pairs that are rarely apart
- The ratio formula joins rare pairs first
- Unigram finds the best split
- Merge
