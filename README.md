# Tokenisation Using BPE, WordPiece and Unigram

Language models do not read words. They read *pieces* of words. That way, a word they have never met, such as *tokenization*, can still be built from parts they know, such as *to*, *ken* and *ization*.

This project builds the three methods behind most of today's models, from scratch in plain Python:

- **BPE**, used by GPT-2
- **WordPiece**, used by BERT
- **Unigram**, used by T5

![Three methods, three ideas](images/idea.png)

## Why not simply use words?

A language model needs a fixed list of things it can read, its **vocabulary**. There are three ways to make one, and two of them have a serious problem:

- **Whole words.** There are too many. My training text has 72,485 different words, and more than half of them appear only once or twice. In new articles, 7.5% of the words are not on the list at all, so the model would see a blank there.
- **Single letters.** Nothing is ever missing, but the average word needs 5 of them. The text becomes long, and long text is slow and expensive.
- **Pieces of words.** Common words stay whole and rare ones are built from parts. With 8,000 pieces, the average word needs 1.4 of them, and almost nothing is missing.

**You meet these pieces whenever you use a chatbot.** They are the "tokens" that companies count and charge for. They also explain a famous weakness. A model that reads *strawberry* as two or three pieces never sees its letters, so asking it to count the r's is harder than it looks.

BPE started in 1994 as a way to make files smaller. In 2016 a team in Edinburgh used it for translation, and since then nearly every language model has used one of the three methods on this page.

### The words used on this page

| Term | Meaning |
|---|---|
| Vocabulary | the fixed list of pieces that a model can read |
| Merge | joining two neighbouring pieces into one new piece |
| Encode | splitting a new word into pieces from the vocabulary |
| Viterbi algorithm | a way to find the best of many paths without trying each one |
| Log | turns multiplying into adding, so that products of many tiny chances stay readable |

## A worked example

Suppose the only text in the world is *low* (5 times), *lower* (2), *newest* (6) and *widest* (3). BPE starts with single letters and joins the most common pair, again and again:

| Step | Most common pair | Times seen | New piece |
|---|---|---|---|
| 1 | s + t | 9 | `st` |
| 2 | e + st | 9 | `est` |
| 3 | o + w | 7 | `ow` |
| 4 | l + ow | 7 | `low` |
| 5 | start of word + low | 7 | `_low` |

Now show it a word it has never seen, *lowest*. It replays the same steps and gets `_low` + `est`. It has found a stem and an ending, without anyone telling it what those are.

![How BPE rebuilds the word lowest](images/joins.png)

**Reading the picture from top to bottom:** every row is one step, and the orange box is the piece that was just joined. After five steps nothing on the list fits any more, so the splitting stops.

## How the code works

Everything is in [tokenizers.py](src/subwords/tokenizers.py).

### BPE and WordPiece share one loop

Join the best pair, update the counts, repeat. The only real difference is what "best" means:

```python
# BPE: the pair seen most often
return pairs[pair]

# WordPiece: the pair that helps most. How much more often do the two pieces meet than chance predicts?
ratio = pairs[pair] * self.total / (single[pair[0]] * single[pair[1]])
return pairs[pair] * math.log(ratio)
```

They also split new words differently. BPE replays its joins in order. WordPiece takes the longest piece it knows from the left, then the next longest, until the word is used up.

**The same example with numbers.** Here is how the two formulas judge three pairs from the small text above. The four words have 79 pieces in total when they are cut into letters:

| Pair | Seen together | First part seen | Second part seen | Ratio | WordPiece score |
|---|---|---|---|---|---|
| s + t | 9 | 9 | 9 | 9 × 79 / (9 × 9) = 8.8 | 9 × log(8.8) = **19.6** |
| l + o | 7 | 7 | 7 | 11.3 | 17.0 |
| w + i | 3 | 3 | 3 | 3 × 79 / (3 × 3) = **26.3** | 9.8 |

The ratio alone says that *w* and *i* belong together most, because they never appear apart. But they only meet three times, so joining them hardly helps. Multiplying by how often the pair occurs puts *s + t* first, as it should be. This difference looks small here. On real text it decides everything, as you will see [below](#where-it-goes-wrong).

**How the training stays fast.** After each join, the counts of all pairs have to be right again. Counting everything from the beginning thousands of times would take hours. So the code remembers which words contain each pair (`where`), and only updates those:

```python
for i in list(where[best]):  # only words containing the pair change
    old, new = words[i], merge(words[i], best, joined)
```

### Unigram goes the other way

It starts with 30,000 candidate pieces, gives each one a probability, and throws out the least useful until the vocabulary is small enough. To split a word it finds the **most likely** split of all, using the Viterbi algorithm:

```python
for end in range(1, len(word) + 1):
    for start in range(max(0, end - self.longest), end):
        ...
        if best[start] + logp > best[end]:
            best[end], back[end] = best[start] + logp, start
```

This works because the best way to reach position 5 must build on the best way to reach some earlier position. A test compares it with trying every possible split.

**A small example.** Suppose these pieces have the following chances: *lower* 0.010, *low* 0.10, *er* 0.08, *lo* 0.02, *wer* 0.01, and every single letter 0.001. The word *lower* can be split in several ways:

| Split | Chance |
|---|---|
| lower | 0.010 |
| low + er | 0.10 × 0.08 = 0.008 |
| lo + wer | 0.02 × 0.01 = 0.0002 |

The whole word wins. Now the method looks for something to throw away:

- Without *lower*, the word would become *low + er*. Its chance drops from 0.010 to 0.008. That is hardly a loss.
- Without *low*, the word *low* would have to be spelled *lo + w*. Its chance drops from 0.10 to 0.00002, which is 5,000 times less.

So *lower* can go, and *low* has to stay. This is what `loss_without` calculates for every piece, multiplied by how often the piece is used. A quarter of the pieces is thrown out in each round. Then all words are split again, because every change shifts the chances of the others.

## Results

Trained on 31,604 different words from Wikipedia articles (WikiText-2), and tested on 195,798 words from articles that were held out.

![Comparison](results/comparison.png)

With 8,000 pieces:

| Method | Pieces per word | Words kept whole | Pieces per brand new word | Words split per second* |
|---|---|---|---|---|
| BPE | **1.39** | **77.4%** | 3.27 | 43,000 |
| WordPiece | 1.41 | 77.3% | 3.37 | **159,000** |
| Unigram | 1.41 | 74.0% | **3.20** | 62,000 |

*\* Measured one at a time, with 1,000 pieces.*

**The three good methods are almost the same size.** What differs is speed, and how they break up words they do not know:

![How each method splits three words](results/splits.png)

Unigram's pieces often look the most sensible (*anti*, *stablishment*, *arian*, *ism*), because it compares whole splits and does not commit to one join at a time.

### How to read these numbers

**Pieces per word** is the most important one. It says how much longer the text becomes for the model. A bigger vocabulary makes it smaller, but with less and less effect:

| Vocabulary | 1,000 | 2,000 | 4,000 | 8,000 |
|---|---|---|---|---|
| BPE, pieces per word | 2.20 | 1.85 | 1.59 | 1.39 |

GPT-2 uses 50,257 pieces, BERT 30,522 and T5 about 32,000. More pieces mean shorter text, but also a larger model, because each piece needs its own list of numbers.

**Pieces per brand new word** shows how well a method copes with words that it did not learn from. **Words kept whole** counts the ones that need only a single piece.

**Why is WordPiece so much faster?** To split a word, it only asks "is this piece on the list?", starting with the longest. BPE has to search for the next join again and again, and Unigram fills in a table for every word.

## Where it goes wrong

**The formula in many tutorials gave a terrible vocabulary.** That is the grey line in the chart. A popular description of WordPiece scores a pair by `pair count / (first count × second count)`. I used it first and got **4 pieces per word where BPE needs 1.4**.

The reason: that formula loves rare pairs. If *q* and *z* each appear once, together, they get a perfect score, while *t* and *h* lose points for being common. The vocabulary fills up with rare junk.

The original paper says to pick the pair that makes the whole training text most likely, which multiplies in how often the pair occurs. With that one change, WordPiece matches BPE. Both versions are in the code (`scoring="ratio"` is the tutorial one), so you can see it for yourself.

**Pieces are not meanings.** *Unhappiness* becomes *un*, *h*, *app*, *iness*. The method found the letters *app*, not the word *happy*.

**A letter it has never seen becomes `[?]`.** This affects 3 in every 10,000 test words. Real tokenisers avoid it by working with bytes, as I do in [transformer-from-scratch](https://github.com/bhargav0823aus-rgb/transformer-from-scratch).

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 28 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                        # needs no data
python download.py                      # 7 MB
python -m subwords.compare BPE          # also: WordPiece, WordPiece-ratio, Unigram, speed
python -m subwords.plots                # after running all of them
```

```python
from subwords.tokenizers import BPE

tok = BPE().train({"low": 5, "lower": 2, "newest": 6, "widest": 3}, size=24)
tok.encode("lowest")                    # ['_low', 'est']
```

Learning 8,000 pieces takes from 6 seconds (Unigram) to about 4 minutes (WordPiece). This code is written to be read. Real libraries do the same job in seconds.

## Questions you might ask

**Why does BPE write `_low`, and WordPiece write `##est`?** Both solve the same problem: the pieces have to fit back together into words later. BPE marks where a word *starts*, and WordPiece marks where it *continues*.

**Does the method know any grammar?** No. It finds *est* and *ization* only because these letters often stand together. Sometimes that matches real word parts, and sometimes it does not, as *h* + *app* + *iness* shows.

**What happens with other languages?** The vocabulary is learned from a training text. If that text is mostly English, words in other languages fall into many small pieces. The model then needs more tokens for the same sentence, which makes it slower and more expensive in those languages.

**Which one should you choose?** For a new model, the size of the result is nearly the same. BPE is the most common choice. What matters much more is that you use the same tokeniser for training and for everything afterwards.

## Limits

- It learns from words made only of letters, so numbers and punctuation are left out.
- One language and one training text. The ranking could change with others.

## Credits

- Sennrich, Haddow and Birch, *Neural Machine Translation of Rare Words with Subword Units* (2016), for BPE and the *low, lower, newest, widest* example
- Schuster and Nakajima, *Japanese and Korean Voice Search* (2012), for WordPiece
- Kudo, *Subword Regularization* (2018), for Unigram
- WikiText-2, Merity et al. (2016), CC BY-SA 3.0
