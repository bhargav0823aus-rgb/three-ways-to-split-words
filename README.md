# Three Ways to Split Words

<!-- series -->
*Project 2 of 20 in my NLP from scratch series. Previous: [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text) · next: [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine)*
<!-- /series -->

Language models do not read words. They read *pieces* of words. That way, a word they have never met, such as *tokenization*, can still be built from parts they know, such as *to*, *ken* and *ization*.

This project builds the three methods behind most of today's models, from scratch in plain Python:

- **BPE**, used by GPT-2
- **WordPiece**, used by BERT
- **Unigram**, used by T5

![Three methods, three ideas](images/idea.png)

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

## Where it goes wrong

**The formula in many tutorials gave a terrible vocabulary.** That is the grey line in the chart. A popular description of WordPiece scores a pair by `pair count / (first count × second count)`. I used it first and got **4 pieces per word where BPE needs 1.4**.

The reason: that formula loves rare pairs. If *q* and *z* each appear once, together, they get a perfect score, while *t* and *h* lose points for being common. The vocabulary fills up with rare junk.

The original paper says to pick the pair that makes the whole training text most likely, which multiplies in how often the pair occurs. With that one change, WordPiece matches BPE. Both versions are in the code (`scoring="ratio"` is the tutorial one), so you can see it for yourself.

**Pieces are not meanings.** *Unhappiness* becomes *un*, *h*, *app*, *iness*. The method found the letters *app*, not the word *happy*.

**A letter it has never seen becomes `[?]`.** This affects 3 in every 10,000 test words. Real tokenisers avoid it by working with bytes, as I do in [building-a-transformer-by-hand](https://github.com/bhargav0823aus-rgb/building-a-transformer-by-hand).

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

## Limits

- It learns from words made only of letters, so numbers and punctuation are left out.
- One language and one training text. The ranking could change with others.

## Credits

- Sennrich, Haddow and Birch, *Neural Machine Translation of Rare Words with Subword Units* (2016), for BPE and the *low, lower, newest, widest* example
- Schuster and Nakajima, *Japanese and Korean Voice Search* (2012), for WordPiece
- Kudo, *Subword Regularization* (2018), for Unigram
- WikiText-2, Merity et al. (2016), CC BY-SA 3.0

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. **Three Ways to Split Words**: BPE, WordPiece, Unigram (you are here)
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
