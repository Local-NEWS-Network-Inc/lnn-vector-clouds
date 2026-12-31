# LNN Vector Clouds

Code and data behind "Vector Clouds," an article by Nathan Morris, CTO of [Local News Network](https://lnn.news), on why AI is surprisingly good at building community connection, and what the geometry of word vectors has to do with it.

**Try it yourself: [Vector Clouds Explorer](https://local-news-network-inc.github.io/lnn-vector-clouds/)**

Type your own words and see the angles between them, compare two phrases as clouds of word arrows, or do arrow arithmetic like king − man + woman. It runs entirely in your browser. Nothing you type is sent anywhere.

## The coupon test

The article compares two back-to-school coupons for a phone repair shop:

- **A:** "Bring in your device and get 10 percent off any repair."
- **B:** "Nominate a teacher who needs a phone repair. You get 10 percent off and the teacher gets their phone repaired free."

Each coupon becomes a cloud of word vectors. The test finds each cloud's center and measures whether it leans toward a community reference cloud or a transaction reference cloud. Lean = community similarity minus transaction similarity.

| Coupon | Lean, plain average | Lean, weighted |
| --- | --- | --- |
| A: plain coupon | −0.046 | −0.052 |
| B: nominate a teacher | +0.011 | +0.031 |
| C: phone cases (control) | −0.161 | −0.201 |

"Weighted" gives rarer, more specific words more pull, a rough stand-in for what attention does in a large language model. The reference clouds always use a plain average. Full output: [`results/coupons_output.txt`](results/coupons_output.txt).

These are 2014-era word vectors, far simpler than what runs inside modern AI models, and the differences are small. The words in the reference clouds were chosen by hand, and different words would move the numbers. Treat it as a demonstration, not a proof. Edit the lists and see for yourself.

## Run it

Both versions print identical results.

```bash
# Python
pip install gensim numpy
python3 scripts/coupons.py

# Node 18 or newer, no dependencies
node scripts/coupons.mjs
```

The first run downloads Stanford's GloVe vectors (glove-wiki-gigaword-100, about 128 MB) from GitHub. After that it runs offline in a few seconds. No API key or account needed.

## What's here

| Path | What it is |
| --- | --- |
| [`scripts/coupons.py`](scripts/coupons.py) | The coupon test, Python |
| [`scripts/coupons.mjs`](scripts/coupons.mjs) | The coupon test, Node |
| [`scripts/figure_numbers.py`](scripts/figure_numbers.py) | Numbers behind the article's four figures |
| [`scripts/make_trimmed.py`](scripts/make_trimmed.py) | Builds the trimmed vector file for the explorer |
| [`results/`](results/) | Output of the coupon test |
| [`figures/`](figures/) | The article's figures |
| [`docs/`](docs/) | The explorer (served by GitHub Pages) |
| [`docs/data/`](docs/data/) | Trimmed GloVe vectors: the 50,000 most common words plus a few article examples, stored as 8-bit integers (about 5 MB) |

The trimmed vectors change cosine scores by a median of 0.0006 (at most 0.004) compared with the full file, so the explorer's numbers can differ from the scripts' in the third decimal place.

## Data and license

Word vectors: [GloVe](https://nlp.stanford.edu/projects/glove/), by Jeffrey Pennington, Richard Socher and Christopher D. Manning, Stanford University (2014), released under the [Public Domain Dedication and License v1.0](https://opendatacommons.org/licenses/pddl/1-0/). The full file is not stored here because it exceeds GitHub's 100 MB file limit; the scripts download it.

Code in this repository is released under [CC0 1.0](LICENSE).

## Further reading

- Mikolov et al. (2013), [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Park, Choe and Veitch (2024), [The Linear Representation Hypothesis and the Geometry of Large Language Models](https://arxiv.org/abs/2311.03658)
- Elhage et al. (2022), [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
- Kantamneni and Tegmark (2025), [Language Models Use Trigonometry to Do Addition](https://arxiv.org/abs/2502.00873)
