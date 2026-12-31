"""
Vector Clouds: the coupon test.

Turns each coupon into a "cloud" of word vectors, finds the cloud's center,
and measures whether that center leans toward a community cloud or a
transaction cloud. Uses Stanford's GloVe vectors (glove-wiki-gigaword-100).

Run:
    pip install gensim numpy
    python3 coupons.py

First run downloads about 128 MB to ~/gensim-data. After that it runs offline.
"""
import re
import numpy as np
import gensim.downloader as api

print("Loading GloVe vectors (first run downloads ~128 MB)...")
model = api.load("glove-wiki-gigaword-100")

# Filler words we drop before building a cloud.
STOP = set("a an the and or of to for in on your you get gets their its is it "
           "any our with at by".split())


def unit(v):
    """Scale a vector to length 1 so only its direction matters."""
    return v / np.linalg.norm(v)


def words_in(text):
    """Lowercase words from the text that GloVe knows, minus filler."""
    return [w for w in re.findall(r"[a-z]+", text.lower())
            if w not in STOP and w in model]


def cloud_center(text, weighted=False):
    """
    Center of the word cloud.
    weighted=False: plain average, every word counts the same.
    weighted=True:  crude stand-in for attention. Rarer words count more.
                    GloVe lists words from most to least common, so a word's
                    position in the list is its rarity rank.
    """
    words = words_in(text)
    if weighted:
        w = np.array([np.log(model.key_to_index[x] + 2) for x in words])
    else:
        w = np.ones(len(words))
    w = w / w.sum()  # weights are positive and sum to 1: a convex combination
    center = sum(wi * unit(model[x]) for wi, x in zip(w, words))
    return unit(center)


def cos(a, b):
    """Cosine similarity of two unit vectors."""
    return float(a @ b)


# 1. Sanity check: king - man + woman
print("\nking - man + woman:")
for word, score in model.most_similar(positive=["king", "woman"],
                                      negative=["man"], topn=3):
    print(f"  {word:10s} {score:.3f}")

# 2. Reference clouds
COMMUNITY = "community neighbors together belong gratitude volunteer friends honor"
TRANSACTION = "discount price purchase sale deal cost payment customer"

COUPONS = {
    "A: plain coupon": "Back to school special. Bring in your device and get "
                       "10 percent off any repair.",
    "B: nominate a teacher": "Nominate a teacher who needs a phone repair. You get "
                             "10 percent off and the teacher gets their phone "
                             "repaired free.",
    "C: phone case sale": "Back to school sale. 10 percent off all phone cases "
                          "and chargers.",
}

# 3. Lean = similarity to community minus similarity to transaction.
for weighted in (False, True):
    label = "weighted (crude attention)" if weighted else "plain average"
    print(f"\nCoupon lean, {label}:")
    # Reference clouds are fixed targets (plain average). Only coupons get weighted.
    C = cloud_center(COMMUNITY)
    T = cloud_center(TRANSACTION)
    for name, text in COUPONS.items():
        v = cloud_center(text, weighted)
        c, t = cos(v, C), cos(v, T)
        print(f"  {name:24s} community={c:.3f} transaction={t:.3f} lean={c - t:+.3f}")

# 4. Single words
print("\nSingle words:")
for a, b in [("teacher", "community"), ("teacher", "discount"),
             ("nominate", "honor"), ("repair", "discount")]:
    print(f"  {a:9s} vs {b:10s} {cos(unit(model[a]), unit(model[b])):.3f}")
