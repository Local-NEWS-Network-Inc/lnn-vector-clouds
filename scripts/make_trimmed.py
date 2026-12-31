"""
Build the trimmed vector file used by the in-browser explorer (docs/).

Takes Stanford's GloVe 100-dimension vectors (glove-wiki-gigaword-100),
keeps the 50,000 most common plain lowercase words, plus a few rarer
words used as examples in the article (listed in EXTRA), scales each vector to
length 1 and stores it as 8-bit integers to keep the download small (~5 MB).

Output (docs/data/):
  vocab.txt      one word per line, most common first
  vectors.bin    int8, N x 100 (N = 50,000 + EXTRA), row-major
  scales.bin     float32, one per word: multiply the int8 row by it
  ranks.bin      int32, each word's position in the full GloVe list
                 (used for the "rarer words count more" weighting)

Run:  pip install gensim numpy && python3 scripts/make_trimmed.py
"""
import re, os
import numpy as np
import gensim.downloader as api

N = 50000
EXTRA = ["kumquat"]  # article examples that fall outside the top 50,000
OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "data")
os.makedirs(OUT, exist_ok=True)

model = api.load("glove-wiki-gigaword-100")
words, ranks = [], []
for rank, w in enumerate(model.index_to_key):
    if re.fullmatch(r"[a-z]+", w):
        words.append(w); ranks.append(rank)
        if len(words) == N:
            break
for w in EXTRA:
    if w not in words:
        words.append(w); ranks.append(model.key_to_index[w])

V = np.stack([model[w] / np.linalg.norm(model[w]) for w in words]).astype(np.float32)
scales = np.abs(V).max(axis=1) / 127.0
Q = np.round(V / scales[:, None]).astype(np.int8)

open(os.path.join(OUT, "vocab.txt"), "w").write("\n".join(words) + "\n")
Q.tofile(os.path.join(OUT, "vectors.bin"))
scales.astype("<f4").tofile(os.path.join(OUT, "scales.bin"))
np.array(ranks, dtype="<i4").tofile(os.path.join(OUT, "ranks.bin"))

# Report how much the 8-bit storage changes cosine scores
D = Q.astype(np.float32) * scales[:, None]
D /= np.linalg.norm(D, axis=1, keepdims=True)
rng = np.random.default_rng(0)
i, j = rng.integers(0, len(words), 5000), rng.integers(0, len(words), 5000)
err = np.abs((V[i] * V[j]).sum(1) - (D[i] * D[j]).sum(1))
print(f"kept {len(words)} words (top {N} by frequency + {len(EXTRA)} extra)")
print(f"cosine error from 8-bit storage: median {np.median(err):.4f}, max {err.max():.4f}")
