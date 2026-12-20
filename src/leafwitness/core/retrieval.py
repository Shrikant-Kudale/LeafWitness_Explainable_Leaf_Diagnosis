"""BM25, latent semantic analysis and reciprocal rank fusion, in plain numpy."""
import math
import re
from collections import Counter

import numpy as np

STOP = frozenset("a an and are as at be by for from has have how i if in is it its my of on or so that the their them "
                 "there this to was what when which with do does can should".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words if w not in STOP]


def bm25_scores(query: str, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    n = len(docs)
    avg = sum(map(len, docs)) / max(n, 1)
    df = Counter(t for d in docs for t in set(d))
    out = np.zeros(n)
    for i, d in enumerate(docs):
        tf = Counter(d)
        for t in set(tokenize(query)):
            if tf[t]:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                out[i] += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
    return out


def _tfidf(tokens: list[str], vocab: dict[str, int], idf: np.ndarray) -> np.ndarray:
    v = np.zeros(len(vocab))
    for t, c in Counter(tokens).items():
        if t in vocab:
            v[vocab[t]] = (1 + math.log(c)) * idf[vocab[t]]
    return v


def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12)


class LsaIndex:
    """Dense index. Documents and queries go through the same fitted projection; metric is cosine similarity."""

    NAME, METRIC = "lsa-tfidf-v1", "cosine_similarity"

    def __init__(self, docs: list[list[str]], dim: int = 64):
        self.vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
        df = Counter(t for d in docs for t in set(d))
        self.idf = np.array([math.log((1 + len(docs)) / (1 + df[t])) + 1 for t in self.vocab])
        x = _unit(np.stack([_tfidf(d, self.vocab, self.idf) for d in docs]))
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        self.dim = min(dim, vt.shape[0])
        self.projection = vt[: self.dim].T
        self.vectors = _unit(x @ self.projection)

    def embed(self, text: str) -> np.ndarray:
        return _unit(_tfidf(tokenize(text), self.vocab, self.idf) @ self.projection)

    def scores(self, query: str) -> np.ndarray:
        return self.vectors @ self.embed(query)


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion. A document with no positive score in a ranking earns nothing from it."""
    out = np.zeros(len(rankings[0]))
    for scores in rankings:
        for rank, i in enumerate(np.argsort(-scores, kind="stable")):
            if scores[i] > 0:
                out[i] += 1 / (k + rank + 1)
    return out
