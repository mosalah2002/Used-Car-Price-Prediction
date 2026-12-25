"""Retrievers. Each one returns a score per chunk; higher is more relevant."""

import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag.chunking import Chunk

STOPWORDS = frozenset(
    "a an and are as at be been by can could do does for from had has have how i if in into is it "
    "its me my of on or should so that the their them then there these they this to was we what "
    "when where which who why will with would you your".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    # A very light plural strip: "models" and "model" should match.
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


def searchable(chunk: Chunk) -> str:
    return f"{chunk.title}. {chunk.text}"


class BM25:
    """Okapi BM25, the classic keyword ranking function."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(searchable(c))) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)
        frequency = Counter(term for c in self.counts for term in c)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.counts))
        for term in tokenize(query):
            for i, counts in enumerate(self.counts):
                tf = counts.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
                    result[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return result


class CharTfidf:
    """Character n-grams catch typos and word variants that BM25 misses."""

    def __init__(self, chunks: list[Chunk]):
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.matrix = self.vectorizer.fit_transform([searchable(c) for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        return (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()


class Dense:
    """Semantic search with a sentence-embedding model (optional dependency)."""

    MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, chunks: list[Chunk], encoder=None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(self.MODEL)
        self.encoder = encoder
        self.matrix = np.asarray(
            encoder.encode([searchable(c) for c in chunks], normalize_embeddings=True)
        )

    def scores(self, query: str) -> np.ndarray:
        vector = np.asarray(self.encoder.encode([query], normalize_embeddings=True))[0]
        return self.matrix @ vector


class Hybrid:
    """Reciprocal rank fusion: combine rankings without comparing raw scores."""

    def __init__(self, retrievers: list, k: int = 60):
        self.retrievers, self.k = retrievers, k

    def scores(self, query: str) -> np.ndarray:
        total = 0
        for retriever in self.retrievers:
            order = np.argsort(-retriever.scores(query), kind="stable")
            ranks = np.empty(len(order), dtype=int)
            ranks[order] = np.arange(1, len(order) + 1)
            total = total + 1 / (self.k + ranks)
        return total
