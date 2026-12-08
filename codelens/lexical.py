"""Identifier-aware BM25 and reciprocal rank fusion, implemented directly."""
from collections import Counter, defaultdict
import math
import re

import numpy as np


def terms(text: str) -> list[str]:
    result = []
    for word in re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+", text):
        result.append(word.lower())
        # Keep whole identifiers AND their snake_case / camelCase components.
        separated = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", word)
        separated = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", separated)
        pieces = [p.lower() for p in re.split(r"[_\s]+", separated) if p]
        if pieces != [word.lower()]:
            result.extend(pieces)
    return result


class BM25:
    def __init__(self, documents: list[str], k1=1.5, b=0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Require k1 > 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        self.size = len(documents)
        self.lengths = np.zeros(self.size)
        postings = defaultdict(list)
        for index, document in enumerate(documents):
            counts = Counter(terms(document))
            self.lengths[index] = sum(counts.values())
            for term, count in counts.items():
                postings[term].append((index, count))
        self.average_length = float(self.lengths.mean()) if self.size else 0
        self.postings = {term: (np.array([i for i, _ in entries]), np.array([n for _, n in entries]))
                         for term, entries in postings.items()}

    def rank(self, query: str, k=20):
        if k < 1:
            raise ValueError("k must be positive")
        scores = np.zeros(self.size)
        for term in sorted(set(terms(query))):
            if term not in self.postings:
                continue
            indices, frequencies = self.postings[term]
            df = len(indices)
            idf = math.log1p((self.size-df+0.5)/(df+0.5))
            normalization = 1-self.b+self.b*self.lengths[indices]/self.average_length
            scores[indices] += idf * frequencies*(self.k1+1)/(frequencies+self.k1*normalization)
        # A nonmatching document must not acquire a fused score from an arbitrary rank.
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]


def reciprocal_rank_fusion(rankings, k=5, constant=60):
    if k < 1 or constant < 0:
        raise ValueError("Invalid fusion parameters")
    scores = defaultdict(float)
    for ranking in rankings:
        seen = set()
        for position, (index, _) in enumerate(ranking, 1):
            if index not in seen:
                scores[index] += 1/(constant+position)
                seen.add(index)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
