import math
import re
from typing import Dict, List, Set, Tuple

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "here", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on",
    "or", "our", "she", "that", "the", "their", "them", "there", "these",
    "they", "this", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "why", "will", "with", "you", "your",
}


def _tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    tokens = re.findall(r"\w+", text.lower())
    if remove_stopwords:
        filtered = [t for t in tokens if t not in STOPWORDS]
        return filtered if filtered else tokens
    return tokens


class BM25Okapi:
    """BM25Okapi lexical retriever with stopword filtering."""

    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_lengths: List[int] = []
        self.avg_doc_len = 0.0
        self.doc_freqs: List[Dict[str, int]] = []
        self.idf: Dict[str, float] = {}

        if self.corpus_size > 0:
            self._initialize(corpus)

    def _initialize(self, corpus: List[str]):
        total_len = 0
        df: Dict[str, int] = {}

        for doc in corpus:
            tokens = _tokenize(doc, remove_stopwords=True)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_len += doc_len

            freq: Dict[str, int] = {}
            for token in tokens:
                freq[token] = freq.get(token, 0) + 1
            self.doc_freqs.append(freq)

            for token in freq.keys():
                df[token] = df.get(token, 0) + 1

        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size > 0 else 0.0

        for token, freq in df.items():
            self.idf[token] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def get_scores(self, query: str) -> List[float]:
        tokens = _tokenize(query, remove_stopwords=True)
        scores = [0.0] * self.corpus_size

        if self.corpus_size == 0 or self.avg_doc_len == 0.0:
            return scores

        for token in tokens:
            if token not in self.idf:
                continue

            idf = self.idf[token]
            for idx, doc_freq in enumerate(self.doc_freqs):
                tf = doc_freq.get(token, 0)
                if tf == 0:
                    continue
                doc_len = self.doc_lengths[idx]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[idx] += idf * (numerator / denominator)

        return scores

    def get_top_n(self, query: str, n: int = 10) -> List[Tuple[int, float]]:
        scores = self.get_scores(query)
        scored_indices = [(i, score) for i, score in enumerate(scores) if score > 0.0]
        scored_indices.sort(key=lambda x: x[1], reverse=True)
        return scored_indices[:n]
