"""Classical Okapi BM25 lexical retrieval baseline module."""

from __future__ import annotations

import re
import time
from typing import Any

from rank_bm25 import BM25Okapi

STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "to", "was", "were", "will", "with", "what", "when", "where",
        "which", "who", "whom", "why", "how", "do", "does", "did", "can",
        "could", "should", "would", "this", "these", "those", "into", "over",
        "such", "than", "then", "their", "there", "they", "we", "you", "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, and remove common English stop words."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in tokens if tok not in STOP_WORDS and len(tok) > 1]


class SparseBM25Retriever:
    """Okapi BM25 lexical retriever over chunked passages."""

    def __init__(self) -> None:
        self.chunks: list[dict[str, Any]] = []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: BM25Okapi | None = None

    def build_index(self, chunks: list[dict[str, Any]]) -> float:
        """Tokenize chunks and construct a BM25Okapi index."""
        start = time.perf_counter()
        self.chunks = list(chunks)
        self.tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.chunks else None
        return round((time.perf_counter() - start) * 1000.0, 2)

    def clear(self) -> None:
        """Reset the BM25 index."""
        self.chunks = []
        self.tokenized_corpus = []
        self.bm25 = None

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Search the BM25 index and return normalized scores + latency."""
        start = time.perf_counter()
        if not self.chunks or self.bm25 is None or not query.strip():
            return {"results": [], "latency_ms": 0.0, "vocabulary_mismatch": True}

        query_tokens = tokenize(query)
        if not query_tokens:
            return {"results": [], "latency_ms": 0.0, "vocabulary_mismatch": True}

        raw_scores = self.bm25.get_scores(query_tokens)
        max_score = float(max(raw_scores)) if len(raw_scores) > 0 else 0.0

        # Sort indices by descending raw BM25 score
        ranked_indices = sorted(
            range(len(raw_scores)),
            key=lambda i: raw_scores[i],
            reverse=True,
        )

        k = min(max(1, top_k), len(self.chunks))
        top_indices = ranked_indices[:k]
        query_token_set = set(query_tokens)

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(top_indices, start=1):
            raw = float(raw_scores[idx])
            norm = (raw / max_score) if max_score > 0.0 else 0.0
            chunk = self.chunks[idx]
            matched_terms = sorted(query_token_set.intersection(self.tokenized_corpus[idx]))
            results.append(
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "doc_name": chunk["doc_name"],
                    "page_or_section": chunk["page_or_section"],
                    "word_count": chunk["word_count"],
                    "text": chunk["text"],
                    "score": round(norm, 4),
                    "raw_score": round(raw, 4),
                    "matched_terms": matched_terms,
                }
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "results": results,
            "latency_ms": latency_ms,
            "vocabulary_mismatch": max_score <= 0.0,
        }
