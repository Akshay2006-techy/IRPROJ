"""Dense Passage Retrieval module using Sentence-Transformers and FAISS."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


class DenseRetriever:
    """Bi-encoder dense retriever backed by FAISS IndexFlatIP (cosine similarity)."""

    def __init__(
        self,
        index_path: str | Path = "data/index.faiss",
        chunks_path: str | Path = "data/chunks.json",
        model_name: str = MODEL_NAME,
    ) -> None:
        self.index_path = Path(index_path)
        self.chunks_path = Path(chunks_path)
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.chunks: list[dict[str, Any]] = []
        self.last_indexing_time_ms: float = 0.0

    def build_index(self, chunks: list[dict[str, Any]], persist: bool = True) -> float:
        """Encode chunks into L2-normalized 384D vectors and build FAISS IndexFlatIP."""
        start = time.perf_counter()
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.chunks = list(chunks)

        if self.chunks:
            texts = [c["text"] for c in self.chunks]
            embeddings = self.model.encode(
                texts,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        self.last_indexing_time_ms = elapsed_ms

        if persist:
            self.save()

        return elapsed_ms

    def save(self) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        self.chunks_path.write_text(
            json.dumps(self.chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self) -> bool:
        """Load persisted FAISS index and chunk metadata if both exist."""
        if not (self.index_path.exists() and self.chunks_path.exists()):
            return False
        self.index = faiss.read_index(str(self.index_path))
        self.chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        return True

    def clear(self) -> None:
        """Reset in-memory index and remove persisted index files."""
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.chunks = []
        self.last_indexing_time_ms = 0.0
        for path in (self.index_path, self.chunks_path):
            if path.exists():
                path.unlink()

    def encode_query(self, query: str) -> np.ndarray:
        """Encode and L2-normalize a single query string into shape (1, 384)."""
        vec = self.model.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        faiss.normalize_L2(vec)
        return vec

    def search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Return top-k semantically similar chunks and search latency in ms."""
        start = time.perf_counter()
        if not self.chunks or self.index.ntotal == 0 or not query.strip():
            return {"results": [], "latency_ms": 0.0}

        k = min(max(1, top_k), len(self.chunks))
        query_vec = self.encode_query(query)
        scores, indices = self.index.search(query_vec, k)

        results: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            clamped_score = float(max(0.0, min(1.0, score)))
            results.append(
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "doc_name": chunk["doc_name"],
                    "page_or_section": chunk["page_or_section"],
                    "word_count": chunk["word_count"],
                    "text": chunk["text"],
                    "score": round(clamped_score, 4),
                }
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {"results": results, "latency_ms": latency_ms}

    def get_all_embeddings(self) -> np.ndarray:
        """Reconstruct all L2-normalized passage embeddings from FAISS."""
        if self.index.ntotal == 0:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        return self.index.reconstruct_n(0, self.index.ntotal)

    def get_chunk_preview_vector(self, idx: int, n_dims: int = 8) -> list[float]:
        """Return the first n_dims of a passage's embedding for inspection."""
        if idx < 0 or idx >= self.index.ntotal:
            return []
        vec = self.index.reconstruct(idx)
        return [round(float(v), 4) for v in vec[:n_dims]]
