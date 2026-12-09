"""IR evaluation metrics and benchmarking engine (Dense Retrieval vs. BM25)."""

from __future__ import annotations

from typing import Any

from dense_retriever import DenseRetriever
from sparse_baseline import SparseBM25Retriever

# 10 paraphrased / synonym-heavy benchmark queries mapped to ground-truth
# document names and distinctive phrases so chunk IDs resolve dynamically
# even if the user adjusts chunk size or overlap.
BENCHMARK_SUITE: list[dict[str, Any]] = [
    {
        "id": 1,
        "query": "How do rooftop panels generate voltage from daylight?",
        "doc_name": "Climate_and_Renewable_Energy.txt",
        "key_phrase": "photoexcitation creates electron-hole pairs",
    },
    {
        "id": 2,
        "query": "Why do keyword engines fail when synonyms replace exact terms?",
        "doc_name": "Information_Retrieval_Concepts.txt",
        "key_phrase": "vocabulary mismatch problem",
    },
    {
        "id": 3,
        "query": "How do spinning propeller towers produce electricity from breezes?",
        "doc_name": "Climate_and_Renewable_Energy.txt",
        "key_phrase": "aerodynamic lift",
    },
    {
        "id": 4,
        "query": "Which scoring method prevents repeated words from dominating long articles?",
        "doc_name": "Information_Retrieval_Concepts.txt",
        "key_phrase": "Okapi BM25 refines TF-IDF",
    },
    {
        "id": 5,
        "query": "How do rechargeable storage cells stabilize utility networks on cloudy days?",
        "doc_name": "Climate_and_Renewable_Energy.txt",
        "key_phrase": "shuttling lithium ions",
    },
    {
        "id": 6,
        "query": "What lookup table maps each vocabulary token to matching file identifiers?",
        "doc_name": "Information_Retrieval_Concepts.txt",
        "key_phrase": "inverted index maps every unique term",
    },
    {
        "id": 7,
        "query": "How can industrial greenhouse gases be locked permanently underground?",
        "doc_name": "Climate_and_Renewable_Energy.txt",
        "key_phrase": "deep saline aquifers",
    },
    {
        "id": 8,
        "query": "Why are long articles broken into overlapping pieces before vector indexing?",
        "doc_name": "SIT_Academic_and_AI_Overview.txt",
        "key_phrase": "sliding-window chunks",
    },
    {
        "id": 9,
        "query": "Which metric checks how early the first correct passage appears in results?",
        "doc_name": "Information_Retrieval_Concepts.txt",
        "key_phrase": "Mean Reciprocal Rank",
    },
    {
        "id": 10,
        "query": "Which university is the engineering college in Tumakuru affiliated with?",
        "doc_name": "SIT_Academic_and_AI_Overview.txt",
        "key_phrase": "Visvesvaraya Technological University",
    },
]


def resolve_ground_truth_ids(
    chunks: list[dict[str, Any]],
    doc_name: str,
    key_phrase: str,
) -> set[int]:
    """Find all chunk IDs in the active index that contain the ground-truth phrase."""
    phrase_lower = key_phrase.lower()
    relevant: set[int] = set()
    for chunk in chunks:
        if chunk["doc_name"] == doc_name and phrase_lower in chunk["text"].lower():
            relevant.add(chunk["chunk_id"])
    # Fallback: match phrase across any document if doc_name was renamed
    if not relevant:
        for chunk in chunks:
            if phrase_lower in chunk["text"].lower():
                relevant.add(chunk["chunk_id"])
    return relevant


def precision_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """Compute Precision@K."""
    if k <= 0 or not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return round(hits / k, 4)


def recall_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """Compute Recall@K."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return round(hits / len(relevant_ids), 4)


def reciprocal_rank(retrieved_ids: list[int], relevant_ids: set[int]) -> tuple[float, int | None]:
    """Return (1/rank, 1-based rank) of the first relevant chunk, or (0.0, None)."""
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return round(1.0 / rank, 4), rank
    return 0.0, None


def run_benchmark(
    dense: DenseRetriever,
    sparse: SparseBM25Retriever,
    k_eval: int = 5,
) -> dict[str, Any]:
    """Run the 10-query benchmark suite comparing Dense Retrieval vs. BM25."""
    chunks = dense.chunks
    if not chunks:
        return {"error": "No chunks indexed. Please load or index a corpus first."}

    per_query: list[dict[str, Any]] = []
    dense_p3_list, dense_r5_list, dense_rr_list, dense_lat_list = [], [], [], []
    bm25_p3_list, bm25_r5_list, bm25_rr_list, bm25_lat_list = [], [], [], []

    for item in BENCHMARK_SUITE:
        query = item["query"]
        relevant_ids = resolve_ground_truth_ids(
            chunks, item["doc_name"], item["key_phrase"]
        )
        if not relevant_ids:
            continue

        dense_out = dense.search(query, top_k=k_eval)
        bm25_out = sparse.search(query, top_k=k_eval)

        dense_ids = [r["chunk_id"] for r in dense_out["results"]]
        # For BM25, if a result has raw_score == 0.0, it is a non-match (vocabulary mismatch)
        bm25_ids = [
            r["chunk_id"]
            for r in bm25_out["results"]
            if r.get("raw_score", 0.0) > 0.0
        ]

        d_p3 = precision_at_k(dense_ids, relevant_ids, 3)
        d_r5 = recall_at_k(dense_ids, relevant_ids, 5)
        d_rr, d_rank = reciprocal_rank(dense_ids, relevant_ids)

        b_p3 = precision_at_k(bm25_ids, relevant_ids, 3)
        b_r5 = recall_at_k(bm25_ids, relevant_ids, 5)
        b_rr, b_rank = reciprocal_rank(bm25_ids, relevant_ids)

        dense_p3_list.append(d_p3)
        dense_r5_list.append(d_r5)
        dense_rr_list.append(d_rr)
        dense_lat_list.append(dense_out["latency_ms"])

        bm25_p3_list.append(b_p3)
        bm25_r5_list.append(b_r5)
        bm25_rr_list.append(b_rr)
        bm25_lat_list.append(bm25_out["latency_ms"])

        per_query.append(
            {
                "id": item["id"],
                "query": query,
                "doc_name": item["doc_name"],
                "ground_truth_chunks": sorted(relevant_ids),
                "dense": {
                    "rank": d_rank,
                    "precision_at_3": d_p3,
                    "recall_at_5": d_r5,
                    "reciprocal_rank": d_rr,
                    "latency_ms": dense_out["latency_ms"],
                },
                "bm25": {
                    "rank": b_rank,
                    "precision_at_3": b_p3,
                    "recall_at_5": b_r5,
                    "reciprocal_rank": b_rr,
                    "latency_ms": bm25_out["latency_ms"],
                    "vocabulary_mismatch": bm25_out.get("vocabulary_mismatch", False),
                },
            }
        )

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return {
        "evaluated_queries": len(per_query),
        "summary": {
            "dense": {
                "mrr": _avg(dense_rr_list),
                "precision_at_3": _avg(dense_p3_list),
                "recall_at_5": _avg(dense_r5_list),
                "avg_latency_ms": round(_avg(dense_lat_list), 2),
            },
            "bm25": {
                "mrr": _avg(bm25_rr_list),
                "precision_at_3": _avg(bm25_p3_list),
                "recall_at_5": _avg(bm25_r5_list),
                "avg_latency_ms": round(_avg(bm25_lat_list), 2),
            },
        },
        "per_query": per_query,
    }
