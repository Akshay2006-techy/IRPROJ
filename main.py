"""FastAPI application for Contextual QA & Semantic Search Using Dense Retrieval."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.decomposition import PCA

from dense_retriever import EMBEDDING_DIM, MODEL_NAME as DENSE_MODEL_NAME, DenseRetriever
from evaluator import run_benchmark
from ingestion import (
    SUPPORTED_EXTENSIONS,
    extract_segments_from_bytes,
    sliding_window_chunk,
)
from qa_reader import QA_MODEL_NAME, ExtractiveQAReader
from sparse_baseline import SparseBM25Retriever

SAMPLE_CORPUS_DIR = Path("sample_corpus")
DATA_DIR = Path("data")
SOURCES_PATH = DATA_DIR / "sources.json"
STATIC_DIR = Path("static")

SAMPLE_QUERIES = [
    {
        "label": "Rooftop Panels → Photovoltaic Cells",
        "query": "How do rooftop panels generate voltage from daylight?",
    },
    {
        "label": "Synonyms → Vocabulary Mismatch",
        "query": "Why do keyword engines fail when synonyms replace exact terms?",
    },
    {
        "label": "Storage Cells → Lithium-Ion Grid Storage",
        "query": "How do rechargeable storage cells stabilize utility networks on cloudy days?",
    },
    {
        "label": "Locked Underground → Geological Mineralization",
        "query": "How can industrial greenhouse gases be locked permanently underground?",
    },
    {
        "label": "Overlapping Pieces → Sliding-Window Chunks",
        "query": "Why are long articles broken into overlapping pieces before vector indexing?",
    },
]


class AppState:
    """Holds singleton IR models, active document sources, and chunking config."""

    def __init__(self) -> None:
        self.dense: DenseRetriever | None = None
        self.sparse: SparseBM25Retriever | None = None
        self.qa: ExtractiveQAReader | None = None
        self.sources: list[dict[str, Any]] = []
        self.chunk_size: int = 150
        self.overlap: int = 30

    def save_sources(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        SOURCES_PATH.write_text(
            json.dumps(self.sources, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load_sources(self) -> bool:
        if not SOURCES_PATH.exists():
            return False
        self.sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
        return True

    def load_sample_corpus_sources(self) -> None:
        self.sources = []
        if not SAMPLE_CORPUS_DIR.exists():
            return
        for file_path in sorted(SAMPLE_CORPUS_DIR.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                segments = extract_segments_from_bytes(
                    file_path.name, file_path.read_bytes()
                )
                if segments:
                    self.sources.append(
                        {
                            "doc_name": file_path.name,
                            "segments": [[sec, txt] for sec, txt in segments],
                        }
                    )
        self.save_sources()

    def build_chunks_from_sources(
        self, chunk_size: int, overlap: int
    ) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        next_id = 0
        for src in self.sources:
            doc_name = src["doc_name"]
            for sec, txt in src["segments"]:
                new_chunks = sliding_window_chunk(
                    text=txt,
                    doc_name=doc_name,
                    page_or_section=sec,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    start_chunk_id=next_id,
                )
                chunks.extend(new_chunks)
                next_id += len(new_chunks)
        return chunks

    def rebuild_all_indices(self, chunk_size: int, overlap: int) -> float:
        assert self.dense is not None and self.sparse is not None
        self.chunk_size = max(20, int(chunk_size))
        self.overlap = max(0, min(int(overlap), self.chunk_size - 1))
        chunks = self.build_chunks_from_sources(self.chunk_size, self.overlap)
        dense_ms = self.dense.build_index(chunks, persist=True)
        self.sparse.build_index(chunks)
        self.save_sources()
        return dense_ms


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize models once at startup and load or build the initial index."""
    state.dense = DenseRetriever(
        index_path=DATA_DIR / "index.faiss",
        chunks_path=DATA_DIR / "chunks.json",
    )
    state.sparse = SparseBM25Retriever()
    state.qa = ExtractiveQAReader()

    loaded_index = state.dense.load()
    loaded_sources = state.load_sources()

    if loaded_index and state.dense.chunks:
        state.sparse.build_index(state.dense.chunks)
        if not loaded_sources:
            state.load_sample_corpus_sources()
    else:
        state.load_sample_corpus_sources()
        state.rebuild_all_indices(state.chunk_size, state.overlap)

    yield


app = FastAPI(
    title="Contextual Question-Answering and Semantic Search System",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)
    mode: str = Field(default="hybrid")


class PasteRequest(BaseModel):
    doc_name: str = Field(default="Pasted_Document.txt")
    text: str = Field(..., min_length=1)
    chunk_size: int = Field(default=150, ge=20, le=500)
    overlap: int = Field(default=30, ge=0, le=200)


class ReindexRequest(BaseModel):
    chunk_size: int = Field(default=150, ge=20, le=500)
    overlap: int = Field(default=30, ge=0, le=200)


class ResetRequest(BaseModel):
    restore_sample: bool = False


class VisualizeRequest(BaseModel):
    query: str = ""


@app.get("/")
async def serve_ui() -> FileResponse:
    """Serve the single-page web dashboard."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_file))


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    """Return index statistics, loaded documents, and sample queries."""
    assert state.dense is not None
    doc_counts: dict[str, int] = {}
    for chunk in state.dense.chunks:
        doc_counts[chunk["doc_name"]] = doc_counts.get(chunk["doc_name"], 0) + 1

    return {
        "total_chunks": len(state.dense.chunks),
        "total_documents": len(doc_counts),
        "documents": [
            {"doc_name": name, "chunk_count": count}
            for name, count in doc_counts.items()
        ],
        "chunk_size": state.chunk_size,
        "overlap": state.overlap,
        "indexing_time_ms": state.dense.last_indexing_time_ms,
        "embedding_dim": EMBEDDING_DIM,
        "dense_model": DENSE_MODEL_NAME,
        "qa_model": QA_MODEL_NAME,
        "sample_queries": SAMPLE_QUERIES,
    }


@app.post("/api/search")
async def search_and_answer(req: SearchRequest) -> dict[str, Any]:
    """Run Dense Retrieval, Okapi BM25, and Extractive QA."""
    assert state.dense is not None and state.sparse is not None and state.qa is not None

    if not state.dense.chunks:
        raise HTTPException(
            status_code=400,
            detail="The corpus index is empty. Upload documents or restore the sample corpus.",
        )

    mode = req.mode.lower()
    dense_out = (
        state.dense.search(req.query, top_k=req.top_k)
        if mode in ("hybrid", "dense")
        else {"results": [], "latency_ms": 0.0}
    )
    bm25_out = (
        state.sparse.search(req.query, top_k=req.top_k)
        if mode in ("hybrid", "bm25")
        else {"results": [], "latency_ms": 0.0, "vocabulary_mismatch": False}
    )

    qa_passages = dense_out["results"] if dense_out["results"] else bm25_out["results"]
    qa_out = state.qa.answer_question(req.query, qa_passages, max_passages=min(3, req.top_k))

    return {
        "query": req.query,
        "mode": mode,
        "top_k": req.top_k,
        "qa": qa_out,
        "dense": dense_out,
        "bm25": bm25_out,
    }


@app.get("/api/chunks")
async def list_chunks() -> dict[str, Any]:
    """Return all indexed chunks with 8-dimensional embedding previews."""
    assert state.dense is not None
    items: list[dict[str, Any]] = []
    for idx, chunk in enumerate(state.dense.chunks):
        items.append(
            {
                **chunk,
                "embedding_dim": EMBEDDING_DIM,
                "vector_preview": state.dense.get_chunk_preview_vector(idx, n_dims=8),
            }
        )
    return {"total": len(items), "chunks": items}


@app.post("/api/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    chunk_size: int = Form(150),
    overlap: int = Form(30),
) -> dict[str, Any]:
    """Upload one or more PDF, DOCX, or TXT files and rebuild indices."""
    added_docs: list[str] = []
    for upload in files:
        filename = upload.filename or "uploaded_file.txt"
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{filename}'. Allowed: .pdf, .docx, .txt",
            )
        content = await upload.read()
        segments = extract_segments_from_bytes(filename, content)
        if not segments:
            continue
        # Replace if a document with the same name already exists
        state.sources = [s for s in state.sources if s["doc_name"] != filename]
        state.sources.append(
            {
                "doc_name": filename,
                "segments": [[sec, txt] for sec, txt in segments],
            }
        )
        added_docs.append(filename)

    if not added_docs:
        raise HTTPException(status_code=400, detail="No readable text found in uploaded files.")

    indexing_ms = state.rebuild_all_indices(chunk_size, overlap)
    return {
        "message": f"Indexed {len(added_docs)} document(s).",
        "added_documents": added_docs,
        "total_chunks": len(state.dense.chunks) if state.dense else 0,
        "indexing_time_ms": indexing_ms,
    }


@app.post("/api/paste")
async def paste_document(req: PasteRequest) -> dict[str, Any]:
    """Ingest raw pasted text as a document and rebuild indices."""
    doc_name = req.doc_name.strip() or "Pasted_Document.txt"
    if not doc_name.lower().endswith(".txt"):
        doc_name = f"{doc_name}.txt"

    state.sources = [s for s in state.sources if s["doc_name"] != doc_name]
    state.sources.append(
        {
            "doc_name": doc_name,
            "segments": [["Pasted Text", req.text]],
        }
    )
    indexing_ms = state.rebuild_all_indices(req.chunk_size, req.overlap)
    return {
        "message": f"Indexed '{doc_name}'.",
        "doc_name": doc_name,
        "total_chunks": len(state.dense.chunks) if state.dense else 0,
        "indexing_time_ms": indexing_ms,
    }


@app.post("/api/reindex")
async def reindex_corpus(req: ReindexRequest) -> dict[str, Any]:
    """Re-chunk and re-index all active documents with updated slider settings."""
    if not state.sources:
        raise HTTPException(status_code=400, detail="No documents loaded to re-index.")
    indexing_ms = state.rebuild_all_indices(req.chunk_size, req.overlap)
    return {
        "message": "Corpus re-indexed successfully.",
        "total_chunks": len(state.dense.chunks) if state.dense else 0,
        "chunk_size": state.chunk_size,
        "overlap": state.overlap,
        "indexing_time_ms": indexing_ms,
    }


@app.post("/api/reset")
async def reset_index(req: ResetRequest) -> dict[str, Any]:
    """Clear the index or restore the pre-loaded sample corpus."""
    assert state.dense is not None and state.sparse is not None
    state.dense.clear()
    state.sparse.clear()
    state.sources = []
    if SOURCES_PATH.exists():
        SOURCES_PATH.unlink()

    if req.restore_sample:
        state.load_sample_corpus_sources()
        indexing_ms = state.rebuild_all_indices(state.chunk_size, state.overlap)
        return {
            "message": "Sample corpus restored and indexed.",
            "total_chunks": len(state.dense.chunks),
            "indexing_time_ms": indexing_ms,
        }

    return {
        "message": "Index cleared.",
        "total_chunks": 0,
        "indexing_time_ms": 0.0,
    }


@app.post("/api/benchmark")
async def benchmark_models() -> dict[str, Any]:
    """Run the 10-query evaluation suite comparing Dense Retrieval vs. BM25."""
    assert state.dense is not None and state.sparse is not None
    result = run_benchmark(state.dense, state.sparse, k_eval=5)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.post("/api/visualize")
async def visualize_vector_space(req: VisualizeRequest) -> dict[str, Any]:
    """Project 384D passage embeddings (and optional query) to 2D using PCA."""
    assert state.dense is not None
    embeddings = state.dense.get_all_embeddings()
    n_samples = embeddings.shape[0]

    if n_samples < 2:
        return {
            "points": [],
            "query_point": None,
            "explained_variance": [0.0, 0.0],
            "message": "At least 2 indexed chunks are required for 2D PCA projection.",
        }

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)
    variance = [round(float(v) * 100.0, 2) for v in pca.explained_variance_ratio_]

    points: list[dict[str, Any]] = []
    for idx, chunk in enumerate(state.dense.chunks):
        preview = chunk["text"][:110] + ("..." if len(chunk["text"]) > 110 else "")
        points.append(
            {
                "x": round(float(coords[idx, 0]), 4),
                "y": round(float(coords[idx, 1]), 4),
                "chunk_id": chunk["chunk_id"],
                "doc_name": chunk["doc_name"],
                "page_or_section": chunk["page_or_section"],
                "preview": preview,
            }
        )

    query_point = None
    if req.query.strip():
        q_vec = state.dense.encode_query(req.query)
        q_coord = pca.transform(q_vec)
        query_point = {
            "x": round(float(q_coord[0, 0]), 4),
            "y": round(float(q_coord[0, 1]), 4),
            "query": req.query,
        }

    return {
        "points": points,
        "query_point": query_point,
        "explained_variance": variance,
    }
