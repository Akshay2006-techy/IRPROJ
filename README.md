# Contextual Question-Answering and Semantic Search System Using Dense Retrieval

**5th-Semester B.E. (Artificial Intelligence & Data Science) — Information Retrieval Micro-Project**  
**Institution:** Siddaganga Institute of Technology (SIT), Tumakuru (AY 2026–27)  
**Team:** Akshay K (`1SI24AD005`), Ritesh T Shet (`1SI24AD038`), Sanjeeva C (`1SI24AD044`)  
**Guide:** Dr. N. R. Sunitha  
**Repository:** [https://github.com/Akshay2006-techy/IRPROJ](https://github.com/Akshay2006-techy/IRPROJ)

---

## Overview

This full-stack Information Retrieval (IR) web application demonstrates **Dense Passage Retrieval (DPR) + Extractive Question-Answering** compared side-by-side against a classical **Okapi BM25** lexical baseline. It runs **100% locally** with zero paid API keys.

### Key Features
1. **Semantic Search & Extractive QA**:
   - Bi-encoder dense retrieval using `sentence-transformers/all-MiniLM-L6-v2` (384D) and `faiss-cpu` (`IndexFlatIP` with L2-normalized vectors for exact cosine similarity).
   - Extractive QA reader using `distilbert-base-cased-distilled-squad` that highlights exact answer spans inside retrieved source passages.
   - Side-by-side comparison with `rank_bm25` (`BM25Okapi`) highlighting **vocabulary mismatch** cases where lexical search fails on synonyms/paraphrases.
2. **Document Corpus & Sliding-Window Chunking Inspector**:
   - Upload `.pdf`, `.docx`, `.txt` files or paste raw text.
   - Adjustable `Chunk Size` and `Overlap` sliders with live re-indexing and 384D vector previews.
3. **IR Evaluation & Metrics Dashboard**:
   - One-click 10-query paraphrased benchmark computing **MRR**, **Precision@3**, **Recall@5**, and **Query Latency (ms)** with Chart.js visualizations.
4. **2D Vector Space Visualizer (PCA)**:
   - Projects 384D passage embeddings and the live query vector into 2D using `scikit-learn` PCA.

---

## Project Structure

```text
.
├── main.py                  # FastAPI server & API endpoints
├── ingestion.py             # PDF/DOCX/TXT ingestion & sliding-window chunking
├── dense_retriever.py       # all-MiniLM-L6-v2 + FAISS IndexFlatIP retriever
├── sparse_baseline.py       # Okapi BM25 lexical baseline
├── qa_reader.py             # DistilBERT-SQuAD extractive QA reader
├── evaluator.py             # 10-query benchmark suite & IR metrics (MRR, P@K, R@K)
├── sample_corpus/           # Pre-loaded 3-document academic & domain corpus
├── data/                    # Persisted FAISS index (index.faiss) & chunk metadata
├── static/index.html        # Single-page Tailwind + Chart.js dashboard
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup & Local Execution

### 1. Create & Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(On Linux/macOS: `source .venv/bin/activate`)*

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Run the Application
```powershell
uvicorn main:app --reload
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser.  
On first startup, the server downloads and caches `all-MiniLM-L6-v2` and `distilbert-base-cased-distilled-squad` from Hugging Face and indexes `sample_corpus/` automatically.

---

## GitHub Push Workflow

The local repository is pre-configured with `origin` pointing to `https://github.com/Akshay2006-techy/IRPROJ.git`. To commit and push updates:

```bash
git init
git remote add origin https://github.com/Akshay2006-techy/IRPROJ.git
git branch -M main
git add .
git commit -m "Initial commit: Dense Retrieval Contextual QA & Semantic Search System"
git push -u origin main
```
