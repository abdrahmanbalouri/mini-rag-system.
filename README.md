# mini-rag-system

Simple local RAG assistant: read a PDF, ask a question, get an answer with source page.

## Structure

```
mini-rag-system/
├── rag.py            # all RAG functions
├── main.py           # entry point
├── requirements.txt  # dependencies
└── README.md
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ollama (free, local):

```bash
ollama serve          # keep running
ollama pull llama3.2
```

## Run

```bash
python main.py document.pdf "Your question?"
```

Output:

```
Answer: ...
Sources:
Page 3
```

## Concepts covered

1. PDF Parsing — PyMuPDF (`read_pdf`)
2. Document Intelligence — local text extraction from PDF (`read_pdf`)
3. Chunking — split text into pieces (`chunk_text`)
4. Embeddings — text to vectors (`make_embeddings`)
5. FAISS — vector search (`build_faiss`, `search_faiss`)
6. BM25 — keyword search (`build_bm25`, `search_bm25`)
7. Hybrid Search — combine FAISS + BM25 (`hybrid_search`)
8. Reranking — Cross-Encoder reorder (`rerank`)
9. RAG — send retrieved text to Ollama (`ask_ollama`)
10. Citations — PDF page numbers (printed in `main`)
11. Azure AI Search — cloud equivalent of this local pipeline (see below)

## Azure AI Search (relation)

Azure AI Search is a managed cloud service doing vector + keyword + hybrid search + reranking + citations. This project builds the same pipeline locally and free: FAISS ≈ vector search, BM25 ≈ keyword, `hybrid_search` ≈ hybrid, Cross-Encoder ≈ reranking, page numbers ≈ citations. Same concepts, no subscription, no paid API.