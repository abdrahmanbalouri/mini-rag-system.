import fitz
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import requests

def read_pdf(path):
    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        pages.append((i + 1, page.get_text()))
    doc.close()
    return pages

def chunk_text(pages):
    chunks = []
    for page_num, text in pages:
        words = text.split()
        for i in range(0, len(words), 100):
            piece = " ".join(words[i:i + 100])
            if piece.strip():
                chunks.append((page_num, piece))
    return chunks

def make_embeddings(chunks):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c[1] for c in chunks]
    emb = model.encode(texts)
    return model, emb

def build_faiss(emb):
    index = faiss.IndexFlatL2(emb.shape[1])
    index.add(emb.astype("float32"))
    return index

def build_bm25(chunks):
    texts = [c[1].split() for c in chunks]
    return BM25Okapi(texts)

def search_faiss(query, model, index, chunks, k=5):
    q = model.encode([query])
    _, ids = index.search(q.astype("float32"), k)
    results = []
    for i in ids[0]:
        results.append(chunks[i])
    return results

def search_bm25(query, bm25, chunks, k=5):
    scores = bm25.get_scores(query.split())
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    results = []
    for i in order[:k]:
        results.append(chunks[i])
    return results

def hybrid_search(faiss_res, bm25_res):
    seen = set()
    out = []
    for r in faiss_res + bm25_res:
        if r[1] not in seen:
            seen.add(r[1])
            out.append(r)
    return out

def rerank(query, results):
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pairs = [[query, r[1]] for r in results]
    scores = model.predict(pairs)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    out = []
    for i in order:
        out.append(results[i])
    return out

def ask_ollama(context, question):
    prompt = "Context:\n" + context + "\nQuestion: " + question
    r = requests.post("http://localhost:11434/api/generate",
                      json={"model": "llama3.2", "prompt": prompt, "stream": False})
    return r.json()["response"]