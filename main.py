import sys
from rag import *

def main():
    if len(sys.argv) < 3:
        print("Usage: python main.py file.pdf \"question\"")
        return
    pdf = sys.argv[1]
    question = sys.argv[2]
    pages = read_pdf(pdf)
    chunks = chunk_text(pages)
    model, emb = make_embeddings(chunks)
    index = build_faiss(emb)
    bm25 = build_bm25(chunks)
    fr = search_faiss(question, model, index, chunks)
    br = search_bm25(question, bm25, chunks)
    cand = hybrid_search(fr, br)
    top = rerank(question, cand)[:3]
    context = "\n".join([c[1] for c in top])
    answer = ask_ollama(context, question)
    print("Answer:", answer)
    print("Sources:")
    for c in top:
        print("Page", c[0])

if __name__ == "__main__":
    main()