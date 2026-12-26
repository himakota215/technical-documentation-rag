"""Phase 6: rerank hybrid candidates with a cross-encoder."""
import sys

from embeddings import load_model, load_store
from retrieval import Retriever

RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def load_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER)


def rerank(query, candidates, reranker, k=5):
    """Score each (query, chunk) pair together and keep the best k."""
    if not candidates:
        return []
    scores = reranker.predict([(query, c["text"]) for c in candidates])
    ranked = sorted(zip(scores, candidates), key=lambda p: p[0], reverse=True)
    return [{**chunk, "score": float(score)} for score, chunk in ranked[:k]]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python rag/reranking.py "question" [technology]')
    query = sys.argv[1]
    tech = sys.argv[2] if len(sys.argv) > 2 else None
    retriever = Retriever(load_model(), *load_store())
    candidates = retriever.hybrid(query, 30, tech)
    for i, r in enumerate(rerank(query, candidates, load_reranker()), start=1):
        preview = " ".join(r["text"].split())[:110]
        print(f"{i}. {r['score']:.2f} [{r['technology']}] {r['chunk_id']}\n   {preview}")