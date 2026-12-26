"""Phase 5: semantic, BM25 and hybrid (RRF) retrieval."""
import re
import sys

from rank_bm25 import BM25Okapi

from embeddings import load_model, load_store, search

RRF_K = 60       # standard smoothing constant
CANDIDATES = 30  # results taken from each method before fusion


def tokenize(text):
    """Keep identifiers whole and also split them: useState -> usestate, use, state."""
    tokens = []
    for word in re.findall(r"[A-Za-z0-9_]+", text):
        tokens.append(word.lower())
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", word)
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
    return tokens


def rrf(rankings, k):
    """Score each chunk by its rank positions, ignoring the raw scores."""
    scores, found = {}, {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            key = chunk["chunk_id"]
            scores[key] = scores.get(key, 0) + 1 / (RRF_K + rank)
            found[key] = chunk
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [{**found[key], "score": scores[key]} for key in best]


class Retriever:
    def __init__(self, model, index, chunks):
        self.model, self.index, self.chunks = model, index, chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def semantic(self, query, k=5, technology=None):
        return search(query, self.model, self.index, self.chunks, k, technology)

    def keyword(self, query, k=5, technology=None):
        scores = self.bm25.get_scores(tokenize(query))
        results = []
        for row in scores.argsort()[::-1]:
            if scores[row] <= 0:  # no query word appears in the chunk
                break
            chunk = self.chunks[row]
            if technology and chunk["technology"] != technology:
                continue
            results.append({**chunk, "score": float(scores[row])})
            if len(results) == k:
                break
        return results

    def hybrid(self, query, k=5, technology=None):
        return rrf([self.semantic(query, CANDIDATES, technology),
                    self.keyword(query, CANDIDATES, technology)], k)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python rag/retrieval.py "question" [technology]')
    query = sys.argv[1]
    tech = sys.argv[2] if len(sys.argv) > 2 else None
    retriever = Retriever(load_model(), *load_store())
    for name in ("semantic", "keyword", "hybrid"):
        print(f"\n=== {name.upper()} ===")
        results = getattr(retriever, name)(query, 5, tech)
        for i, r in enumerate(results, start=1):
            preview = " ".join(r["text"].split())[:110]
            print(f"{i}. [{r['technology']}] {r['chunk_id']}\n   {preview}")