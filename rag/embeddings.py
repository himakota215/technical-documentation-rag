"""Phase 4: embed chunks, store them in FAISS, and search by meaning."""
import json
import sys
from collections import Counter
from pathlib import Path

import faiss
import numpy as np

CHUNKS = Path("data/processed/chunks.json")
STORE = Path("vectorstore")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL)


def embed(model, texts):
    # Normalised vectors make the inner product equal to cosine similarity
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True,
                           show_progress_bar=len(texts) > 1)
    return np.asarray(vectors, dtype="float32")


def build(model):
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    vectors = embed(model, [c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])  # exact search
    index.add(vectors)
    STORE.mkdir(exist_ok=True)
    faiss.write_index(index, str(STORE / "index.faiss"))
    # FAISS holds only vectors: row i of the index is chunk i in this file
    (STORE / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    print(f"indexed {index.ntotal} chunks, dimension {index.d}")
    print(dict(Counter(c["technology"] for c in chunks)))


def load_store():
    index = faiss.read_index(str(STORE / "index.faiss"))
    chunks = json.loads((STORE / "chunks.json").read_text(encoding="utf-8"))
    return index, chunks


def search(query, model, index, chunks, k=5, technology=None):
    # Rank everything, then filter, so a small technology still gets k results
    limit = index.ntotal if technology else k
    scores, rows = index.search(embed(model, [query]), limit)
    results = []
    for score, row in zip(scores[0], rows[0]):
        chunk = chunks[row]
        if technology and chunk["technology"] != technology:
            continue
        results.append({**chunk, "score": float(score)})
        if len(results) == k:
            break
    return results


if __name__ == "__main__":
    model = load_model()
    if len(sys.argv) < 2:
        build(model)
    else:
        tech = sys.argv[2] if len(sys.argv) > 2 else None
        for r in search(sys.argv[1], model, *load_store(), technology=tech):
            print(f"\n{r['score']:.3f} [{r['technology']}] {r['section']}")
            print(r["source_url"])
            print(r["text"][:300])
