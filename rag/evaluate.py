"""Phase 8a: compare retrieval methods with Precision@K, Recall@K and MRR."""
import json
import sys
from pathlib import Path

from embeddings import load_model, load_store
from reranking import load_reranker, rerank
from retrieval import Retriever

QUESTIONS = Path("data/evaluation/questions.json")
K = 5


def is_relevant(chunk, item):
    """Right page and, if 'keyword' is given, the chunk must contain it."""
    keyword = item.get("keyword", "").lower()
    return (chunk["source_url"] in item["relevant_urls"]
            and keyword in chunk["text"].lower())


def score(results, item, k=K):
    top = results[:k]
    hits = [is_relevant(c, item) for c in top]
    found = {c["source_url"] for c, hit in zip(top, hits) if hit}
    first = next((rank for rank, hit in enumerate(hits, 1) if hit), None)
    return {"precision": sum(hits) / k,
            "recall": len(found) / len(set(item["relevant_urls"])),
            "mrr": 1 / first if first else 0.0}


def average(rows):
    return {m: sum(r[m] for r in rows) / len(rows) for m in rows[0]}


def main(use_filter=True):
    items = json.loads(QUESTIONS.read_text(encoding="utf-8-sig"))
    retriever = Retriever(load_model(), *load_store())
    reranker = load_reranker()
    methods = {
        "semantic": retriever.semantic,
        "bm25": retriever.keyword,
        "hybrid": retriever.hybrid,
        "hybrid+rerank": lambda q, k, t: rerank(
            q, retriever.hybrid(q, 30, t), reranker, k),
    }
    known = {c["source_url"] for c in retriever.chunks}
    for item in items:
        for url in item["relevant_urls"]:
            if url not in known:
                print(f"WARNING: URL not in index: {url}")

    technologies = sorted({i["technology"] for i in items})
    for name, method in methods.items():
        rows = {t: [] for t in technologies}
        for item in items:
            tech = item["technology"]
            results = method(item["question"], K, tech if use_filter else None)
            rows[tech].append(score(results, item))
        print(f"\n{name}")
        groups = list(rows.items())
        groups.append(("ALL", [r for group in rows.values() for r in group]))
        for tech, group in groups:
            s = average(group)
            print(f"  {tech:12} P@{K}={s['precision']:.2f} "
                  f"R@{K}={s['recall']:.2f} MRR={s['mrr']:.2f} (n={len(group)})")


if __name__ == "__main__":
    main(use_filter="--no-filter" not in sys.argv)