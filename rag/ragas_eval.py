"""Phase 8b: RAGAS scores for retrieval and generated answers.

Usage: python rag/ragas_eval.py [number_of_questions]   (default 3)
"""
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference,
                                       ContextRecall, Faithfulness)

QUESTIONS = Path("data/evaluation/questions.json")
RESULTS = Path("data/evaluation/ragas_results.json")
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def build_scorers():
    client = AsyncOpenAI(api_key=os.environ["GROQ_API_KEY"],
                         base_url="https://api.groq.com/openai/v1")
    # The judge is a different model from the one writing the answers
    judge = llm_factory(os.getenv("RAGAS_MODEL", "openai/gpt-oss-120b"),
                        client=client, max_tokens=4096, reasoning_effort="low")
    embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2")
    return {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings,
                                            strictness=1),
        "context_precision": ContextPrecisionWithReference(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }


async def with_retry(call, waits=(30, 60, 90)):
    """Groq limits requests per minute, so wait and try again."""
    for wait in waits:
        try:
            return await call()
        except Exception as error:
            print(f"    retrying in {wait}s: {str(error)[:150]}")
            await asyncio.sleep(wait)
    return await call()


async def score_one(scorers, item, result):
    question, reference = item["question"], item["ground_truth"]
    answer, contexts = result["answer"], result["contexts"]
    inputs = {
        "faithfulness": dict(user_input=question, response=answer,
                             retrieved_contexts=contexts),
        "answer_relevancy": dict(user_input=question, response=answer),
        "context_precision": dict(user_input=question, reference=reference,
                                  retrieved_contexts=contexts),
        "context_recall": dict(user_input=question, reference=reference,
                               retrieved_contexts=contexts),
    }
    scores = {}
    for name in METRICS:
        outcome = await with_retry(lambda: scorers[name].ascore(**inputs[name]))
        scores[name] = float(outcome.value)
        print(f"    {name}: {scores[name]:.2f}")
    return scores


def summarise(done):
    print(f"\nAverages over {len(done)} questions")
    for name in METRICS:
        print(f"  {name:18} {sum(r[name] for r in done) / len(done):.2f}")


async def main(limit):
    from pipeline import RAGPipeline

    load_dotenv()
    items = json.loads(QUESTIONS.read_text(encoding="utf-8-sig"))
    # Take questions from each technology in turn, so a small run is mixed
    groups = {}
    for item in items:
        groups.setdefault(item["technology"], []).append(item)
    ordered = [q for i in range(len(items)) for g in groups.values()
               for q in g[i:i + 1]]

    done = (json.loads(RESULTS.read_text(encoding="utf-8"))
            if RESULTS.exists() else [])
    finished = {r["question"] for r in done}
    pipeline, scorers = RAGPipeline(), build_scorers()
    for item in ordered[:limit]:
        if item["question"] in finished:
            continue
        print(f"\n[{item['technology']}] {item['question']}")
        try:
            result = await with_retry(lambda: asyncio.to_thread(
                pipeline.ask, item["question"], item["technology"]))
            scores = await score_one(scorers, item, result)
        except Exception as error:
            print(f"Stopped: {error}\nRun the command again later to resume.")
            break
        done.append({"question": item["question"],
                     "technology": item["technology"],
                     "answer": result["answer"],
                     "contexts": result["contexts"], **scores})
        RESULTS.write_text(json.dumps(done, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    if done:
        summarise(done)


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))