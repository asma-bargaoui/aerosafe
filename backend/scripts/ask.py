"""Pose une question au RAG. Depuis la racine :

    python -m backend.scripts.ask "What caused crews to report strange odors?"
"""

import argparse
import asyncio

from dotenv import load_dotenv

from backend.app.services.bm25 import BM25Index
from backend.app.services.dense import DenseSearch
from backend.app.services.llm import build_llm
from backend.app.services.rag_engine import RagEngine
from backend.app.services.reranker import Reranker, fastembed_scorer
from backend.app.services.retrieval import HybridSearch
from backend.scripts.compare_search import CHUNKS_PATH, COLLECTION, open_index
from ingestion.chunk import read_jsonl
from ingestion.index_qdrant import fastembed_embedder


def show_sources(citations: list[dict]) -> None:
    print("\n\nSources :")
    if not citations:
        print("  aucune")
    for citation in citations:
        passage = " ".join(citation["text"].split())[:150]
        print(f"  [{citation['index']}] {citation['chunk_id']}  "
              f"score {citation['score']:.3f}  {passage}")


def show_summary(done: dict) -> None:
    ttft = "aucun mot" if done["ttft_ms"] is None else f"{done['ttft_ms']:.0f} ms"
    steps = done["latencies"]
    print(f"\nbest_score : {done['best_score']:.3f}   refused : {done['refused']}")
    print(f"Recherche : {steps['search_ms']:.0f} ms   "
          f"Reranking : {steps['rerank_ms']:.0f} ms   LLM : {steps['llm_ms']:.0f} ms")
    print(f"Premier mot : {ttft}   Total : {done['total_latency_ms']:.0f} ms")
    if done["invalid_citations"]:
        print(f"ATTENTION, citations sans source : {done['invalid_citations']}")


async def ask(question: str) -> None:
    llm = build_llm()  # en premier : echoue vite si une variable manque

    client = open_index()
    try:
        chunks = list(read_jsonl(CHUNKS_PATH))
        dense = DenseSearch(client, fastembed_embedder(), COLLECTION)
        engine = RagEngine(
            hybrid=HybridSearch(dense, BM25Index(chunks)),
            reranker=Reranker(fastembed_scorer(), max_chars=800),
            chunks_by_id={chunk["chunk_id"]: chunk for chunk in chunks},
            llm=llm,
        )

        await engine.warm_up()  # pour ne pas compter le premier calcul dans les temps

        citations = []
        async for event in engine.query_rag(question):
            if event["type"] == "status":
                print(event["message"])
            elif event["type"] == "sources":
                citations = event["citations"]
                print()
            elif event["type"] == "token":
                print(event["content"], end="", flush=True)
            elif event["type"] == "done":
                show_sources(citations)
                show_summary(event)
    finally:
        client.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Question au RAG avec citations")
    ap.add_argument("question")
    args = ap.parse_args()

    load_dotenv(".env", encoding="utf-8-sig")  # utf-8-sig : accepte un BOM Windows
    asyncio.run(ask(args.question))


if __name__ == "__main__":
    main()
