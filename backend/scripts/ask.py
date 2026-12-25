"""Pose une question au RAG. Depuis la racine :

    python -m backend.scripts.ask "What caused crews to report strange odors?"
"""

import argparse
import asyncio
import time

from dotenv import load_dotenv

from backend.app.services.abbreviations import expand_query
from backend.app.services.bm25 import BM25Index
from backend.app.services.dense import DenseSearch
from backend.app.services.llm import build_llm, stream_answer
from backend.app.services.reranker import Reranker, fastembed_scorer
from backend.app.services.retrieval import HybridSearch
from backend.scripts.compare_search import CHUNKS_PATH, COLLECTION, open_index
from ingestion.chunk import read_jsonl
from ingestion.index_qdrant import fastembed_embedder


async def ask(question: str) -> None:
    llm = build_llm()  # en premier : echoue vite si une variable manque

    client = open_index()
    try:
        chunks = list(read_jsonl(CHUNKS_PATH))
        by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        dense = DenseSearch(client, fastembed_embedder(), COLLECTION)
        hybrid = HybridSearch(dense, BM25Index(chunks))
        reranker = Reranker(fastembed_scorer(), max_chars=800)

        start = time.perf_counter()  # les modeles sont deja charges
        ids = await hybrid.search(question, top_k=20, candidates=20)
    finally:
        client.close()

    candidates = [by_id[chunk_id] for chunk_id in ids]
    sources = reranker.rerank(expand_query(question), candidates, top_k=5)
    if not sources:
        print("Aucun extrait trouve pour cette question.")
        return

    first_word = None
    async for piece in stream_answer(llm, question, sources):
        if first_word is None and piece.strip():
            first_word = time.perf_counter() - start
        print(piece, end="", flush=True)
    total = time.perf_counter() - start

    print("\n\nSources :")
    for number, chunk in enumerate(sources, start=1):
        passage = " ".join(chunk["text"].split())[:150]
        print(f"  [{number}] {chunk['chunk_id']}  {passage}")

    if first_word is None:
        print(f"\nLe modele n'a rien repondu. Temps total : {total:.1f} s")
    else:
        print(f"\nPremier mot : {first_word:.1f} s   Total : {total:.1f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Question au RAG avec citations")
    ap.add_argument("question")
    args = ap.parse_args()

    load_dotenv(".env", encoding="utf-8-sig")  # utf-8-sig : accepte un BOM Windows
    asyncio.run(ask(args.question))


if __name__ == "__main__":
    main()
