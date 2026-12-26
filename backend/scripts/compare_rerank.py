"""Compare le top 5 hybride avant et apres reranking. Depuis la racine :

    python -m backend.scripts.compare_rerank "traffic alert during approach"
"""

import argparse
import asyncio
import statistics
import time

from backend.app.services.bm25 import BM25Index
from backend.app.services.dense import DenseSearch
from backend.app.services.reranker import DEFAULT_MODEL, Reranker, fastembed_scorer
from backend.app.services.retrieval import HybridSearch
from backend.scripts.compare_search import CHUNKS_PATH, COLLECTION, open_index, show
from ingestion.chunk import read_jsonl
from ingestion.index_qdrant import fastembed_embedder

CANDIDATES = 20
RUNS = 5


def measure_ms(reranker: Reranker, question: str, chunks: list[dict]) -> float:
    """Temps median du reranking, apres un essai de chauffe non compte."""
    reranker.rerank(question, chunks)
    durations = []
    for _ in range(RUNS):
        start = time.perf_counter()
        reranker.rerank(question, chunks)
        durations.append((time.perf_counter() - start) * 1000)
    return statistics.median(durations)


def main() -> None:
    ap = argparse.ArgumentParser(description="Top 5 avant et apres reranking")
    ap.add_argument("question")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="modele de reranking")
    args = ap.parse_args()

    client = open_index()
    try:
        chunks = list(read_jsonl(CHUNKS_PATH))
        by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        texts = {chunk_id: chunk["text"] for chunk_id, chunk in by_id.items()}
        dense = DenseSearch(client, fastembed_embedder(), COLLECTION)
        hybrid = HybridSearch(dense, BM25Index(chunks))
        ids = asyncio.run(hybrid.search(args.question, top_k=CANDIDATES))
        candidates = [by_id[chunk_id] for chunk_id in ids]
    finally:
        client.close()

    if not candidates:
        print("Aucun resultat pour cette question.")
        return

    reranker = Reranker(fastembed_scorer(args.model))

    show("AVANT (hybride)", ids[:5], texts)
    print(f"\n=== APRES (reranking : {args.model})")
    for rank, chunk in enumerate(reranker.rerank(args.question, candidates), start=1):
        passage = " ".join(chunk["text"].split())[:150]
        print(f"  {rank}. {chunk['score']:.3f}  {chunk['chunk_id']}  {passage}")

    duration = measure_ms(reranker, args.question, candidates)
    print(f"\nReranking de {len(candidates)} extraits : {duration:.0f} ms (mediane de {RUNS})")


if __name__ == "__main__":
    main()
