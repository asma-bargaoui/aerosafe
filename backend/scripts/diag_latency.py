"""Pourquoi le reranking est-il plus lent apres la recherche ? Sans LLM.

Depuis la racine : python -m backend.scripts.diag_latency

Seul le reranking est chronometre dans les 4 modes :
  A. ancien reglage : reranking seul (candidats calcules avant, puis pause de 2 s)
  B. ancien reglage : recherche hybride puis reranking immediat, comme dans rag_engine
  C. ancien reglage : recherche hybride, pause de 1 s, puis reranking
  D. reglage actuel : comme B, avec l'embedder de dense.py

Ancien reglage : embedder cree sans le parametre threads.
"""

import asyncio
import os
import statistics
import time

import onnxruntime
from backend.app.services.abbreviations import expand_query
from backend.app.services.bm25 import BM25Index
from backend.app.services.dense import (
    EMBEDDING_MODEL,
    DenseSearch,
    Embedder,
    fastembed_embedder,
)
from backend.app.services.factory import (
    CANDIDATES,
    COLLECTION,
    RERANK_MAX_CHARS,
    load_chunks,
)
from backend.app.services.reranker import Reranker, fastembed_scorer
from backend.app.services.retrieval import HybridSearch
from backend.scripts.compare_search import CHUNKS_PATH, open_index
from qdrant_client import QdrantClient

WARMUP_QUESTION = "Which reports mention a bird strike during takeoff?"
QUESTIONS = [
    "What caused crews to report strange odors in the cabin?",
    "How did pilots respond to a TCAS resolution advisory?",
    "What led to runway incursions during taxi?",
    "Which problems were reported during an unstabilized approach?",
    "How did fatigue affect flight crew performance?",
    "What happened after a hydraulic system failure?",
]
RUNS = 3
PAUSE_A = 2.0
PAUSE_C = 1.0


def old_embedder() -> Embedder:
    """Ancien reglage : TextEmbedding sans le parametre threads."""
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=EMBEDDING_MODEL)
    return lambda texts: [v.tolist() for v in model.embed(texts, batch_size=64)]


async def search(hybrid: HybridSearch, question: str) -> list[str]:
    return await hybrid.search(question, top_k=CANDIDATES, candidates=CANDIDATES)


async def time_search(hybrid: HybridSearch, question: str) -> tuple[list[str], float]:
    start = time.perf_counter()
    ids = await search(hybrid, question)
    return ids, (time.perf_counter() - start) * 1000


async def time_rerank(reranker: Reranker, question: str, chunks: list[dict]) -> float:
    """Comme rag_engine : question avec les sigles, reranking dans un thread."""
    query = expand_query(question)
    start = time.perf_counter()
    await asyncio.to_thread(reranker.rerank, query, chunks, len(chunks))
    return (time.perf_counter() - start) * 1000


def show(label: str, durations: list[float]) -> None:
    times = "  ".join(f"{duration:7.0f}" for duration in durations)
    print(f"  {label} : {times}  ms")


async def run_alone(hybrid: HybridSearch, reranker: Reranker,
                    by_id: dict[str, dict]) -> list[float]:
    print("\n=== A. ancien réglage : reranking seul")
    cases = [[by_id[i] for i in await search(hybrid, question)] for question in QUESTIONS]
    await asyncio.sleep(PAUSE_A)

    results = []
    for number, (question, chunks) in enumerate(zip(QUESTIONS, cases, strict=True), 1):
        durations = [await time_rerank(reranker, question, chunks) for _ in range(RUNS)]
        show(f"Q{number} reranking", durations)
        results.extend(durations)
    return results


async def run_after_search(title: str, hybrid: HybridSearch, reranker: Reranker,
                           by_id: dict[str, dict],
                           pause: float = 0.0) -> tuple[list[float], list[float]]:
    """Retourne les temps de reranking et les temps de recherche."""
    print(f"\n=== {title}")
    reranks, searches = [], []
    for number, question in enumerate(QUESTIONS, 1):
        rerank_times, search_times = [], []
        for _ in range(RUNS):
            ids, search_ms = await time_search(hybrid, question)
            chunks = [by_id[chunk_id] for chunk_id in ids]
            if pause:  # sans pause, on ne rend pas la main entre les deux etapes
                await asyncio.sleep(pause)
            rerank_times.append(await time_rerank(reranker, question, chunks))
            search_times.append(search_ms)
        show(f"Q{number} reranking", rerank_times)
        show(f"Q{number} recherche", search_times)
        reranks.extend(rerank_times)
        searches.extend(search_times)
    return reranks, searches


async def build_hybrid(client: QdrantClient, bm25: BM25Index,
                       embed: Embedder) -> HybridSearch:
    """Moteur de recherche deja chauffe."""
    hybrid = HybridSearch(DenseSearch(client, embed, COLLECTION), bm25)
    await search(hybrid, WARMUP_QUESTION)
    return hybrid


async def run_default_threads(client: QdrantClient, bm25: BM25Index, reranker: Reranker,
                              by_id: dict[str, dict]) -> dict:
    """Modes A, B et C. L'embedder est libere a la sortie de la fonction."""
    hybrid = await build_hybrid(client, bm25, old_embedder())
    warmup = [by_id[chunk_id] for chunk_id in await search(hybrid, WARMUP_QUESTION)]
    await time_rerank(reranker, WARMUP_QUESTION, warmup)  # chauffe, non comptee

    a = await run_alone(hybrid, reranker, by_id)
    b = await run_after_search("B. ancien réglage : recherche puis reranking", hybrid,
                               reranker, by_id)
    c = await run_after_search("C. ancien réglage : recherche, pause, reranking", hybrid, reranker,
                               by_id, pause=PAUSE_C)
    return {"A": (a, []), "B": b, "C": c}


async def measure(client: QdrantClient, chunks: list[dict]) -> dict:
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    bm25 = BM25Index(chunks)
    reranker = Reranker(fastembed_scorer(), max_chars=RERANK_MAX_CHARS)

    results = await run_default_threads(client, bm25, reranker, by_id)
    # Cree seulement maintenant, pour ne pas influencer A, B et C
    hybrid = await build_hybrid(client, bm25, fastembed_embedder())
    results["D"] = await run_after_search("D. réglage actuel : recherche puis reranking", hybrid,
                                          reranker, by_id)
    return results


def summary(results: dict) -> None:
    print("\n=== Medianes du reranking")
    for mode, (reranks, _) in results.items():
        print(f"  {mode} : {statistics.median(reranks):7.0f} ms")

    search_b = statistics.median(results["B"][1])
    search_d = statistics.median(results["D"][1])
    print("\n=== Mediane de la recherche")
    print(f"  B : {search_b:7.0f} ms   D : {search_d:7.0f} ms   "
          f"D - B : {search_d - search_b:+.0f} ms")


def main() -> None:
    print(f"Coeurs : {os.cpu_count()}   onnxruntime : {onnxruntime.__version__}")
    print(f"Candidats : {CANDIDATES}   max_chars : {RERANK_MAX_CHARS}")
    for number, question in enumerate(QUESTIONS, 1):
        print(f"  Q{number} : {question}")

    chunks = load_chunks(CHUNKS_PATH)
    client = open_index()
    try:
        results = asyncio.run(measure(client, chunks))
    finally:
        client.close()
    summary(results)


if __name__ == "__main__":
    main()
