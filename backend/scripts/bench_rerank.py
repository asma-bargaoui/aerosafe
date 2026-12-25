"""Mesure la vitesse et la qualite du reranker. Depuis la racine :

    python -m backend.scripts.bench_rerank
"""

import asyncio
import statistics
import time

from backend.app.services.abbreviations import expand_query
from backend.app.services.bm25 import BM25Index
from backend.app.services.dense import DenseSearch
from backend.app.services.reranker import DEFAULT_MODEL, Reranker, fastembed_scorer
from backend.app.services.retrieval import HybridSearch
from backend.scripts.compare_search import CHUNKS_PATH, COLLECTION, open_index
from ingestion.chunk import read_jsonl
from ingestion.index_qdrant import fastembed_embedder

# (question, rapports attendus)
QUESTIONS = [
    ("strange odor made the crew feel sick", {"1780240"}),
    ("traffic alert during approach", {"1781462", "1781538"}),
    ("Which reports describe aircraft responding to a TCAS resolution advisory?",
     {"1780553"}),
]
# (nombre de candidats, max_chars)
CONFIGS = [(20, None), (20, 800), (10, None), (10, 800)]
RUNS = 3


def first_rank(chunks: list[dict], expected: set[str]) -> str:
    """Rang (a partir de 1) du premier chunk d'un rapport attendu."""
    for rank, chunk in enumerate(chunks, start=1):
        if chunk["metadata"]["acn"] in expected:
            return str(rank)
    return "absent"


def run_config(reranker: Reranker, cases: list[tuple], size: int) -> tuple[float, list[str]]:
    """Retourne le temps median (ms) et le rang dans le top 5 pour chaque question."""
    question, _, candidates = cases[0]
    reranker.rerank(question, candidates[:size])  # chauffe, non comptee

    medians, ranks = [], []
    for question, expected, candidates in cases:
        durations = []
        for _ in range(RUNS):
            start = time.perf_counter()
            top = reranker.rerank(question, candidates[:size], top_k=5)
            durations.append((time.perf_counter() - start) * 1000)
        medians.append(statistics.median(durations))
        ranks.append(first_rank(top, expected))
    return statistics.median(medians), ranks


def main() -> None:
    client = open_index()
    try:
        chunks = list(read_jsonl(CHUNKS_PATH))
        by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        dense = DenseSearch(client, fastembed_embedder(), COLLECTION)
        hybrid = HybridSearch(dense, BM25Index(chunks))

        # La recherche hybride est faite une seule fois par question
        cases = []
        for question, expected in QUESTIONS:
            ids = asyncio.run(hybrid.search(question, top_k=20))
            cases.append((question, expected, [by_id[chunk_id] for chunk_id in ids]))
    finally:
        client.close()

    print("Rang du rapport attendu parmi les 20 candidats hybrides :")
    for number, (question, expected, candidates) in enumerate(cases, start=1):
        print(f"  Q{number} : {first_rank(candidates, expected):>6}  {question}")

    scorer = fastembed_scorer()  # le modele est charge une seule fois

    print(f"\nModele : {DEFAULT_MODEL}")
    print("Rang dans le top 5 apres reranking")
    print(f"{'candidats':>9} {'max_chars':>9} {'question':>9} {'temps ms':>9} "
          f"{'Q1':>7} {'Q2':>7} {'Q3':>7}")
    # Memes candidats, seule la question lue par le reranker change
    expanded = [(expand_query(q), expected, found) for q, expected, found in cases]
    for size, max_chars in CONFIGS:
        for label, variant in [("origine", cases), ("enrichie", expanded)]:
            duration, ranks = run_config(Reranker(scorer, max_chars), variant, size)
            columns = " ".join(f"{rank:>7}" for rank in ranks)
            print(f"{size:>9} {str(max_chars):>9} {label:>9} {duration:>9.0f} {columns}")


if __name__ == "__main__":
    main()
