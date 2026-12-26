"""Compare 3 versions de la question donnee au reranker, sans LLM. Depuis la racine :

    python -m backend.scripts.bench_acronyms

  A. ancienne : expand_query (sigle ajoute a la fin)
  B. actuelle : replace_with_acronyms, comme le moteur
  C. score maximum, par extrait, entre la question d'origine et B
"""

import asyncio
import statistics
import time

from backend.app.services.abbreviations import (
    expand_query,
    replace_with_acronyms,
)
from backend.app.services.bm25 import BM25Index
from backend.app.services.dense import DenseSearch, fastembed_embedder
from backend.app.services.factory import (
    CANDIDATES,
    COLLECTION,
    REFUSAL_THRESHOLD,
    RERANK_MAX_CHARS,
    load_chunks,
)
from backend.app.services.reranker import Reranker, fastembed_scorer
from backend.app.services.retrieval import HybridSearch
from backend.scripts.compare_search import CHUNKS_PATH, open_index

NMAC_REPORTS = ["1781462", "1781502", "1781549"]
# (question, rapports attendus) ; aucun rapport attendu = hors sujet, a refuser
QUESTIONS: list[tuple[str, list[str]]] = [
    ("near mid-air collision", NMAC_REPORTS),
    ("Which reports describe a near mid-air collision?", NMAC_REPORTS),
    ("Which reports describe aircraft responding to a TCAS resolution advisory?",
     ["1780553"]),
    ("ground proximity warning during approach", ["1781440"]),
    ("auxiliary power unit problem", ["1780946", "1780986"]),
    ("strange odor made the crew feel sick", ["1780240"]),
    ("best chocolate cake recipe", []),
    ("What is the salary of an air traffic controller?", []),
    ("How do I repair a bicycle tire?", []),
]
VERSIONS = ("A", "B", "C")
RUNS = 3


def texts_for(version: str, question: str) -> list[str]:
    """Textes envoyes au reranker ; C n'en garde qu'un s'ils sont identiques."""
    if version == "A":
        return [expand_query(question)]
    replaced = replace_with_acronyms(question)
    if version == "B":
        return [replaced]
    return list(dict.fromkeys([question, replaced]))


def rank_chunks(reranker: Reranker, texts: list[str], chunks: list[dict]) -> list[dict]:
    """Classe les extraits avec, pour chacun, son meilleur score parmi les textes."""
    best: dict[str, dict] = {}
    for text in texts:
        for chunk in reranker.rerank(text, chunks, len(chunks)):
            kept = best.get(chunk["chunk_id"])
            if kept is None or chunk["score"] > kept["score"]:
                best[chunk["chunk_id"]] = chunk
    return sorted(best.values(), key=lambda chunk: (-chunk["score"], chunk["chunk_id"]))


def measure(reranker: Reranker, texts: list[str],
            chunks: list[dict]) -> tuple[list[dict], float]:
    """Retourne le classement et le temps median (ms) de RUNS essais."""
    durations = []
    for _ in range(RUNS):
        start = time.perf_counter()
        ranked = rank_chunks(reranker, texts, chunks)
        durations.append((time.perf_counter() - start) * 1000)
    return ranked, statistics.median(durations)


def describe_report(ranked: list[dict], acn: str) -> str:
    """Rang et score du meilleur extrait d'un rapport parmi les candidats."""
    for rank, chunk in enumerate(ranked, start=1):
        if chunk["metadata"]["acn"] == acn:
            return f"{acn} : rang {rank}, score {chunk['score']:.3f}"
    return f"{acn} : absent des candidats"


def find_candidates() -> list[list[dict]]:
    """Candidats de chaque question, les memes pour les 3 versions."""
    chunks = load_chunks(CHUNKS_PATH)
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    client = open_index()
    try:
        dense = DenseSearch(client, fastembed_embedder(), COLLECTION)
        hybrid = HybridSearch(dense, BM25Index(chunks))
        cases = []
        for question, _ in QUESTIONS:
            ids = asyncio.run(
                hybrid.search(question, top_k=CANDIDATES, candidates=CANDIDATES))
            cases.append([by_id[chunk_id] for chunk_id in ids])
        return cases
    finally:
        client.close()


def main() -> None:
    candidates = find_candidates()
    reranker = Reranker(fastembed_scorer(), max_chars=RERANK_MAX_CHARS)
    reranker.rerank("warm up", candidates[0])  # chauffe, non comptee

    refused_expected: dict[str, list[str]] = {version: [] for version in VERSIONS}
    accepted_off_topic: dict[str, list[str]] = {version: [] for version in VERSIONS}

    for (question, expected), chunks in zip(QUESTIONS, candidates, strict=True):
        print(f"\n######## {question}" + ("" if expected else "   (hors sujet)"))
        for version in VERSIONS:
            texts = texts_for(version, question)
            ranked, duration = measure(reranker, texts, chunks)
            best_score = ranked[0]["score"] if ranked else 0.0
            accepted = bool(ranked) and best_score >= REFUSAL_THRESHOLD

            print(f"\n  {version}. texte envoye : " + "  |  ".join(texts))
            print(f"     best_score {best_score:.3f}   "
                  f"{'accepte' if accepted else 'refuse'}   {duration:.0f} ms")
            for acn in expected:
                print(f"     {describe_report(ranked, acn)}")

            if expected and not accepted:
                refused_expected[version].append(question)
            elif not expected and accepted:
                accepted_off_topic[version].append(question)

    print(f"\n=== Bilan (seuil de refus : {REFUSAL_THRESHOLD})")
    for version in VERSIONS:
        print(f"\n  Version {version}")
        for label, questions in [("attendues refusees", refused_expected[version]),
                                 ("hors sujet acceptees", accepted_off_topic[version])]:
            print(f"    {label} : {len(questions)}")
            for question in questions:
                print(f"      - {question}")


if __name__ == "__main__":
    main()
