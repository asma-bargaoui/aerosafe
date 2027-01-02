"""Compare reasoning_effort "medium" et "low" du LLM. Depuis la racine :

    python -m backend.scripts.bench_llm
"""

import asyncio
import io
import os
import statistics
import sys
import time
from typing import Literal

import openai
from backend.app.services.abbreviations import expand_query
from backend.app.services.factory import build_engine
from backend.app.services.generation import build_llm, stream_answer
from backend.app.services.rag_engine import (
    RagEngine,
    find_invalid_citations,
    select_sources,
)
from backend.scripts.compare_search import CHUNKS_PATH, open_index
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

QUESTIONS = [
    "What caused the crew to report a strange odor?",
    "traffic alert during approach",
    "Which reports describe aircraft responding to a TCAS resolution advisory?",
    "near mid-air collision",
]
EFFORTS: tuple[Literal["medium", "low"], ...] = ("medium", "low")
RUNS = 2
PAUSE = 20.0  # quota gratuit de Groq
TOP_K = 5  # valeur par defaut de query_rag

# (premier mot en ms, ou None si la reponse est vide ; total en ms)
Timing = tuple[float | None, float]


def make_llm(effort: str) -> ChatOpenAI:
    """Memes reglages que build_llm, plus reasoning_effort et sans relance."""
    return ChatOpenAI(
        base_url=os.environ["LLM_BASE_URL"],
        api_key=SecretStr(os.environ["LLM_API_KEY"]),
        model=os.environ["LLM_MODEL"],
        temperature=0,
        timeout=30,
        reasoning_effort=effort,
        max_retries=0,
    )


async def find_sources(engine: RagEngine, question: str) -> list[dict]:
    """Recherche, reranking et choix des extraits, comme dans query_rag."""
    ids = await engine.hybrid.search(question, top_k=engine.candidates,
                                     candidates=engine.candidates)
    chunks = [engine.chunks_by_id[chunk_id] for chunk_id in ids]
    ranked = await asyncio.to_thread(
        engine.reranker.rerank, expand_query(question), chunks, len(chunks))
    if not ranked or ranked[0]["score"] < engine.threshold:
        return []  # le moteur refuserait sans appeler le LLM
    return select_sources(ranked, TOP_K, min(engine.min_score, ranked[0]["score"]),
                          engine.max_per_report)


async def call_llm(llm: ChatOpenAI, question: str, sources: list[dict]) -> Timing:
    """Pose la question, puis affiche les temps, les citations et la reponse."""
    ttft_ms = None
    pieces = []
    start = time.perf_counter()
    async for piece in stream_answer(llm, question, sources):
        if ttft_ms is None and piece.strip():
            ttft_ms = (time.perf_counter() - start) * 1000
        pieces.append(piece)
    total_ms = (time.perf_counter() - start) * 1000

    answer = "".join(pieces)
    first = "aucun mot" if ttft_ms is None else f"{ttft_ms:.0f} ms"
    print(f"Premier mot : {first}   Total : {total_ms:.0f} ms")
    print(f"Citations invalides : {find_invalid_citations(answer, len(sources))}")
    print(answer)
    return ttft_ms, total_ms


def summary(timings: dict[str, list[Timing]]) -> None:
    print("\n=== Medianes")
    for effort, results in timings.items():
        firsts = [first for first, _ in results if first is not None]
        first_text = f"{statistics.median(firsts):.0f} ms" if firsts else "aucun"
        totals = [total for _, total in results]
        total_text = f"{statistics.median(totals):.0f} ms" if totals else "aucun"
        print(f"  {effort:<6}  premier mot : {first_text}   total : {total_text}   "
              f"({len(results)} appels reussis)")


async def bench(engine: RagEngine) -> None:
    llms = {effort: make_llm(effort) for effort in EFFORTS}
    timings: dict[str, list[Timing]] = {effort: [] for effort in EFFORTS}
    cases = [(question, await find_sources(engine, question)) for question in QUESTIONS]

    called = False
    for question, sources in cases:
        print(f"\n######## {question}")
        if not sources:
            print("Refus avant le LLM : aucun extrait, question ignoree.")
            continue
        for run in range(1, RUNS + 1):
            for effort, llm in llms.items():
                if called:
                    await asyncio.sleep(PAUSE)
                called = True
                print(f"\n=== Reglage : {effort}   essai {run}")
                try:
                    timings[effort].append(await call_llm(llm, question, sources))
                except openai.APIStatusError as error:
                    if error.status_code != 429:
                        # Sans le message du serveur : il peut citer une partie de la cle
                        raise SystemExit(f"Erreur HTTP {error.status_code} du LLM.") from None
                    key = os.environ["LLM_API_KEY"]
                    print(f"Erreur 429 : {str(error).replace(key, '***')}")
                except openai.APIConnectionError as error:  # reseau ou delai depasse
                    print(f"Erreur de connexion : {type(error).__name__}")
    summary(timings)


def main() -> None:
    # Une reponse peut contenir des caracteres absents de la console Windows
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")

    load_dotenv(".env", encoding="utf-8-sig")  # utf-8-sig : accepte un BOM Windows
    client = open_index()
    try:
        # build_llm signale une variable manquante avant de charger les modeles
        engine = build_engine(client, CHUNKS_PATH, llm=build_llm())
        asyncio.run(bench(engine))
    finally:
        client.close()


if __name__ == "__main__":
    main()
