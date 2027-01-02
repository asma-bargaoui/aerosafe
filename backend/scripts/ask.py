"""Pose une question au RAG. Depuis la racine :

    python -m backend.scripts.ask "What caused crews to report strange odors?"
    python -m backend.scripts.ask "smoke in the cabin" --phase cruise --year-min 2021
"""

import argparse
import asyncio

from backend.app.services.factory import build_engine
from backend.app.services.filters import resolve_filters
from backend.scripts.compare_search import CHUNKS_PATH, open_index
from dotenv import load_dotenv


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
    if done["missing_citations"]:
        print("ATTENTION, reponse sans citation valide")


async def ask(question: str, filters: dict) -> None:
    client = open_index()
    try:
        engine = build_engine(client, CHUNKS_PATH)

        await engine.warm_up()  # pour ne pas compter le premier calcul dans les temps

        citations = []
        async for event in engine.query_rag(question, filters):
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
    ap.add_argument("--phase", help="phase de vol, par exemple 'Final Approach'")
    ap.add_argument("--aircraft", help="partie du nom de l'avion, par exemple B737")
    ap.add_argument("--year-min", type=int)
    ap.add_argument("--year-max", type=int)
    args = ap.parse_args()
    filters = {"flight_phase": args.phase, "aircraft": args.aircraft,
               "year_min": args.year_min, "year_max": args.year_max}
    try:
        resolve_filters(filters, [])  # signale une erreur avant de charger les modeles
    except ValueError as error:
        ap.error(str(error))

    load_dotenv(".env", encoding="utf-8-sig")  # utf-8-sig : accepte un BOM Windows
    asyncio.run(ask(args.question, filters))


if __name__ == "__main__":
    main()
