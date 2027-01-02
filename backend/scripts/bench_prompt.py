"""Relit les reponses du prompt actuel sur des questions connues. Depuis la racine :

    python -m backend.scripts.bench_prompt
"""

import asyncio
import io
import os
import sys

import openai
from backend.app.services.factory import build_engine
from backend.app.services.generation import PROMPT_VERSION
from backend.app.services.rag_engine import CITATION, RagEngine
from backend.scripts.compare_search import CHUNKS_PATH, open_index
from dotenv import load_dotenv

QUESTIONS = [
    "What caused the crew to report a strange odor?",
    "Which reports describe aircraft responding to a TCAS resolution advisory?",
    "near mid-air collision",
    "traffic alert during approach",
]
RUNS = 3
PAUSE = 20.0  # quota gratuit de Groq


async def ask(engine: RagEngine, question: str) -> None:
    """Pose la question comme ask.py, puis affiche la reponse et ses controles."""
    pieces = []
    done: dict = {}
    async for event in engine.query_rag(question):
        if event["type"] == "token":
            pieces.append(event["content"])
        elif event["type"] == "done":
            done = event

    answer = "".join(pieces)
    ttft = "aucun mot" if done["ttft_ms"] is None else f"{done['ttft_ms']:.0f} ms"
    print(answer)
    print(f"Refus : {done['refused']}   Premier mot : {ttft}")
    print(f"Citations invalides : {done['invalid_citations']}")
    if "excerpt" in answer.lower():
        print('ATTENTION : la reponse contient le mot "excerpt".')
    if not CITATION.search(answer):
        print("ATTENTION : la reponse n'a aucune citation [n].")


async def bench(engine: RagEngine) -> None:
    await engine.warm_up()  # pour ne pas compter le premier calcul dans les temps

    called = False
    for question in QUESTIONS:
        print(f"\n######## {question}")
        for run in range(1, RUNS + 1):
            if called:
                await asyncio.sleep(PAUSE)
            called = True
            print(f"\n=== Essai {run}")
            try:
                await ask(engine, question)
            except openai.APIStatusError as error:
                if error.status_code != 429:
                    # Sans le message du serveur : il peut citer une partie de la cle
                    raise SystemExit(f"Erreur HTTP {error.status_code} du LLM.") from None
                key = os.environ["LLM_API_KEY"]
                print(f"Erreur 429 : {str(error).replace(key, '***')}")
            except openai.APIConnectionError as error:  # reseau ou delai depasse
                print(f"Erreur de connexion : {type(error).__name__}")


def main() -> None:
    # Une reponse peut contenir des caracteres absents de la console Windows
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")

    load_dotenv(".env", encoding="utf-8-sig")  # utf-8-sig : accepte un BOM Windows
    client = open_index()
    try:
        engine = build_engine(client, CHUNKS_PATH)  # meme moteur que ask.py
        # Le nom du modele seulement, jamais la cle
        print(f"Modele : {os.getenv('LLM_MODEL')}   Prompt {PROMPT_VERSION}")
        asyncio.run(bench(engine))
    finally:
        client.close()


if __name__ == "__main__":
    main()
