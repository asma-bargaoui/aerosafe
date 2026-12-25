"""Compare BM25, dense et hybride sur une question. Depuis la racine :

    python -m backend.scripts.compare_search "traffic alert during approach"
"""

import argparse
import asyncio
from pathlib import Path

from qdrant_client import QdrantClient

from backend.app.services.bm25 import BM25Index
from backend.app.services.dense import DenseSearch
from backend.app.services.retrieval import HybridSearch
from ingestion.chunk import read_jsonl
from ingestion.index_qdrant import fastembed_embedder

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
QDRANT_PATH = Path("data/processed/qdrant_local")
COLLECTION = "aerosafe_chunks"
MISSING_INDEX = (
    "Index local introuvable ou vide. Depuis la racine, lance d'abord :\n"
    "    python -m backend.scripts.index_local"
)


def open_index() -> QdrantClient:
    """Ouvre l'index existant sans le modifier, ou arrete avec un message."""
    # Teste avant d'ouvrir : QdrantClient creerait un dossier vide
    if not (QDRANT_PATH / "meta.json").exists():
        raise SystemExit(MISSING_INDEX)

    client = QdrantClient(path=str(QDRANT_PATH))
    names = {c.name for c in client.get_collections().collections}
    if COLLECTION not in names or client.count(COLLECTION).count == 0:
        client.close()
        raise SystemExit(MISSING_INDEX)
    return client


def show(title: str, chunk_ids: list[str], texts: dict[str, str]) -> None:
    print(f"\n=== {title}")
    if not chunk_ids:
        print("  aucun resultat")
    for rank, chunk_id in enumerate(chunk_ids, start=1):
        passage = " ".join(texts.get(chunk_id, "(texte absent)").split())[:150]
        print(f"  {rank}. {chunk_id}  {passage}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare BM25, dense et hybride")
    ap.add_argument("question")
    args = ap.parse_args()

    client = open_index()
    try:
        chunks = list(read_jsonl(CHUNKS_PATH))
        texts = {chunk["chunk_id"]: chunk["text"] for chunk in chunks}
        bm25 = BM25Index(chunks)
        dense = DenseSearch(client, fastembed_embedder(), COLLECTION)
        hybrid = HybridSearch(dense, bm25)

        show("BM25", bm25.search(args.question, top_k=5), texts)
        show("Dense", dense.search(args.question, top_k=5), texts)
        show("Hybride", asyncio.run(hybrid.search(args.question, top_k=5)), texts)
    finally:
        client.close()


if __name__ == "__main__":
    main()
