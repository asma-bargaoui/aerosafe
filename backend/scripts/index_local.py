"""Indexe les chunks dans un Qdrant local (sans Docker). Depuis la racine :

    python -m backend.scripts.index_local
    python -m backend.scripts.index_local --query "traffic alert during approach"
"""

import argparse
from pathlib import Path

from backend.app.services.semantic import DenseSearch
from ingestion.chunk import read_jsonl
from ingestion.index_qdrant import ensure_collection, fastembed_embedder, index_chunks
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
QDRANT_PATH = "data/processed/qdrant_local"
COLLECTION = "aerosafe_chunks"


def reset_collection(client: QdrantClient, name: str) -> None:
    """Supprime la collection si elle existe, puis la recree vide."""
    if name in {c.name for c in client.get_collections().collections}:
        # En mode local sous Windows, delete_collection peut laisser les points
        # sur le disque : on les efface d'abord.
        client.delete(name, points_selector=qm.FilterSelector(filter=qm.Filter()), wait=True)
        client.delete_collection(name)
    ensure_collection(client, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Indexation dans un Qdrant local")
    ap.add_argument("--query", help="affiche les 5 premiers resultats pour cette question")
    args = ap.parse_args()

    # Lire et charger le modele avant de supprimer quoi que ce soit
    chunks = list(read_jsonl(CHUNKS_PATH))
    embed = fastembed_embedder()

    client = QdrantClient(path=QDRANT_PATH)
    try:
        reset_collection(client, COLLECTION)
        sent = index_chunks(client, COLLECTION, chunks, embed)
        total = client.count(COLLECTION, exact=True).count
        print(f"Chunks envoyes : {sent}   Points dans la collection : {total}")

        if args.query:
            texts = {chunk["chunk_id"]: chunk["text"] for chunk in chunks}
            search = DenseSearch(client, embed, COLLECTION)
            for chunk_id in search.search(args.query, top_k=5):
                passage = " ".join(texts[chunk_id].split())[:150]
                print(f"  {chunk_id}  {passage}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
