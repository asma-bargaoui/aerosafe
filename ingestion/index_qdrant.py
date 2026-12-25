"""S2 : indexation des chunks dans Qdrant (F2).

    docker compose up -d qdrant
    python -m ingestion.index_qdrant
    python -m ingestion.index_qdrant --test-query "traffic alert during approach"

Fiche M1, etape 4 :
  1. collection de taille 384, distance Cosine ;
  2. index de payload sur flight_phase, aircraft, date (filtres rapides) ;
  3. envoi par lots de 64 ;
  4. ID de chaque point = uuid5(chunk_id) : relancer le script ne cree pas de doublon.

Payload d'un point (a valider avec M2 dans docs/contrats.md) : chunk_id, text, et
les champs de `metadata` du contrat A mis a plat (acn, date, aircraft, ...).
"""

from __future__ import annotations

import argparse
import os
import uuid
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from ingestion.chunk import EMBEDDING_MODEL, read_jsonl

Embedder = Callable[[list[str]], list[list[float]]]

VECTOR_SIZE = 384
BATCH_SIZE = 64
INDEXED_FIELDS = ("flight_phase", "aircraft", "date", "acn")
# Le meme prefixe doit etre utilise par M2 pour les questions (modeles bge).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def point_id(chunk_id: str) -> str:
    """ID stable : le meme chunk_id donne toujours le meme ID Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def fastembed_embedder(model_name: str = EMBEDDING_MODEL) -> Embedder:
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=model_name)
    return lambda texts: [v.tolist() for v in model.embed(texts, batch_size=BATCH_SIZE)]


def ensure_collection(client: QdrantClient, name: str, size: int = VECTOR_SIZE) -> bool:
    """Cree la collection et les index si besoin. Retourne True si elle a ete creee."""
    existing = {c.name for c in client.get_collections().collections}
    created = name not in existing
    if created:
        client.create_collection(
            collection_name=name,
            vectors_config=qm.VectorParams(size=size, distance=qm.Distance.COSINE),
            hnsw_config=qm.HnswConfigDiff(m=16, ef_construct=100),
        )
        for field in INDEXED_FIELDS:
            client.create_payload_index(name, field_name=field,
                                        field_schema=qm.PayloadSchemaType.KEYWORD)
    return created


def to_payload(chunk: dict) -> dict:
    return {"chunk_id": chunk["chunk_id"], "text": chunk["text"], **chunk["metadata"]}


def batched(items: Iterable[dict], n: int) -> Iterator[list[dict]]:
    batch: list[dict] = []
    for it in items:
        batch.append(it)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def index_chunks(client: QdrantClient, name: str, chunks: Iterable[dict],
                 embed: Embedder, batch_size: int = BATCH_SIZE) -> int:
    """Upsert par lots. Retourne le nombre de chunks envoyes."""
    sent = 0
    for batch in batched(chunks, batch_size):
        vectors = embed([c["text"] for c in batch])
        client.upsert(collection_name=name, wait=True, points=[
            qm.PointStruct(id=point_id(c["chunk_id"]), vector=v, payload=to_payload(c))
            for c, v in zip(batch, vectors, strict=True)
        ])
        sent += len(batch)
    return sent


def main() -> None:
    ap = argparse.ArgumentParser(description="Indexation des chunks dans Qdrant")
    ap.add_argument("--chunks", default="data/processed/chunks.jsonl")
    ap.add_argument("--url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    ap.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "aerosafe_chunks"))
    ap.add_argument("--test-query", help="recherche de controle apres l'indexation")
    args = ap.parse_args()

    client = QdrantClient(url=args.url)
    embed = fastembed_embedder()
    if ensure_collection(client, args.collection):
        print(f"Collection '{args.collection}' creee (384, Cosine).")
    sent = index_chunks(client, args.collection, read_jsonl(Path(args.chunks)), embed)
    total = client.count(args.collection, exact=True).count
    print(f"Chunks envoyes : {sent}   Points dans la collection : {total}")

    if args.test_query:
        vec = embed([QUERY_PREFIX + args.test_query])[0]
        for hit in client.search(args.collection, query_vector=vec, limit=5):
            p = hit.payload or {}
            print(f"  {hit.score:.3f}  ACN {p.get('acn')}  {p.get('flight_phase')}  "
                  f"{(p.get('text') or '')[:90]!r}")


if __name__ == "__main__":
    main()
