"""Recherche dense (par le sens) dans Qdrant."""

from collections.abc import Callable

from qdrant_client import QdrantClient

Embedder = Callable[[list[str]], list[list[float]]]

# Copie de QUERY_PREFIX dans ingestion/index_qdrant.py : le backend ne doit pas
# importer ingestion. Si la valeur change la-bas, il faut la changer ici aussi.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseSearch:
    """Cherche les chunks dont le vecteur est le plus proche de la question."""

    def __init__(self, client: QdrantClient, embed: Embedder,
                 collection: str = "aerosafe_chunks"):
        self.client = client
        self.embed = embed
        self.collection = collection

    def search(self, query: str, top_k: int = 20) -> list[str]:
        """Retourne au plus top_k chunk_id, du plus proche au moins proche."""
        if not query.strip():
            return []

        vector = self.embed([QUERY_PREFIX + query])[0]
        hits = self.client.search(self.collection, query_vector=vector, limit=top_k)
        return [hit.payload["chunk_id"] for hit in hits]
