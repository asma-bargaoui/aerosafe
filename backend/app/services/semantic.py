"""Recherche dense (par le sens) dans Qdrant."""

from collections.abc import Callable

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

Embedder = Callable[[list[str]], list[list[float]]]

# Copie de QUERY_PREFIX dans ingestion/index_qdrant.py : le backend ne doit pas
# importer ingestion. Si la valeur change la-bas, il faut la changer ici aussi.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Meme modele que l'indexation (ingestion/chunk.py) : sinon les vecteurs
# des questions et des chunks ne seraient pas comparables
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def fastembed_embedder(model_name: str = EMBEDDING_MODEL) -> Embedder:
    """Embedder base sur FastEmbed."""
    # Import ici : les tests n'ont pas besoin de charger FastEmbed
    from fastembed import TextEmbedding

    # Un seul thread : apres la recherche, les threads de l'embedder genent le
    # reranker (mesure : 700 ms au lieu de 315 ms)
    model = TextEmbedding(model_name=model_name, threads=1)
    return lambda texts: [v.tolist() for v in model.embed(texts, batch_size=64)]


class DenseSearch:
    """Cherche les chunks dont le vecteur est le plus proche de la question."""

    def __init__(self, client: QdrantClient, embed: Embedder, collection: str = "aerosafe_chunks"):
        self.client = client
        self.embed = embed
        self.collection = collection

    def search(
        self, query: str, top_k: int = 20, allowed: dict[str, set[str]] | None = None
    ) -> list[str]:
        """Retourne au plus top_k chunk_id, du plus proche au moins proche.

        `allowed` (voir filters.py) est applique par Qdrant pendant la recherche.
        """
        if not query.strip():
            return []
        # Un champ sans aucune valeur possible : aucun chunk ne peut convenir
        if allowed and not all(allowed.values()):
            return []

        vector = self.embed([QUERY_PREFIX + query])[0]
        query_filter = None
        if allowed:
            query_filter = qm.Filter(
                must=[
                    qm.FieldCondition(key=field, match=qm.MatchAny(any=sorted(values)))
                    for field, values in allowed.items()
                ]
            )
        hits = self.client.search(
            self.collection, query_vector=vector, query_filter=query_filter, limit=top_k
        )
        chunk_ids = []
        for hit in hits:
            if hit.payload is None or "chunk_id" not in hit.payload:
                raise ValueError(
                    f"Point {hit.id} de la collection '{self.collection}' sans chunk_id : "
                    "relance l'indexation."
                )
            chunk_ids.append(hit.payload["chunk_id"])
        return chunk_ids
