"""Recherche dense (par le sens) dans Qdrant."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.core.exceptions import VectorStoreError

logger = logging.getLogger(__name__)

Embedder = Callable[[list[str]], list[list[float]]]

# Copie de QUERY_PREFIX dans ingestion/index_qdrant.py : le backend ne doit pas
# importer ingestion. Si la valeur change la-bas, il faut la changer ici aussi.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class DenseHit:
    """Single dense retrieval match returned from Qdrant."""

    chunk_id: str
    score: float
    payload: dict[str, Any]


def build_fastembed_embedder(
    model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 32,
) -> Embedder:
    """Create a FastEmbed callable matching the ingestion embedding model."""
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=model_name)

    def _embed(texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in model.embed(texts, batch_size=batch_size)]

    return _embed


def check_qdrant_health(client: QdrantClient, collection: str) -> dict[str, Any]:
    """Check Qdrant connectivity and verify whether the target collection exists."""
    try:
        collections = {c.name for c in client.get_collections().collections}
        exists = collection in collections
        points_count: int | None = None
        if exists:
            points_count = int(client.count(collection, exact=False).count)
        return {
            "status": "ok" if exists else "degraded",
            "collection": collection,
            "collection_exists": exists,
            "points_count": points_count,
        }
    except Exception as exc:
        logger.warning("Qdrant health check failed: %s", type(exc).__name__)
        return {
            "status": "error",
            "collection": collection,
            "collection_exists": False,
            "error": "Qdrant is unreachable",
        }


class DenseSearch:
    """Cherche les chunks dont le vecteur est le plus proche de la question."""

    def __init__(
        self,
        client: QdrantClient,
        embed: Embedder,
        collection: str = "aerosafe_chunks",
    ) -> None:
        self.client = client
        self.embed = embed
        self.collection = collection

    def search_with_scores(
        self,
        query: str,
        top_k: int = 20,
        query_filter: qm.Filter | None = None,
    ) -> list[DenseHit]:
        """Return up to top_k DenseHit entries ordered from closest to farthest.

        Raises:
            VectorStoreError: If Qdrant is unreachable, collection is missing,
                or embedding generation fails.
        """
        if not isinstance(query, str) or not query.strip() or top_k <= 0:
            return []

        try:
            vectors = self.embed([QUERY_PREFIX + query.strip()])
        except Exception as exc:
            logger.exception("Query embedding failed")
            raise VectorStoreError("Failed to generate query embedding.") from exc

        if not vectors:
            return []

        try:
            hits = self.client.search(
                collection_name=self.collection,
                query_vector=vectors[0],
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        except UnexpectedResponse as exc:
            if getattr(exc, "status_code", None) == 404:
                logger.error("Qdrant collection '%s' does not exist", self.collection)
                raise VectorStoreError(
                    f"Vector collection '{self.collection}' is not available."
                ) from exc
            logger.exception("Qdrant returned an unexpected response")
            raise VectorStoreError("Vector database query failed.") from exc
        except (ValueError, ResponseHandlingException, OSError, RuntimeError) as exc:
            message = str(exc).lower()
            if "not found" in message or "doesn't exist" in message:
                logger.error("Qdrant collection '%s' not found", self.collection)
                raise VectorStoreError(
                    f"Vector collection '{self.collection}' is not available."
                ) from exc
            logger.exception("Qdrant connection or query failure")
            raise VectorStoreError("Vector database is currently unavailable.") from exc
        except Exception as exc:
            logger.exception("Unexpected Qdrant error")
            raise VectorStoreError("Vector database is currently unavailable.") from exc

        results: list[DenseHit] = []
        for hit in hits:
            payload = dict(hit.payload) if hit.payload else {}
            chunk_id = payload.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id:
                continue
            results.append(
                DenseHit(
                    chunk_id=chunk_id,
                    score=float(hit.score),
                    payload=payload,
                )
            )
        return results

    def search(self, query: str, top_k: int = 20) -> list[str]:
        """Retourne au plus top_k chunk_id, du plus proche au moins proche."""
        return [hit.chunk_id for hit in self.search_with_scores(query, top_k=top_k)]
