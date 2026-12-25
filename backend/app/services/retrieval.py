"""Recherche hybride : BM25 et recherche dense, fusionnees par RRF."""

import asyncio

from .abbreviations import expand_query
from .fusion import rrf


class HybridSearch:
    """Combine deux moteurs qui ont une methode search(query, top_k)."""

    def __init__(self, dense, bm25):
        self.dense = dense
        self.bm25 = bm25

    async def search(self, query: str, top_k: int = 20, candidates: int = 20) -> list[str]:
        """Retourne au plus top_k chunk_id.

        Chaque moteur propose au plus `candidates` chunks avant la fusion.
        """
        if not query.strip():
            return []

        # Les deux recherches bloquent : chacune tourne dans son propre thread
        rankings = await asyncio.gather(
            asyncio.to_thread(self.dense.search, query, candidates),
            # Seul BM25 recoit les sigles : il ne compare que des mots exacts
            asyncio.to_thread(self.bm25.search, expand_query(query), candidates),
        )
        return [chunk_id for chunk_id, _ in rrf(rankings)[:top_k]]
