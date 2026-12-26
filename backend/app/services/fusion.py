"""Fusion de classements par Reciprocal Rank Fusion (RRF)."""

import math


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fusionne des classements de chunk_id (rang 1 = meilleur).

    Retourne des couples (chunk_id, score), du meilleur au moins bon.
    A score egal, les chunks sont tries par chunk_id.
    """
    contributions: dict[str, list[float]] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            contributions.setdefault(chunk_id, []).append(1 / (k + rank))

    scores = [(chunk_id, math.fsum(parts)) for chunk_id, parts in contributions.items()]
    return sorted(scores, key=lambda item: (-item[1], item[0]))
