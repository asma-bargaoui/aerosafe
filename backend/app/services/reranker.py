"""Reranking : un Cross-Encoder relit chaque couple (question, extrait)."""

import math
from collections.abc import Callable

DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

Scorer = Callable[[str, list[str]], list[float]]


def sigmoid(x: float) -> float:
    """Ramene un nombre quelconque entre 0 et 1, sans depassement."""
    # On n'appelle exp() que sur un nombre negatif ou nul : exp(1000) planterait
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


class Reranker:
    """Reclasse des chunks avec une fonction de score."""

    def __init__(self, scorer: Scorer, max_chars: int | None = None):
        self.scorer = scorer
        self.max_chars = max_chars

    def rerank(self, query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
        """Retourne des copies des top_k meilleurs chunks, avec 'score' (0 a 1)."""
        if not query.strip() or not chunks:
            return []

        # Seul le scorer voit le texte coupe ; [:None] garde tout le texte
        texts = [chunk["text"][:self.max_chars] for chunk in chunks]
        raw_scores = self.scorer(query, texts)
        scored = [
            {**chunk, "score": sigmoid(raw)}
            for chunk, raw in zip(chunks, raw_scores, strict=True)
        ]
        scored.sort(key=lambda chunk: (-chunk["score"], chunk["chunk_id"]))
        return scored[:top_k]


def fastembed_scorer(model_name: str = DEFAULT_MODEL) -> Scorer:
    """Scorer base sur TextCrossEncoder de FastEmbed."""
    # Import ici : les tests n'ont pas besoin de charger FastEmbed
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    model = TextCrossEncoder(model_name=model_name)
    return lambda query, texts: [float(s) for s in model.rerank(query, texts)]
