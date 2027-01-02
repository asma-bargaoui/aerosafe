"""Recherche par mots-cles (BM25) sur les chunks."""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from .filters import matches


def tokenize(text: str) -> list[str]:
    """Decoupe en mots en minuscules, faits de lettres et de chiffres."""
    return re.findall(r"[^\W_]+", text.lower())


class BM25Index:
    """Index BM25 sur des chunks ayant les cles 'chunk_id' et 'text'.

    La cle 'metadata' est facultative : elle ne sert qu'aux filtres.
    """

    def __init__(self, chunks: list[dict]):
        self.chunk_ids = [chunk["chunk_id"] for chunk in chunks]
        self.metadatas = [chunk.get("metadata", {}) for chunk in chunks]
        corpus = [tokenize(chunk["text"]) for chunk in chunks]
        self.words = [set(tokens) for tokens in corpus]
        # BM25Okapi divise par zero si aucun chunk ne contient de mot
        self.bm25 = BM25Okapi(corpus) if any(corpus) else None

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "BM25Index":
        """Construit l'index a partir d'un fichier JSONL (un chunk par ligne)."""
        with open(path, encoding="utf-8") as f:
            return cls([json.loads(line) for line in f if line.strip()])

    def search(
        self, query: str, top_k: int = 20, allowed: dict[str, set[str]] | None = None
    ) -> list[str]:
        """Retourne au plus top_k chunk_id, du meilleur au moins bon.

        `allowed` (voir filters.py) est applique avant de couper a top_k.
        """
        query_tokens = tokenize(query)
        if self.bm25 is None or not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        found = [
            (chunk_id, score)
            for chunk_id, score, words, metadata in zip(
                self.chunk_ids, scores, self.words, self.metadatas, strict=True
            )
            if words.intersection(query_tokens) and matches(metadata, allowed or {})
        ]
        found.sort(key=lambda item: (-item[1], item[0]))
        return [chunk_id for chunk_id, _ in found[:top_k]]
