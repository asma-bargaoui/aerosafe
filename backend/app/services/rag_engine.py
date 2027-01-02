"""Moteur RAG complet : recherche, reranking, refus et reponse avec citations."""

import asyncio
import re
import time
from collections.abc import AsyncGenerator

from .abbreviations import replace_with_acronyms
from .filters import resolve_filters
from .generation import stream_answer

REFUSAL = "The available reports do not contain enough evidence to answer this question."
# Page de recherche ASRS, utilisee quand un chunk n'a pas sa propre adresse
ASRS_URL = "https://asrs.arc.nasa.gov/search/database.html"

# [1], mais aussi [1, 2] ou [1-3] ; les marques ASRS comme [Runway] sont ignorees
CITATION = re.compile(r"\[(\d+(?:\s*[,;\-\u2013]\s*\d+)*)\]")


def cited_numbers(answer: str) -> set[int]:
    """Tous les numeros cites dans la reponse, valides ou non."""
    return {
        int(number) for group in CITATION.findall(answer) for number in re.findall(r"\d+", group)
    }


def find_invalid_citations(answer: str, n_sources: int) -> list[int]:
    """Numeros cites dans la reponse qui ne correspondent a aucune source."""
    return sorted(n for n in cited_numbers(answer) if not 1 <= n <= n_sources)


def has_valid_citation(answer: str, n_sources: int) -> bool:
    """Vrai si au moins un numero cite correspond a une source."""
    return any(1 <= n <= n_sources for n in cited_numbers(answer))


def to_citation(index: int, chunk: dict) -> dict:
    metadata = chunk.get("metadata", {})
    fields = ("acn", "date", "aircraft", "flight_phase", "sha256", "ingested_at")
    return {
        "index": index,
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "score": chunk["score"],
        **{field: metadata.get(field) for field in fields},  # absent -> None
        "source_url": metadata.get("source_url") or ASRS_URL,
    }


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def select_sources(
    ranked: list[dict], top_k: int, min_score: float, max_per_report: int
) -> list[dict]:
    """Choisit au plus top_k extraits, sans changer l'ordre du classement."""
    selected: list[dict] = []
    per_report: dict[str, int] = {}
    for chunk in ranked:
        if len(selected) >= top_k:
            break
        if chunk["score"] < min_score:
            continue
        acn = chunk.get("metadata", {}).get("acn")
        if acn:  # sans acn, pas de limite
            if per_report.get(acn, 0) >= max_per_report:
                continue
            per_report[acn] = per_report.get(acn, 0) + 1
        selected.append(chunk)
    return selected


class RagEngine:
    def __init__(
        self,
        hybrid,
        reranker,
        chunks_by_id: dict[str, dict],
        llm,
        threshold: float = 0.30,
        candidates: int = 20,
        min_score: float = 0.05,
        max_per_report: int = 2,
    ):
        self.hybrid = hybrid
        self.reranker = reranker
        self.chunks_by_id = chunks_by_id
        self.llm = llm
        self.threshold = threshold
        self.candidates = candidates
        self.min_score = min_score
        self.max_per_report = max_per_report

    async def warm_up(self) -> None:
        """Premiere execution a vide des modeles de recherche, sans le LLM."""
        query = "warm up"
        await self.hybrid.search(query, top_k=self.candidates, candidates=self.candidates)
        chunks = list(self.chunks_by_id.values())[: self.candidates]
        await asyncio.to_thread(self.reranker.rerank, query, chunks)

    async def query_rag(
        self, query: str, filters: dict | None = None, top_k: int = 5
    ) -> AsyncGenerator[dict, None]:
        """Produit les evenements : status, status, sources, token..., done.

        `filters` : flight_phase, aircraft, year_min, year_max (voir filters.py).
        """
        allowed = None
        if filters:  # avant tout evenement : un filtre invalide leve ValueError
            metadatas = (c.get("metadata", {}) for c in self.chunks_by_id.values())
            allowed = resolve_filters(filters, metadatas)

        start = time.perf_counter()
        yield {"type": "status", "message": "Recherche hybride..."}
        step = time.perf_counter()
        ids = await self.hybrid.search(
            query, top_k=self.candidates, candidates=self.candidates, allowed=allowed
        )
        search_ms = elapsed_ms(step)

        yield {"type": "status", "message": "Reranking..."}
        step = time.perf_counter()
        missing = [chunk_id for chunk_id in ids if chunk_id not in self.chunks_by_id]
        if missing:
            raise RuntimeError(
                f"L'index ne correspond plus aux extraits (chunk_id inconnu : {missing[0]}). "
                "Relance : python -m backend.scripts.index_local"
            )
        chunks = [self.chunks_by_id[chunk_id] for chunk_id in ids]
        ranked = await asyncio.to_thread(  # tous les candidats sont rendus, classes
            self.reranker.rerank, replace_with_acronyms(query), chunks, len(chunks)
        )
        rerank_ms = elapsed_ms(step)

        best_score = ranked[0]["score"] if ranked else 0.0
        refused = not ranked or best_score < self.threshold
        # min(...) : sans refus, le meilleur extrait passe toujours le filtre
        sources = (
            []
            if refused
            else select_sources(ranked, top_k, min(self.min_score, best_score), self.max_per_report)
        )
        refused = not sources  # couvre aussi top_k=0 : jamais de LLM sans extrait
        confidence = sum(c["score"] for c in sources) / len(sources) if sources else 0.0
        citations = [to_citation(i, c) for i, c in enumerate(sources, 1)]
        yield {"type": "sources", "citations": citations}

        ttft_ms = None
        llm_ms = 0.0
        pieces = []
        if refused:
            ttft_ms = elapsed_ms(start)
            yield {"type": "token", "content": REFUSAL}
        else:
            step = time.perf_counter()
            async for piece in stream_answer(self.llm, query, sources):
                if ttft_ms is None and piece.strip():
                    ttft_ms = elapsed_ms(start)
                pieces.append(piece)
                yield {"type": "token", "content": piece}
            llm_ms = elapsed_ms(step)

        answer = "".join(pieces)
        yield {
            "type": "done",
            "refused": refused,
            "confidence": confidence,
            "best_score": best_score,
            "ttft_ms": ttft_ms,
            "total_latency_ms": elapsed_ms(start),
            "latencies": {"search_ms": search_ms, "rerank_ms": rerank_ms, "llm_ms": llm_ms},
            "invalid_citations": find_invalid_citations(answer, len(citations)),
            "missing_citations": not refused and not has_valid_citation(answer, len(citations)),
        }


_engine: RagEngine | None = None


def set_engine(engine: RagEngine | None) -> None:
    """Choisit le moteur utilise par query_rag (au demarrage de l'API)."""
    global _engine
    _engine = engine


async def query_rag(
    query: str, filters: dict | None = None, top_k: int = 5
) -> AsyncGenerator[dict, None]:
    """Point d'entree de l'API."""
    if _engine is None:
        raise RuntimeError("Aucun moteur RAG : appelle set_engine(engine) au demarrage.")
    async for event in _engine.query_rag(query, filters, top_k):
        yield event
