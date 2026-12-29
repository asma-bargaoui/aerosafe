"""Unified hybrid retrieval service combining BM25, Qdrant Dense Search, and RRF."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qdrant_client.http import models as qm

from app.core.exceptions import VectorStoreError
from app.services.bm25 import BM25Index
from app.services.dense import DenseHit, DenseSearch
from app.services.fusion import rrf

logger = logging.getLogger(__name__)

ASRS_DEFAULT_SOURCE_URL = "https://asrs.arc.nasa.gov/search/database.html"


@dataclass(frozen=True)
class RetrievedChunk:
    """Structured retrieval result with content, ranking scores, and metadata."""

    chunk_id: str
    text: str
    score: float
    rrf_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_citation(self, index: int) -> dict[str, Any]:
        """Convert to Contract C / docs/contrat-rag.md citation dict."""
        meta = self.metadata
        source_url = meta.get("source_url") or ASRS_DEFAULT_SOURCE_URL
        return {
            "index": index,
            "chunk_id": self.chunk_id,
            "acn": meta.get("acn"),
            "text": self.text,
            "score": round(max(0.0, min(1.0, self.score)), 4),
            "rrf_score": round(self.rrf_score, 6),
            "date": meta.get("date"),
            "aircraft": meta.get("aircraft"),
            "flight_phase": meta.get("flight_phase"),
            "anomaly": meta.get("anomaly"),
            "sha256": meta.get("sha256"),
            "ingested_at": meta.get("ingested_at"),
            "source_url": source_url,
        }


@dataclass(frozen=True)
class RetrievalResult:
    """Output of a hybrid retrieval call."""

    query: str
    chunks: list[RetrievedChunk]
    latencies: dict[str, float]
    degraded: bool = False
    warnings: list[str] = field(default_factory=list)


def load_chunks_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load Contract A chunk records from a UTF-8 JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        logger.warning("Chunks file not found at '%s'; starting with empty corpus.", file_path)
        return []
    chunks: list[dict[str, Any]] = []
    with file_path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if isinstance(record, dict) and "chunk_id" in record and "text" in record:
                chunks.append(record)
    logger.info("Loaded %d chunk(s) from '%s'.", len(chunks), file_path)
    return chunks


def _extract_year(date_value: Any) -> int | None:
    if not date_value:
        return None
    text = str(date_value).strip()
    if len(text) >= 4 and text[:4].isdigit():
        return int(text[:4])
    return None


def _clean_nullable(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null"}:
        return None
    return value


def _normalize_metadata(payload: dict[str, Any], fallback_meta: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {**fallback_meta, **payload}
    merged.pop("chunk_id", None)
    merged.pop("text", None)
    merged.pop("metadata", None)
    return {key: _clean_nullable(val) for key, val in merged.items()}


def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True

    phase_filter = filters.get("flight_phase")
    if isinstance(phase_filter, str) and phase_filter.strip():
        target = phase_filter.strip().casefold()
        raw_phase = metadata.get("flight_phase")
        if isinstance(raw_phase, list):
            phases = [str(p).strip().casefold() for p in raw_phase if p is not None]
        elif isinstance(raw_phase, str):
            phases = [p.strip().casefold() for p in raw_phase.split(";") if p.strip()]
        else:
            phases = []
        if target not in phases:
            return False

    aircraft_filter = filters.get("aircraft")
    if isinstance(aircraft_filter, str) and aircraft_filter.strip():
        target_ac = aircraft_filter.strip().casefold()
        raw_ac = metadata.get("aircraft")
        if not isinstance(raw_ac, str) or target_ac not in raw_ac.casefold():
            return False

    year_min = filters.get("year_min")
    year_max = filters.get("year_max")
    if year_min is not None or year_max is not None:
        year = _extract_year(metadata.get("date"))
        if year is None:
            return False
        if year_min is not None and year < int(year_min):
            return False
        if year_max is not None and year > int(year_max):
            return False

    return True


def _build_qdrant_filter(filters: dict[str, Any] | None) -> qm.Filter | None:
    """Build exact-match Qdrant filter clauses where safe for payload indexes."""
    if not filters:
        return None
    must: list[qm.Condition] = []
    # Note: flight_phase and aircraft matching in Contract A are case-insensitive /
    # substring-based, so we only push down safe exact filters and always verify locally.
    year_min = filters.get("year_min")
    year_max = filters.get("year_max")
    if year_min is not None and year_max is not None and int(year_min) == int(year_max):
        must.append(
            qm.FieldCondition(
                key="date",
                match=qm.MatchText(text=str(int(year_min))),
            )
        )
    return qm.Filter(must=must) if must else None


class HybridRetriever:
    """Runs BM25 + Dense Search, fuses rankings via RRF, and hydrates chunk metadata."""

    def __init__(
        self,
        *,
        bm25_index: BM25Index | None = None,
        dense_search: DenseSearch | None = None,
        chunks: list[dict[str, Any]] | None = None,
        rrf_k: int = 60,
        per_method_top_k: int = 20,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1.")
        self.rrf_k = rrf_k
        self.per_method_top_k = per_method_top_k
        self.dense_search = dense_search

        self._chunks_by_id: dict[str, dict[str, Any]] = {}
        for chunk in chunks or []:
            cid = chunk.get("chunk_id")
            if isinstance(cid, str) and cid:
                self._chunks_by_id[cid] = chunk

        if bm25_index is not None:
            self.bm25_index = bm25_index
        else:
            self.bm25_index = BM25Index(list(self._chunks_by_id.values()))

    @classmethod
    def from_jsonl(
        cls,
        chunks_path: str | Path,
        *,
        dense_search: DenseSearch | None = None,
        rrf_k: int = 60,
        per_method_top_k: int = 20,
    ) -> HybridRetriever:
        """Build a HybridRetriever from a Contract A JSONL file and optional DenseSearch."""
        chunks = load_chunks_jsonl(chunks_path)
        return cls(
            dense_search=dense_search,
            chunks=chunks,
            rrf_k=rrf_k,
            per_method_top_k=per_method_top_k,
        )

    @property
    def corpus_size(self) -> int:
        """Return number of chunks loaded in memory for BM25 and hydration."""
        return len(self._chunks_by_id)

    def _run_bm25(
        self,
        query: str,
        limit: int,
        filters: dict[str, Any] | None,
    ) -> list[str]:
        if not filters:
            return self.bm25_index.search(query, top_k=limit)
        # Over-fetch before applying metadata filters so filtered queries keep enough recall.
        pool_size = max(limit * 5, len(self._chunks_by_id))
        candidates = self.bm25_index.search(query, top_k=pool_size)
        filtered = [
            cid
            for cid in candidates
            if _matches_filters(
                _normalize_metadata({}, self._chunks_by_id.get(cid, {}).get("metadata", {})),
                filters,
            )
        ]
        return filtered[:limit]

    def _run_dense(
        self,
        query: str,
        limit: int,
        filters: dict[str, Any] | None,
    ) -> list[DenseHit]:
        if self.dense_search is None:
            return []
        fetch_limit = limit * 4 if filters else limit
        hits = self.dense_search.search_with_scores(
            query,
            top_k=fetch_limit,
            query_filter=_build_qdrant_filter(filters),
        )
        if not filters:
            return hits[:limit]
        filtered = [
            hit
            for hit in hits
            if _matches_filters(
                _normalize_metadata(
                    hit.payload,
                    self._chunks_by_id.get(hit.chunk_id, {}).get("metadata", {}),
                ),
                filters,
            )
        ]
        return filtered[:limit]

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        *,
        allow_dense_fallback: bool = True,
    ) -> RetrievalResult:
        """Run BM25, Dense Search, and RRF fusion synchronously."""
        t0 = time.perf_counter()
        if not isinstance(query, str) or not query.strip() or top_k <= 0:
            return RetrievalResult(
                query=query if isinstance(query, str) else "",
                chunks=[],
                latencies={"bm25_ms": 0.0, "dense_ms": 0.0, "fusion_ms": 0.0, "total_ms": 0.0},
            )

        cleaned_query = query.strip()
        method_k = max(self.per_method_top_k, top_k)
        warnings: list[str] = []
        degraded = False

        # 1. BM25
        t_bm25 = time.perf_counter()
        bm25_ids = self._run_bm25(cleaned_query, method_k, filters)
        bm25_ms = (time.perf_counter() - t_bm25) * 1000

        # 2. Dense Search
        t_dense = time.perf_counter()
        dense_hits: list[DenseHit] = []
        if self.dense_search is not None:
            try:
                dense_hits = self._run_dense(cleaned_query, method_k, filters)
            except VectorStoreError as exc:
                if not allow_dense_fallback:
                    raise
                degraded = True
                warnings.append(f"Dense search unavailable: {exc.message}")
                logger.warning("Dense search unavailable, falling back to BM25: %s", exc.message)
        dense_ms = (time.perf_counter() - t_dense) * 1000

        dense_ids = [hit.chunk_id for hit in dense_hits]
        dense_map = {hit.chunk_id: hit for hit in dense_hits}
        dense_ranks = {cid: rank for rank, cid in enumerate(dense_ids, start=1)}
        bm25_ranks = {cid: rank for rank, cid in enumerate(bm25_ids, start=1)}

        # 3. RRF Fusion (preserves deterministic order & avoids duplicates)
        t_fusion = time.perf_counter()
        rankings = [ranking for ranking in (dense_ids, bm25_ids) if ranking]
        fused = rrf(rankings, k=self.rrf_k)
        fusion_ms = (time.perf_counter() - t_fusion) * 1000

        # 4. Hydrate chunk text and metadata
        results: list[RetrievedChunk] = []
        max_possible_single = 1.0 / (self.rrf_k + 1)
        for chunk_id, rrf_score in fused:
            if len(results) >= top_k:
                break
            local_chunk = self._chunks_by_id.get(chunk_id, {})
            dense_hit = dense_map.get(chunk_id)
            payload = dense_hit.payload if dense_hit else {}

            text = payload.get("text") or local_chunk.get("text") or ""
            metadata = _normalize_metadata(payload, local_chunk.get("metadata", {}))

            if filters and not _matches_filters(metadata, filters):
                continue

            if dense_hit is not None:
                normalized_score = max(0.0, min(1.0, dense_hit.score))
            else:
                normalized_score = max(0.0, min(1.0, rrf_score / (2 * max_possible_single)))

            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=str(text),
                    score=normalized_score,
                    rrf_score=float(rrf_score),
                    dense_score=dense_hit.score if dense_hit else None,
                    dense_rank=dense_ranks.get(chunk_id),
                    bm25_rank=bm25_ranks.get(chunk_id),
                    metadata=metadata,
                )
            )

        total_ms = (time.perf_counter() - t0) * 1000
        return RetrievalResult(
            query=cleaned_query,
            chunks=results,
            latencies={
                "bm25_ms": round(bm25_ms, 2),
                "dense_ms": round(dense_ms, 2),
                "fusion_ms": round(fusion_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            degraded=degraded,
            warnings=warnings,
        )

    async def retrieve_async(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        *,
        allow_dense_fallback: bool = True,
    ) -> RetrievalResult:
        """Execute hybrid retrieval in a worker thread to keep the event loop non-blocking."""
        return await asyncio.to_thread(
            self.retrieve,
            query,
            top_k,
            filters,
            allow_dense_fallback=allow_dense_fallback,
        )
