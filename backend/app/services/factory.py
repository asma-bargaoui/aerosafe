"""Fabrique du moteur RAG : assemble les pieces avec les reglages du projet."""

import json
from pathlib import Path

from qdrant_client import QdrantClient

from .bm25 import BM25Index
from .generation import build_llm
from .hybrid import HybridSearch
from .rag_engine import RagEngine
from .reranker import Reranker, Scorer, fastembed_scorer
from .semantic import DenseSearch, Embedder, fastembed_embedder

CANDIDATES = 20
RERANK_MAX_CHARS = 800
REFUSAL_THRESHOLD = 0.30
COLLECTION = "aerosafe_chunks"
MIN_SOURCE_SCORE = 0.05
MAX_CHUNKS_PER_REPORT = 2


def load_chunks(path: str | Path) -> list[dict]:
    """Lit le fichier JSONL des chunks (un chunk par ligne)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de chunks introuvable : {path.resolve()}")
    with path.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    if not chunks:
        raise ValueError(f"Fichier de chunks vide : {path.resolve()}")
    return chunks


def build_engine(
    client: QdrantClient,
    chunks_path: str | Path,
    llm=None,
    embed: Embedder | None = None,
    scorer: Scorer | None = None,
    collection: str = COLLECTION,
    threshold: float = REFUSAL_THRESHOLD,
) -> RagEngine:
    """Construit le moteur. L'appelant reste responsable de fermer le client."""
    chunks = load_chunks(chunks_path)
    # Le LLM d'abord : une variable manquante est signalee avant de charger les modeles
    if llm is None:
        llm = build_llm()
    if embed is None:
        embed = fastembed_embedder()
    if scorer is None:
        scorer = fastembed_scorer()

    dense = DenseSearch(client, embed, collection)
    return RagEngine(
        hybrid=HybridSearch(dense, BM25Index(chunks)),
        reranker=Reranker(scorer, max_chars=RERANK_MAX_CHARS),
        chunks_by_id={chunk["chunk_id"]: chunk for chunk in chunks},
        llm=llm,
        threshold=threshold,
        candidates=CANDIDATES,
        min_score=MIN_SOURCE_SCORE,
        max_per_report=MAX_CHUNKS_PER_REPORT,
    )
