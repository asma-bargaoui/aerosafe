"""S2 : decoupage des rapports en chunks (F2), format du contrat A.

    python -m ingestion.chunk                      # 350 tokens, overlap 50
    python -m ingestion.chunk --size 250           # pour comparer 250 / 350 / 450 avec M3

Entree : data/processed/incidents_clean.jsonl
Sortie : data/processed/chunks.jsonl (une ligne = un chunk, contrat A)

Regles (fiche M1, etape 3) :
  - chaque chunk commence par un contexte court : avion + phase + synopsis,
    pour qu'il se comprenne tout seul ;
  - environ 350 tokens, overlap 50, jamais plus de 512 (le modele couperait
    la fin sans prevenir).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path

TokenCounter = Callable[[str], int]

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 512
MAX_SYNOPSIS_TOKENS = 80

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def approx_token_count(text: str) -> int:
    """Estimation prudente (le vrai tokenizer donne en general moins)."""
    pieces = re.findall(r"\w+|[^\w\s]", text)
    return math.ceil(len(pieces) * 1.15)


def get_token_counter() -> tuple[TokenCounter, str]:
    """Tokenizer du modele d'embeddings si disponible, sinon estimation."""
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained(EMBEDDING_MODEL)
        tok.no_truncation()
        # +2 pour [CLS] et [SEP], comptes une seule fois par chunk (pas par phrase)
        return ((lambda t: len(tok.encode(t, add_special_tokens=False).ids) + 2),
                f"tokenizer {EMBEDDING_MODEL}")
    except Exception:  # pas installe ou pas de reseau
        return approx_token_count, "estimation (tokenizers indisponible)"


def _truncate_words(text: str, max_tokens: int, count: TokenCounter) -> str:
    words = text.split()
    while words and count(" ".join(words)) > max_tokens:
        words = words[: max(1, int(len(words) * 0.9))] if len(words) > 1 else []
    return " ".join(words)


def build_context(rec: dict, count: TokenCounter) -> str:
    """En-tete du chunk : 'Aircraft: B737-800 | Phase: Initial Approach' + synopsis."""
    parts = []
    if rec.get("aircraft"):
        parts.append(f"Aircraft: {rec['aircraft']}")
    if rec.get("flight_phase"):
        parts.append(f"Phase: {rec['flight_phase']}")
    header = " | ".join(parts)
    synopsis = rec.get("synopsis") or ""
    if synopsis:
        synopsis = _truncate_words(synopsis, MAX_SYNOPSIS_TOKENS, count)
        header = f"{header}\nSynopsis: {synopsis}" if header else f"Synopsis: {synopsis}"
    return header


def _units(narrative: str, budget: int, count: TokenCounter) -> list[str]:
    """Phrases ; une phrase trop longue est coupee en morceaux de mots."""
    units: list[str] = []
    for sent in _SENTENCE_END.split(narrative):
        sent = sent.strip()
        if not sent:
            continue
        if count(sent) <= budget:
            units.append(sent)
            continue
        piece, total, base = [], 0, count("")
        for w in sent.split():
            n = count(w) - base
            if piece and total + n > budget - base:
                units.append(" ".join(piece))
                piece, total = [], 0
            piece.append(w)
            total += n
        if piece:
            units.append(" ".join(piece))
    return units


def split_narrative(narrative: str, budget: int, overlap: int,
                    count: TokenCounter) -> list[str]:
    """Regroupe les phrases jusqu'a `budget` tokens, en repetant ~`overlap` tokens."""
    # Chaque phrase est comptee une seule fois ; la somme des phrases est une
    # estimation prudente du chunk (le tokenizer compte ses tokens speciaux a
    # chaque appel), donc on ne depasse jamais le budget.
    base = count("")  # tokens speciaux ajoutes a chaque appel (0 pour l'estimation)
    units = [(u, count(u) - base) for u in _units(narrative, budget, count)]
    budget -= base
    bodies: list[str] = []
    current: list[tuple[str, int]] = []
    total = 0
    for unit, n in units:
        if current and total + n > budget:
            bodies.append(" ".join(u for u, _ in current))
            # overlap : on garde les dernieres phrases (<= overlap tokens)
            carry: list[tuple[str, int]] = []
            carried = 0
            for prev, pn in reversed(current):
                if carried + pn > overlap:
                    break
                carry.insert(0, (prev, pn))
                carried += pn
            current, total = (carry, carried) if carried + n <= budget else ([], 0)
        current.append((unit, n))
        total += n
    if current:
        bodies.append(" ".join(u for u, _ in current))
    return bodies


def chunk_report(rec: dict, *, size: int = 350, overlap: int = 50,
                 count: TokenCounter = approx_token_count,
                 ingested_at: str | None = None) -> list[dict]:
    """Un rapport -> liste de chunks au format du contrat A."""
    ingested_at = ingested_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    context = build_context(rec, count)
    prefix = f"{context}\nNarrative: " if context else "Narrative: "
    budget = max(50, min(size, MAX_TOKENS) - count(prefix))

    chunks = []
    for i, body in enumerate(split_narrative(rec["narrative"], budget, overlap, count)):
        text = prefix + body
        if count(text) > MAX_TOKENS:  # securite : ne jamais depasser 512
            text = prefix + _truncate_words(body, MAX_TOKENS - count(prefix), count)
        chunks.append({
            "chunk_id": f"asrs-{rec['acn']}-{i}",
            "text": text,
            "metadata": {
                "acn": rec["acn"],
                "source": "ASRS",
                "date": rec.get("date"),
                "aircraft": rec.get("aircraft"),
                "flight_phase": rec.get("flight_phase"),
                "anomaly": rec.get("anomaly") or [],
                "chunk_index": i,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "ingested_at": ingested_at,
            },
        })
    return chunks


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chunking des rapports ASRS (contrat A)")
    ap.add_argument("--input", default="data/processed/incidents_clean.jsonl")
    ap.add_argument("--output", default="data/processed/chunks.jsonl")
    ap.add_argument("--size", type=int, default=350)
    ap.add_argument("--overlap", type=int, default=50)
    args = ap.parse_args()

    count, how = get_token_counter()
    ingested_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_reports, sizes = 0, []
    with out.open("w", encoding="utf-8") as f:
        for rec in read_jsonl(Path(args.input)):
            n_reports += 1
            for ch in chunk_report(rec, size=args.size, overlap=args.overlap,
                                   count=count, ingested_at=ingested_at):
                sizes.append(count(ch["text"]))
                f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    print(f"Comptage des tokens : {how}")
    print(f"Rapports : {n_reports}   Chunks : {len(sizes)}")
    if sizes:
        print(f"Tokens par chunk : moyenne {sum(sizes) / len(sizes):.0f}, max {max(sizes)}"
              f" (limite {MAX_TOKENS})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
