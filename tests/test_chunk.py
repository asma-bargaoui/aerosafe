import hashlib

from ingestion.chunk import MAX_TOKENS, approx_token_count, chunk_report


def words(text: str) -> int:
    return len(text.split())


REC = {
    "acn": "1000001",
    "date": "2021-06",
    "aircraft": "B737-800",
    "flight_phase": "Initial Approach",
    "anomaly": ["Conflict NMAC"],
    "synopsis": "FAKE synopsis: TCAS RA on approach.",
    "narrative": " ".join(f"Sentence number {i} of the fake report goes here." for i in range(200)),
}


def test_every_chunk_respects_the_limits():
    chunks = chunk_report(REC, size=350, overlap=50, count=words)
    assert len(chunks) > 1
    assert all(words(c["text"]) <= 350 for c in chunks)
    assert all(words(c["text"]) <= MAX_TOKENS for c in chunks)


def test_context_prefix_on_every_chunk():
    for c in chunk_report(REC, count=words):
        assert c["text"].startswith("Aircraft: B737-800 | Phase: Initial Approach\nSynopsis: ")
        assert "\nNarrative: " in c["text"]


def test_consecutive_chunks_overlap():
    chunks = chunk_report(REC, size=120, overlap=30, count=words)
    first_body = chunks[0]["text"].split("Narrative: ", 1)[1]
    second_body = chunks[1]["text"].split("Narrative: ", 1)[1]
    last_sentence = first_body.rsplit(". ", 1)[-1]
    assert last_sentence in second_body


def test_nothing_from_the_narrative_is_lost():
    chunks = chunk_report(REC, size=120, overlap=0, count=words)
    joined = " ".join(c["text"].split("Narrative: ", 1)[1] for c in chunks)
    assert joined == REC["narrative"]


def test_contract_a_fields_and_stable_ids():
    chunks = chunk_report(REC, count=words, ingested_at="2026-01-10T10:00:00Z")
    again = chunk_report(REC, count=words, ingested_at="2026-01-10T10:00:00Z")
    assert chunks == again
    for i, c in enumerate(chunks):
        assert c["chunk_id"] == f"asrs-1000001-{i}"
        m = c["metadata"]
        assert set(m) == {"acn", "source", "date", "aircraft", "flight_phase", "anomaly",
                          "chunk_index", "sha256", "ingested_at"}
        assert m["chunk_index"] == i and m["source"] == "ASRS"
        assert m["sha256"] == hashlib.sha256(c["text"].encode()).hexdigest()


def test_very_long_sentence_is_split():
    rec = {**REC, "narrative": "word " * 2000}
    chunks = chunk_report(rec, size=350, overlap=50, count=words)
    assert all(words(c["text"]) <= 350 for c in chunks)


def test_missing_optional_fields():
    rec = {"acn": "9", "narrative": "Only a narrative. " * 30}
    chunks = chunk_report(rec, count=approx_token_count)
    assert chunks[0]["text"].startswith("Narrative: ")
    assert chunks[0]["metadata"]["anomaly"] == []
