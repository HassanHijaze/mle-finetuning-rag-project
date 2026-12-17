"""Chunking, indexing and the threshold gate."""

import json
from contextlib import closing

import pytest

from northstar_hybrid.documents import chunk_document, load_chunks
from northstar_hybrid.index import PolicyIndex, build_index
from northstar_hybrid.retrieval import Retriever, load_threshold


def test_chunks_keep_their_metadata(tmp_path):
    path = tmp_path / "refunds.md"
    path.write_bytes(b"# Refund Policy\r\n\r\nFirst\r\nparagraph.\r\n\r\nSecond   paragraph.\r\n")

    first, second = chunk_document(path)

    assert (first.doc_id, first.title, first.position) == ("refunds", "Refund Policy", 0)
    assert first.text == "First paragraph."
    assert (second.chunk_id, second.text) == ("refunds#1", "Second paragraph.")


def test_chunk_ids_are_stable_and_unique(project):
    first = [chunk.chunk_id for chunk in load_chunks(project.knowledge_base)]
    second = [chunk.chunk_id for chunk in load_chunks(project.knowledge_base)]

    assert first == second
    assert len(set(first)) == len(first)


@pytest.mark.parametrize("text", ["No heading.\n\nText.", "# Title\n\n" + "word " * 151])
def test_unusable_document_is_rejected(tmp_path, text):
    path = tmp_path / "policy.md"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError):
        chunk_document(path)


def test_metadata_survives_the_index(project, embedder):
    chunks = {chunk.chunk_id: chunk for chunk in load_chunks(project.knowledge_base)}
    with closing(build_index(project, embedder)) as index:
        hits = Retriever(index).retrieve("delivery address warehouse", k=len(chunks))

    assert {hit.chunk_id for hit in hits} == set(chunks)
    for hit in hits:
        chunk = chunks[hit.chunk_id]
        assert (hit.doc_id, hit.title, hit.position, hit.text) == (
            chunk.doc_id, chunk.title, chunk.position, chunk.text,
        )
    assert hits[0].chunk_id == "shipping#1"
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_rebuilding_a_stored_index_replaces_old_chunks(project, embedder, tmp_path):
    chunks = load_chunks(project.knowledge_base)
    with closing(PolicyIndex(chunks, embedder, tmp_path / "qdrant")):
        pass
    with closing(PolicyIndex(chunks[:2], embedder, tmp_path / "qdrant")) as index:
        assert len(index.search("refund", k=10)) == 2


def test_gate_abstains_only_below_the_threshold(project, embedder):
    question = "Can a delivery address be changed?"
    with closing(build_index(project, embedder)) as index:
        retriever = Retriever(index)
        top_score = retriever.retrieve(question)[0].score
        at_threshold = retriever.retrieve_gated(question, threshold=top_score)
        below_threshold = retriever.retrieve_gated(question, threshold=top_score + 0.001)

    assert (at_threshold.status, at_threshold.reason) == ("retrieved", None)
    assert len(at_threshold.evidence) == 3
    assert (below_threshold.status, below_threshold.reason) == ("abstained", "below_threshold")
    assert below_threshold.hits and below_threshold.evidence == []


def test_threshold_of_another_index_is_rejected(tmp_path):
    path = tmp_path / "threshold.json"
    with pytest.raises(FileNotFoundError, match="threshold"):
        load_threshold(path, "current")

    path.write_text(json.dumps({"threshold": 0.4, "index_fingerprint": "old"}), encoding="utf-8")
    assert load_threshold(path, "old") == 0.4
    with pytest.raises(ValueError, match="different index"):
        load_threshold(path, "current")
