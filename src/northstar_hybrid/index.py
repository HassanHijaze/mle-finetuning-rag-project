"""Embed the chunks and store them in a local Qdrant index."""

import hashlib
from pathlib import Path
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from .config import Settings
from .documents import Chunk, load_chunks

COLLECTION = "northstar_policies"


class Embedder(Protocol):
    """Turns texts into vectors of length 1."""

    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class MiniLMEmbedder:
    """The pinned Sentence Transformers model, on CPU."""

    def __init__(self, model: str, revision: str) -> None:
        # Imported here so tests and --help do not load PyTorch.
        from sentence_transformers import SentenceTransformer

        self.name = f"{model}@{revision}"
        self._model = SentenceTransformer(model, revision=revision, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


class PolicyIndex:
    """A Qdrant collection that is rebuilt from the chunks each time it is created."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, storage: Path | None = None) -> None:
        self.chunks = chunks
        self._embedder = embedder
        self._client = QdrantClient(path=str(storage)) if storage else QdrantClient(":memory:")

        vectors = embedder.encode([chunk.embedded_text for chunk in chunks])
        if self._client.collection_exists(COLLECTION):
            # On Windows the stored file can survive delete_collection, so empty it first.
            self._client.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter()))
            self._client.delete_collection(COLLECTION)
        self._client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
        )
        self._client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                    vector=vector.tolist(),
                    payload=chunk.model_dump(),
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )

    @property
    def fingerprint(self) -> str:
        """Identifies the indexed text and the model, so an outdated threshold is noticed."""
        parts = [self._embedder.name, *(f"{c.chunk_id}\n{c.embedded_text}" for c in self.chunks)]
        return hashlib.sha256("\n\n".join(parts).encode("utf-8")).hexdigest()

    def search(self, question: str, k: int) -> list[tuple[Chunk, float]]:
        """Return the k most similar chunks with their cosine scores, best first."""
        vector = self._embedder.encode([question])[0].tolist()
        points = self._client.query_points(COLLECTION, query=vector, limit=k, with_payload=True).points
        return [(Chunk.model_validate(point.payload), float(point.score)) for point in points]

    def close(self) -> None:
        self._client.close()


def build_index(settings: Settings, embedder: Embedder) -> PolicyIndex:
    """Build the index from the current policy files."""
    return PolicyIndex(load_chunks(settings.knowledge_base), embedder, settings.vector_storage_path)
