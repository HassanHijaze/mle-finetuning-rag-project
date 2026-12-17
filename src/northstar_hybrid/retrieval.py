"""Retrieve ranked evidence and decide whether it is strong enough to answer from."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .config import TOP_K
from .index import PolicyIndex


class Hit(BaseModel):
    """One retrieved chunk with its rank metadata."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    title: str
    position: int
    text: str
    score: float


class GatedRetrieval(BaseModel):
    """The hits for a question and the decision of the threshold gate."""

    model_config = ConfigDict(frozen=True)

    question: str
    status: Literal["retrieved", "abstained"]
    reason: Literal["below_threshold"] | None
    threshold: float
    hits: list[Hit]

    @property
    def evidence(self) -> list[Hit]:
        """The hits a model may see. Empty after an abstention, so weak matches cannot be used."""
        return self.hits if self.status == "retrieved" else []


class Retriever:
    """Searches the policy index."""

    def __init__(self, index: PolicyIndex) -> None:
        self._index = index

    def retrieve(self, question: str, k: int = TOP_K) -> list[Hit]:
        """Return the k best chunks, best first."""
        if not question.strip():
            raise ValueError("The question is empty")
        return [
            Hit(chunk_id=chunk.chunk_id, score=score, **chunk.model_dump())
            for chunk, score in self._index.search(question, k)
        ]

    def retrieve_gated(self, question: str, threshold: float, k: int = TOP_K) -> GatedRetrieval:
        """Retrieve, then abstain if the best score is below the threshold."""
        hits = self.retrieve(question, k)
        answerable = bool(hits) and hits[0].score >= threshold
        return GatedRetrieval(
            question=question,
            status="retrieved" if answerable else "abstained",
            reason=None if answerable else "below_threshold",
            threshold=threshold,
            hits=hits,
        )


def load_threshold(path: Path, fingerprint: str) -> float:
    """Read the chosen threshold and check that it belongs to the current index."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m northstar_hybrid threshold")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["index_fingerprint"] != fingerprint:
        raise ValueError("The threshold was set on a different index. Run the threshold command again")
    return float(saved["threshold"])
