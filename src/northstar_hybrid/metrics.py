"""Retrieval metrics, the threshold rule and the response-style check, as defined in docs/plan.md."""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from .datasets import EvalCase
from .retrieval import Hit

CaseType = Literal["supported", "near-miss", "off-topic"]

OFF_TOPIC = {"eval-cafeteria", "eval-bicycle", "stress-banana-bread", "stress-lisbon-weather"}
STYLE_DOC = "response-style"
FALLBACK_MARGIN = 0.01


def case_type(case: EvalCase) -> CaseType:
    """Sort a case into the three groups the plan uses."""
    if not case.should_abstain:
        return "supported"
    return "off-topic" if case.id in OFF_TOPIC else "near-miss"


# --- Retrieval metrics: `docs` is the document ID of each retrieved chunk, best first ---


def recall_at_k(docs: Sequence[str], expected: Sequence[str], k: int) -> float:
    """Share of the expected sources found in the top k."""
    return len(set(expected) & set(docs[:k])) / len(set(expected))


def hit_at_k(docs: Sequence[str], expected: Sequence[str], k: int) -> float:
    """1 if at least one expected source is in the top k, otherwise 0."""
    return float(any(doc in expected for doc in docs[:k]))


def reciprocal_rank_at_k(docs: Sequence[str], expected: Sequence[str], k: int) -> float:
    """1 / rank of the first chunk from an expected source, or 0 if none is in the top k."""
    return next((1 / rank for rank, doc in enumerate(docs[:k], start=1) if doc in expected), 0.0)


def context_precision_at_k(docs: Sequence[str], expected: Sequence[str], k: int) -> float:
    """Share of the top-k chunks that come from an expected source."""
    return sum(doc in expected for doc in docs[:k]) / k


class RetrievalScores(BaseModel):
    """Averages over the supported cases of one file, for one k."""

    k: int
    cases: int
    recall: float
    hit: float
    mrr: float
    context_precision: float
    missed: dict[str, list[str]]


def score_retrieval(cases: Sequence[EvalCase], docs: dict[str, list[str]], k: int) -> RetrievalScores:
    """Average the metrics over the supported cases and list every missed source."""
    supported = [case for case in cases if not case.should_abstain]

    def mean(metric) -> float:
        return sum(metric(docs[c.id], c.expected_sources, k) for c in supported) / len(supported)

    missed = {c.id: sorted(set(c.expected_sources) - set(docs[c.id][:k])) for c in supported}
    return RetrievalScores(
        k=k,
        cases=len(supported),
        recall=mean(recall_at_k),
        hit=mean(hit_at_k),
        mrr=mean(reciprocal_rank_at_k),
        context_precision=mean(context_precision_at_k),
        missed={case_id: sources for case_id, sources in missed.items() if sources},
    )


# --- Threshold ---


class ThresholdChoice(BaseModel):
    """The chosen threshold and the scores it comes from."""

    threshold: float
    rule: Literal["midpoint", "fallback"]
    highest_off_topic: float
    lowest_supported: float
    supported_blocked: list[str]


def choose_threshold(cases: Sequence[EvalCase], top_scores: dict[str, float]) -> ThresholdChoice:
    """Apply decision 5: the midpoint between off-topic and supported scores, or the fallback."""
    off_topic = max(top_scores[case.id] for case in cases if case_type(case) == "off-topic")
    supported = {case.id: top_scores[case.id] for case in cases if case_type(case) == "supported"}
    lowest = min(supported.values())
    overlap = off_topic >= lowest
    threshold = off_topic + FALLBACK_MARGIN if overlap else (off_topic + lowest) / 2
    return ThresholdChoice(
        threshold=threshold,
        rule="fallback" if overlap else "midpoint",
        highest_off_topic=off_topic,
        lowest_supported=lowest,
        supported_blocked=[case_id for case_id, score in supported.items() if score < threshold],
    )


# --- response-style.md ---


class StyleEffect(BaseModel):
    """What the response-style chunks do to one question."""

    case_id: str
    type: CaseType
    style_ranks: list[int]
    style_in_top_k: int
    pushed_out: list[str]


def style_effect(case: EvalCase, hits: Sequence[Hit], k: int) -> StyleEffect:
    """Compare the top k with and without the style chunks. `hits` must rank the whole index."""
    docs = [hit.doc_id for hit in hits]
    without_style = [doc for doc in docs if doc != STYLE_DOC]
    pushed_out = set(case.expected_sources) & set(without_style[:k]) - set(docs[:k])
    return StyleEffect(
        case_id=case.id,
        type=case_type(case),
        style_ranks=[rank for rank, doc in enumerate(docs, start=1) if doc == STYLE_DOC],
        style_in_top_k=docs[:k].count(STYLE_DOC),
        pushed_out=sorted(pushed_out),
    )
