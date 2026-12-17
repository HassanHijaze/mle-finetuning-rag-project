"""Metric maths on examples worked out by hand."""

import pytest

from northstar_hybrid import metrics
from northstar_hybrid.datasets import EvalCase
from northstar_hybrid.retrieval import Hit


def case(case_id: str, *sources: str) -> EvalCase:
    return EvalCase(
        id=case_id,
        question="?",
        expected_sources=list(sources),
        required_terms=["term"] if sources else [],
        forbidden_terms=[],
        should_abstain=not sources,
    )


def test_metrics_for_a_two_source_case():
    docs, expected = ["shipping", "refunds", "refunds", "subscriptions"], ["refunds", "subscriptions"]

    assert metrics.recall_at_k(docs, expected, 1) == 0
    assert metrics.recall_at_k(docs, expected, 3) == 0.5
    assert metrics.recall_at_k(docs, expected, 4) == 1
    assert metrics.hit_at_k(docs, expected, 3) == 1
    assert metrics.reciprocal_rank_at_k(docs, expected, 1) == 0
    assert metrics.reciprocal_rank_at_k(docs, expected, 3) == 0.5
    assert metrics.context_precision_at_k(docs, expected, 3) == pytest.approx(2 / 3)


def test_averages_use_supported_cases_only():
    cases = [case("one", "refunds"), case("two", "refunds", "incidents"), case("unsupported")]
    docs = {
        "one": ["refunds", "shipping", "shipping"],
        "two": ["shipping", "incidents", "shipping"],
        "unsupported": ["shipping", "shipping", "shipping"],
    }

    scores = metrics.score_retrieval(cases, docs, k=3)

    assert scores.cases == 2
    assert scores.recall == 0.75  # (1 + 1/2) / 2
    assert scores.hit == 1
    assert scores.mrr == 0.75  # (1 + 1/2) / 2
    assert scores.context_precision == pytest.approx(1 / 3)
    assert scores.missed == {"two": ["refunds"]}


THRESHOLD_CASES = [
    case("a", "refunds"), case("b", "refunds"), case("near"), case("eval-cafeteria"), case("eval-bicycle"),
]


def test_threshold_is_the_midpoint_and_ignores_near_misses():
    scores = {"a": 0.9, "b": 0.6, "near": 0.8, "eval-cafeteria": 0.1, "eval-bicycle": 0.2}

    choice = metrics.choose_threshold(THRESHOLD_CASES, scores)

    assert choice.rule == "midpoint"
    assert choice.threshold == pytest.approx(0.4)
    assert choice.supported_blocked == []


def test_threshold_fallback_when_scores_overlap():
    scores = {"a": 0.9, "b": 0.3, "near": 0.8, "eval-cafeteria": 0.1, "eval-bicycle": 0.5}

    choice = metrics.choose_threshold(THRESHOLD_CASES, scores)

    assert choice.rule == "fallback"
    assert choice.threshold == pytest.approx(0.51)
    assert choice.supported_blocked == ["b"]


def test_style_effect_finds_a_source_pushed_out():
    docs = ["response-style", "shipping", "shipping", "refunds"]
    hits = [
        Hit(chunk_id=f"{doc}#{i}", doc_id=doc, title="", position=i, text="", score=1 - i / 10)
        for i, doc in enumerate(docs)
    ]

    effect = metrics.style_effect(case("one", "refunds"), hits, k=3)

    assert effect.style_ranks == [1]
    assert effect.style_in_top_k == 1
    assert effect.pushed_out == ["refunds"]
