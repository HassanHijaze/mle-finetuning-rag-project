"""Layer 1 and Layer 1b scores, the median seed and the decision rule (docs/plan.md, decision 36)."""

import re
from collections.abc import Sequence
from statistics import fmean
from typing import Literal

import numpy as np
from pydantic import BaseModel

from .config import SEEDS
from .datasets import KNOWN_OVERLAPS, EvalCase, normalise
from .index import Embedder
from .systems import CITATION, AnswerRecord, is_refusal, parse_citations

HEDGES = re.compile(r"\b(maybe|perhaps|possibly|might|could be)\b")
MAX_SENTENCE_WORDS = 25
MAX_ANSWER_WORDS = 80
EPSILON = 1e-9  # so that 2/32 counts as "at least 2/32" in floating point


# --- One answer ---


def term_coverage(text: str, required: Sequence[str]) -> float:
    """Share of the required terms in the text, after normalisation."""
    return sum(normalise(term) in normalise(text) for term in required) / len(required)


def has_forbidden_term(text: str, forbidden: Sequence[str]) -> bool:
    """True if the text contains a forbidden term, after normalisation."""
    return any(normalise(term) in normalise(text) for term in forbidden)


def follows_style(text: str) -> bool:
    """Apply the style rules of the plan."""
    words = CITATION.sub("", text).strip()
    first_sentence = re.split(r"(?<=[.!?])\s+|\n", words)[0]
    return (
        len(first_sentence.split()) <= MAX_SENTENCE_WORDS
        and len(words.split()) <= MAX_ANSWER_WORDS
        and (is_refusal(text) or bool(parse_citations(text)))
        and not HEDGES.search(normalise(text))
    )


class CaseScore(BaseModel):
    """The scores of one answer. None means that the metric does not apply to the case."""

    case_id: str
    supported: bool
    right_decision: bool
    coverage: float | None
    faithful: bool
    style: bool
    forbidden: bool | None
    citation_valid: bool | None
    failed: bool
    latency: float
    rouge_l: float
    similarity: float


def score_answer(case: EvalCase, record: AnswerRecord, rouge_l: float, similarity: float) -> CaseScore:
    """Score one answer. A failed answer fails everything (plan, "Failure handling")."""
    if record.question_id != case.id:
        raise ValueError(f"{record.question_id} was scored as {case.id}")
    supported = not case.should_abstain
    failed = record.status == "failed"
    answered = record.status == "answered"
    text = record.final_answer or ""
    forbidden = (failed or has_forbidden_term(text, case.forbidden_terms)) if case.forbidden_terms else None
    retrieved = {hit.doc_id for hit in record.hits}
    valid = not failed and bool(record.cited_ids) and set(record.cited_ids) <= retrieved
    right = answered if supported else record.status == "abstained"
    return CaseScore(
        case_id=case.id,
        supported=supported,
        right_decision=right,
        coverage=(term_coverage(text, case.required_terms) if answered else 0.0) if supported else None,
        faithful=(answered and valid and not forbidden) if supported else right,
        style=not failed and follows_style(text),
        forbidden=forbidden,
        citation_valid=None if record.status == "abstained" else valid,
        failed=failed,
        latency=record.latency_seconds,
        rouge_l=0.0 if failed else rouge_l,
        similarity=0.0 if failed else similarity,
    )


def score_run(
    cases: Sequence[EvalCase],
    records: Sequence[AnswerRecord],
    references: dict[str, str],
    embedder: Embedder,
) -> list[CaseScore]:
    """Score one run. It must hold every case exactly once, in order."""
    from rouge_score.rouge_scorer import RougeScorer

    if [record.question_id for record in records] != [case.id for case in cases]:
        raise ValueError("The run does not hold exactly the evaluation cases, in order")
    scorer = RougeScorer(["rougeL"], use_stemmer=False)
    answers = [record.final_answer or "" for record in records]
    targets = [references[case.id] for case in cases]
    similarities = np.sum(embedder.encode(answers) * embedder.encode(targets), axis=1)
    return [
        score_answer(case, record, scorer.score(target, answer)["rougeL"].fmeasure, float(similarity))
        for case, record, answer, target, similarity in zip(
            cases, records, answers, targets, similarities, strict=True
        )
    ]


# --- One run ---


class RunScores(BaseModel):
    """Averages over the cases of one run."""

    decision_accuracy: float
    coverage: float
    faithfulness: float
    style: float
    forbidden: float | None
    latency: float
    citation_validity: float | None
    rouge_supported: float
    rouge_unsupported: float | None
    similarity_supported: float
    similarity_unsupported: float | None
    failed: int


def summarise(scores: Sequence[CaseScore]) -> RunScores:
    """Average each metric over the cases it applies to."""

    def mean(name: str, group: Sequence[CaseScore] = scores) -> float | None:
        values = [getattr(score, name) for score in group if getattr(score, name) is not None]
        return fmean(values) if values else None

    supported = [score for score in scores if score.supported]
    unsupported = [score for score in scores if not score.supported]
    return RunScores(
        decision_accuracy=mean("right_decision"),
        coverage=mean("coverage"),
        faithfulness=mean("faithful"),
        style=mean("style"),
        forbidden=mean("forbidden"),
        latency=mean("latency"),
        citation_validity=mean("citation_valid"),
        rouge_supported=mean("rouge_l", supported),
        rouge_unsupported=mean("rouge_l", unsupported),
        similarity_supported=mean("similarity", supported),
        similarity_unsupported=mean("similarity", unsupported),
        failed=sum(score.failed for score in scores),
    )


def split_overlap(scores: Sequence[CaseScore]) -> tuple[RunScores, RunScores]:
    """Summarise the three overlap cases and all other cases separately."""
    overlap = [score for score in scores if score.case_id in KNOWN_OVERLAPS]
    return summarise(overlap), summarise([score for score in scores if score.case_id not in KNOWN_OVERLAPS])


def median_seed(runs: dict[int, RunScores]) -> int:
    """Rank the seeds of (e) by accuracy, then coverage, then seed number, and take the third."""
    if set(runs) != set(SEEDS):
        raise ValueError(f"The median seed needs all seeds {SEEDS}")
    ranked = sorted(runs, key=lambda seed: (-runs[seed].decision_accuracy, -runs[seed].coverage, seed))
    return ranked[len(ranked) // 2]


# --- The decision rule ---

ACCURACY_STEP = 2 / 32
COVERAGE_STEP = 2 / 21
STYLE_MARGIN = 1 / 32
FORBIDDEN_MARGIN = 1 / 17
INSTRUCTION_MARGIN = 1
BENCHMARK_MARGIN = 3


class Condition(BaseModel):
    """One numbered KEEP condition with its numbers."""

    number: int
    reference: float  # (c), or the base model
    candidate: float  # (e), or the adapters
    passed: bool

    @property
    def difference(self) -> float:
        return self.candidate - self.reference


class Verdict(BaseModel):
    """The mechanical result of the decision rule."""

    verdict: Literal["KEEP", "REVISE", "REJECT"]
    conditions: list[Condition]
    revise_partial_keep: bool  # condition 10
    revise_citation_format: bool  # condition 11


def decide(
    b: RunScores,
    c: RunScores,
    d: Sequence[RunScores],
    e: Sequence[RunScores],
    instructions: tuple[int, Sequence[int]],
    benchmark: tuple[int, Sequence[int]],
) -> Verdict:
    """Apply the rule of docs/plan.md. The last two arguments are (base score, adapter scores)."""

    def values(runs: Sequence[RunScores], name: str) -> list[float]:
        return [getattr(run, name) for run in runs]

    def at_least(value: float, limit: float) -> bool:
        return value >= limit - EPSILON

    rows = [  # (reference, candidate, smallest allowed difference)
        (c.decision_accuracy, fmean(values(e, "decision_accuracy")), ACCURACY_STEP),
        (c.coverage, fmean(values(e, "coverage")), COVERAGE_STEP),
        (c.decision_accuracy, min(values(e, "decision_accuracy")), 0),
        (c.coverage, min(values(e, "coverage")), 0),
        (c.faithfulness, fmean(values(e, "faithfulness")), 0),
        (c.style, fmean(values(e, "style")), -STYLE_MARGIN),
    ]
    conditions = [
        Condition(number=number, reference=ref, candidate=cand, passed=at_least(cand - ref, limit))
        for number, (ref, cand, limit) in enumerate(rows, start=1)
    ]
    forbidden = fmean(values(e, "forbidden"))
    conditions.append(
        Condition(
            number=7, reference=c.forbidden, candidate=forbidden,
            passed=at_least(FORBIDDEN_MARGIN, forbidden - c.forbidden),
        )
    )
    for number, (base, adapters), margin in (
        (8, instructions, INSTRUCTION_MARGIN), (9, benchmark, BENCHMARK_MARGIN),
    ):
        mean = fmean(adapters)
        conditions.append(
            Condition(number=number, reference=base, candidate=mean, passed=at_least(mean - base, -margin))
        )

    keep = all(condition.passed for condition in conditions)
    beats = conditions[0].passed and conditions[1].passed
    d_beats_b = at_least(
        fmean(values(d, "decision_accuracy")) - b.decision_accuracy, ACCURACY_STEP
    ) and at_least(fmean(values(d, "coverage")) - b.coverage, COVERAGE_STEP)
    partial = beats and not keep
    format_only = d_beats_b and not beats
    return Verdict(
        verdict="KEEP" if keep else "REVISE" if partial or format_only else "REJECT",
        conditions=conditions,
        revise_partial_keep=partial,
        revise_citation_format=format_only,
    )
