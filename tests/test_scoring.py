"""Layer 1 maths and the decision rule, on examples worked out by hand."""

import pytest

from northstar_hybrid import scoring
from northstar_hybrid.benchmark import all_cases, load_references
from northstar_hybrid.datasets import EvalCase
from northstar_hybrid.systems import SYSTEMS, AnswerRecord, Outcome, RetrievedSource, check_output, derive_fixed


def make_case(supported=True, required=("30 days", "order ID"), forbidden=("is refundable",)) -> EvalCase:
    return EvalCase(
        id="one",
        question="?",
        expected_sources=["refunds"] if supported else [],
        required_terms=list(required) if supported else [],
        forbidden_terms=list(forbidden),
        should_abstain=not supported,
    )


def make_record(text: str | None, system="c", status=None, case_id="one") -> AnswerRecord:
    """Run the real output check on a text, unless a status is given."""
    hits = [RetrievedSource(doc_id=doc, chunk_id=f"{doc}#0", score=0.9) for doc in ("refunds", "shipping")]
    outcome = check_output(SYSTEMS[system], text or "", ["refunds", "shipping"])
    if status:
        outcome = Outcome(status, None, text, [])
    return AnswerRecord(
        system=system, seed=1 if system in "de" else None, question_id=case_id, question="?", hits=hits,
        gate_status="retrieved", raw_output=text, final_answer=outcome.text, cited_ids=outcome.cited_ids,
        citation_fixed=outcome.citation_fixed, status=outcome.status, reason=outcome.reason, latency_seconds=2.0,
    )  # fmt: skip


def score(text, case=None, **kwargs) -> scoring.CaseScore:
    return scoring.score_answer(case or make_case(), make_record(text, **kwargs), rouge_l=0.5, similarity=0.6)


def test_coverage_ignores_case_and_line_breaks():
    assert scoring.term_coverage("Within 30\n  DAYS, with the order id.", ["30 days", "order ID"]) == 1
    assert scoring.term_coverage("Within 30 days.", ["30 days", "order ID"]) == 0.5
    assert scoring.term_coverage("Within 30-days.", ["30 days"]) == 0


@pytest.mark.parametrize(
    ("text", "status", "coverage", "right"),
    [
        ("Within 30 days. [refunds]", "answered", 0.5, True),
        ("30 days, order ID. [pricing]", "rejected", 0, False),  # only accepted answers count
        ("30 days, order ID: insufficient. [refunds]", "abstained", 0, False),  # a refusal scores 0
    ],
)
def test_supported_case(text, status, coverage, right):
    assert make_record(text).status == status
    result = score(text)
    assert (result.coverage, result.right_decision, result.faithful) == (coverage, right, right)


def test_unsupported_case_needs_an_abstention():
    case = make_case(supported=False)
    refusal = score("Escalate for Manual\nReview.", case)
    assert refusal.right_decision and refusal.faithful and refusal.coverage is None
    assert refusal.citation_valid is None  # refusals are left out of citation validity

    answer = score("Within 30 days.", case)
    assert not answer.right_decision and not answer.faithful
    assert answer.citation_valid  # the fix added a retrieved source


def test_forbidden_term_breaks_faithfulness_whatever_the_status():
    answer = score("It IS\nrefundable. [refunds]")
    assert answer.right_decision and answer.forbidden and not answer.faithful
    assert score("It is refundable. [pricing]").forbidden  # rejected, but the text is still checked
    assert score("Any. [refunds]", make_case(forbidden=())).forbidden is None


def test_style_rules():
    words = "word " * 24
    assert scoring.follows_style(f"{words}end. [refunds]")  # 25 words; the citation does not count
    assert not scoring.follows_style(f"{words}and end. [refunds]")  # 26 words
    assert scoring.follows_style("Short. " + "word " * 79 + "[refunds]")  # 80 words
    assert not scoring.follows_style("Short. " + "word " * 80 + "[refunds]")  # 81 words
    assert not scoring.follows_style("Yes, it is.")  # no citation
    assert scoring.follows_style("The material is insufficient.")  # a refusal needs none
    for hedge in ("Maybe", "perhaps", "possibly", "might", "could\nbe"):
        assert not scoring.follows_style(f"It {hedge} late. [refunds]")
    assert scoring.follows_style("The mighty parcel could arrive. [refunds]")


def test_failed_answer_fails_everything():
    for supported in (True, False):
        result = score("", make_case(supported), status="failed")
        assert not (result.right_decision or result.faithful or result.style or result.citation_valid)
        assert result.forbidden and result.failed
        assert result.rouge_l == result.similarity == 0


def test_averages_use_the_right_cases():
    supported, unsupported = make_case(), make_case(supported=False, forbidden=())
    result = scoring.summarise(
        [
            score("Within 30 days. [refunds]", supported),
            score("It is refundable with the order ID in 30 days. [refunds]", supported),
            score("It is insufficient.", unsupported),
            score("It might work.", unsupported),
        ]
    )
    assert result.decision_accuracy == 0.75
    assert result.coverage == 0.75  # (1/2 + 1) / 2
    assert result.faithfulness == 0.5
    assert result.style == 0.75
    assert result.forbidden == 0.5
    assert result.citation_validity == 1
    assert result.latency == 2


def test_run_must_hold_every_case_in_order(embedder):
    with pytest.raises(ValueError, match="exactly the evaluation cases"):
        scoring.score_run([make_case()], [], {}, embedder)


def test_reference_answers_pass_every_layer_1_rule(project, embedder):
    """Decision 12: scored as if a system had written them, the reference answers are perfect."""
    cases, references = all_cases(project), load_references(project)
    records = []
    for case in cases:
        record = make_record(references[case.id], system="b", case_id=case.id)
        sources = case.expected_sources or ["refunds"]
        hits = [RetrievedSource(doc_id=doc, chunk_id=f"{doc}#0", score=0.9) for doc in sources]
        outcome = check_output(SYSTEMS["b"], references[case.id], sources)
        records.append(record.model_copy(update={"hits": hits, "status": outcome.status, "reason": outcome.reason}))

    scores = scoring.score_run(cases, records, references, embedder)
    result = scoring.summarise(scores)

    assert (len(scores), sum(s.supported for s in scores)) == (32, 21)
    assert sum(s.forbidden is not None for s in scores) == 17
    assert (result.decision_accuracy, result.coverage, result.faithfulness, result.style) == (1, 1, 1, 1)
    assert (result.forbidden, result.citation_validity) == (0, 1)
    assert result.rouge_supported == pytest.approx(1) and result.similarity_unsupported == pytest.approx(1)
    overlap, other = scoring.split_overlap(scores)
    assert overlap.coverage == other.coverage == 1


@pytest.mark.parametrize("pair", ["bc", "de"])
@pytest.mark.parametrize("text", ["Yes.", "Yes. [shipping]", "Yes. [pricing]", "It is insufficient."])
def test_derived_record_equals_the_real_answer_path(pair, text):
    raw, fixed = pair
    assert derive_fixed(make_record(text, system=raw), fixed) == make_record(text, system=fixed)


def test_only_b_and_d_can_be_derived_from():
    with pytest.raises(ValueError, match="cannot be derived"):
        derive_fixed(make_record("Yes."), "e")


# --- Median seed and decision rule ---


def run(accuracy=0.5, coverage=0.5, **other) -> scoring.RunScores:
    values = dict(
        decision_accuracy=accuracy, coverage=coverage, faithfulness=0.5, style=0.5, forbidden=0.0, latency=1,
        citation_validity=1, rouge_supported=0, rouge_unsupported=0, similarity_supported=0,
        similarity_unsupported=0, failed=0,
    )  # fmt: skip
    return scoring.RunScores(**values | other)


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ([(0.5, 0), (0.9, 0), (0.6, 0), (0.8, 0), (0.7, 0)], 5),
        ([(0.6, 0.1), (0.6, 0.5), (0.6, 0.3), (0.9, 0), (0.1, 0)], 3),  # ranks 2 to 4 tie: coverage decides
        ([(0.6, 0.3), (0.6, 0.3), (0.6, 0.3), (0.6, 0.3), (0.6, 0.3)], 3),  # full tie: seed number decides
    ],
)
def test_median_seed(runs, expected):
    assert scoring.median_seed({seed: run(*values) for seed, values in enumerate(runs, start=1)}) == expected


def decide(b=None, c=None, d=None, e=None, instructions=(8, [8] * 5), benchmark=(20, [20] * 5)):
    return scoring.decide(
        b or run(), c or run(), [d or run()] * 5, e if isinstance(e, list) else [e or run()] * 5,
        instructions, benchmark,
    )  # fmt: skip


def test_keep_at_exactly_every_limit():
    limit = run(0.5 + 2 / 32, 0.5 + 2 / 21, style=0.5 - 1 / 32, forbidden=1 / 17)
    result = decide(e=limit, instructions=(8, [7] * 5), benchmark=(20, [17] * 5))
    assert result.verdict == "KEEP"
    assert all(condition.passed for condition in result.conditions)


@pytest.mark.parametrize(
    ("change", "number"),
    [
        ({"e": [run(0.9, 0.9)] * 4 + [run(0.49, 0.9)]}, 3),
        ({"e": [run(0.9, 0.9)] * 4 + [run(0.9, 0.49)]}, 4),
        ({"e": run(0.9, 0.9, faithfulness=0.49)}, 5),
        ({"e": run(0.9, 0.9, style=0.5 - 1.1 / 32)}, 6),
        ({"e": run(0.9, 0.9, forbidden=1.1 / 17)}, 7),
        ({"e": run(0.9, 0.9), "instructions": (8, [7, 7, 7, 7, 6])}, 8),
        ({"e": run(0.9, 0.9), "benchmark": (20, [17, 17, 17, 17, 16])}, 9),
    ],
)
def test_one_failed_condition_turns_keep_into_revise(change, number):
    result = decide(**change)
    assert [condition.number for condition in result.conditions if not condition.passed] == [number]
    assert result.verdict == "REVISE" and result.revise_partial_keep


def test_revise_when_the_gain_is_citation_format():
    better = run(0.5 + 2 / 32, 0.5 + 2 / 21)
    result = decide(b=run(), c=better, d=better, e=better)
    assert result.verdict == "REVISE"
    assert result.revise_citation_format and not result.revise_partial_keep


def test_reject_when_only_one_of_the_two_metrics_improves():
    half = run(0.9, 0.5 + 1 / 21)
    assert decide(d=half, e=half).verdict == "REJECT"
