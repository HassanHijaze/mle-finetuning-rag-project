"""Data validation catches broken records and changed files."""

import json

import pytest
from pydantic import ValidationError

from northstar_hybrid import datasets
from northstar_hybrid.datasets import EvalCase, TrainingExample

SOURCES = {"refunds": "Tickets are refundable until 24\nhours before the start."}


def example(**changes) -> TrainingExample:
    fields = {
        "id": "train-1",
        "reference_ids": ["refunds"],
        "context": "[refunds] Refunds take three days.",
        "question": "How long does a refund take?",
        "answer": "It takes three days. [refunds]",
    }
    return TrainingExample(**(fields | changes))


def case(**changes) -> EvalCase:
    fields = {
        "id": "case-1",
        "question": "Can I get a refund?",
        "expected_sources": ["refunds"],
        "required_terms": ["24 hours"],
        "forbidden_terms": [],
        "should_abstain": False,
    }
    return EvalCase(**(fields | changes))


def test_supplied_data_passes(project, embedder):
    report = datasets.validate_data(project, embedder)

    assert report.passed, report.errors
    assert report.counts["cases"] + report.counts["stress_cases"] == report.counts["reference_answers"] == 32
    assert set(report.context_copies) == datasets.KNOWN_CONTEXT_COPIES


def test_unknown_source_id_is_an_error():
    assert datasets.check_training([example(reference_ids=["pricing"])], SOURCES) == [
        "train-1: unknown source ID 'pricing'"
    ]
    errors, _ = datasets.check_cases([case(expected_sources=["refunds", "pricing"])], SOURCES)
    assert errors == ["case-1: unknown source ID 'pricing'"]


def test_duplicate_ids_are_an_error():
    assert datasets.check_training([example(), example()], SOURCES) == ["train-1: ID is used 2 times"]
    assert datasets.check_cases([case(), case()], SOURCES)[0] == ["case-1: ID is used 2 times"]


def test_id_shared_by_both_case_files_fails_validation(project, embedder):
    path = project.evaluation / "stress.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows[0]["id"] = "eval-pause"
    path.write_text(json.dumps(rows), encoding="utf-8")

    assert "eval-pause: ID is used 2 times" in datasets.validate_data(project, embedder).errors


def test_missing_and_extra_reference_answers_are_errors():
    errors = datasets.check_references({"other": "An answer."}, [case()])

    assert errors == ["case-1: reference answer is missing", "other: reference answer has no case"]


def test_required_term_must_be_in_the_source():
    errors, issues = datasets.check_cases([case()], SOURCES)
    assert errors == []
    assert issues == ["case-1: required term '24 hours' is split by a line break in its source"]

    errors, _ = datasets.check_cases([case(required_terms=["48 hours"])], SOURCES)
    assert errors == ["case-1: required term '48 hours' is not in its expected source"]


def test_training_text_in_the_evaluation_data_is_an_error():
    errors = datasets.check_separation(
        [example()],
        [case(question="how long does a  refund take?")],
        {"case-1": "It takes three days."},
    )

    assert errors == [
        "case-1: question is identical to train-1",
        "case-1: reference answer is identical to the answer of train-1",
    ]


def test_answer_copied_from_context_is_found():
    copied = example(id="train-2", answer="Refunds take three days. [refunds]")

    assert datasets.context_copies([example(), copied]) == ["train-2"]


@pytest.mark.parametrize("changes", [{"answer": " "}, {"reference_ids": []}, {"unknown_field": 1}])
def test_incomplete_training_record_is_rejected(changes):
    with pytest.raises(ValidationError):
        example(**changes)


def test_contradictory_case_labels_are_rejected():
    with pytest.raises(ValidationError, match="unsupported case"):
        case(should_abstain=True)


@pytest.mark.parametrize("name", datasets.FROZEN_FILES)
def test_changed_frozen_file_fails(project, embedder, name):
    with (project.root / name).open("a", encoding="utf-8") as file:
        file.write("\n")

    report = datasets.validate_data(project, embedder)

    assert not report.passed
    assert any(error.startswith(f"{name}: SHA-256 does not match") for error in report.errors)


def test_hash_ignores_windows_line_endings(tmp_path):
    unix, windows = tmp_path / "unix", tmp_path / "windows"
    unix.write_bytes(b"a\nb\n")
    windows.write_bytes(b"a\r\nb\r\n")

    assert datasets.sha256_lf(unix) == datasets.sha256_lf(windows)
