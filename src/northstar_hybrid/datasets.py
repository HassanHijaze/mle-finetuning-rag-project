"""Load and validate the training, evaluation and reference files. Nothing here edits them."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from .config import Settings
from .index import Embedder

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# Frozen file -> the decision entry that records its SHA-256.
FROZEN_FILES = {
    "data/evaluation/stress.json": 2,
    "data/evaluation/reference_answers.json": 12,
    "prompts/answer_prompt_v1.md": 18,
}

# The three near-duplicate pairs named in docs/plan.md: evaluation case -> training example.
KNOWN_OVERLAPS = {
    "eval-standard-shipping": "train-shipping-01",
    "eval-annual-refund": "train-subscription-02",
    "eval-log-secrets": "train-incident-02",
}

KNOWN_CONTEXT_COPIES = {"train-refund-03", "train-shipping-01", "train-shipping-02", "train-style-03"}

NEAR_DUPLICATES_SHOWN = 10


class TrainingExample(BaseModel):
    """One supervised example for LoRA training."""

    model_config = ConfigDict(extra="forbid")

    id: Text
    reference_ids: list[Text] = Field(min_length=1)
    context: Text
    question: Text
    answer: Text


class EvalCase(BaseModel):
    """One labelled question from cases.json or stress.json."""

    model_config = ConfigDict(extra="forbid")

    id: Text
    question: Text
    expected_sources: list[Text]
    required_terms: list[Text]
    forbidden_terms: list[Text]
    should_abstain: bool
    nearest_existing: str | None = None  # comment field, only used in stress.json

    @model_validator(mode="after")
    def labels_agree(self) -> "EvalCase":
        if self.should_abstain and (self.expected_sources or self.required_terms):
            raise ValueError("an unsupported case must not have expected sources or required terms")
        if not self.should_abstain and not (self.expected_sources and self.required_terms):
            raise ValueError("a supported case needs expected sources and required terms")
        return self


class NearDuplicate(BaseModel):
    """An evaluation text and the training text closest to it."""

    case_id: str
    training_id: str
    similarity: float


class ValidationReport(BaseModel):
    """Result of all checks. Errors fail the run; issues are known or minor and only reported."""

    passed: bool
    counts: dict[str, int]
    errors: list[str]
    issues: list[str]
    sha256: dict[str, str]
    context_copies: list[str]
    known_overlaps: list[NearDuplicate]
    nearest_questions: list[NearDuplicate]
    nearest_answers: list[NearDuplicate]


def normalise(text: str) -> str:
    """Lower-case and collapse all whitespace, as defined in docs/plan.md."""
    return " ".join(text.lower().split())


def without_citations(text: str) -> str:
    """Remove [source-id] markers."""
    return re.sub(r"\s*\[[\w-]+\]", "", text)


def load_training(path: Path) -> list[TrainingExample]:
    """Load the JSONL training examples."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [TrainingExample.model_validate_json(line) for line in lines if line.strip()]


def load_cases(path: Path) -> list[EvalCase]:
    """Load cases.json or stress.json."""
    return [EvalCase.model_validate(row) for row in json.loads(path.read_text(encoding="utf-8"))]


def sha256_lf(path: Path) -> str:
    """Hash a file with LF line endings, so Windows and Linux checkouts agree."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def recorded_sha256(log: str, decision: int) -> str:
    """Read the SHA-256 recorded in one numbered entry of the decisions log."""
    match = re.search(rf"^## {decision}\. .*?(?=^## \d+\. |\Z)", log, re.MULTILINE | re.DOTALL)
    hashes = re.findall(r"`([0-9a-f]{64})`", match.group(0)) if match else []
    if len(hashes) != 1:
        raise ValueError(f"decision {decision} must record exactly one SHA-256, found {len(hashes)}")
    return hashes[0]


def check_hashes(root: Path, log: str) -> tuple[dict[str, str], list[str]]:
    """Compare each frozen file with the hash in the decisions log."""
    hashes, errors = {}, []
    for name, decision in FROZEN_FILES.items():
        hashes[name] = sha256_lf(root / name)
        try:
            if hashes[name] != recorded_sha256(log, decision):
                errors.append(f"{name}: SHA-256 does not match decision {decision}")
        except ValueError as error:
            errors.append(f"{name}: {error}")
    return hashes, errors


def check_training(examples: list[TrainingExample], sources: dict[str, str]) -> list[str]:
    """Check unique IDs and that every cited source exists."""
    errors = duplicate_ids([example.id for example in examples])
    for example in examples:
        for source in example.reference_ids:
            if source not in sources:
                errors.append(f"{example.id}: unknown source ID '{source}'")
    return errors


def check_cases(cases: list[EvalCase], sources: dict[str, str]) -> tuple[list[str], list[str]]:
    """Check unique IDs, known sources and that required terms appear in an expected source."""
    errors, issues = duplicate_ids([case.id for case in cases]), []
    for case in cases:
        unknown = [source for source in case.expected_sources if source not in sources]
        errors += [f"{case.id}: unknown source ID '{source}'" for source in unknown]
        texts = [sources[source] for source in case.expected_sources if source in sources]
        for term in case.required_terms:
            if not any(normalise(term) in normalise(text) for text in texts):
                errors.append(f"{case.id}: required term '{term}' is not in its expected source")
            elif not any(term.lower() in text.lower() for text in texts):
                issues.append(f"{case.id}: required term '{term}' is split by a line break in its source")
    return errors, issues


def check_references(answers: dict[str, str], cases: list[EvalCase]) -> list[str]:
    """Check that the reference answers cover exactly the evaluation cases."""
    case_ids = {case.id for case in cases}
    errors = [f"{case_id}: reference answer is missing" for case_id in sorted(case_ids - answers.keys())]
    errors += [f"{case_id}: reference answer has no case" for case_id in sorted(answers.keys() - case_ids)]
    errors += [f"{case_id}: reference answer is empty" for case_id, text in answers.items() if not text.strip()]
    return errors


def check_separation(
    examples: list[TrainingExample], cases: list[EvalCase], answers: dict[str, str]
) -> list[str]:
    """Check that no evaluation question or reference answer appears in the training data."""
    questions = {normalise(example.question): example.id for example in examples}
    replies = {normalise(without_citations(example.answer)): example.id for example in examples}
    errors = []
    for case in cases:
        if match := questions.get(normalise(case.question)):
            errors.append(f"{case.id}: question is identical to {match}")
        if match := replies.get(normalise(without_citations(answers.get(case.id, "")))):
            errors.append(f"{case.id}: reference answer is identical to the answer of {match}")
    return errors


def context_copies(examples: list[TrainingExample]) -> list[str]:
    """Return the examples whose answer, without citation, is copied from their own context."""
    return [
        example.id
        for example in examples
        if normalise(without_citations(example.answer)) in normalise(example.context)
    ]


def nearest_training(
    texts: dict[str, str], training: dict[str, str], embedder: Embedder
) -> list[NearDuplicate]:
    """Find the closest training text for each evaluation text, most similar first."""
    training_ids = list(training)
    scores = embedder.encode(list(texts.values())) @ embedder.encode(list(training.values())).T
    nearest = [
        NearDuplicate(
            case_id=case_id,
            training_id=training_ids[int(row.argmax())],
            similarity=round(float(row.max()), 4),
        )
        for case_id, row in zip(texts, scores, strict=True)
    ]
    return sorted(nearest, key=lambda pair: -pair.similarity)


def duplicate_ids(ids: list[str]) -> list[str]:
    """Return one error for each ID that is used more than once."""
    return [f"{item}: ID is used {count} times" for item, count in Counter(ids).items() if count > 1]


def validate_data(settings: Settings, embedder: Embedder) -> ValidationReport:
    """Run every data check and collect the results."""
    sources = {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(settings.knowledge_base.glob("*.md"))
    }
    try:
        examples = load_training(settings.training_file)
        case_set = load_cases(settings.evaluation / "cases.json")
        stress_set = load_cases(settings.evaluation / "stress.json")
    except ValidationError as error:
        raise ValueError(f"A data file has an invalid record:\n{error}") from error
    reference_file = settings.evaluation / "reference_answers.json"
    answers: dict[str, str] = json.loads(reference_file.read_text(encoding="utf-8"))
    cases = case_set + stress_set

    hashes, errors = check_hashes(settings.root, settings.decisions_log.read_text(encoding="utf-8"))
    errors += check_training(examples, sources)
    case_errors, issues = check_cases(cases, sources)
    errors += case_errors
    errors += check_references(answers, cases)
    errors += check_separation(examples, cases, answers)

    copies = context_copies(examples)
    issues += [f"{example_id}: answer is copied from its own context" for example_id in copies]
    if set(copies) != KNOWN_CONTEXT_COPIES:
        errors.append(f"context copies differ from the plan: {sorted(set(copies) ^ KNOWN_CONTEXT_COPIES)}")

    questions = nearest_training(
        {case.id: case.question for case in cases},
        {example.id: example.question for example in examples},
        embedder,
    )
    supported = {case.id for case in cases if not case.should_abstain}
    replies = nearest_training(
        {case_id: without_citations(text) for case_id, text in answers.items() if case_id in supported},
        {example.id: without_citations(example.answer) for example in examples},
        embedder,
    )
    overlaps = [pair for pair in questions if pair.case_id in KNOWN_OVERLAPS]
    for pair in overlaps:
        issues.append(f"{pair.case_id}: near-duplicate of {pair.training_id} ({pair.similarity:.2f})")
        if pair.training_id != KNOWN_OVERLAPS[pair.case_id]:
            errors.append(f"{pair.case_id}: nearest example is not {KNOWN_OVERLAPS[pair.case_id]}")

    return ValidationReport(
        passed=not errors,
        counts={
            "policy_files": len(sources),
            "training_examples": len(examples),
            "cases": len(case_set),
            "stress_cases": len(stress_set),
            "supported": len(supported),
            "unsupported": len(cases) - len(supported),
            "reference_answers": len(answers),
        },
        errors=errors,
        issues=issues,
        sha256=hashes,
        context_copies=copies,
        known_overlaps=overlaps,
        nearest_questions=questions[:NEAR_DUPLICATES_SHOWN],
        nearest_answers=replies[:NEAR_DUPLICATES_SHOWN],
    )
