"""The six compared systems and the answer path they share (docs/plan.md, decision 32)."""

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from .config import FEW_SHOT_PROMPT_LIMIT, PROMPT_LIMIT, TIMEOUT_SECONDS
from .datasets import TrainingExample, normalise
from .generation import Generation
from .prompts import PromptTemplate, check_length, encode_base_prompt, encode_prompt, format_evidence
from .retrieval import GatedRetrieval, Retriever

SystemName = Literal["a", "b", "c", "d", "e", "f"]
Status = Literal["answered", "abstained", "rejected", "failed"]
Reason = Literal[
    "below_threshold",
    "model_refused",
    "invented_citation",
    "no_citation",
    "exception",
    "empty_output",
    "timeout",
]

REFUSAL_PHRASES = ("insufficient", "manual review")
CITATION = re.compile(r"\[\s*([\w#-]+(?:\s*[,;]\s*[\w#-]+)*)\s*\]")


@dataclass(frozen=True)
class System:
    """What makes one system different from the others."""

    name: SystemName
    title: str
    retrieval: bool = True
    adapter: bool = False
    few_shot: bool = False
    citation_fix: bool = False

    @property
    def prompt_limit(self) -> int:
        return FEW_SHOT_PROMPT_LIMIT if self.few_shot else PROMPT_LIMIT


SYSTEMS: dict[SystemName, System] = {
    "a": System("a", "base-only", retrieval=False),
    "b": System("b", "baseline RAG"),
    "c": System("c", "format-fixed baseline RAG", citation_fix=True),
    "d": System("d", "hybrid RAG + LoRA", adapter=True),
    "e": System("e", "format-fixed hybrid", adapter=True, citation_fix=True),
    "f": System("f", "few-shot RAG", few_shot=True, citation_fix=True),
}


class Generator(Protocol):
    """A model that continues an encoded prompt."""

    tokenizer: Any

    def generate(self, prompt: list[int]) -> Generation: ...


class RetrievedSource(BaseModel):
    """The part of a hit that is kept in the answer record."""

    doc_id: str
    chunk_id: str
    score: float


class AnswerRecord(BaseModel):
    """Everything that happened for one question in one system."""

    model_config = ConfigDict(extra="forbid")

    system: SystemName
    seed: int | None
    question_id: str | None
    question: str
    hits: list[RetrievedSource] = []
    gate_status: Literal["retrieved", "abstained"] | None = None
    raw_output: str | None = None
    # The text after the citation fix. Only an "answered" or "abstained" text may be shown to a user.
    final_answer: str | None = None
    cited_ids: list[str] = []
    citation_fixed: bool = False
    status: Status
    reason: Reason | None = None
    error: str | None = None
    latency_seconds: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class SharedRetrieval:
    """One retrieval result, passed unchanged to every RAG system."""

    gated: GatedRetrieval
    seconds: float


def retrieve_once(retriever: Retriever, question: str, threshold: float) -> SharedRetrieval:
    """Retrieve the evidence for a question and measure the time."""
    start = time.perf_counter()
    gated = retriever.retrieve_gated(question, threshold)
    return SharedRetrieval(gated, time.perf_counter() - start)


def is_refusal(text: str) -> bool:
    """Apply the refusal rule of decision 6."""
    return any(phrase in normalise(text) for phrase in REFUSAL_PHRASES)


def parse_citations(text: str) -> list[str]:
    """Return the cited IDs in order, lower-case and without repeats (decision 33)."""
    ids = [item.lower() for group in CITATION.findall(text) for item in re.split(r"\s*[,;]\s*", group)]
    return list(dict.fromkeys(ids))


@dataclass(frozen=True)
class Outcome:
    """The result of checking one model output."""

    status: Status
    reason: Reason | None
    text: str
    cited_ids: list[str]
    citation_fixed: bool = False


def check_output(system: System, text: str, retrieved_ids: Sequence[str]) -> Outcome:
    """Check for a refusal, read the citations, fix them if the system allows it, and validate."""
    cited = parse_citations(text)
    if is_refusal(text):
        return Outcome("abstained", "model_refused", text, cited)
    if not system.retrieval:
        return Outcome("answered", None, text, cited)

    fixed = system.citation_fix and not cited
    if fixed:
        cited = [retrieved_ids[0]]
        text = f"{text} [{retrieved_ids[0]}]"
    if any(doc_id not in retrieved_ids for doc_id in cited):
        return Outcome("rejected", "invented_citation", text, cited)
    if not cited:
        return Outcome("rejected", "no_citation", text, cited)
    return Outcome("answered", None, text, cited, fixed)


def derive_fixed(record: AnswerRecord, name: SystemName) -> AnswerRecord:
    """Turn a record of (b) or (d) into one of (c) or (e): same raw output, plus the citation fix."""
    if (record.system, name) not in {("b", "c"), ("d", "e")}:
        raise ValueError(f"System ({name}) cannot be derived from ({record.system})")
    if record.status == "failed" or record.reason == "below_threshold":
        return record.model_copy(update={"system": name})
    outcome = check_output(SYSTEMS[name], record.raw_output.strip(), [hit.doc_id for hit in record.hits])
    return record.model_copy(
        update={
            "system": name,
            "final_answer": outcome.text,
            "cited_ids": outcome.cited_ids,
            "citation_fixed": outcome.citation_fixed,
            "status": outcome.status,
            "reason": outcome.reason,
        }
    )


class AnswerPath:
    """Answers questions with any of the systems."""

    def __init__(self, template: PromptTemplate, examples: Sequence[TrainingExample]) -> None:
        self._template = template
        self._examples = examples  # the three fixed examples of system (f)

    def build_prompt(self, system: System, tokenizer: Any, question: str, gated: GatedRetrieval | None) -> list[int]:
        """Encode the prompt of a system. A prompt over the limit raises an error."""
        if gated is None:
            prompt = encode_base_prompt(tokenizer, self._template, question)
        else:
            evidence = format_evidence(gated.evidence)
            examples = self._examples if system.few_shot else ()
            prompt = encode_prompt(tokenizer, self._template, evidence, question, examples)
        check_length(len(prompt), system.prompt_limit, f"The prompt of system ({system.name})")
        return prompt

    def answer(
        self,
        system: System,
        question: str,
        generator: Generator,
        retrieval: SharedRetrieval | None = None,
        seed: int | None = None,
        question_id: str | None = None,
    ) -> AnswerRecord:
        """Run one system on one question. A failure is recorded and never replaced."""
        if system.retrieval != (retrieval is not None):
            raise ValueError(f"System ({system.name}) got the wrong retrieval input")
        if system.adapter != (seed is not None):
            raise ValueError(f"System ({system.name}) got the wrong seed input")

        gated = retrieval.gated if retrieval else None
        hits = gated.hits if gated else []
        record: dict[str, Any] = {
            "system": system.name,
            "seed": seed,
            "question_id": question_id,
            "question": question,
            "hits": [RetrievedSource(doc_id=h.doc_id, chunk_id=h.chunk_id, score=h.score) for h in hits],
            "gate_status": gated.status if gated else None,
        }
        retrieval_seconds = retrieval.seconds if retrieval else 0.0

        if gated and gated.status == "abstained":
            return AnswerRecord(
                **record,
                final_answer=self._template.refusal,
                status="abstained",
                reason="below_threshold",
                latency_seconds=retrieval_seconds,
            )

        start = time.perf_counter()
        try:
            prompt = self.build_prompt(system, generator.tokenizer, question, gated)
            record["prompt_tokens"] = len(prompt)
            generation = generator.generate(prompt)
        except Exception as error:  # any crash counts against the system (decision 17)
            return AnswerRecord(
                **record,
                status="failed",
                reason="exception",
                error=f"{type(error).__name__}: {error}",
                latency_seconds=retrieval_seconds + time.perf_counter() - start,
            )
        record |= {
            "raw_output": generation.text,
            "output_tokens": generation.output_tokens,
            "latency_seconds": retrieval_seconds + time.perf_counter() - start,
        }

        if generation.seconds >= TIMEOUT_SECONDS:
            return AnswerRecord(**record, status="failed", reason="timeout")
        text = generation.text.strip()
        if not text:
            return AnswerRecord(**record, status="failed", reason="empty_output")

        outcome = check_output(system, text, [hit.doc_id for hit in hits])
        return AnswerRecord(
            **record,
            final_answer=outcome.text,
            cited_ids=outcome.cited_ids,
            citation_fixed=outcome.citation_fixed,
            status=outcome.status,
            reason=outcome.reason,
        )
