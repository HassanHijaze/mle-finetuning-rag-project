"""The answer path of the six systems, with a fake model and a fake embedder."""

import json
from contextlib import closing

import pytest

from northstar_hybrid.config import TIMEOUT_SECONDS
from northstar_hybrid.datasets import load_training
from northstar_hybrid.generation import Generation
from northstar_hybrid.index import build_index
from northstar_hybrid.prompts import FEW_SHOT_IDS, PromptTemplate, few_shot_examples
from northstar_hybrid.retrieval import GatedRetrieval, Hit, Retriever
from northstar_hybrid.systems import SYSTEMS, AnswerPath, SharedRetrieval, parse_citations, retrieve_once

RAG = ("b", "c", "d", "e", "f")
FIXED = ("c", "e", "f")
QUESTION = "Can I change the address?"
EVIDENCE = {"shipping": "Addresses can change before packing.", "refunds": "Refunds take three days."}


class WordTokenizer:
    """TEST DOUBLE: one token per word, and it remembers the messages it was given."""

    def __init__(self):
        self.messages = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.messages.append(messages)
        return "\n".join(message["content"] for message in messages)

    def __call__(self, text, add_special_tokens):
        return {"input_ids": list(range(len(text.split())))}


class FakeGenerator:
    """TEST DOUBLE: returns a fixed reply instead of running a model."""

    def __init__(self, reply="", seconds=0.1, error=None):
        self.tokenizer = WordTokenizer()
        self.calls = 0
        self._reply, self._seconds, self._error = reply, seconds, error

    def generate(self, prompt):
        self.calls += 1
        if self._error:
            raise self._error
        return Generation(self._reply, len(self._reply.split()), True, self._seconds)


def shared(status="retrieved", evidence=None) -> SharedRetrieval:
    hits = [
        Hit(chunk_id=f"{doc}#0", doc_id=doc, title=doc, position=0, text=text, score=0.9 - rank / 10)
        for rank, (doc, text) in enumerate((evidence or EVIDENCE).items())
    ]
    reason = None if status == "retrieved" else "below_threshold"
    gated = GatedRetrieval(question=QUESTION, status=status, reason=reason, threshold=0.5, hits=hits)
    return SharedRetrieval(gated, seconds=0.5)


@pytest.fixture
def path(project) -> AnswerPath:
    examples = few_shot_examples(load_training(project.training_file))
    return AnswerPath(PromptTemplate.load(project.prompt_file), examples)


def run(path, name, generator, retrieval=None, question=QUESTION):
    system = SYSTEMS[name]
    if system.retrieval and retrieval is None:
        retrieval = shared()
    return path.answer(system, question, generator, retrieval, seed=1 if system.adapter else None)


@pytest.mark.parametrize("name", RAG)
def test_gate_abstains_without_calling_the_model(path, name):
    generator = FakeGenerator("Yes. [shipping]")

    record = run(path, name, generator, shared("abstained"))

    assert generator.calls == 0
    assert (record.status, record.reason) == ("abstained", "below_threshold")
    assert record.final_answer.startswith("The approved material is insufficient")
    assert record.raw_output is None
    assert record.latency_seconds == 0.5


@pytest.mark.parametrize("name", ["a", *RAG])
@pytest.mark.parametrize(
    "reply", ["The material is INSUFFICIENT.", "Escalate for manual\n review. [invented]"]
)
def test_refusal_is_never_fixed_or_rejected(path, name, reply):
    record = run(path, name, FakeGenerator(reply))

    assert (record.status, record.reason) == ("abstained", "model_refused")
    assert record.final_answer == reply
    assert not record.citation_fixed


@pytest.mark.parametrize("name", FIXED)
def test_fix_adds_the_top_source_only_without_a_citation(path, name):
    without = run(path, name, FakeGenerator("Yes, before packing."))
    assert without.status == "answered"
    assert without.final_answer == "Yes, before packing. [shipping]"
    assert without.raw_output == "Yes, before packing."
    assert without.citation_fixed and without.cited_ids == ["shipping"]

    with_citation = run(path, name, FakeGenerator("Three days. [refunds]"))
    assert with_citation.final_answer == "Three days. [refunds]"
    assert with_citation.cited_ids == ["refunds"] and not with_citation.citation_fixed


@pytest.mark.parametrize("name", ["b", "d"])
def test_raw_systems_never_get_the_fix(path, name):
    record = run(path, name, FakeGenerator("Yes, before packing."))

    assert (record.status, record.reason) == ("rejected", "no_citation")
    assert record.final_answer == record.raw_output == "Yes, before packing."
    assert not record.citation_fixed


@pytest.mark.parametrize("name", RAG)
def test_invented_source_is_rejected_even_next_to_a_valid_one(path, name):
    record = run(path, name, FakeGenerator("Yes. [shipping] [pricing]"))

    assert (record.status, record.reason) == ("rejected", "invented_citation")
    assert record.cited_ids == ["shipping", "pricing"]
    assert record.raw_output == "Yes. [shipping] [pricing]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yes. [refunds]", ["refunds"]),
        ("[Refunds] and [refunds]", ["refunds"]),
        ("Yes. [refunds, account-security]", ["refunds", "account-security"]),
        ("See [1].", ["1"]),
        ("Dear [your name here], see [Shipping Policy].", []),
        ("No brackets: refunds", []),
    ],
)
def test_citation_parsing(text, expected):
    assert parse_citations(text) == expected


@pytest.mark.parametrize("name", ["a", *RAG])
def test_failures_are_recorded(path, name):
    empty = run(path, name, FakeGenerator(" \n"))
    assert (empty.status, empty.reason, empty.final_answer) == ("failed", "empty_output", None)

    crash = run(path, name, FakeGenerator(error=RuntimeError("out of memory")))
    assert (crash.status, crash.reason) == ("failed", "exception")
    assert crash.error == "RuntimeError: out of memory"

    slow = run(path, name, FakeGenerator("Yes. [shipping]", seconds=TIMEOUT_SECONDS))
    assert (slow.status, slow.reason) == ("failed", "timeout")
    assert slow.raw_output == "Yes. [shipping]"


def test_all_rag_systems_see_the_same_evidence(path):
    retrieval = shared()
    prompts, records = [], []
    for name in RAG:
        generator = FakeGenerator("Yes. [shipping]")
        records.append(run(path, name, generator, retrieval))
        prompts.append(generator.tokenizer.messages[0])

    assert len({json.dumps([hit.model_dump() for hit in record.hits]) for record in records}) == 1
    assert len({messages[0]["content"] for messages in prompts}) == 1
    assert {messages[-1]["content"] for messages in prompts} == {
        "Evidence:\n[shipping] Addresses can change before packing.\n[refunds] Refunds take three days."
        f"\n\nQuestion: {QUESTION}"
    }


def test_few_shot_prompt_has_exactly_the_three_fixed_examples(path, project):
    generator = FakeGenerator("Yes. [shipping]")
    run(path, "f", generator)
    _, *turns, _ = generator.tokenizer.messages[0]

    examples = {example.id: example for example in load_training(project.training_file)}
    expected = [examples[i] for i in ("train-refund-01", "train-security-02", "train-style-02")]
    assert [turn["role"] for turn in turns] == ["user", "assistant"] * 3
    assert [turn["content"] for turn in turns[1::2]] == [example.answer for example in expected]
    for turn, example in zip(turns[::2], expected, strict=True):
        assert turn["content"] == f"Evidence:\n{example.context}\n\nQuestion: {example.question}"

    part_five = project.prompt_file.read_text(encoding="utf-8").split("## 5. Examples")[1]
    positions = [part_five.index(f"`{example_id}`") for example_id in FEW_SHOT_IDS]
    assert positions == sorted(positions)


def test_base_only_gets_no_evidence(path):
    generator = FakeGenerator("Yes, any time.")
    record = run(path, "a", generator)

    assert generator.tokenizer.messages[0] == [
        {"role": "system", "content": "You are a Northstar support assistant."},
        {"role": "user", "content": QUESTION},
    ]
    assert (record.status, record.hits, record.gate_status) == ("answered", [], None)
    with pytest.raises(ValueError, match="wrong retrieval input"):
        path.answer(SYSTEMS["a"], QUESTION, generator, shared())


def test_prompt_over_its_limit_raises_and_is_recorded_as_failed(path):
    retrieval = shared(evidence={"shipping": "word " * 300})
    generator = FakeGenerator("Yes. [shipping]")

    with pytest.raises(ValueError, match="over the limit of 256"):
        path.build_prompt(SYSTEMS["b"], generator.tokenizer, QUESTION, retrieval.gated)
    record = run(path, "b", generator, retrieval)
    assert (record.status, record.reason, generator.calls) == ("failed", "exception", 0)
    assert "over the limit of 256" in record.error

    assert run(path, "f", generator, retrieval).status == "answered"  # its limit is 640
    longer = shared(evidence={"shipping": "word " * 700})
    assert "over the limit of 640" in run(path, "f", generator, longer).error


def test_adapter_systems_need_a_seed(path):
    with pytest.raises(ValueError, match="wrong seed input"):
        path.answer(SYSTEMS["d"], QUESTION, FakeGenerator("Yes."), shared())


def test_retrieval_runs_through_the_real_index(project, embedder, path):
    question = "Can a delivery address be changed before the warehouse packs the order?"
    with closing(build_index(project, embedder)) as index:
        retrieval = retrieve_once(Retriever(index), question, threshold=0.3)

    record = run(path, "c", FakeGenerator("Yes."), retrieval, question)

    assert record.final_answer == "Yes. [shipping]"
    assert len(record.hits) == 3 and record.latency_seconds >= retrieval.seconds
