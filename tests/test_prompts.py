"""Training and inference use the same prompt."""

import pytest

from northstar_hybrid.datasets import load_training
from northstar_hybrid.prompts import PromptTemplate, encode_prompt, format_evidence
from northstar_hybrid.retrieval import Hit
from northstar_hybrid.training import encode_example


def as_hits(context: str) -> list[Hit]:
    """Turn the context of a training example into retrieval hits."""
    hits = []
    for position, line in enumerate(context.splitlines()):
        source, text = line.removeprefix("[").split("] ", 1)
        hits.append(Hit(chunk_id="", doc_id=source, title="", position=position, text=text, score=1))
    return hits


def test_template_holds_only_the_text_for_the_model(project):
    template = PromptTemplate.load(project.prompt_file)

    assert template.system.splitlines() == [
        "You are a Northstar support assistant.",
        "Answer only from the evidence.",
        "Cite only source IDs from the evidence. If the evidence does not answer the question, "
        "say that the approved material is insufficient and escalate for manual review.",
        "Give the answer, then the next action, then the source ID in square brackets.",
    ]


def test_braces_in_the_text_are_kept(project):
    template = PromptTemplate.load(project.prompt_file)

    assert template.user_message("[a] {question}", "Why {evidence}?") == (
        "Evidence:\n[a] {question}\n\nQuestion: Why {evidence}?"
    )


def test_prompt_file_without_a_part_is_rejected(tmp_path):
    path = tmp_path / "prompt.md"
    path.write_text("## 1. Role\n\n```text\nYou help.\n```\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no text for part"):
        PromptTemplate.load(path)


def test_training_and_inference_serialize_identically(project, tokenizer):
    template = PromptTemplate.load(project.prompt_file)
    for example in load_training(project.training_file):
        # Inference builds its evidence from retrieval hits, training from the context field.
        evidence = format_evidence(as_hits(example.context))
        prompt = encode_prompt(tokenizer, template, evidence, example.question)
        trained = encode_example(tokenizer, template, example, max_tokens=10_000).input_ids

        assert trained[: len(prompt)] == prompt
        assert trained[-1] == tokenizer.eos_token_id

        messages = [
            {"role": "system", "content": template.system},
            {"role": "user", "content": template.user_message(evidence, example.question)},
            {"role": "assistant", "content": example.answer},
        ]
        full_chat = tokenizer.apply_chat_template(messages, tokenize=False)
        assert tokenizer.decode(trained) == full_chat.removesuffix("\n")
