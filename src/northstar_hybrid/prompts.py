"""Build the prompt for training and inference from the one versioned prompt file."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .datasets import TrainingExample
from .retrieval import Hit

SYSTEM_PARTS = (1, 2, 4, 6)
CONTEXT_PART = 3

# Part 5 of the prompt file: the worked examples of system (f), in this order.
FEW_SHOT_IDS = ("train-refund-01", "train-security-02", "train-style-02")


@dataclass(frozen=True)
class PromptTemplate:
    """The text of prompts/answer_prompt_v1.md that is sent to the model."""

    role: str
    system: str
    context: str
    refusal: str

    @classmethod
    def load(cls, path: Path) -> "PromptTemplate":
        """Read the code block of each numbered part."""
        text = path.read_text(encoding="utf-8")
        parts: dict[int, str] = {}
        for section in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
            match = re.match(r"(\d+)\. .*?^```text\n(.*?)\n```", section, re.MULTILINE | re.DOTALL)
            if match:
                parts[int(match.group(1))] = match.group(2)
        missing = [part for part in (*SYSTEM_PARTS, CONTEXT_PART) if part not in parts]
        if missing:
            raise ValueError(f"{path.name} has no text for part {missing}")
        refusal = re.search(r"^## Fixed refusal text\n.*?^```text\n(.*?)\n```", text, re.MULTILINE | re.DOTALL)
        if not refusal:
            raise ValueError(f"{path.name} has no fixed refusal text")
        return cls(
            role=parts[1],
            system="\n".join(parts[part] for part in SYSTEM_PARTS),
            context=parts[CONTEXT_PART],
            refusal=refusal.group(1),
        )

    def user_message(self, evidence: str, question: str) -> str:
        """Fill in part 3 in one pass, so braces in the evidence or question stay as they are."""
        values = {"evidence": evidence, "question": question}
        return re.sub(r"\{(evidence|question)\}", lambda match: values[match.group(1)], self.context)


def format_evidence(hits: Sequence[Hit]) -> str:
    """Write one "[source-id] text" line per chunk, like the context of a training example."""
    return "\n".join(f"[{hit.doc_id}] {hit.text}" for hit in hits)


def few_shot_examples(examples: Sequence[TrainingExample]) -> list[TrainingExample]:
    """Pick the three fixed examples of system (f), in the order of the prompt file."""
    by_id = {example.id: example for example in examples}
    return [by_id[example_id] for example_id in FEW_SHOT_IDS]


def encode_prompt(
    tokenizer: Any,
    template: PromptTemplate,
    evidence: str,
    question: str,
    examples: Sequence[TrainingExample] = (),
) -> list[int]:
    """Return the prompt tokens, up to the point where the model writes the answer."""
    messages = [{"role": "system", "content": template.system}]
    for example in examples:
        messages.append({"role": "user", "content": template.user_message(example.context, example.question)})
        messages.append({"role": "assistant", "content": example.answer})
    messages.append({"role": "user", "content": template.user_message(evidence, question)})
    return _encode_messages(tokenizer, messages)


def encode_base_prompt(tokenizer: Any, template: PromptTemplate, question: str) -> list[int]:
    """Return the prompt of system (a): the role line and the question, without evidence."""
    messages = [{"role": "system", "content": template.role}, {"role": "user", "content": question}]
    return _encode_messages(tokenizer, messages)


def encode_instruction(tokenizer: Any, instruction: str) -> list[int]:
    """Return the prompt of the regression check: the instruction alone, as the user message."""
    return _encode_messages(tokenizer, [{"role": "user", "content": instruction}])


def _encode_messages(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode_answer(tokenizer: Any, answer: str) -> list[int]:
    """Return the answer tokens, closed by the end token."""
    return [*tokenizer(answer, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id]


def check_length(tokens: int, limit: int, name: str) -> None:
    """Refuse text over the limit. Nothing is ever cut."""
    if tokens > limit:
        raise ValueError(f"{name} has {tokens} tokens, over the limit of {limit}")
