"""Build the prompt for training and inference from the one versioned prompt file."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .retrieval import Hit

SYSTEM_PARTS = (1, 2, 4, 6)
CONTEXT_PART = 3


@dataclass(frozen=True)
class PromptTemplate:
    """The text of prompts/answer_prompt_v1.md that is sent to the model."""

    system: str
    context: str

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
        return cls("\n".join(parts[part] for part in SYSTEM_PARTS), parts[CONTEXT_PART])

    def user_message(self, evidence: str, question: str) -> str:
        """Fill in part 3 in one pass, so braces in the evidence or question stay as they are."""
        values = {"evidence": evidence, "question": question}
        return re.sub(r"\{(evidence|question)\}", lambda match: values[match.group(1)], self.context)


def format_evidence(hits: Sequence[Hit]) -> str:
    """Write one "[source-id] text" line per chunk, like the context of a training example."""
    return "\n".join(f"[{hit.doc_id}] {hit.text}" for hit in hits)


def encode_prompt(tokenizer: Any, template: PromptTemplate, evidence: str, question: str) -> list[int]:
    """Return the prompt tokens, up to the point where the model writes the answer."""
    messages = [
        {"role": "system", "content": template.system},
        {"role": "user", "content": template.user_message(evidence, question)},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode_answer(tokenizer: Any, answer: str) -> list[int]:
    """Return the answer tokens, closed by the end token."""
    return [*tokenizer(answer, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id]


def check_length(tokens: int, limit: int, name: str) -> None:
    """Refuse text over the limit. Nothing is ever cut."""
    if tokens > limit:
        raise ValueError(f"{name} has {tokens} tokens, over the limit of {limit}")
