"""Capability checks without retrieval, and the perplexity of the reference answers."""

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel

from .datasets import normalise
from .generation import generate
from .prompts import encode_instruction

INSTRUCTION_TOKENS = 80  # fixed in general_instructions.json


class ModelChecks(BaseModel):
    """The results of one model. Keys are item IDs."""

    instruction_answers: dict[str, str]
    instructions: dict[str, bool]
    benchmark_choices: dict[str, str]
    benchmark: dict[str, bool]
    perplexity: float

    @property
    def instructions_right(self) -> int:
        return sum(self.instructions.values())

    @property
    def benchmark_right(self) -> int:
        return sum(self.benchmark.values())


def load_items(path: Path) -> list[dict[str, Any]]:
    """Read the items of one regression file."""
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def passes_check(answer: str, check: dict[str, Any]) -> bool:
    """Apply one deterministic check of general_instructions.json."""
    text = normalise(answer)

    def find(word: str, start: int = 0) -> re.Match | None:
        return re.compile(rf"(?<!\w){re.escape(word)}(?!\w)").search(text, start)

    match check["type"]:
        case "contains_any":
            return any(find(word) for word in check["words"])
        case "contains_exact_case":
            return check["text"] in answer
        case "starts_with":
            words = re.findall(r"\w+", text)
            return bool(words) and words[0] == check["word"]
        case "in_order":
            position = 0
            for word in check["words"]:
                found = find(word, position)
                if not found:
                    return False
                position = found.end()
            return True
        case "count_from_list":
            return check["min"] <= sum(bool(find(word)) for word in check["words"]) <= check["max"]
        case "one_sentence_with_any":
            sentences = len(re.findall(r"[.!?]+(?=\s|$)", text))
            return sentences == 1 and any(find(word) for word in check["words"])
    raise ValueError(f"Unknown check type {check['type']}")


def log_probability(model: Any, prompt: list[int], continuation: list[int]) -> float:
    """Sum of the log-probabilities of the continuation tokens after the prompt."""
    input_ids = torch.tensor([prompt + continuation], device=model.device)
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).logits[0]
    scores = torch.log_softmax(logits[len(prompt) - 1 : -1].float(), dim=-1)
    return float(scores.gather(1, input_ids[0, len(prompt) :, None]).sum())


def choose_option(model: Any, tokenizer: Any, item: dict[str, Any]) -> str:
    """Pick the option with the highest log-probability per character, as the ARC file defines."""

    def encode(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    prompt = encode(f"Question: {item['question']}\nAnswer:")
    scores = {
        label: log_probability(model, prompt, encode(f" {text}")) / len(text)
        for label, text in item["choices"].items()
    }
    return max(scores, key=scores.get)


def perplexity(model: Any, pairs: Sequence[tuple[list[int], list[int]]]) -> float:
    """Perplexity over all answer tokens of the (prompt, answer) pairs."""
    total = sum(log_probability(model, prompt, answer) for prompt, answer in pairs)
    return math.exp(-total / sum(len(answer) for _, answer in pairs))


def check_model(
    model: Any,
    tokenizer: Any,
    instructions: Sequence[dict[str, Any]],
    benchmark: Sequence[dict[str, Any]],
    pairs: Sequence[tuple[list[int], list[int]]],
) -> ModelChecks:
    """Run both capability checks and the perplexity for one model."""
    answers = {
        item["id"]: generate(
            model, tokenizer, encode_instruction(tokenizer, item["instruction"]), INSTRUCTION_TOKENS
        ).text
        for item in instructions
    }
    choices = {item["id"]: choose_option(model, tokenizer, item) for item in benchmark}
    return ModelChecks(
        instruction_answers=answers,
        instructions={item["id"]: passes_check(answers[item["id"]], item["check"]) for item in instructions},
        benchmark_choices=choices,
        benchmark={item["id"]: choices[item["id"]] == item["answer"] for item in benchmark},
        perplexity=perplexity(model, pairs),
    )
