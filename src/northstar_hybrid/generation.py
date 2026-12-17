"""Load the base model or an adapter, and generate answers."""

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
from peft import PeftConfig, PeftModel

from .config import TIMEOUT_SECONDS, TRAINING, Settings, TrainingConfig
from .datasets import load_training, sha256_lf
from .prompts import PromptTemplate
from .training import (
    Loader,
    TrainingSummary,
    encode_example,
    evaluate_loss,
    load_base,
    load_summary,
    pick_device,
)

LOSS_TOLERANCE = 1e-3


def check_provenance(
    settings: Settings, summary: TrainingSummary, seed: int, config: TrainingConfig = TRAINING
) -> None:
    """Refuse an adapter that does not belong to the current model, training data and prompt."""
    adapter = PeftConfig.from_pretrained(str(settings.adapter_dir(seed)))
    checks = {
        "seed": (summary.seed, seed),
        "base model": (summary.config["base_model"], config.base_model),
        "base model revision": (summary.config["base_revision"], config.base_revision),
        "revision in the adapter file": (adapter.revision, config.base_revision),
        "training data SHA-256": (summary.training_sha256, sha256_lf(settings.training_file)),
        "prompt SHA-256": (summary.prompt_sha256, sha256_lf(settings.prompt_file)),
    }
    for name, (saved, current) in checks.items():
        if saved != current:
            raise ValueError(f"Adapter of seed {seed} refused: {name} is {saved}, expected {current}")


def load_adapter(
    settings: Settings, seed: int, config: TrainingConfig = TRAINING, loader: Loader = load_base
) -> tuple[Any, Any, TrainingSummary]:
    """Check an adapter, then load it on top of a fresh base model."""
    summary = load_summary(settings, seed)
    check_provenance(settings, summary, seed, config)
    base, tokenizer = loader(config)
    model = PeftModel.from_pretrained(base, str(settings.adapter_dir(seed)))
    return model.to(pick_device()).eval(), tokenizer, summary


@dataclass(frozen=True)
class Generation:
    """The unchanged text a model wrote, with its size and speed."""

    text: str
    output_tokens: int
    finished: bool  # True if the model ended the answer itself
    seconds: float


def generate(model: Any, tokenizer: Any, prompt: list[int], max_new_tokens: int) -> Generation:
    """Generate greedily. Generation stops on its own once the time limit is reached."""
    start = time.perf_counter()
    input_ids = torch.tensor([prompt], device=model.device)
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            max_time=TIMEOUT_SECONDS,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[0, len(prompt) :].tolist()
    finished = bool(new_tokens) and new_tokens[-1] == tokenizer.eos_token_id
    return Generation(
        text=tokenizer.decode(new_tokens, skip_special_tokens=True),
        output_tokens=len(new_tokens),
        finished=finished,
        seconds=time.perf_counter() - start,
    )


class ModelGenerator:
    """A loaded model that answers encoded prompts."""

    def __init__(self, model: Any, tokenizer: Any, max_new_tokens: int) -> None:
        self.tokenizer = tokenizer
        self._model = model
        self._max_new_tokens = max_new_tokens
        # The first run is slower, so a one-token run counts as loading, not as latency.
        generate(model, tokenizer, tokenizer("Hello", add_special_tokens=False)["input_ids"], 1)

    @classmethod
    def base(cls, settings: Settings) -> "ModelGenerator":
        """Load the unchanged base model."""
        model, tokenizer = load_base(TRAINING)
        return cls(model.to(pick_device()).eval(), tokenizer, settings.max_new_tokens)

    @classmethod
    def adapter(cls, settings: Settings, seed: int) -> "ModelGenerator":
        """Load the base model with one adapter, after the provenance checks."""
        model, tokenizer, _ = load_adapter(settings, seed)
        return cls(model, tokenizer, settings.max_new_tokens)

    def generate(self, prompt: list[int]) -> Generation:
        return generate(self._model, self.tokenizer, prompt, self._max_new_tokens)


@dataclass(frozen=True)
class ReloadResult:
    """Evidence that a saved adapter still works after loading it again."""

    example_id: str
    question: str
    expected: str
    answer: str
    finished: bool
    loss_saved: float
    loss_reloaded: float
    loss_base: float

    @property
    def matches(self) -> bool:
        return math.isclose(self.loss_saved, self.loss_reloaded, abs_tol=LOSS_TOLERANCE)


def reload_check(
    settings: Settings, seed: int, config: TrainingConfig = TRAINING, loader: Loader = load_base
) -> ReloadResult:
    """Reload an adapter, compare its loss with the saved one and answer one training question."""
    model, tokenizer, summary = load_adapter(settings, seed, config, loader)
    example = next(e for e in load_training(settings.training_file) if e.id == summary.reload_example)
    template = PromptTemplate.load(settings.prompt_file)
    encoded = encode_example(tokenizer, template, example, config.max_tokens)

    reply = generate(model, tokenizer, encoded.prompt, settings.max_new_tokens)
    loss_reloaded = evaluate_loss(model, encoded)
    with model.disable_adapter():
        loss_base = evaluate_loss(model, encoded)
    return ReloadResult(
        example_id=example.id,
        question=example.question,
        expected=example.answer,
        answer=reply.text.strip(),
        finished=reply.finished,
        loss_saved=summary.reload_example_loss,
        loss_reloaded=loss_reloaded,
        loss_base=loss_base,
    )
