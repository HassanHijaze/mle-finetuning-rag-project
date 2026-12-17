"""Reload a trained adapter and generate answers with it."""

import math
from dataclasses import dataclass
from typing import Any

import torch
from peft import PeftConfig, PeftModel

from .config import TRAINING, Settings, TrainingConfig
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


def generate(model: Any, tokenizer: Any, prompt: list[int], max_new_tokens: int) -> tuple[str, bool]:
    """Generate greedily. Return the text and whether the model ended the answer itself."""
    input_ids = torch.tensor([prompt], device=model.device)
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[0, len(prompt) :].tolist()
    finished = bool(new_tokens) and new_tokens[-1] == tokenizer.eos_token_id
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), finished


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

    answer, finished = generate(model, tokenizer, encoded.prompt, settings.max_new_tokens)
    loss_reloaded = evaluate_loss(model, encoded)
    with model.disable_adapter():
        loss_base = evaluate_loss(model, encoded)
    return ReloadResult(
        example_id=example.id,
        question=example.question,
        expected=example.answer,
        answer=answer,
        finished=finished,
        loss_saved=summary.reload_example_loss,
        loss_reloaded=loss_reloaded,
        loss_base=loss_base,
    )
