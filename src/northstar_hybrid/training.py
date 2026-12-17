"""Train one LoRA adapter per seed on the supplied examples."""

import json
import platform
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from pydantic import BaseModel

from .config import TRAINING, Settings, TrainingConfig, check_seed
from .datasets import TrainingExample, load_training, sha256_lf
from .prompts import PromptTemplate, check_length, encode_answer, encode_prompt

IGNORED = -100
LIBRARIES = ("torch", "transformers", "peft", "numpy")

# Used to prove that a reloaded adapter behaves like the trained one. It is a training example.
RELOAD_EXAMPLE = "train-security-03"

# Loads the base model and its tokenizer. Tests pass a tiny model instead.
Loader = Callable[[TrainingConfig], tuple[Any, Any]]


@dataclass(frozen=True)
class EncodedExample:
    """One training example as tokens. Labels are -100 for the prompt."""

    example_id: str
    prompt: list[int]
    answer: list[int]

    @property
    def input_ids(self) -> list[int]:
        return self.prompt + self.answer

    @property
    def labels(self) -> list[int]:
        return [IGNORED] * len(self.prompt) + self.answer


class TrainingSummary(BaseModel):
    """Everything needed to trace and check one trained adapter."""

    seed: int
    config: dict[str, Any]
    training_sha256: str
    prompt_sha256: str
    trainable_parameters: int
    total_parameters: int
    tokens_per_example: dict[str, int]
    loss_per_epoch: list[float]
    loss_per_step: list[float]
    reload_example: str
    reload_example_loss: float
    training_seconds: float
    device: str
    libraries: dict[str, str]


def pick_device() -> torch.device:
    """Use a GPU when there is one."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_base(config: TrainingConfig) -> tuple[Any, Any]:
    """Load the pinned base model and its tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.base_model, revision=config.base_revision)
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model, revision=config.base_revision, dtype=torch.float32
    )
    return model, tokenizer


def set_seeds(seed: int) -> None:
    """Seed every random number generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_example(
    tokenizer: Any, template: PromptTemplate, example: TrainingExample, max_tokens: int
) -> EncodedExample:
    """Put the answer behind the same prompt that inference uses."""
    prompt = encode_prompt(tokenizer, template, example.context, example.question)
    answer = encode_answer(tokenizer, example.answer)
    check_length(len(prompt) + len(answer), max_tokens, example.id)
    return EncodedExample(example.id, prompt, answer)


def example_loss(model: Any, example: EncodedExample) -> torch.Tensor:
    """Mean loss over the answer tokens of one example."""
    input_ids = torch.tensor([example.input_ids], device=model.device)
    labels = torch.tensor([example.labels], device=model.device)
    return model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), labels=labels).loss


def evaluate_loss(model: Any, example: EncodedExample) -> float:
    """Loss of one example without dropout."""
    model.eval()
    with torch.no_grad():
        return float(example_loss(model, example))


def summary_path(settings: Settings, seed: int) -> Path:
    return settings.adapter_dir(seed) / "training_summary.json"


def load_summary(settings: Settings, seed: int) -> TrainingSummary:
    """Read the summary saved with an adapter."""
    path = summary_path(settings, seed)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m northstar_hybrid train --seed {seed}")
    return TrainingSummary.model_validate_json(path.read_text(encoding="utf-8"))


def train_adapter(
    settings: Settings,
    seed: int,
    config: TrainingConfig = TRAINING,
    loader: Loader = load_base,
    log: Callable[[str], object] = print,
) -> TrainingSummary:
    """Train, save and summarise the adapter for one seed."""
    check_seed(seed)
    if config.batch_size != 1:
        raise ValueError("Only batch size 1 is supported")
    device = pick_device()
    base, tokenizer = loader(config)
    template = PromptTemplate.load(settings.prompt_file)
    examples = [
        encode_example(tokenizer, template, example, config.max_tokens)
        for example in load_training(settings.training_file)
    ]
    lengths = {example.example_id: len(example.input_ids) for example in examples}
    log(f"  {len(examples)} examples, {min(lengths.values())} to {max(lengths.values())} tokens")

    # Seeded after loading, so the LoRA weights, dropout and order depend only on the seed.
    set_seeds(seed)
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(config.lora_targets),
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        revision=config.base_revision,
    )
    model = get_peft_model(base, lora).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)

    loss_per_epoch: list[float] = []
    loss_per_step: list[float] = []
    start = time.perf_counter()
    model.train()
    for epoch in range(1, config.epochs + 1):
        epoch_losses = []
        for example in random.sample(examples, len(examples)):
            loss = example_loss(model, example)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_losses.append(loss.item())
        loss_per_step += epoch_losses
        loss_per_epoch.append(sum(epoch_losses) / len(epoch_losses))
        log(f"  epoch {epoch}: loss {loss_per_epoch[-1]:.3f}")
    seconds = time.perf_counter() - start
    if not np.isfinite(loss_per_step).all():
        raise RuntimeError("Training failed: the loss is not a finite number")

    reload_example = next(example for example in examples if example.example_id == RELOAD_EXAMPLE)
    summary = TrainingSummary(
        seed=seed,
        config=asdict(config),
        training_sha256=sha256_lf(settings.training_file),
        prompt_sha256=sha256_lf(settings.prompt_file),
        trainable_parameters=sum(parameter.numel() for parameter in trainable),
        total_parameters=sum(parameter.numel() for parameter in model.parameters()),
        tokens_per_example=lengths,
        loss_per_epoch=loss_per_epoch,
        loss_per_step=loss_per_step,
        reload_example=RELOAD_EXAMPLE,
        reload_example_loss=evaluate_loss(model, reload_example),
        training_seconds=seconds,
        device=str(device),
        libraries={"python": platform.python_version(), **{name: version(name) for name in LIBRARIES}},
    )

    folder = settings.adapter_dir(seed)
    folder.mkdir(parents=True, exist_ok=True)
    # On a PEFT model this writes only the adapter, never the base model.
    model.save_pretrained(folder, save_embedding_layers=False)
    text = json.dumps(summary.model_dump(), indent=2) + "\n"
    summary_path(settings, seed).write_text(text, encoding="utf-8", newline="\n")
    return summary
