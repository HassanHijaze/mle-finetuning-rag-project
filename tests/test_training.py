"""Training and reloading, with a tiny random model instead of the real one."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from northstar_hybrid import generation, training
from northstar_hybrid.config import SEEDS, TRAINING, Settings
from northstar_hybrid.datasets import load_training
from northstar_hybrid.prompts import PromptTemplate, encode_prompt

# The test tokenizer makes one token per byte, so examples are longer than with the real one.
TINY = replace(TRAINING, epochs=2, max_tokens=2000)


def quiet(message: str) -> None:
    """Drop the training log."""


@pytest.fixture
def trained(project, tiny_loader):
    """A project with a tiny adapter for seed 1."""
    training.train_adapter(project, 1, TINY, tiny_loader, log=quiet)
    return project


def test_exactly_the_prompt_tokens_are_masked(project, tokenizer):
    template = PromptTemplate.load(project.prompt_file)
    for example in load_training(project.training_file):
        prompt = encode_prompt(tokenizer, template, example.context, example.question)
        encoded = training.encode_example(tokenizer, template, example, TINY.max_tokens)

        assert len(encoded.labels) == len(encoded.input_ids)
        assert encoded.labels[: len(prompt)] == [-100] * len(prompt)
        assert encoded.labels[len(prompt) :] == encoded.input_ids[len(prompt) :]
        assert tokenizer.decode(encoded.labels[len(prompt) :]) == example.answer + "<|im_end|>"


def test_overlong_example_raises(project, tokenizer):
    template = PromptTemplate.load(project.prompt_file)
    example = load_training(project.training_file)[0]
    length = len(training.encode_example(tokenizer, template, example, TINY.max_tokens).input_ids)

    training.encode_example(tokenizer, template, example, length)
    with pytest.raises(ValueError, match=f"train-refund-01 has {length} tokens"):
        training.encode_example(tokenizer, template, example, length - 1)


def test_seeds_come_from_the_plan_not_from_env(project, tiny_loader):
    (project.root / ".env").write_text("RANDOM_SEED=42\n", encoding="utf-8")
    settings = Settings.load(project.root)

    assert SEEDS == (1, 2, 3, 4, 5)
    with pytest.raises(RuntimeError, match="RANDOM_SEED"):
        _ = settings.random_seed
    with pytest.raises(ValueError, match="Seed 42 is not in the plan"):
        training.train_adapter(settings, 42, TINY, tiny_loader, log=quiet)


def test_same_seed_repeats_and_another_seed_differs(project, tiny_loader):
    first, again, other = (
        training.train_adapter(project, seed, TINY, tiny_loader, log=quiet).loss_per_step
        for seed in (1, 1, 2)
    )

    assert first == again
    assert first != other


def test_only_the_adapter_and_its_summary_are_saved(trained):
    summary = training.load_summary(trained, 1)

    assert len(summary.loss_per_epoch) == 2
    assert len(summary.loss_per_step) == 2 * 16
    assert 0 < summary.trainable_parameters < summary.total_parameters
    assert {path.name for path in trained.adapter_dir(1).iterdir()} <= {
        "adapter_config.json", "adapter_model.safetensors", "README.md", "training_summary.json",
    }


def test_reloaded_adapter_behaves_like_the_trained_one(trained, tiny_loader):
    result = generation.reload_check(trained, 1, TINY, tiny_loader)

    assert result.matches
    assert result.loss_base != pytest.approx(result.loss_reloaded, abs=1e-6)


@pytest.mark.parametrize("field", ["base_model", "base_revision", "training_sha256", "prompt_sha256"])
def test_changed_provenance_is_refused(trained, tiny_loader, field):
    path = training.summary_path(trained, 1)
    summary = json.loads(path.read_text(encoding="utf-8"))
    (summary["config"] if field.startswith("base") else summary)[field] = "changed"
    path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="refused"):
        generation.load_adapter(trained, 1, TINY, tiny_loader)


def test_changed_training_file_is_refused(trained, tiny_loader):
    with trained.training_file.open("a", encoding="utf-8") as file:
        file.write("\n")

    with pytest.raises(ValueError, match="training data SHA-256"):
        generation.load_adapter(trained, 1, TINY, tiny_loader)


@pytest.mark.parametrize("ends", [True, False])
def test_generate_returns_only_the_new_text(tokenizer, ends):
    prompt = tokenizer("Question", add_special_tokens=False)["input_ids"]
    reply = tokenizer("Answer", add_special_tokens=False)["input_ids"]
    reply += [tokenizer.eos_token_id] if ends else []
    model = SimpleNamespace(device="cpu", generate=lambda **kwargs: torch.tensor([prompt + reply]))

    result = generation.generate(model, tokenizer, prompt, max_new_tokens=80)

    assert (result.text, result.finished) == ("Answer", ends)
    assert result.output_tokens == len(reply)
