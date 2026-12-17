"""Shared test fixtures. No test downloads a model."""

import hashlib
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from northstar_hybrid.config import Settings

ROOT = Path(__file__).parents[1]


class FakeEmbedder:
    """TEST DOUBLE, not a real model: hashes words into a vector, so shared words mean similarity."""

    name = "fake-embedder-for-tests"

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), 4096), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, int(hashlib.sha256(word.encode()).hexdigest(), 16) % 4096] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def project(tmp_path: Path) -> Settings:
    """A copy of the real data files that a test may change."""
    for folder in ("data", "docs", "prompts"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    return Settings(root=tmp_path)


# Same chat format as SmolLM2-135M-Instruct, without its default system message.
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.fixture
def tokenizer():
    """TEST DOUBLE: a byte-level tokenizer built here, with the special tokens of the real one."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {token: i for i, token in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="<|im_start|>", eos_token="<|im_end|>", pad_token="<|im_end|>"
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


@pytest.fixture
def tiny_loader(tokenizer):
    """TEST DOUBLE: loads a tiny random Llama model instead of the real base model."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    def load(config):
        torch.manual_seed(0)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=2048,
            )
        )
        return model, tokenizer

    return load
