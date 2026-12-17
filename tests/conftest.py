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
