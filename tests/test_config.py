"""Settings come from .env, except the values fixed by the plan."""

import pytest

from northstar_hybrid import config
from northstar_hybrid.config import Settings


def test_empty_revision_uses_the_pinned_default(project):
    (project.root / ".env").write_text("EMBEDDING_REVISION=\nTOP_K=9\n", encoding="utf-8")

    assert Settings.load(project.root).embedding_revision == config.DEFAULT_EMBEDDING_REVISION
    assert config.TOP_K == 3


def test_another_model_needs_its_own_revision(project):
    (project.root / ".env").write_text("EMBEDDING_MODEL=other/model\n", encoding="utf-8")

    with pytest.raises(ValueError, match="EMBEDDING_REVISION"):
        Settings.load(project.root)


def test_wrong_folder_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="not the project root"):
        Settings.load(tmp_path)
