"""Project settings: model choices from .env, experiment constants from the plan."""

from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# Fixed by docs/plan.md (decision 23). TOP_K and RANDOM_SEED in .env are ignored on purpose.
TOP_K = 3
REPORTED_K = (1, 3, 5)
SEEDS = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class Settings:
    """Paths and model settings used by every command."""

    root: Path
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str = DEFAULT_EMBEDDING_REVISION
    vector_storage_path: Path | None = None

    @classmethod
    def load(cls, root: Path | None = None) -> "Settings":
        """Read settings from .env in the project root, which is the current folder by default."""
        root = (root or Path.cwd()).resolve()
        if not (root / "data" / "knowledge_base").is_dir():
            raise FileNotFoundError(f"{root} is not the project root: data/knowledge_base is missing")

        # dotenv_values reads the file without exporting secrets such as API keys.
        env = dotenv_values(root / ".env")
        model = env.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        revision = env.get("EMBEDDING_REVISION")
        if not revision:
            if model != DEFAULT_EMBEDDING_MODEL:
                raise ValueError("Set EMBEDDING_REVISION when EMBEDDING_MODEL is changed")
            revision = DEFAULT_EMBEDDING_REVISION
        storage = env.get("VECTOR_STORAGE_PATH")
        return cls(root, model, revision, root / storage if storage else None)

    @property
    def knowledge_base(self) -> Path:
        return self.root / "data" / "knowledge_base"

    @property
    def training_file(self) -> Path:
        return self.root / "data" / "training" / "instruction_examples.jsonl"

    @property
    def evaluation(self) -> Path:
        return self.root / "data" / "evaluation"

    @property
    def decisions_log(self) -> Path:
        return self.root / "docs" / "decisions.md"

    @property
    def reports(self) -> Path:
        return self.root / "reports" / "milestone1"
