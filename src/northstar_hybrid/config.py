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

DEFAULT_MAX_NEW_TOKENS = 80

# Fixed by docs/plan.md.
PROMPT_LIMIT = 256
FEW_SHOT_PROMPT_LIMIT = 640
TIMEOUT_SECONDS = 120.0


@dataclass(frozen=True)
class TrainingConfig:
    """The training setup fixed by decision 28. It is the same for every seed."""

    base_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    base_revision: str = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
    lora_targets: tuple[str, ...] = ("q_proj", "v_proj")
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    epochs: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    batch_size: int = 1
    max_tokens: int = 256


TRAINING = TrainingConfig()


def check_seed(seed: int) -> int:
    """Accept only the seeds fixed by the plan."""
    if seed not in SEEDS:
        raise ValueError(f"Seed {seed} is not in the plan. Use one of {SEEDS}")
    return seed


@dataclass(frozen=True)
class Settings:
    """Paths and model settings used by every command."""

    root: Path
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str = DEFAULT_EMBEDDING_REVISION
    vector_storage_path: Path | None = None
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS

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

        base_model = env.get("BASE_MODEL") or TRAINING.base_model
        base_revision = env.get("BASE_MODEL_REVISION") or TRAINING.base_revision
        if (base_model, base_revision) != (TRAINING.base_model, TRAINING.base_revision):
            raise ValueError("BASE_MODEL in .env differs from the model fixed in decision 28")
        max_new_tokens = int(env.get("MAX_NEW_TOKENS") or DEFAULT_MAX_NEW_TOKENS)
        return cls(root, model, revision, root / storage if storage else None, max_new_tokens)

    @property
    def random_seed(self) -> int:
        raise RuntimeError("RANDOM_SEED in .env is not used. Seeds come from the plan: config.SEEDS")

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

    @property
    def training_reports(self) -> Path:
        return self.root / "reports" / "milestone2"

    @property
    def runs(self) -> Path:
        return self.root / "reports" / "runs"

    @property
    def benchmark_reports(self) -> Path:
        return self.root / "reports" / "milestone4"

    @property
    def prompt_file(self) -> Path:
        return self.root / "prompts" / "answer_prompt_v1.md"

    @property
    def demo_questions(self) -> Path:
        return self.root / "data" / "demo" / "demo_questions.json"

    def adapter_dir(self, seed: int) -> Path:
        return self.root / "artifacts" / "adapters" / f"seed-{check_seed(seed)}"
