"""Run all systems on the 32 cases, check the models, and score everything (Milestone 4)."""

import csv
import json
import os
import platform
import random
import re
import subprocess
from collections.abc import Callable, Sequence
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .config import SEEDS, TRAINING, Settings
from .datasets import EvalCase, load_cases, load_training, sha256_lf
from .documents import load_chunks
from .index import Embedder, build_index
from .prompts import PromptTemplate, few_shot_examples
from .retrieval import Retriever, load_threshold
from .scoring import CaseScore, RunScores, Verdict, decide, median_seed, score_run, summarise
from .systems import SYSTEMS, AnswerPath, AnswerRecord, SharedRetrieval, derive_fixed, retrieve_once

# Frozen input -> the decision entry that records its SHA-256.
FREEZE = {
    "data/evaluation/cases.json": 36,
    "data/evaluation/stress.json": 2,
    "data/evaluation/reference_answers.json": 12,
    "data/evaluation/general_instructions.json": 15,
    "data/evaluation/arc_easy_subset.json": 15,
    "data/training/instruction_examples.jsonl": 36,
    "prompts/answer_prompt_v1.md": 18,
    "eval/judge_rubric.md": 19,
    "reports/evaluation_report.template.md": 22,
    "reports/milestone1/threshold.json": 36,
}

# Run name -> (system, seed). One JSONL file each in reports/runs/.
RUNS: dict[str, tuple[str, int | None]] = {
    "a": ("a", None), "b": ("b", None), "c": ("c", None),
    **{f"d-seed{seed}": ("d", seed) for seed in SEEDS},
    **{f"e-seed{seed}": ("e", seed) for seed in SEEDS},
    "f": ("f", None),
}  # fmt: skip

CRITERIA = (
    "answer_relevance", "faithfulness", "correctness", "completeness",
    "coherence", "conciseness", "abstention_appropriateness",
)  # fmt: skip
LABEL_SEED = 7
LABELS_PER_SYSTEM = 6


class AdapterInfo(BaseModel):
    """Training facts of one adapter, copied because artifacts/ is not in Git."""

    training_seconds: float
    final_loss: float
    size_bytes: int


class Manifest(BaseModel):
    """What was run, on what, and from which inputs."""

    date: str
    commit: str
    uncommitted_files: list[str]
    hardware: str
    libraries: dict[str, str]
    sha256: dict[str, str]
    threshold: float
    max_new_tokens: int
    trainable_parameters: int
    total_parameters: int
    base_model_bytes: int
    adapters: dict[int, AdapterInfo]


class Results(BaseModel):
    """Everything the report needs, except the hand-written texts."""

    manifest: Manifest
    median_seed: int
    runs: dict[str, RunScores]
    cases: dict[str, list[CaseScore]]
    checks: dict[str, Any]  # "base" and "seed-1" to "seed-5"
    verdict: Verdict


def verify_freeze(root: Path) -> dict[str, str]:
    """Compare every frozen input with the decisions log. Any difference is an error."""
    log = (root / "docs" / "decisions.md").read_text(encoding="utf-8")
    hashes, errors = {}, []
    for name, decision in FREEZE.items():
        hashes[name] = sha256_lf(root / name)
        entry = re.search(rf"^## {decision}\. .*?(?=^## \d+\. |\Z)", log, re.MULTILINE | re.DOTALL)
        if not entry or hashes[name] not in re.findall(r"`([0-9a-f]{64})`", entry.group(0)):
            errors.append(f"{name} does not match decision {decision}")
    if errors:
        raise ValueError("Freeze check failed: " + "; ".join(errors))
    return hashes


def all_cases(settings: Settings) -> list[EvalCase]:
    """The 32 cases, cases.json first."""
    return [case for name in ("cases.json", "stress.json") for case in load_cases(settings.evaluation / name)]


def load_references(settings: Settings) -> dict[str, str]:
    return json.loads((settings.evaluation / "reference_answers.json").read_text(encoding="utf-8"))


def describe_hardware() -> str:
    """CPU name, logical cores and system."""
    processor = platform.processor()
    if platform.system() == "Windows":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            processor = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return f"{processor}, {os.cpu_count()} logical cores, {platform.system()} {platform.release()}"


def make_manifest(settings: Settings, hashes: dict[str, str], threshold: float) -> Manifest:
    """Collect the facts of this run."""
    from huggingface_hub import hf_hub_download

    from .training import load_summary

    def git(*command: str) -> str:
        return subprocess.run(
            ["git", *command], cwd=settings.root, capture_output=True, text=True, check=True
        ).stdout

    summaries = {seed: load_summary(settings, seed) for seed in SEEDS}
    weights = hf_hub_download(TRAINING.base_model, "model.safetensors", revision=TRAINING.base_revision)
    return Manifest(
        date=date.today().isoformat(),
        commit=git("rev-parse", "HEAD").strip(),
        uncommitted_files=[line[3:] for line in git("status", "--porcelain").splitlines()],
        hardware=f"{describe_hardware()}; model on {summaries[1].device}",
        libraries=summaries[1].libraries,
        sha256=hashes,
        threshold=threshold,
        max_new_tokens=settings.max_new_tokens,
        trainable_parameters=summaries[1].trainable_parameters,
        total_parameters=summaries[1].total_parameters,
        base_model_bytes=Path(weights).stat().st_size,
        adapters={
            seed: AdapterInfo(
                training_seconds=summary.training_seconds,
                final_loss=summary.loss_per_epoch[-1],
                size_bytes=(settings.adapter_dir(seed) / "adapter_model.safetensors").stat().st_size,
            )
            for seed, summary in summaries.items()
        },
    )


# --- Running ---


def save_run(settings: Settings, name: str, records: Sequence[AnswerRecord]) -> None:
    settings.runs.mkdir(parents=True, exist_ok=True)
    text = "".join(record.model_dump_json() + "\n" for record in records)
    (settings.runs / f"{name}.jsonl").write_text(text, encoding="utf-8", newline="\n")


def load_run(settings: Settings, name: str) -> list[AnswerRecord]:
    lines = (settings.runs / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [AnswerRecord.model_validate_json(line) for line in lines]


def run_everything(
    settings: Settings,
    embedder: Embedder,
    hashes: dict[str, str],
    cases: Sequence[EvalCase],
    log: Callable[[str], object] = print,
) -> None:
    """Answer every case with every system, then check the six models. Saves as it goes."""
    from . import regression
    from .generation import ModelGenerator, load_adapter
    from .training import load_base, pick_device

    template = PromptTemplate.load(settings.prompt_file)
    path = AnswerPath(template, few_shot_examples(load_training(settings.training_file)))
    with closing(build_index(settings, embedder)) as index:
        threshold = load_threshold(settings.reports / "threshold.json", index.fingerprint)
        retriever = Retriever(index)
        evidence = {case.id: retrieve_once(retriever, case.question, threshold) for case in cases}
    manifest = make_manifest(settings, hashes, threshold)

    instructions = regression.load_items(settings.evaluation / "general_instructions.json")
    benchmark = regression.load_items(settings.evaluation / "arc_easy_subset.json")
    references = load_references(settings)
    checks: dict[str, dict] = {}

    def answer_all(name: str, generator: ModelGenerator) -> list[AnswerRecord]:
        letter, seed = RUNS[name]
        system = SYSTEMS[letter]
        log(f"System {name}: {len(cases)} cases")
        records = [
            path.answer(
                system, case.question, generator, evidence[case.id] if system.retrieval else None, seed, case.id
            )
            for case in cases
        ]
        save_run(settings, name, records)
        return records

    def check(name: str, model: Any, tokenizer: Any) -> None:
        log(f"Model checks: {name}")
        pairs = reference_pairs(path, tokenizer, cases, evidence, references)
        checks[name] = regression.check_model(model, tokenizer, instructions, benchmark, pairs).model_dump()

    base, tokenizer = load_base(TRAINING)
    base = base.to(pick_device()).eval()
    generator = ModelGenerator(base, tokenizer, settings.max_new_tokens)
    answer_all("a", generator)
    save_run(settings, "c", [derive_fixed(record, "c") for record in answer_all("b", generator)])
    answer_all("f", generator)
    check("base", base, tokenizer)
    for seed in SEEDS:
        model, tokenizer, _ = load_adapter(settings, seed)
        records = answer_all(f"d-seed{seed}", ModelGenerator(model, tokenizer, settings.max_new_tokens))
        save_run(settings, f"e-seed{seed}", [derive_fixed(record, "e") for record in records])
        check(f"seed-{seed}", model, tokenizer)

    # Written last, so an interrupted run is never mistaken for a complete one.
    write_json(settings.runs / "checks.json", checks)
    write_json(settings.runs / "manifest.json", manifest.model_dump())


def reference_pairs(
    path: AnswerPath,
    tokenizer: Any,
    cases: Sequence[EvalCase],
    evidence: dict[str, SharedRetrieval],
    references: dict[str, str],
) -> list[tuple[list[int], list[int]]]:
    """Prompt of (b) and reference answer, as tokens, for every case that passes the threshold."""
    return [
        (
            path.build_prompt(SYSTEMS["b"], tokenizer, case.question, evidence[case.id].gated),
            tokenizer(references[case.id], add_special_tokens=False)["input_ids"],
        )
        for case in cases
        if evidence[case.id].gated.status == "retrieved"
    ]


def write_json(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


# --- Scoring ---


def score_everything(
    cases: Sequence[EvalCase],
    records: dict[str, list[AnswerRecord]],
    references: dict[str, str],
    checks: dict[str, dict],
    manifest: Manifest,
    embedder: Embedder,
) -> Results:
    """Score all runs and apply the decision rule."""
    scores = {name: score_run(cases, records[name], references, embedder) for name in RUNS}
    runs = {name: summarise(group) for name, group in scores.items()}
    models = [f"seed-{seed}" for seed in SEEDS]

    def right(kind: str) -> tuple[int, list[int]]:
        return sum(checks["base"][kind].values()), [sum(checks[name][kind].values()) for name in models]

    return Results(
        manifest=manifest,
        median_seed=median_seed({seed: runs[f"e-seed{seed}"] for seed in SEEDS}),
        runs=runs,
        cases=scores,
        checks=checks,
        verdict=decide(
            runs["b"],
            runs["c"],
            [runs[f"d-seed{seed}"] for seed in SEEDS],
            [runs[f"e-seed{seed}"] for seed in SEEDS],
            right("instructions"),
            right("benchmark"),
        ),
    )


# --- Sheets for the human review ---


def judged_runs(seed: int) -> dict[str, str]:
    """System letter -> run name, for the five judged systems."""
    return {"b": "b", "c": "c", "d": f"d-seed{seed}", "e": f"e-seed{seed}", "f": "f"}


def evidence_text(record: AnswerRecord, chunks: dict[str, str]) -> str:
    """The evidence the model saw, or "(none)" after a threshold abstention."""
    if record.gate_status != "retrieved":
        return "(none)"
    return "\n".join(f"[{hit.doc_id}] {chunks[hit.chunk_id]}" for hit in record.hits)


def write_csv(path: Path, rows: Sequence[dict[str, str]]) -> None:
    """Write a UTF-8 CSV that Excel opens correctly. An existing file is never overwritten."""
    if path.exists():
        raise FileExistsError(f"{path} exists and may hold hand-written notes")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label_rows(
    settings: Settings, cases: Sequence[EvalCase], records: dict[str, list[AnswerRecord]], seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Draw the 30 answers to label (decision 36). Returns the blind sheet and its key."""
    references = load_references(settings)
    chunks = {chunk.chunk_id: chunk.text for chunk in load_chunks(settings.knowledge_base)}
    by_id = {case.id: case for case in cases}
    rng = random.Random(LABEL_SEED)
    drawn = [
        (letter, name, case_id)
        for letter, name in judged_runs(seed).items()
        for case_id in rng.sample(list(by_id), LABELS_PER_SYSTEM)
    ]
    rng.shuffle(drawn)
    sheet, key = [], []
    for number, (letter, name, case_id) in enumerate(drawn, start=1):
        record = next(record for record in records[name] if record.question_id == case_id)
        label_id = f"L{number:02}"
        sheet.append(
            {
                "id": label_id,
                "question": record.question,
                "retrieved_evidence": evidence_text(record, chunks),
                "refusal_expected": "yes" if by_id[case_id].should_abstain else "no",
                "reference_answer": references[case_id],
                "answer": record.final_answer or "",
                **dict.fromkeys(CRITERIA, ""),
                "note": "",
            }
        )
        key.append({"id": label_id, "system": letter, "run": name, "case_id": case_id})
    return sheet, key


def reading_rows(
    settings: Settings, cases: Sequence[EvalCase], records: dict[str, list[AnswerRecord]], seed: int
) -> list[dict[str, str]]:
    """Every answer of (c) next to the one of the median seed of (e)."""
    references = load_references(settings)
    chunks = {chunk.chunk_id: chunk.text for chunk in load_chunks(settings.knowledge_base)}
    return [
        {
            "case": case.id,
            "question": case.question,
            "expected": "abstain" if case.should_abstain else "answer",
            "retrieved_evidence": evidence_text(c, chunks),
            "reference_answer": references[case.id],
            "c_status": c.status,
            "c_answer": c.final_answer or "",
            "e_status": e.status,
            "e_answer": e.final_answer or "",
            "my note": "",
        }
        for case, c, e in zip(cases, records["c"], records[f"e-seed{seed}"], strict=True)
    ]
