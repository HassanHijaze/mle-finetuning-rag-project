"""Command line. Run every command from the project root."""

import json
import sys
from contextlib import closing
from pathlib import Path

import click

from . import datasets, metrics, plots
from .config import REPORTED_K, SEEDS, TOP_K, Settings
from .datasets import EvalCase
from .index import MiniLMEmbedder, PolicyIndex, build_index
from .retrieval import Hit, Retriever, load_threshold

CASE_FILES = ("cases.json", "stress.json")


def save_json(path: Path, content: object) -> None:
    """Write a report file with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    click.echo(f"\nSaved {path.relative_to(Path.cwd()).as_posix()}")


def open_index(settings: Settings) -> PolicyIndex:
    """Load the pinned model and rebuild the index."""
    return build_index(settings, MiniLMEmbedder(settings.embedding_model, settings.embedding_revision))


def print_hits(hits: list[Hit]) -> None:
    for rank, hit in enumerate(hits, start=1):
        click.echo(f"  {rank}. {hit.score:.3f}  {hit.chunk_id}  ({hit.title}, position {hit.position})")
        click.echo(f"     {hit.text}")


@click.group()
def main() -> None:
    """Northstar support assistant: data checks, retrieval and adapter training."""
    # Windows consoles may not use UTF-8 by default.
    sys.stdout.reconfigure(encoding="utf-8")


@main.command("validate-data")
def validate_data() -> None:
    """Check all supplied and frozen data files."""
    settings = Settings.load()
    embedder = MiniLMEmbedder(settings.embedding_model, settings.embedding_revision)
    report = datasets.validate_data(settings, embedder)

    click.echo("Counts: " + ", ".join(f"{name} {count}" for name, count in report.counts.items()))
    click.echo("\nFrozen files (SHA-256, LF):")
    for name, value in report.sha256.items():
        click.echo(f"  {name}: {value[:12]}...")
    click.echo("\nClosest training question for each evaluation question (top matches):")
    for pair in report.nearest_questions:
        known = "  known overlap" if pair.case_id in datasets.KNOWN_OVERLAPS else ""
        click.echo(f"  {pair.similarity:.2f}  {pair.case_id} / {pair.training_id}{known}")
    click.echo("\nClosest training answer for each reference answer (top matches):")
    for pair in report.nearest_answers:
        click.echo(f"  {pair.similarity:.2f}  {pair.case_id} / {pair.training_id}")
    click.echo(f"\nIssues, reported but not fixed ({len(report.issues)}):")
    for issue in report.issues:
        click.echo(f"  - {issue}")
    click.echo(f"\nErrors ({len(report.errors)}):")
    for error in report.errors:
        click.echo(f"  - {error}")
    click.echo(f"\nResult: {'PASSED' if report.passed else 'FAILED'}")

    save_json(settings.reports / "data_validation.json", report.model_dump())
    if not report.passed:
        raise click.exceptions.Exit(1)


@main.command("index")
def index_command() -> None:
    """Build the index and show sample chunks."""
    with closing(open_index(Settings.load())) as index:
        chunks = index.chunks
        click.echo(f"Indexed {len(chunks)} chunks from {len({c.doc_id for c in chunks})} files")
        for chunk in (chunks[0], chunks[len(chunks) // 2], chunks[-1]):
            click.echo(f"\nchunk_id: {chunk.chunk_id}\ndoc_id:   {chunk.doc_id}\ntitle:    {chunk.title}")
            click.echo(f"position: {chunk.position}\ntext:     {chunk.text}")


@main.command("retrieve")
@click.argument("question")
def retrieve(question: str) -> None:
    """Show the evidence for one QUESTION and the gate status."""
    settings = Settings.load()
    with closing(open_index(settings)) as index:
        threshold = load_threshold(settings.reports / "threshold.json", index.fingerprint)
        result = Retriever(index).retrieve_gated(question, threshold)
    reason = f" ({result.reason})" if result.reason else ""
    click.echo(f"Question:  {question}")
    click.echo(f"Status:    {result.status}{reason}")
    click.echo(f"Threshold: {threshold:.3f}")
    click.echo("Hits:")
    print_hits(result.hits)


@main.command("response-style")
def response_style() -> None:
    """Check on cases.json where the response-style chunks rank."""
    settings = Settings.load()
    cases = datasets.load_cases(settings.evaluation / "cases.json")
    with closing(open_index(settings)) as index:
        retriever = Retriever(index)
        effects = [
            metrics.style_effect(case, retriever.retrieve(case.question, len(index.chunks)), TOP_K)
            for case in cases
        ]
    click.echo(f"{'case':28} {'type':10} style ranks     in top {TOP_K}  pushed out")
    for effect in effects:
        ranks = ", ".join(map(str, effect.style_ranks))
        pushed = ", ".join(effect.pushed_out) or "-"
        click.echo(f"{effect.case_id:28} {effect.type:10} {ranks:15} {effect.style_in_top_k:^8}  {pushed}")
    supported = [effect for effect in effects if effect.type == "supported"]
    summary = {
        "supported_cases": len(supported),
        "supported_with_style_in_top_k": sum(e.style_in_top_k > 0 for e in supported),
        "supported_with_style_first": sum(1 in e.style_ranks for e in supported),
        "supported_with_source_pushed_out": sum(bool(e.pushed_out) for e in supported),
        "unsupported_with_style_in_top_k": sum(
            e.style_in_top_k > 0 for e in effects if e.type != "supported"
        ),
    }
    for name, value in summary.items():
        click.echo(f"{name}: {value}")
    save_json(
        settings.reports / "response_style.json",
        {"k": TOP_K, "summary": summary, "cases": [effect.model_dump() for effect in effects]},
    )


@main.command("threshold")
def threshold_command() -> None:
    """Choose the threshold on cases.json, plot it, and report its effect on stress.json."""
    settings = Settings.load()
    files = {name: datasets.load_cases(settings.evaluation / name) for name in CASE_FILES}
    with closing(open_index(settings)) as index:
        retriever, fingerprint = Retriever(index), index.fingerprint
        tops = {c.id: retriever.retrieve(c.question, 1)[0] for cases in files.values() for c in cases}
    scores = {case_id: hit.score for case_id, hit in tops.items()}

    cases, stress = files["cases.json"], files["stress.json"]
    choice = metrics.choose_threshold(cases, scores)

    def rows(group: list[EvalCase]) -> list[dict]:
        return [
            {
                "id": case.id,
                "type": metrics.case_type(case),
                "top_score": scores[case.id],
                "top_chunk": tops[case.id].chunk_id,
                "passes": scores[case.id] >= choice.threshold,
            }
            for case in sorted(group, key=lambda case: -scores[case.id])
        ]

    stress_rows = rows(stress)

    def stress_ids(kind: str, passes: bool) -> list[str]:
        return [row["id"] for row in stress_rows if row["type"] == kind and row["passes"] == passes]

    stress_effect = {
        "supported_blocked": stress_ids("supported", False),
        "off_topic_stopped": stress_ids("off-topic", False),
        "off_topic_passing": stress_ids("off-topic", True),
        "near_misses_passing": stress_ids("near-miss", True),
        "near_misses_stopped": stress_ids("near-miss", False),
    }

    for row in rows(cases):
        mark = "pass" if row["passes"] else "stop"
        click.echo(f"{row['top_score']:.3f}  {mark}  {row['type']:10} {row['id']:28} {row['top_chunk']}")
    click.echo(f"\nHighest off-topic score: {choice.highest_off_topic:.3f}")
    click.echo(f"Lowest supported score:  {choice.lowest_supported:.3f}")
    click.echo(f"Threshold ({choice.rule}):    {choice.threshold:.3f}")
    click.echo(f"Supported cases blocked: {', '.join(choice.supported_blocked) or 'none'}")
    click.echo("\nEffect on stress.json (reported only, not used to choose):")
    for name, ids in stress_effect.items():
        click.echo(f"  {name}: {', '.join(ids) or 'none'}")

    save_json(
        settings.reports / "threshold.json",
        {
            **choice.model_dump(),
            "index_fingerprint": fingerprint,
            "cases": rows(cases),
            "stress_effect": stress_effect,
            "stress_cases": stress_rows,
        },
    )
    plots.plot_threshold(rows(cases), choice.threshold, settings.reports / "threshold.png")
    click.echo("Saved reports/milestone1/threshold.png")


@main.command("retrieval-eval")
def retrieval_eval() -> None:
    """Report recall, hit, MRR and context precision for k = 1, 3 and 5."""
    settings = Settings.load()
    results: dict[str, list[dict]] = {}
    with closing(open_index(settings)) as index:
        retriever = Retriever(index)
        for name in CASE_FILES:
            cases = datasets.load_cases(settings.evaluation / name)
            docs = {
                case.id: [hit.doc_id for hit in retriever.retrieve(case.question, max(REPORTED_K))]
                for case in cases
            }
            results[name] = [metrics.score_retrieval(cases, docs, k).model_dump() for k in REPORTED_K]

    click.echo(f"{'file':12} {'k':>2} {'cases':>6} {'recall':>7} {'hit':>6} {'MRR':>6} {'precision':>10}")
    for name, rows in results.items():
        for row in rows:
            click.echo(
                f"{name:12} {row['k']:>2} {row['cases']:>6} {row['recall']:>7.3f} {row['hit']:>6.3f} "
                f"{row['mrr']:>6.3f} {row['context_precision']:>10.3f}"
            )
    click.echo("\nMissed sources:")
    for name, rows in results.items():
        for row in rows:
            for case_id, sources in row["missed"].items():
                click.echo(f"  {name}, k={row['k']}: {case_id} misses {', '.join(sources)}")
    save_json(settings.reports / "retrieval.json", results)


# PyTorch and PEFT are imported inside the commands that need them, so the others start quickly.


@main.command("train")
@click.option("--seed", type=click.Choice(SEEDS), help="Train one seed. Default: all five.")
def train(seed: int | None) -> None:
    """Train the LoRA adapter, one run per seed."""
    from . import training

    settings = Settings.load()
    for current in (seed,) if seed else SEEDS:
        click.echo(f"\nSeed {current}")
        summary = training.train_adapter(settings, current, log=click.echo)
        click.echo(f"  {summary.training_seconds:.1f} s on {summary.device}")
        click.echo(f"  Saved artifacts/adapters/seed-{current}")

    missing = [s for s in SEEDS if not training.summary_path(settings, s).exists()]
    if missing:
        click.echo(f"\nNo loss plot yet: seeds {missing} are not trained")
        return
    losses = {s: training.load_summary(settings, s).loss_per_epoch for s in SEEDS}
    settings.training_reports.mkdir(parents=True, exist_ok=True)
    plots.plot_losses(losses, settings.training_reports / "loss.png")
    click.echo("\nSaved reports/milestone2/loss.png")


@main.command("adapter-info")
@click.option("--seed", type=click.Choice(SEEDS), required=True)
def adapter_info(seed: int) -> None:
    """Print the training summary of one adapter, without the loss of every step."""
    from . import training

    summary = training.load_summary(Settings.load(), seed)
    click.echo(summary.model_dump_json(indent=2, exclude={"loss_per_step"}))


@main.command("reload-check")
@click.option("--seed", type=click.Choice(SEEDS), required=True)
def reload_check(seed: int) -> None:
    """Reload one adapter, compare its loss with training, and answer a training question."""
    from . import generation

    result = generation.reload_check(Settings.load(), seed)
    click.echo(f"Seed {seed}, training example {result.example_id}")
    click.echo(f"Question:        {result.question}")
    click.echo(f"Training answer: {result.expected}")
    click.echo(f"Model answer:    {result.answer}")
    click.echo(f"Ended by itself: {'yes' if result.finished else 'no, stopped at the token limit'}")
    click.echo(
        f"Loss:            {result.loss_saved:.4f} after training, {result.loss_reloaded:.4f} reloaded, "
        f"{result.loss_base:.4f} without the adapter"
    )
    click.echo(f"Reload:          {'OK' if result.matches else 'FAILED'}")
    if not result.matches:
        raise click.exceptions.Exit(1)
