"""Command line. Run every command from the project root."""

import json
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import click

from . import datasets, metrics, plots, systems
from .config import REPORTED_K, SEEDS, TOP_K, Settings
from .datasets import EvalCase
from .index import MiniLMEmbedder, PolicyIndex, build_index
from .prompts import PromptTemplate, few_shot_examples
from .retrieval import Hit, Retriever, load_threshold
from .systems import AnswerPath, AnswerRecord, SharedRetrieval, SystemName

CASE_FILES = ("cases.json", "stress.json")
DEMO_SIMILARITY_LIMIT = 0.8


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
    """Northstar support assistant: data checks, retrieval, adapter training, answers and evaluation."""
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


@main.command("demo-check")
def demo_check() -> None:
    """Check that the demo questions are new: below 0.8 similarity to all other questions."""
    settings = Settings.load()
    demo = json.loads(settings.demo_questions.read_text(encoding="utf-8"))
    others = {example.id: example.question for example in datasets.load_training(settings.training_file)}
    for name in CASE_FILES:
        others |= {case.id: case.question for case in datasets.load_cases(settings.evaluation / name)}
    embedder = MiniLMEmbedder(settings.embedding_model, settings.embedding_revision)
    nearest = datasets.nearest_training({row["id"]: row["question"] for row in demo}, others, embedder)
    for pair in nearest:
        click.echo(f"{pair.similarity:.2f}  {pair.case_id}  closest: {pair.training_id}")
    if any(pair.similarity >= DEMO_SIMILARITY_LIMIT for pair in nearest):
        raise click.ClickException(f"A demo question reaches {DEMO_SIMILARITY_LIMIT} similarity")


def answer_question(
    names: Sequence[SystemName], question: str, seed: int | None
) -> tuple[SharedRetrieval | None, list[AnswerRecord]]:
    """Retrieve once, load only the models that are needed, and run each system."""
    from .generation import ModelGenerator

    settings = Settings.load()
    chosen = [systems.SYSTEMS[name] for name in names]
    examples = few_shot_examples(datasets.load_training(settings.training_file))
    path = AnswerPath(PromptTemplate.load(settings.prompt_file), examples)

    retrieval = None
    if any(system.retrieval for system in chosen):
        with closing(open_index(settings)) as index:
            threshold = load_threshold(settings.reports / "threshold.json", index.fingerprint)
            retrieval = systems.retrieve_once(Retriever(index), question, threshold)

    base = ModelGenerator.base(settings) if any(not system.adapter for system in chosen) else None
    adapter = ModelGenerator.adapter(settings, seed) if any(system.adapter for system in chosen) else None
    records = [
        path.answer(
            system,
            question,
            adapter if system.adapter else base,
            retrieval if system.retrieval else None,
            seed if system.adapter else None,
        )
        for system in chosen
    ]
    return retrieval, records


def print_evidence(retrieval: SharedRetrieval | None) -> None:
    if retrieval is None:
        click.echo("Evidence:  none, this system does not retrieve")
        return
    gated = retrieval.gated
    click.echo(f"Gate:      {gated.status} (best score {gated.hits[0].score:.3f}, threshold {gated.threshold:.3f})")
    click.echo("Evidence:")
    print_hits(gated.hits)


def print_record(record: AnswerRecord) -> None:
    seed = f", seed {record.seed}" if record.seed else ""
    reason = f" ({record.reason})" if record.reason else ""
    raw = "(model not called)" if record.raw_output is None else record.raw_output
    if record.error:
        raw = f"(none) {record.error}"
    click.echo(f"\n({record.system}) {systems.SYSTEMS[record.system].title}{seed}")
    click.echo(f"  Status:  {record.status}{reason}")
    click.echo(f"  Raw:     {raw}")
    click.echo(f"  Final:   {record.final_answer or '(none)'}")
    cited = ", ".join(record.cited_ids) or "none"
    click.echo(f"  Cited:   {cited}{' (added by the fix)' if record.citation_fixed else ''}")
    click.echo(
        f"  Latency: {record.latency_seconds:.2f} s, tokens: {record.prompt_tokens or 0} in, "
        f"{record.output_tokens or 0} out"
    )


@main.command("ask")
@click.option("--system", "name", type=click.Choice(list(systems.SYSTEMS)), required=True)
@click.option("--seed", type=click.Choice(SEEDS), help="Adapter seed, needed for systems d and e.")
@click.argument("question")
def ask(name: SystemName, seed: int | None, question: str) -> None:
    """Answer one QUESTION with one system."""
    if systems.SYSTEMS[name].adapter != (seed is not None):
        raise click.UsageError("--seed is needed for systems d and e, and only for them")
    retrieval, records = answer_question([name], question, seed)
    click.echo(f"Question:  {question}")
    print_evidence(retrieval)
    print_record(records[0])


@main.command("compare")
@click.option("--seed", type=click.Choice(SEEDS), default=1, show_default=True, help="Adapter seed for d and e.")
@click.argument("question")
def compare(seed: int, question: str) -> None:
    """Answer one QUESTION with all six systems on the same evidence."""
    retrieval, records = answer_question(list(systems.SYSTEMS), question, seed)
    click.echo(f"Question:  {question}")
    print_evidence(retrieval)
    for record in records:
        print_record(record)


@main.command("freeze-check")
def freeze_check() -> None:
    """Compare the SHA-256 of every frozen input with the decisions log."""
    from . import benchmark

    for name, value in benchmark.verify_freeze(Settings.load().root).items():
        click.echo(f"OK  {value[:12]}...  {name}  (decision {benchmark.FREEZE[name]})")


@main.command("evaluate")
@click.option("--fresh", is_flag=True, help="Generate all answers again instead of using the saved runs.")
def evaluate(fresh: bool) -> None:
    """Run the benchmark on all 32 cases, score it and apply the decision rule. Needs no API key."""
    from . import benchmark, report

    settings = Settings.load()
    hashes = benchmark.verify_freeze(settings.root)
    cases = benchmark.all_cases(settings)
    embedder = MiniLMEmbedder(settings.embedding_model, settings.embedding_revision)

    manifest_path = settings.runs / "manifest.json"
    if fresh or not manifest_path.exists():
        manifest_path.unlink(missing_ok=True)
        benchmark.run_everything(settings, embedder, hashes, cases, log=click.echo)
    else:
        click.echo("Using the saved runs in reports/runs/. Use --fresh to generate them again")
    manifest = benchmark.Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.sha256 != hashes:
        raise click.ClickException("The saved runs used other inputs")
    checks = json.loads((settings.runs / "checks.json").read_text(encoding="utf-8"))
    records = {name: benchmark.load_run(settings, name) for name in benchmark.RUNS}
    references = benchmark.load_references(settings)
    results = benchmark.score_everything(cases, records, references, checks, manifest, embedder)

    click.echo(f"\n{'run':9} {'accuracy':>8} {'coverage':>8} {'faithful':>8} {'style':>6} {'forbidden':>9} {'seconds':>7}")
    for name, run in results.runs.items():
        click.echo(
            f"{name:9} {run.decision_accuracy:>8.3f} {run.coverage:>8.3f} {run.faithfulness:>8.3f} "
            f"{run.style:>6.3f} {run.forbidden:>9.3f} {run.latency:>7.2f}"
        )
    click.echo(f"\nMedian seed: {results.median_seed}")
    for condition in results.verdict.conditions:
        click.echo(
            f"Condition {condition.number}: {condition.reference:.3f} -> {condition.candidate:.3f}  "
            f"{'pass' if condition.passed else 'fail'}"
        )
    click.echo(f"Verdict: {results.verdict.verdict}")

    folder = settings.benchmark_reports
    save_json(folder / "results.json", results.model_dump())
    plots.plot_scoreboard(report.scoreboard_rows(results), folder / "scoreboard.png")
    click.echo("Saved reports/milestone4/scoreboard.png")


@main.command("review-sheets")
def review_sheets() -> None:
    """Write the sheets for the human review. Existing sheets are never overwritten."""
    from . import benchmark

    settings = Settings.load()
    folder = settings.benchmark_reports
    results = benchmark.Results.model_validate_json((folder / "results.json").read_text(encoding="utf-8"))
    cases = benchmark.all_cases(settings)
    records = {name: benchmark.load_run(settings, name) for name in benchmark.RUNS}
    labels, key = benchmark.label_rows(settings, cases, records, results.median_seed)
    sheets = {
        "hand_labels.csv": labels,
        "hand_labels_key.csv": key,
        "reading_sheet.csv": benchmark.reading_rows(settings, cases, records, results.median_seed),
    }
    existing = [name for name in sheets if (folder / name).exists()]
    if existing:
        raise click.ClickException(f"Not overwritten, they may hold hand-written notes: {', '.join(existing)}")
    for name, rows in sheets.items():
        benchmark.write_csv(folder / name, rows)
        click.echo(f"Saved reports/milestone4/{name} ({len(rows)} rows)")


@main.command("judge")
def judge_command() -> None:
    """Optional: score the answers with the LLM judge. Needs OPENAI_API_KEY unless the replies are saved."""
    from . import benchmark, judge

    settings = Settings.load()
    benchmark.verify_freeze(settings.root)
    folder = settings.benchmark_reports
    labels = judge.load_labels(folder)  # the hand labels must be complete before the first call
    results = benchmark.Results.model_validate_json((folder / "results.json").read_text(encoding="utf-8"))
    cases = benchmark.all_cases(settings)
    records = {name: benchmark.load_run(settings, name) for name in benchmark.RUNS}
    replies = judge.run_judge(
        settings, cases, records, results.median_seed, lambda: judge.openai_client(settings.root),
        folder / "judge.jsonl", log=click.echo,
    )
    judged = judge.summarise_judge(cases, records, results, replies, labels)
    judge.save_results(folder / "judge_results.json", judged)

    click.echo(f"\n{'criterion':28}" + "".join(f"{f'({letter})':>6}" for letter in judged.averages) + "  kappa")
    for criterion, means in judged.means.items():
        agreement = judged.agreement[criterion]
        kappa = "n/a" if agreement.kappa is None else f"{agreement.kappa:.2f}"
        trust = "ok" if agreement.trusted else "direction only"
        click.echo(f"{criterion:28}" + "".join(f"{mean:>6.2f}" for mean in means.values()) + f"  {kappa} {trust}")
    click.echo(f"{'average':28}" + "".join(f"{mean:>6.2f}" for mean in judged.averages.values()))
    winners = list(judged.pairs.values())
    click.echo("\nPairs: " + ", ".join(f"{name} {winners.count(name)}" for name in ("c", "e", "tie", "judge failed")))
    click.echo(f"Judge failed, pointwise: {judged.failed}")
    click.echo(
        f"{judged.calls} calls ({judged.retries} retries), {judged.input_tokens:,} input and "
        f"{judged.output_tokens:,} output tokens, at most ${judged.cost:.3f}"
    )


@main.command("report")
def report_command() -> None:
    """Fill the report template from the saved results and reports/milestone4/narrative.toml."""
    from . import benchmark, report

    settings = Settings.load()
    results_path = settings.benchmark_reports / "results.json"
    results = benchmark.Results.model_validate_json(results_path.read_text(encoding="utf-8"))
    records = {name: benchmark.load_run(settings, name) for name in benchmark.RUNS}
    text = report.build_report(
        settings, benchmark.all_cases(settings), records, results, report.load_narrative(settings),
        report.load_judge(settings), report.load_notes(settings),
    )
    (settings.root / "reports" / "evaluation_report.md").write_text(text, encoding="utf-8", newline="\n")
    click.echo(f"Saved reports/evaluation_report.md ({text.count(report.PENDING)} pending values)")
