"""Fill reports/evaluation_report.template.md with the results and the hand-written texts."""

import csv
import json
import re
import tomllib
from collections.abc import Sequence
from statistics import fmean

from .benchmark import CRITERIA, RUNS, Results, judged_runs
from .config import SEEDS, TOP_K, TRAINING, Settings
from .datasets import EvalCase
from .judge import MODEL, JudgeResults
from .metrics import STYLE_DOC
from .scoring import CaseScore, RunScores, split_overlap
from .systems import AnswerRecord

PENDING = "{pending}"
PLACEHOLDER = re.compile(r"\{[^{}]+\}")
DASH = "–"


class Filler:
    """Fills the template from top to bottom. A line is found by its start, so none can be skipped."""

    def __init__(self, template: str) -> None:
        self._lines = template.replace("\r\n", "\n").split("\n")
        self._position = 0

    def fill(self, start: str, *values: object) -> None:
        """Fill the next line with placeholders, which must begin with `start`."""
        index = self._next()
        line = self._lines[index]
        if not line.startswith(start):
            raise ValueError(f"Expected a line starting with {start!r}, found {line!r}")
        if len(PLACEHOLDER.findall(line)) != len(values):
            raise ValueError(f"{start!r} needs {len(PLACEHOLDER.findall(line))} values, got {len(values)}")
        parts = iter(values)
        self._lines[index] = PLACEHOLDER.sub(lambda _: str(next(parts)), line)
        self._position = index + 1

    def replace(self, start: str, lines: Sequence[str]) -> None:
        """Replace the next line with placeholders by other lines."""
        index = self._next()
        if not self._lines[index].startswith(start):
            raise ValueError(f"Expected a line starting with {start!r}, found {self._lines[index]!r}")
        self._lines[index : index + 1] = lines
        self._position = index + len(lines)

    def _next(self) -> int:
        for index in range(self._position, len(self._lines)):
            if PLACEHOLDER.search(self._lines[index]):
                return index
        raise ValueError("The template has no placeholder left")

    def finish(self) -> str:
        """Return the text. Every placeholder must be filled, except the pending ones."""
        left = [p for line in self._lines for p in PLACEHOLDER.findall(line) if p != PENDING]
        if left:
            raise ValueError(f"Unfilled placeholders: {left}")
        return "\n".join(self._lines)


# --- Formatting ---


def number(value: float | None, digits: int = 3) -> str:
    return DASH if value is None else f"{value:.{digits}f}"


def change(value: float, digits: int = 3) -> str:
    """A difference with its sign. Rounding to zero gives no sign."""
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def cell(text: str) -> str:
    """Make model text safe for a Markdown table cell and for the placeholder check."""
    text = " ".join(text.split())
    for old, new in (("&", "&amp;"), ("<", "&lt;"), ("|", "\\|"), ("{", "&#123;"), ("}", "&#125;"), ("*", "\\*")):
        text = text.replace(old, new)
    return text or "(empty)"


def yes(value: bool | None) -> str:
    return DASH if value is None else "yes" if value else "no"


def names(items: Sequence[str]) -> str:
    return ", ".join(f"`{item}`" for item in items) or "none"


def passed(value: bool) -> str:
    return "pass" if value else "fail"


SCOREBOARD = ("decision_accuracy", "coverage", "faithfulness", "style", "forbidden", "latency")
SUPPORTING = (
    "citation_validity", "rouge_supported", "rouge_unsupported", "similarity_supported", "similarity_unsupported",
)  # fmt: skip


def digits_of(metric: str) -> int:
    return 2 if metric == "latency" else 3


def build_report(
    settings: Settings,
    cases: Sequence[EvalCase],
    records: dict[str, list[AnswerRecord]],
    results: Results,
    narrative: dict,
    judged: JudgeResults | None = None,
    notes: dict[str, str] | None = None,
) -> str:
    """Return the report as Markdown. Judge values and notes stay pending until they exist."""
    notes = notes or {}
    template = (settings.root / "reports" / "evaluation_report.template.md").read_text(encoding="utf-8")
    filler = Filler(template)
    manifest, verdict, runs = results.manifest, results.verdict, results.runs
    seeds = {letter: [runs[f"{letter}-seed{seed}"] for seed in SEEDS] for letter in "de"}
    retrieval = json.loads((settings.reports / "retrieval.json").read_text(encoding="utf-8"))
    threshold = json.loads((settings.reports / "threshold.json").read_text(encoding="utf-8"))
    style_ranks = json.loads((settings.reports / "response_style.json").read_text(encoding="utf-8"))

    def mean(system: str, metric: str) -> float | None:
        values = [getattr(run, metric) for run in (seeds[system] if system in seeds else [runs[system]])]
        return None if None in values else fmean(values)

    # Bottom line
    filler.replace(
        "> Template",
        [
            "> Filled in from [the template](evaluation_report.template.md), which was fixed before any run. "
            "Every section and row is kept."
            + ("" if judged and len(notes) == len(cases) else " `{pending}` marks values that are still missing.")
        ],
    )
    filler.fill("**{KEEP", verdict.verdict, narrative["bottom"]["reason"])
    filler.fill(
        "- **What LoRA adds",
        f"decision accuracy {change(mean('e', 'decision_accuracy') - runs['c'].decision_accuracy)}",
        f"coverage {change(mean('e', 'coverage') - runs['c'].coverage)}",
    )
    filler.fill("- **What it costs", narrative["bottom"]["costs"])
    filler.fill("- **How sure", narrative["bottom"]["certainty"])

    # Configuration
    config = TRAINING
    code_state = " plus uncommitted Milestone 4 code" if manifest.uncommitted_files else ""
    for value in (
        f"{manifest.date}, commit `{manifest.commit[:7]}`{code_state}, {manifest.hardware}",
        "yes for the stress set and reference answers (decisions 2 and 12). `cases.json` had no hash in the log "
        "before this milestone; Git shows no change since the first commit, and decision 36 now records it",
        f"`{settings.embedding_model}` at `{settings.embedding_revision}`",
        "Qdrant (local), cosine similarity",
        "one chunk per paragraph, embedded with its title (decision 24)",
        TOP_K,
        f"{manifest.threshold:.3f}",
        f"`{config.base_model}` at `{config.base_revision}`",
        f"`prompts/answer_prompt_v1.md`, `{manifest.sha256['prompts/answer_prompt_v1.md']}`",
        f"greedy, {manifest.max_new_tokens} new tokens",
        ", ".join(f"`{target}`" for target in config.lora_targets),
        f"{config.lora_rank} / {config.lora_alpha} / {config.lora_dropout}",
        f"{config.epochs} epochs, {config.learning_rate:g}, {config.batch_size}, "
        f"AdamW (weight decay {config.weight_decay})",
        f"{config.max_tokens} tokens",
        f"{', '.join(map(str, SEEDS))}; the median seed is {results.median_seed}",
        f"{manifest.trainable_parameters:,} / {manifest.total_parameters:,}",
        "`artifacts/adapters/seed-N/` (not in Git)",
    ):
        filler.fill("| ", value)
    filler.fill(
        "| Judge",
        f"`{MODEL}`, temperature 0, `{manifest.sha256['eval/judge_rubric.md']}`"
        + ("" if judged else ". Not run yet"),
    )
    filler.fill("**Changes from the plan", narrative["changes_from_plan"])

    # 1. Retrieval
    for name, rows in retrieval.items():
        for row in rows:
            filler.fill(
                f"| {name} | {row['k']} |",
                *(number(row[metric]) for metric in ("recall", "hit", "mrr", "context_precision")),
            )
    missed = [
        f"k = {row['k']}: "
        + "; ".join(f"`{case_id}` misses {names(sources)}" for case_id, sources in row["missed"].items())
        for rows in retrieval.values()
        for row in rows
        if row["missed"]
    ]
    filler.fill("**Missed sources", ". ".join(missed) or "none")
    filler.fill("![Top retrieval", "milestone1/threshold.png")
    near_misses = [row["top_score"] for row in threshold["cases"] if row["type"] == "near-miss"]
    filler.fill("| Lowest", number(threshold["lowest_supported"]))
    filler.fill("| Highest off-topic", number(threshold["highest_off_topic"]))
    filler.fill("| Highest near-miss", number(max(near_misses)))
    filler.fill("| Chosen", number(threshold["threshold"]))
    filler.fill("| Fallback", yes(threshold["rule"] == "fallback"))
    filler.fill("| Supported cases", names(threshold["supported_blocked"]))
    effect = threshold["stress_effect"]
    filler.fill(
        "**Effect on stress.json",
        f"it blocks {len(effect['supported_blocked'])} of 11 supported cases "
        f"({names(effect['supported_blocked'])}), stops both off-topic cases, and lets "
        f"{len(effect['near_misses_passing'])} of 5 near-misses through ({names(effect['near_misses_passing'])}). "
        "No RAG system can therefore score above 28/32 on decision accuracy or 17/21 on coverage.",
    )
    with_style = [r.question_id for r in records["b"] if any(hit.doc_id == STYLE_DOC for hit in r.hits)]
    best_rank = min(min(case["style_ranks"]) for case in style_ranks["cases"])
    filler.fill(
        "**Where `response-style.md`",
        f"on `cases.json` it is in the top {TOP_K} for "
        f"{style_ranks['summary']['supported_with_style_in_top_k']} of 10 supported and "
        f"{style_ranks['summary']['unsupported_with_style_in_top_k']} of 4 unsupported questions, with a best "
        f"rank of {best_rank}. Over all 32 cases it reaches the top {TOP_K} for: {names(with_style)}.",
    )

    # 2. Scoreboard
    for system in "abcdef":
        cells = []
        for metric in SCOREBOARD:
            if system == "a" and metric in ("faithfulness", "style"):
                continue
            digits = digits_of(metric)
            if system in seeds:
                values = [getattr(run, metric) for run in seeds[system]]
                cells += [number(value, digits) for value in (fmean(values), min(values), max(values))]
            else:
                cells.append(number(getattr(runs[system], metric), digits))
        filler.fill(f"| ({system})", *cells, *([] if system == "a" else [judge_average(judged, system)]))
    for system in "abcdef":
        metrics = SUPPORTING[1:] if system == "a" else SUPPORTING
        failed = mean(system, "failed")
        filler.fill(f"| ({system})", *(number(mean(system, metric)) for metric in metrics), f"{failed:g}")
    for criterion in CRITERIA:
        values = [PENDING] * 7
        if judged:
            agreement = judged.agreement[criterion]
            values = [number(judged.means[criterion][letter], 2) for letter in "bcdef"]
            values += [number(agreement.kappa, 2), "ok" if agreement.trusted else "direction only"]
        filler.fill(f"| {criterion.split('_')[0].capitalize()}", *values)
    winners = list(judged.pairs.values()) if judged else []
    filler.fill(
        "- **Pairwise",
        *(winners.count(name) if judged else PENDING for name in ("c", "e", "tie", "judge failed")),
    )
    filler.fill(
        "- **Judge failed",
        ", ".join(f"({letter}) {count}" for letter, count in judged.failed.items()) if judged else PENDING,
    )

    # 3. What each change adds
    for first, second in ("ab", "bc", "bd", "ce", "cf"):
        metrics = [m for m in SCOREBOARD if not (first == "a" and m in ("faithfulness", "style"))]
        cells = [change(mean(second, m) - mean(first, m), digits_of(m)) for m in metrics]
        filler.fill(f"| {'**' if second == 'e' else ''}({first}) → ({second})", *cells)
    filler.fill("**Reading", narrative["steps_reading"])

    # 4. Seed stability
    filler.fill("| Base model", number(results.checks["base"]["perplexity"], 2))
    for seed, d, e in zip(SEEDS, seeds["d"], seeds["e"], strict=True):
        filler.fill(
            "| {seed",
            seed,
            *(number(v) for v in (d.decision_accuracy, d.coverage, e.decision_accuracy, e.coverage, e.faithfulness)),
            number(manifest.adapters[seed].final_loss),
            number(results.checks[f"seed-{seed}"]["perplexity"], 2),
        )
    c = runs["c"]
    filler.fill("| **(c), for", *(number(v) for v in (c.decision_accuracy, c.coverage, c.faithfulness)))
    filler.fill("![Training loss", "milestone2/loss.png")
    filler.fill("- **Median seed", results.median_seed)
    filler.fill("- **Cases where", seed_disagreements(results))
    filler.fill("- **Reading", narrative["seeds_reading"])

    # 5. Regression check
    base = results.checks["base"]
    kinds = ("instructions", "benchmark")
    base_right = [sum(base[kind].values()) for kind in kinds]
    filler.fill("| Base model", *base_right)
    adapter_right = []
    for seed in SEEDS:
        right = [sum(results.checks[f"seed-{seed}"][kind].values()) for kind in kinds]
        adapter_right.append(right)
        pairs = [(value, change(value - before, 0)) for value, before in zip(right, base_right, strict=True)]
        filler.fill("| {seed", seed, *(part for pair in pairs for part in pair))
    means = [fmean(column) for column in zip(*adapter_right, strict=True)]
    filler.fill(
        "| **Mean",
        *(part for m, before in zip(means, base_right, strict=True) for part in (f"{m:.1f}", change(m - before, 1))),
    )
    filler.fill("- **Can the check", narrative["regression_detect"])
    filler.fill("- **What was forgotten", forgotten(results))

    # 6. Cost
    adapters = manifest.adapters.values()
    times = [adapter.training_seconds for adapter in adapters]
    filler.fill("| Training time per seed", f"{min(times):.0f}–{max(times):.0f} s")
    filler.fill("| Training time, all", f"{sum(times):.0f} s")
    filler.fill("| Adapter size", f"{max(a.size_bytes for a in adapters) / 1e6:.2f} MB per seed")
    filler.fill("| Base model size", f"{manifest.base_model_bytes / 1e6:.0f} MB")
    for system in "ef":
        extra = mean(system, "latency") - c.latency
        filler.fill(f"| Extra latency of ({system})", f"{change(extra, 2)} s per answer ({extra / c.latency:+.0%})")
    for row, value in (
        ("| Judge calls", judged and f"{judged.calls} ({judged.retries} retries)"),
        ("| Judge input", judged and f"{judged.input_tokens:,} / {judged.output_tokens:,}"),
        ("| Judge cost", judged and f"at most ${judged.cost:.2f}"),
    ):
        filler.fill(row, value or PENDING)
    filler.fill("**Upkeep", narrative["upkeep"])

    # 7. Overlap subset
    for system in "bcdef":
        group = [f"{system}-seed{seed}" for seed in SEEDS] if system in seeds else [system]
        parts = [split_overlap(results.cases[name]) for name in group]
        filler.fill(
            f"| ({system})",
            *(
                number(fmean(getattr(part[side], metric) for part in parts))
                for metric in ("decision_accuracy", "coverage")
                for side in (0, 1)
            ),
        )
    filler.fill("**Reading", narrative["overlap_reading"])

    # 8. Per-case table
    shown = {"a": "a", **judged_runs(results.median_seed)}
    by_case = {name: {s.case_id: s for s in results.cases[name]} for name in RUNS}
    answers = {name: {r.question_id: r for r in records[name]} for name in RUNS}
    for case in cases:
        cells = [
            f"{answers[run][case.id].status} {'✓' if by_case[run][case.id].right_decision else '✗'}"
            for run in shown.values()
        ]
        filler.fill(f"| {case.id} | {'abstain' if case.should_abstain else 'answer'} |", *cells, cell(notes[case.id]) if case.id in notes else PENDING)
    filler.replace(
        "| {case ID}",
        [
            detail_row(letter, answers[run][case.id], by_case[run][case.id], judged, notes.get(case.id))
            for case in cases
            for letter, run in shown.items()
        ],
    )

    # 9. Verdict
    for condition in verdict.conditions:
        digits = 1 if condition.number >= 8 else 3
        filler.fill(
            f"| {condition.number} |",
            f"{condition.reference:.{digits}f}",
            f"{condition.candidate:.{digits}f}",
            change(condition.difference, digits),
            passed(condition.passed),
        )
    failed_conditions = [str(condition.number) for condition in verdict.conditions if not condition.passed]
    filler.fill(
        "| 10 |",
        f"failed: {', '.join(failed_conditions) or 'none'}",
        passed(verdict.revise_partial_keep),
    )
    filler.fill(
        "| 11 |",
        f"{number(mean('b', 'decision_accuracy'))} and {number(mean('b', 'coverage'))}",
        f"{number(mean('d', 'decision_accuracy'))} and {number(mean('d', 'coverage'))}",
        passed(verdict.revise_citation_format),
    )
    filler.fill("**Verdict", verdict.verdict)
    filler.fill("{Two", narrative["verdict_text"])

    # 10 to 13: hand-written
    for section, failure in zip(("10.1", "10.2"), narrative["failures"], strict=True):
        filler.fill(f"### {section}", failure["case"], failure["title"])
        for start, key in (
            ("- **Type", "type"), ("- **Systems", "affected"), ("- **Question", "question"),
            ("- **Retrieved", "evidence"), ("- **Answer", "answer"), ("- **What", "problem"),
            ("- **Layer", "layer"), ("- **Possible", "fix"),
        ):  # fmt: skip
            filler.fill(start, failure[key])
    filler.fill("**Planned check", narrative["day_31"])
    for position, answer in enumerate(narrative["answers"], start=1):
        filler.fill(f"{position}. ", answer)
    for start, key in (
        ("- **Size", "size"), ("- **Shared", "shared_policies"), ("- **Word", "word_matching"),
        ("- **Refusal", "refusal_rule"), ("- **Judge", "judge"), ("- **Reference", "references"),
        ("- **Other", "other"),
    ):  # fmt: skip
        filler.fill(start, narrative["limitations"][key])
    for start, key in (
        ("- **Question", "question"), ("- **Change", "change"), ("- **Kept", "kept"),
        ("- **Result", "result"), ("- **Estimated", "cost"), ("**After", "after"),
    ):  # fmt: skip
        filler.fill(start, narrative["next_experiment"][key])
    return filler.finish()


def seed_disagreements(results: Results) -> str:
    """Cases where the five seeds of (e) differ in the decision or in coverage."""
    by_seed = [results.cases[f"e-seed{seed}"] for seed in SEEDS]
    decision = [group[0].case_id for group in zip(*by_seed, strict=True) if len({s.right_decision for s in group}) > 1]
    coverage = [group[0].case_id for group in zip(*by_seed, strict=True) if len({s.coverage for s in group}) > 1]
    return f"in the decision of (e): {names(decision)}. In the coverage of (e): {names(coverage)}"


def forgotten(results: Results) -> str:
    """Items the base model got right and an adapter got wrong."""
    base = results.checks["base"]["instructions"]
    lost = {
        item: [str(seed) for seed in SEEDS if not results.checks[f"seed-{seed}"]["instructions"][item]]
        for item, right in base.items()
        if right
    }
    return "; ".join(f"`{item}` (seeds {', '.join(s)})" for item, s in lost.items() if s) or "nothing"


def judge_average(judged: JudgeResults | None, letter: str, case_id: str | None = None) -> str:
    """Mean over the seven criteria, for one system or for one of its answers."""
    if judged is None:
        return PENDING
    if case_id is None:
        return number(judged.averages[letter], 2)
    scores = judged.scores[letter][case_id]
    return number(fmean(scores.values()), 2) if scores else "judge failed"


def detail_row(
    letter: str, record: AnswerRecord, score: CaseScore, judged: JudgeResults | None, note: str | None
) -> str:
    """One line of the details table."""
    reason = f" ({record.reason})" if record.reason else ""
    comparable = letter != "a"
    cells = [
        score.case_id,
        f"({letter})",
        cell(record.final_answer or record.error or ""),
        record.status + reason,
        number(score.coverage, 2),
        yes(score.faithful) if comparable else "not comparable",
        yes(score.style) if comparable else "not comparable",
        yes(score.forbidden),
        judge_average(judged, letter, score.case_id) if comparable else "not judged",
        (cell(note) if note else PENDING) if letter in "ce" else DASH,
    ]
    return f"| {' | '.join(cells)} |"


def load_judge(settings: Settings) -> JudgeResults | None:
    """Read the judge results, if the judge has run."""
    path = settings.benchmark_reports / "judge_results.json"
    return JudgeResults.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


def load_notes(settings: Settings) -> dict[str, str]:
    """Read the notes from the reading sheet. Empty cells stay missing."""
    with (settings.benchmark_reports / "reading_sheet.csv").open(encoding="utf-8-sig", newline="") as file:
        return {row["case"]: row["my note"].strip() for row in csv.DictReader(file) if row["my note"].strip()}


def load_narrative(settings: Settings) -> dict:
    """Read the hand-written parts of the report."""
    return tomllib.loads((settings.benchmark_reports / "narrative.toml").read_text(encoding="utf-8"))


def scoreboard_rows(results: Results) -> list[dict]:
    """The numbers of the scoreboard chart: (mean, lowest, highest) per metric."""
    labels = {
        "a": "(a) base-only", "b": "(b) baseline\nRAG", "c": "(c) baseline\n+ fix",
        "d": "(d) LoRA", "e": "(e) LoRA\n+ fix", "f": "(f) few-shot\n+ fix",
    }  # fmt: skip

    def spread(runs: list[RunScores], metric: str) -> tuple[float, float, float]:
        values = [getattr(run, metric) for run in runs]
        return fmean(values), min(values), max(values)

    rows = []
    for letter, label in labels.items():
        runs = [results.runs[name] for name, (system, _) in RUNS.items() if system == letter]
        rows.append(
            {
                "label": label,
                "seeds": len(runs) > 1,
                "accuracy": spread(runs, "decision_accuracy"),
                "coverage": spread(runs, "coverage"),
            }
        )
    return rows
