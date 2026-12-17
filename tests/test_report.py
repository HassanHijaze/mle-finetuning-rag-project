"""Report generation and the review sheets, from made-up runs on the real cases."""

import json
import re
import shutil
from pathlib import Path

import pytest

from northstar_hybrid import benchmark, judge, plots, report
from northstar_hybrid.config import SEEDS
from northstar_hybrid.systems import SYSTEMS, AnswerRecord, RetrievedSource, check_output

ROOT = Path(__file__).parents[1]

NARRATIVE = {
    "bottom": dict.fromkeys(("reason", "costs", "certainty"), "Text."),
    **dict.fromkeys(
        ("changes_from_plan", "steps_reading", "seeds_reading", "regression_detect", "upkeep", "overlap_reading",
         "verdict_text", "day_31"),
        "Text.",
    ),
    "failures": [
        dict.fromkeys(("case", "title", "type", "affected", "question", "evidence", "answer", "problem", "layer",
                       "fix"), "Text.")
    ] * 2,
    "answers": ["Text."] * 5,
    "limitations": dict.fromkeys(
        ("size", "shared_policies", "word_matching", "refusal_rule", "judge", "references", "other"), "Text."
    ),
    "next_experiment": dict.fromkeys(("question", "change", "kept", "result", "cost", "after"), "Text."),
}  # fmt: skip


@pytest.fixture
def bench(project, embedder):
    """Made-up answers for all 14 runs, scored with the real code."""
    for folder in ("eval", "reports"):
        shutil.copytree(
            ROOT / folder, project.root / folder, ignore=shutil.ignore_patterns("runs", "milestone4")
        )
    cases = benchmark.all_cases(project)
    records = {}
    for name, (letter, seed) in benchmark.RUNS.items():
        rows = []
        for position, case in enumerate(cases):
            text = "Yes | {braces} *now*." if position % 2 else "It needs manual review."
            outcome = check_output(SYSTEMS[letter], text, ["refunds"])
            hits = [RetrievedSource(doc_id="refunds", chunk_id="refunds#0", score=0.9)] if letter != "a" else []
            rows.append(
                AnswerRecord(
                    system=letter, seed=seed, question_id=case.id, question=case.question, hits=hits,
                    gate_status="retrieved" if hits else None, raw_output=text, final_answer=outcome.text,
                    cited_ids=outcome.cited_ids, status=outcome.status, reason=outcome.reason, latency_seconds=1,
                )
            )  # fmt: skip
        records[name] = rows
    manifest = benchmark.Manifest(
        date="2026-01-01", commit="0" * 40, uncommitted_files=[], hardware="test", libraries={},
        sha256=benchmark.verify_freeze(project.root), threshold=0.363, max_new_tokens=80,
        trainable_parameters=1, total_parameters=2, base_model_bytes=1,
        adapters={seed: {"training_seconds": 1, "final_loss": 1, "size_bytes": 1} for seed in SEEDS},
    )  # fmt: skip
    check = {"instructions": {"x": True}, "benchmark": {"y": True}, "perplexity": 2.0}
    checks = {name: check for name in ("base", *(f"seed-{seed}" for seed in SEEDS))}
    references = benchmark.load_references(project)
    results = benchmark.score_everything(cases, records, references, checks, manifest, embedder)
    return project, cases, records, results


def test_report_fills_everything_except_the_allowed_pending_values(bench):
    project, cases, records, results = bench
    # What is saved must be enough to build the report.
    results = benchmark.Results.model_validate_json(results.model_dump_json())

    text = report.build_report(project, cases, records, results, NARRATIVE)

    assert set(re.findall(r"\{[^{}]*\}", text)) == {"{pending}"}
    template = (project.root / "reports/evaluation_report.template.md").read_text(encoding="utf-8")
    headings = [line for line in template.splitlines() if line.startswith("#") and "{" not in line]
    assert [line for line in text.splitlines() if line in headings] == headings

    pending = [line for line in text.splitlines() if "{pending}" in line]
    allowed = re.compile(
        r"> Filled in|\| \([b-f]\)|\| (Answer relevance|Faithfulness to|Correctness|Completeness|Coherence|"
        r"Conciseness|Abstention app|Judge)|- \*\*(Pairwise|Judge failed)|\| (eval|stress)-"
    )
    assert all(allowed.match(line) for line in pending)
    details = text.split("### Details")[1].split("## 9.")[0]
    rows = [line for line in details.splitlines() if line.startswith(("| eval-", "| stress-"))]
    assert len(rows) == 32 * 6
    assert all(len(re.findall(r"(?<!\\)\|", line)) == 11 for line in rows)


def test_finished_report_has_no_pending_value(bench):
    project, cases, records, results = bench
    labels = [
        {"system": letter, "case_id": case.id, "scores": dict.fromkeys(benchmark.CRITERIA, 2 + i % 3)}
        for letter in "bcdef"
        for i, case in enumerate(cases[:6])
    ]
    verdict = {criterion: {"reason": "x", "score": 4} for criterion in benchmark.CRITERIA}
    replies = {
        f"point/{letter}/{case.id}": judge.Reply(
            key="k", calls=1, input_tokens=10, output_tokens=1, raw=[], errors=[], verdict=verdict
        )
        for letter in "bcdef"
        for case in cases
    }
    judged = judge.summarise_judge(cases, records, results, replies, labels)  # (c) and (e) have equal texts
    assert judged.averages == dict.fromkeys("bcdef", 4) and set(judged.pairs.values()) == {"tie"}
    notes = {case.id: "A | note" for case in cases}

    text = report.build_report(project, cases, records, results, NARRATIVE, judged, notes)

    assert "{" not in text
    assert "| 160 (0 retries) |" in text


def test_filler_refuses_gaps():
    template = "| A | {x} |\n| B | {x} | {y} |"
    with pytest.raises(ValueError, match="Expected a line starting with"):
        report.Filler(template).fill("| B", 1, 2)
    filler = report.Filler(template)
    filler.fill("| A", 1)
    with pytest.raises(ValueError, match="needs 2 values"):
        filler.fill("| B", 1)
    with pytest.raises(ValueError, match="Unfilled placeholders"):
        filler.finish()


def test_label_sheet_is_blind_balanced_and_repeatable(bench):
    project, cases, records, results = bench
    sheet, key = benchmark.label_rows(project, cases, records, results.median_seed)

    assert (sheet, key) == benchmark.label_rows(project, cases, records, results.median_seed)
    assert [row["id"] for row in sheet] == [row["id"] for row in key] == [f"L{i:02}" for i in range(1, 31)]
    assert sorted(row["system"] for row in key) == sorted("bcdef" * 6)
    assert len({(row["system"], row["case_id"]) for row in key}) == 30
    assert not {"system", "run", "case_id", "status"} & set(sheet[0])
    assert all(row[criterion] == "" for row in sheet for criterion in benchmark.CRITERIA)
    for row, hidden in zip(sheet, key, strict=True):
        record = next(r for r in records[hidden["run"]] if r.question_id == hidden["case_id"])
        assert row["answer"] == record.final_answer


def test_sheets_are_never_overwritten(tmp_path):
    path = tmp_path / "sheet.csv"
    benchmark.write_csv(path, [{"id": "1", "note": ""}])
    with pytest.raises(FileExistsError):
        benchmark.write_csv(path, [{"id": "2", "note": ""}])


def test_freeze_check_finds_a_changed_file(bench):
    project = bench[0]
    path = project.evaluation / "cases.json"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cases.json does not match decision 36"):
        benchmark.verify_freeze(project.root)


def test_scoreboard_chart_is_drawn(bench, tmp_path):
    plots.plot_scoreboard(report.scoreboard_rows(bench[3]), tmp_path / "chart.png")
    assert (tmp_path / "chart.png").stat().st_size > 10_000
    json.dumps(report.scoreboard_rows(bench[3]))
