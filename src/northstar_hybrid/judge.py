"""The LLM judge of eval/judge_rubric.md. Reported only, never used by the decision rule."""

import csv
import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
from threading import Lock
from typing import Annotated, Any, Literal, Protocol

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .benchmark import CRITERIA, Results, evidence_text, judged_runs, load_references
from .config import Settings
from .datasets import EvalCase
from .documents import load_chunks
from .systems import AnswerRecord

MODEL = "gpt-4.1-mini-2025-04-14"
INPUT_PRICE, OUTPUT_PRICE = 0.40 / 1e6, 1.60 / 1e6  # dollars per token, decision 19
TRUST_LIMIT = 0.6
WORKERS = 4
NETWORK_RETRIES = 8

Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\r\n]+$")]


class Score(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    reason: Reason
    score: int = Field(ge=1, le=5)


class Pointwise(BaseModel):
    """Exactly the seven criteria of the rubric."""

    model_config = ConfigDict(extra="forbid", strict=True)

    answer_relevance: Score
    faithfulness: Score
    correctness: Score
    completeness: Score
    coherence: Score
    conciseness: Score
    abstention_appropriateness: Score


class Pairwise(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    reason: Reason
    winner: Literal["A", "B", "tie"]


class Reply(BaseModel):
    """One judged item. `verdict` is None if both replies were invalid."""

    key: str
    calls: int
    input_tokens: int
    output_tokens: int
    raw: list[str]
    errors: list[str]
    verdict: dict[str, Any] | None


class Client(Protocol):
    """Sends messages. Returns the text and the input and output token counts."""

    def __call__(self, messages: list[dict[str, str]]) -> tuple[str, int, int]: ...


def openai_client(root: Path) -> Client:
    """The pinned judge. The key is read from .env and never printed or saved."""
    from openai import OpenAI

    key = dotenv_values(root / ".env").get("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is missing in .env. Only the judge needs it")
    # The library waits and sends the same request again after rate limits and network errors.
    client = OpenAI(api_key=key, max_retries=NETWORK_RETRIES)

    def send(messages: list[dict[str, str]]) -> tuple[str, int, int]:
        response = client.chat.completions.create(model=MODEL, messages=messages, temperature=0)
        usage = response.usage
        return response.choices[0].message.content or "", usage.prompt_tokens, usage.completion_tokens

    return send


class Rubric:
    """The prompts, read from the rubric file so that code and rubric cannot differ."""

    def __init__(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")

        def section(title: str) -> str:
            return re.search(rf"^## {title}\n.*?(?=^## |\Z)", text, re.MULTILINE | re.DOTALL).group(0)

        def block(part: str, title: str) -> str:
            pattern = rf"^### {title}\n.*?^```text\n(.*?)\n```"
            return re.search(pattern, part, re.MULTILINE | re.DOTALL).group(1)

        self.criteria = section("Criteria").strip()
        pointwise, pairwise = section("Pointwise prompt"), section("Pairwise prompt")
        self.pointwise_system, self.pointwise_user = block(pointwise, "System message"), block(pointwise, "User message")
        self.pairwise_system, self.pairwise_user = block(pairwise, "System message"), block(pairwise, "User message")
        self.retry = block(section("Output schemas"), "Retry message")

    @staticmethod
    def fill(template: str, values: dict[str, str]) -> str:
        """Replace all {{...}} in one pass. A placeholder is matched by the start of its description."""

        def value(match: re.Match) -> str:
            found = [text for start, text in values.items() if match.group(1).startswith(start)]
            if len(found) != 1:
                raise ValueError(f"No single value for {match.group(0)}")
            return found[0]

        return re.sub(r"\{\{(.+?)\}\}", value, template)


def ask(
    client: Client, rubric: Rubric, key: str, system: str, user: str, schema: type[BaseModel]
) -> Reply:
    """Ask once, and once more after an invalid reply."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    reply = Reply(key=key, calls=0, input_tokens=0, output_tokens=0, raw=[], errors=[], verdict=None)
    for _ in range(2):
        text, input_tokens, output_tokens = client(messages)
        reply.calls += 1
        reply.input_tokens += input_tokens
        reply.output_tokens += output_tokens
        reply.raw.append(text)
        try:
            reply.verdict = schema.model_validate_json(text).model_dump()
            return reply
        except ValidationError as error:
            problem = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}" for e in error.errors())
            reply.errors.append(problem)
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": rubric.fill(rubric.retry, {"validation error": problem})},
            ]
    return reply


def run_judge(
    settings: Settings,
    cases: Sequence[EvalCase],
    records: dict[str, list[AnswerRecord]],
    median: int,
    make_client: Callable[[], Client],
    path: Path,
    log: Callable[[str], object] = print,
) -> dict[str, Reply]:
    """Judge every answer and every pair. Saved replies are reused, so an interrupted run can go on."""
    rubric = Rubric(settings.root / "eval" / "judge_rubric.md")
    references = load_references(settings)
    chunks = {chunk.chunk_id: chunk.text for chunk in load_chunks(settings.knowledge_base)}
    runs = judged_runs(median)
    jobs: list[tuple[str, str, str, type[BaseModel]]] = []

    for letter, name in runs.items():
        for case, record in zip(cases, records[name], strict=True):
            if record.status != "failed":
                values = material(case, record, references, chunks)
                values |= {"criteria": rubric.criteria, "answer": record.final_answer}
                user = rubric.fill(rubric.pointwise_user, values)
                jobs.append((f"point/{letter}/{case.id}", rubric.pointwise_system, user, Pointwise))
    for case, c, e in zip(cases, records["c"], records[runs["e"]], strict=True):
        if needs_comparison(c, e):
            for order, (first, second) in {"ce": (c, e), "ec": (e, c)}.items():
                values = material(case, c, references, chunks)
                values |= {"answer A": first.final_answer, "answer B": second.final_answer}
                user = rubric.fill(rubric.pairwise_user, values)
                jobs.append((f"pair/{order}/{case.id}", rubric.pairwise_system, user, Pairwise))

    saved = {}
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        saved = {reply.key: reply for reply in map(Reply.model_validate_json, lines)}
    todo = [job for job in jobs if job[0] not in saved]
    log(f"{len(jobs)} judgements: {len(saved)} saved, {len(todo)} to ask")
    if todo:
        client, lock = make_client(), Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

        def work(job: tuple[str, str, str, type[BaseModel]]) -> None:
            key, system, user, schema = job
            reply = ask(client, rubric, key, system, user, schema)
            with lock, path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(reply.model_dump_json() + "\n")
                saved[key] = reply

        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(work, todo))
    return {key: saved[key] for key, *_ in jobs}


def material(
    case: EvalCase, record: AnswerRecord, references: dict[str, str], chunks: dict[str, str]
) -> dict[str, str]:
    """The parts of the prompt that both modes share."""
    return {
        "question": case.question,
        "retrieved_evidence": evidence_text(record, chunks),
        "yes if should_abstain": "yes" if case.should_abstain else "no",
        "reference answer": references[case.id],
    }


def needs_comparison(c: AnswerRecord, e: AnswerRecord) -> bool:
    """Identical texts and failed answers are decided without a call."""
    return "failed" not in (c.status, e.status) and c.final_answer != e.final_answer


# --- Results ---


class Agreement(BaseModel):
    """Judge against hand labels for one criterion."""

    kappa: float | None
    same_score: int
    within_one: int
    answers: int
    trusted: bool


class JudgeResults(BaseModel):
    """Everything the report needs from the judge."""

    means: dict[str, dict[str, float]]  # criterion -> system letter -> mean score
    averages: dict[str, float]
    scores: dict[str, dict[str, dict[str, int] | None]]  # system letter -> case -> scores
    failed: dict[str, int]
    pairs: dict[str, Literal["c", "e", "tie", "judge failed"]]
    pairs_without_call: int
    position_changed: int  # pairs where the two orders named different winners
    calls: int
    retries: int
    input_tokens: int
    output_tokens: int
    cost: float
    agreement: dict[str, Agreement]


def quadratic_kappa(first: Sequence[int], second: Sequence[int]) -> float | None:
    """Cohen's kappa with quadratic weights. None if no disagreement is expected by chance."""
    if len(first) != len(second) or not first:
        raise ValueError("Kappa needs two score lists of the same length")
    n = len(first)
    observed = sum((a - b) ** 2 for a, b in zip(first, second, strict=True)) / n
    expected = sum((a - b) ** 2 for a in first for b in second) / n**2
    return None if expected == 0 else 1 - observed / expected


def pair_winner(ce: str | None, ec: str | None) -> str:
    """Combine both orders. In "ce" the answer A is (c); in "ec" it is (e)."""
    if ce is None or ec is None:
        return "judge failed"
    first = {"A": "c", "B": "e", "tie": "tie"}[ce]
    second = {"A": "e", "B": "c", "tie": "tie"}[ec]
    return first if first == second else "tie"


def load_labels(folder: Path) -> list[dict[str, Any]]:
    """Read the hand labels and join them with the key."""

    def rows(name: str) -> list[dict[str, str]]:
        with (folder / name).open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    labels = []
    for sheet, key in zip(rows("hand_labels.csv"), rows("hand_labels_key.csv"), strict=True):
        scores = {criterion: int(sheet[criterion]) for criterion in CRITERIA}
        if sheet["id"] != key["id"] or not all(1 <= score <= 5 for score in scores.values()):
            raise ValueError(f"Label row {sheet['id']} is not valid")
        labels.append({"system": key["system"], "case_id": key["case_id"], "scores": scores})
    return labels


def summarise_judge(
    cases: Sequence[EvalCase],
    records: dict[str, list[AnswerRecord]],
    results: Results,
    replies: dict[str, Reply],
    labels: Sequence[dict[str, Any]],
) -> JudgeResults:
    """Average the scores, combine the pairs and compare with the hand labels."""
    runs = judged_runs(results.median_seed)
    scores: dict[str, dict[str, dict[str, int] | None]] = {}
    for letter, name in runs.items():
        scores[letter] = {}
        for record in records[name]:
            if record.status == "failed":
                scores[letter][record.question_id] = dict.fromkeys(CRITERIA, 1)
                continue
            verdict = replies[f"point/{letter}/{record.question_id}"].verdict
            scores[letter][record.question_id] = verdict and {c: verdict[c]["score"] for c in CRITERIA}
    valid = {letter: [s for s in group.values() if s] for letter, group in scores.items()}
    means = {c: {letter: fmean(s[c] for s in group) for letter, group in valid.items()} for c in CRITERIA}

    pairs, position_changed, without_call = {}, 0, 0
    for case, c, e in zip(cases, records["c"], records[runs["e"]], strict=True):
        if needs_comparison(c, e):
            found = [replies[f"pair/{order}/{case.id}"].verdict for order in ("ce", "ec")]
            ce, ec = (verdict and verdict["winner"] for verdict in found)
            pairs[case.id] = pair_winner(ce, ec)
            position_changed += ce == ec and ce in ("A", "B")
        else:
            without_call += 1
            failed = [r.status == "failed" for r in (c, e)]
            pairs[case.id] = "tie" if failed[0] == failed[1] else "e" if failed[0] else "c"

    agreement = {}
    for criterion in CRITERIA:
        both = [
            (label["scores"][criterion], judged[criterion])
            for label in labels
            if (judged := scores[label["system"]][label["case_id"]])
        ]
        human, judge = zip(*both, strict=True)
        kappa = quadratic_kappa(human, judge)
        agreement[criterion] = Agreement(
            kappa=kappa,
            same_score=sum(a == b for a, b in both),
            within_one=sum(abs(a - b) <= 1 for a, b in both),
            answers=len(both),
            trusted=kappa is not None and kappa >= TRUST_LIMIT,
        )

    calls = sum(reply.calls for reply in replies.values())
    inputs = sum(reply.input_tokens for reply in replies.values())
    outputs = sum(reply.output_tokens for reply in replies.values())
    return JudgeResults(
        means=means,
        averages={letter: fmean(means[c][letter] for c in CRITERIA) for letter in runs},
        scores=scores,
        failed={letter: sum(s is None for s in group.values()) for letter, group in scores.items()},
        pairs=pairs,
        pairs_without_call=without_call,
        position_changed=position_changed,
        calls=calls,
        retries=calls - len(replies),
        input_tokens=inputs,
        output_tokens=outputs,
        cost=inputs * INPUT_PRICE + outputs * OUTPUT_PRICE,
        agreement=agreement,
    )


def save_results(path: Path, judged: JudgeResults) -> None:
    text = json.dumps(judged.model_dump(), indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
