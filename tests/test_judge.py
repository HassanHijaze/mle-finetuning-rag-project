"""The judge, with a fake client instead of OpenAI."""

import json
import math
from pathlib import Path

import pytest

from northstar_hybrid import judge
from northstar_hybrid.benchmark import CRITERIA, all_cases
from northstar_hybrid.config import Settings
from northstar_hybrid.systems import AnswerRecord, RetrievedSource

ROOT = Path(__file__).parents[1]


def scores(value=3) -> dict:
    return {criterion: {"reason": "Because.", "score": value} for criterion in CRITERIA}


class FakeClient:
    """TEST DOUBLE: returns the given replies in order, then repeats the last one."""

    def __init__(self, *replies):
        self.replies, self.messages = list(replies), []

    def __call__(self, messages):
        self.messages.append([dict(message) for message in messages])
        return (self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]), 100, 10


@pytest.fixture
def rubric():
    return judge.Rubric(ROOT / "eval" / "judge_rubric.md")


def test_prompts_come_word_for_word_from_the_rubric(rubric):
    text = (ROOT / "eval" / "judge_rubric.md").read_text(encoding="utf-8")
    assert rubric.criteria in text
    assert all(f". {criterion}" in rubric.criteria for criterion in CRITERIA)
    for prompt in (rubric.pointwise_system, rubric.pairwise_system):
        assert prompt in text and prompt.startswith("You are a strict and fair evaluator")
    values = {
        "criteria": "RUBRIC", "question": "Q {{answer}}", "retrieved_evidence": "E", "yes if should_abstain": "no",
        "reference answer": "R", "answer": "A",
    }  # fmt: skip
    user = rubric.fill(rubric.pointwise_user, values)
    assert "<question>\nQ {{answer}}\n</question>" in user  # inserted text is never filled again
    assert "REFUSAL EXPECTED: no\nREFERENCE ANSWER: R\n" in user
    assert user.endswith("}")


@pytest.mark.parametrize(
    "reply",
    [
        "```json\n" + json.dumps(scores()) + "\n```",
        json.dumps(scores(6)),
        json.dumps(scores("3")),
        json.dumps(scores() | {"extra": 1}),
        json.dumps({k: v for k, v in scores().items() if k != "coherence"}),
        json.dumps(scores() | {"coherence": {"reason": "two\nlines", "score": 3}}),
        json.dumps(scores() | {"coherence": {"reason": " ", "score": 3}}),
        "",
    ],
)
def test_invalid_output_is_retried_once_then_failed(rubric, reply):
    client = FakeClient(reply, json.dumps(scores()))
    result = judge.ask(client, rubric, "k", "S", "U", judge.Pointwise)
    assert (result.calls, result.input_tokens, result.verdict) == (2, 200, scores())
    assert [m["role"] for m in client.messages[1]] == ["system", "user", "assistant", "user"]
    assert client.messages[1][-1]["content"].startswith("Your reply was not valid: ")

    result = judge.ask(FakeClient(reply), rubric, "k", "S", "U", judge.Pointwise)
    assert (result.calls, result.verdict, len(result.errors)) == (2, None, 2)


@pytest.mark.parametrize(
    ("ce", "ec", "winner"),
    [
        ("A", "B", "c"), ("B", "A", "e"), ("A", "A", "tie"), ("B", "B", "tie"), ("A", "tie", "tie"),
        ("tie", "tie", "tie"), (None, "B", "judge failed"), ("A", None, "judge failed"),
    ],
)  # fmt: skip
def test_a_win_must_hold_in_both_orders(ce, ec, winner):
    assert judge.pair_winner(ce, ec) == winner


def test_kappa_by_hand():
    assert judge.quadratic_kappa([1, 3, 5], [1, 3, 5]) == 1
    assert judge.quadratic_kappa([1, 5], [5, 1]) == -1
    # Observed (0 + 1 + 0 + 1) / 4 = 0.5. Expected: 14 for the 1 and 6 for each 3, so 32 / 16 = 2.
    assert math.isclose(judge.quadratic_kappa([1, 2, 3, 4], [1, 3, 3, 3]), 0.75)
    assert judge.quadratic_kappa([5, 5], [5, 5]) is None
    assert judge.quadratic_kappa([5, 5], [5, 4]) == 0


def make_records(cases, text) -> list[AnswerRecord]:
    hits = [RetrievedSource(doc_id="refunds", chunk_id="refunds#0", score=0.9)]
    return [
        AnswerRecord(
            system="c", seed=None, question_id=case.id, question=case.question, hits=hits, gate_status="retrieved",
            final_answer=text if i else "same", status="answered", latency_seconds=1,
        )
        for i, case in enumerate(cases)
    ]  # fmt: skip


def test_run_is_complete_blind_and_resumable(tmp_path):
    settings = Settings(root=ROOT)
    cases = all_cases(settings)
    records = {name: make_records(cases, f"Text {name}") for name in ("b", "c", "d-seed5", "e-seed5", "f")}

    def client(messages):
        pairwise = "Compare two answers" in messages[0]["content"]
        assert "seed" not in messages[1]["content"].split("<answer")[0]
        return json.dumps({"reason": "x", "winner": "A"} if pairwise else scores()), 1, 1

    path = tmp_path / "judge.jsonl"
    replies = judge.run_judge(settings, cases, records, 5, lambda: client, path, log=lambda _: None)
    # 5 systems x 32 cases, and 31 pairs in two orders, because one pair has identical texts.
    assert len(replies) == 160 + 62

    def no_client():
        raise AssertionError("saved replies must be reused")

    assert judge.run_judge(settings, cases, records, 5, no_client, path, log=lambda _: None) == replies
