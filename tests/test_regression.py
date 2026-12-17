"""The capability checks and perplexity, with a tiny random model."""

import math

import pytest
import torch

from northstar_hybrid import regression
from northstar_hybrid.config import TRAINING


@pytest.mark.parametrize(
    ("check", "good", "bad"),
    [
        ({"type": "contains_any", "words": ["5", "five"]}, "It is Five.", "It is 15."),
        ({"type": "contains_exact_case", "text": "HELLO"}, "HELLO!", "Hello!"),
        ({"type": "starts_with", "word": "yes"}, '"Yes", it is.', "Well, yes."),
        ({"type": "in_order", "words": ["1", "2", "3"]}, "1, 2,\n3", "1, 3, 2"),
        ({"type": "in_order", "words": ["1", "2"]}, "1 2", "12"),
        ({"type": "count_from_list", "words": ["red", "blue", "green"], "min": 2, "max": 2}, "Red, blue, red", "Red"),
        ({"type": "count_from_list", "words": ["red", "blue", "green"], "min": 2, "max": 2}, "red blue", "red blue green"),
        ({"type": "one_sentence_with_any", "words": ["dog"]}, "The dog ran 1.5 miles.", "The dog ran. It slept."),
        ({"type": "one_sentence_with_any", "words": ["dog"]}, "A dog!", "A cat."),
    ],
)
def test_instruction_checks(check, good, bad):
    assert regression.passes_check(good, check)
    assert not regression.passes_check(bad, check)
    assert not regression.passes_check("", check)


def test_every_supplied_check_is_known(project):
    items = regression.load_items(project.evaluation / "general_instructions.json")
    assert len(items) == 10
    for item in items:
        regression.passes_check("any text", item["check"])


class FixedModel:
    """TEST DOUBLE: gives the next token the probability 1/2 if it is token 1, the rest is shared."""

    device = torch.device("cpu")

    def __call__(self, input_ids, attention_mask):
        probabilities = torch.tensor([0.25, 0.5, 0.25]).log()
        return type("Output", (), {"logits": probabilities.expand(1, input_ids.shape[1], 3)})()


def test_log_probability_and_perplexity_by_hand():
    model = FixedModel()
    assert regression.log_probability(model, [0, 0], [1, 2]) == pytest.approx(math.log(0.5 * 0.25))
    # 3 answer tokens with probabilities 1/2, 1/4 and 1/2: (1/16) ** (-1/3)
    assert regression.perplexity(model, [([0], [1, 2]), ([0, 0], [1])]) == pytest.approx(16 ** (1 / 3))


def test_log_probability_matches_the_model_loss(tiny_loader):
    model, _ = tiny_loader(TRAINING)
    ids = torch.tensor([[5, 9, 3, 7, 2]])
    loss = model(input_ids=ids, labels=torch.tensor([[-100, -100, 3, 7, 2]])).loss
    assert regression.log_probability(model.eval(), [5, 9], [3, 7, 2]) == pytest.approx(-3 * float(loss), rel=1e-4)


def test_options_are_compared_per_character(monkeypatch):
    class Letters:
        def __call__(self, text, add_special_tokens):
            return {"input_ids": list(text)}

    seen = []

    def fake(model, prompt, continuation):
        seen.append(("".join(prompt), "".join(continuation)))
        return {" ab": -4.0, " abcdefgh": -8.0}["".join(continuation)]

    monkeypatch.setattr(regression, "log_probability", fake)
    item = {"question": "Why?", "choices": {"A": "ab", "B": "abcdefgh"}}

    assert regression.choose_option(None, Letters(), item) == "B"  # -1 per character beats -2
    assert seen[0] == ("Question: Why?\nAnswer:", " ab")
