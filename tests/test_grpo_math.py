from collections import Counter
from types import SimpleNamespace
import random

import pytest
import torch
from trl import GRPOTrainer

from src.grpo_trainer import GroupTrainer
from src.math_task import answer, correct, math_prompt


@pytest.mark.parametrize("text,gold", [
    ("Final answer: **$1,234.50**", "1234.5"),
    (r"\boxed{\frac{3}{4}}", "0.75"),
    ("Final answer is −3 dollars.", "-3"),
    ("#### 1.5e2", "150"), ("42", "42"),
    ("Final answer: 8\nFinal answer: 9", "9"),
])
def test_supported_math(text, gold):
    assert correct(answer(text), gold)


@pytest.mark.parametrize("text", ["we tried 42", "Final answer: 2 + 5",
                                  "Final answer: 1/0", "Final answer: 1,2", "Final answer: 3 or 4"])
def test_no_partial_numeric_credit(text):
    assert answer(text) is None


@pytest.mark.parametrize("mixed,expected", [(True, 1), (False, 0)])
def test_bounded_replacement(monkeypatch, mixed, expected):
    row = {"prompt": math_prompt("q"), "gold":"1"}
    state = object.__new__(GroupTrainer)
    state.__dict__.update(num_generations=2, dynamic=True, retries=1, cost=Counter(),
                            rng=random.Random(42), train_dataset=[row], _metrics={"train":{}},
                            processing_class=SimpleNamespace(batch_decode=lambda ids, **kw: ["1","2"]))
    def generate(self, inputs):
        active = self.cost["groups"] and mixed
        return {"completion_ids":None, "completion_mask":torch.ones(2, 1),
                "advantages":torch.tensor([1., -1.] if active else [0.,0.]), "num_items_in_batch":2}
    monkeypatch.setattr(GRPOTrainer, "_generate_and_score_completions", generate)
    batch = GroupTrainer._generate_and_score_completions(state, [row,row])
    assert state.cost["groups"] == 2 and state.cost["retries"] == 1
    assert state.cost["effective"] == expected
    assert bool(batch["completion_mask"].any()) == mixed
