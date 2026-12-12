import math

from evals.metrics import context_precision, context_recall, dedupe_docs, hit_at, mrr

G = {"a", "b"}


def test_dedupe_keeps_first_rank():
    assert dedupe_docs(["x", "a", "x", "b", "a"]) == ["x", "a", "b"]


def test_recall():
    assert context_recall(["a", "x", "b"], G, 3) == 1.0
    assert context_recall(["a", "x", "b"], G, 2) == 0.5
    assert math.isnan(context_recall(["a"], set(), 3))


def test_precision_rewards_early_ranks():
    assert context_precision(["a", "b", "x"], G, 3) == 1.0
    # relevant at ranks 2 and 3: (1/2 + 2/3) / 2
    assert abs(context_precision(["x", "a", "b"], G, 3) - (0.5 + 2 / 3) / 2) < 1e-9
    assert context_precision(["x", "y"], G, 2) == 0.0


def test_mrr_and_hit():
    assert mrr(["x", "y", "b"], G) == 1 / 3
    assert mrr(["x"], G) == 0.0
    assert hit_at(["x", "a"], G, 1) == 0.0 and hit_at(["x", "a"], G, 2) == 1.0
