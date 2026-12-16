"""Standard P@k, condensed R-Prec and macro-F1 with invalid gold in lm_eval.opencteval.metrics."""

import pytest

from lm_eval.api.metrics import f1_score
from lm_eval.opencteval.metrics import (
    INVALID_GOLD,
    P5_score,
    P10_score,
    R_prec_score,
    macro_labels,
)


def _items(query_id, rows):
    """rows: (doc_id, gold, pred, P(relevant)) -> harness ranking items (3 choices)."""
    return [
        (
            {"query_id": query_id, "doc_id": doc_id},
            gold,
            pred,
            [1 - p, 0.0, p],
        )
        for doc_id, gold, pred, p in rows
    ]


def test_p10_counts_relevant_by_gold_not_predictions():
    # Ranked by P(relevant): d1..d4. Gold relevant: d1, d3. Every prediction "not relevant" (0):
    # the old metric (precision of predicted labels) gave 0, standard P@10 is 2/10.
    items = _items(
        "q1",
        [("d1", 2, 0, 0.9), ("d2", 0, 0, 0.8), ("d3", 1, 0, 0.7), ("d4", 0, 0, 0.1)],
    )
    assert P10_score(items) == pytest.approx(0.2)
    assert P5_score(items) == pytest.approx(0.4)


def test_p10_divides_by_k_and_averages_queries():
    items = _items("q1", [("a", 2, 2, 0.9)]) + _items(
        "q2", [("b", 0, 0, 0.9), ("c", 0, 0, 0.8)]
    )
    # q1: 1/10; q2: no relevant document, counts as 0.
    assert P10_score(items) == pytest.approx(0.05)


def test_r_prec_condensed_list():
    # R = 2 relevant scored documents; top 2 = d1 (rel), d2 (not) -> 0.5.
    items = _items(
        "q1",
        [("d1", 2, 0, 0.9), ("d2", 0, 2, 0.8), ("d3", 1, 0, 0.7)],
    )
    # A query with no relevant document is skipped.
    items += _items("q2", [("x", 0, 0, 0.5)])
    assert R_prec_score(items) == pytest.approx(0.5)


def test_ties_broken_by_doc_id_descending():
    items = _items("q1", [("d1", 0, 0, 0.5), ("d2", 2, 0, 0.5)])
    # d2 ranks first on the tie, R = 1 -> 1.0.
    assert R_prec_score(items) == pytest.approx(1.0)


def test_macro_f1_ignores_invalid_gold_class():
    # Four-way task; one sample's gold is not a choice (-100) and was predicted as class 0.
    items = [(0, 0), (1, 1), (2, 2), (3, 3), (INVALID_GOLD, 0)]
    # Class 0: tp 1, fp 1 -> F1 2/3; classes 1-3: F1 1 -> macro (2/3 + 3) / 4.
    assert f1_score(items) == pytest.approx((2 / 3 + 3) / 4)
    assert INVALID_GOLD not in macro_labels([0, INVALID_GOLD], [1])


def test_binary_f1_unchanged():
    items = [(1, 1), (0, 1), (1, 0), (0, 0)]
    assert f1_score(items) == pytest.approx(0.5)
