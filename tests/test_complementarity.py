import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import complementarity as cp


def row(is_original, gold, pred, family=None, mode="original"):
    return (is_original, gold, pred, family, mode, False)


def test_majority_breaks_ties_with_the_first_member():
    assert cp.majority(["E", "C", "C"]) == "C"
    assert cp.majority(["E", "C", None]) == "E"


def test_align_matches_rows_to_ids_and_rejects_a_mismatch():
    groups = {"s1": [row(True, "E", "E"), row(False, "E", "C", "F2", "append_definition")]}
    out = cp.align(groups, {"s1": ["a", "b"]})
    assert out["b"][1][2] == "C" and out["a"][0] == "s1"
    with pytest.raises(ValueError):
        cp.align(groups, {"s1": ["a"]})


def test_combine_votes_per_row_and_keeps_the_first_members_gold():
    systems = {
        "U": {"a": ("s1", row(True, "E", "E")), "b": ("s1", row(False, "E", "C", "F2", "append_definition"))},
        "G": {"a": ("s1", row(True, "E", "C")), "b": ("s1", row(False, "E", "C", "F2", "append_definition"))},
        "F": {"a": ("s1", row(True, "E", "E")), "b": ("s1", row(False, "E", "E", "F2", "append_definition"))},
    }
    groups = cp.combine(systems, ["U", "G", "F"], ["a", "b"])
    assert [r[2] for r in groups["s1"]] == ["E", "C"]
    assert cp.gold_accuracy(groups, ["s1"]) == 0.5
