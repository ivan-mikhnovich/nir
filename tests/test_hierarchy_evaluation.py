"""Behavioral tests for pair-level hierarchy folds and held-out threshold calibration."""

from collections import Counter

import pytest

from src.matching_rules import to_alignment
from src.runners.hierarchy_evaluation import evaluate_fold, folds


def test_folds_cover_pairs_without_leakage_and_rotate_validation():
    splits = folds(21, seed=7)
    assert splits == folds(21, seed=7)
    assert splits != folds(21, seed=8)
    pairs = set(range(21))
    assert Counter(test for _, _, test in splits) == dict.fromkeys(pairs, 1)
    assert Counter(i for _, val, _ in splits for i in val) == dict.fromkeys(
        pairs, 4
    )
    windows = {test: val for _, val, test in splits}
    for train, val, test in splits:
        assert (len(train), len(val)) == (16, 4)
        assert set(train) | set(val) | {test} == pairs
        # Consecutive pairs see the same ring shifted by one position.
        assert windows[val[0]][:3] == val[1:]


def test_threshold_is_validation_only_and_keeps_boundary_matches():
    val = to_alignment([("a", "x", 0.8), ("b", "y", 0.39)], "A", "B")
    val_gold = to_alignment([("a", "x", 1)], "A", "B")
    prediction = to_alignment([("c", "z", 0.4), ("d", "w", 0.3)], "C", "D")
    test_gold = to_alignment([("c", "z", 1)], "C", "D")
    alternate_gold = to_alignment([("d", "w", 1)], "C", "D")
    first = evaluate_fold([(val, val_gold)], prediction, test_gold)
    second = evaluate_fold([(val, val_gold)], prediction, alternate_gold)

    # Validation F1 is maximal across 0.4 to 0.8; choose the smallest cut.
    assert first["threshold"] == second["threshold"] == 0.4
    assert first["matches"] == [["c", "z", 0.4], ["d", "w", 0.3]]
    assert first["raw"]["f1"] == pytest.approx(2 / 3)
    assert first["calibrated"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "total_predicted": 1,
        "total_ground_truth": 1,
        "true_positives": 1,
    }
    assert second["calibrated"]["f1"] == 0.0


def test_threshold_weights_pairs_equally_instead_of_pooling_matches():
    # At a low cut the large pair is perfect but the two small pairs have F1
    # 1/3. At 0.4 the large pair scores zero while both small pairs are perfect.
    large = to_alignment([(str(i), str(i), 0.39) for i in range(10)], "A", "B")
    validation = [(large, large)]
    for source in ("C", "D"):
        right = [("a", "x", 0.4)]
        wrong = [(str(i), str(i), 0.39) for i in range(4)]
        validation.append(
            (
                to_alignment(right + wrong, source, "B"),
                to_alignment(right, source, "B"),
            )
        )
    assert evaluate_fold(validation, large, large)["threshold"] == 0.4
