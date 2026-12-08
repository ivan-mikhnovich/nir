"""Pair-level splits and validation-only calibration for the hierarchy study."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict
from fractions import Fraction
from random import Random

from src.metrics import evaluate_1to1
from src.runners.consistency import THRESHOLDS as THRESHOLDS
from src.runners.consistency import above
from src.taxonomy import Alignment


def folds(
    n: int, validation_size: int = 4, seed: int = 42
) -> list[tuple[list[int], list[int], int]]:
    """Hold out each pair once, validating on its next neighbors in a shuffled ring."""
    if not 1 <= validation_size <= n - 2:
        raise ValueError(
            "a fold needs at least one training, validation and test pair"
        )
    order = list(range(n))
    Random(seed).shuffle(order)
    ring = order + order
    splits = []
    for i, test in enumerate(order):
        cut = i + 1 + validation_size
        splits.append((ring[cut : i + n], ring[i + 1 : cut], test))
    return sorted(splits, key=lambda split: split[2])


def _choose_threshold(validation: list[tuple[Alignment, Alignment]]) -> float:
    if not validation:
        raise ValueError("threshold selection requires validation pairs")
    # The number of pairs is constant across the grid, so maximizing the sum
    # maximizes the mean. Exact sums give mathematical ties to the smaller cut.
    sums = [Fraction(0)] * len(THRESHOLDS)
    for prediction, gold in validation:
        reference = gold.as_pairs()
        counts = [0] * len(THRESHOLDS)
        hits = [0] * len(THRESHOLDS)
        for match in prediction.matches:
            # Bin by the highest inclusive threshold passed, without rematching.
            i = bisect_right(THRESHOLDS, match.confidence) - 1
            if i >= 0:
                counts[i] += 1
                hits[i] += (match.source_id, match.target_id) in reference
        kept = correct = 0
        for i in reversed(range(len(THRESHOLDS))):
            kept += counts[i]
            correct += hits[i]
            if correct:
                sums[i] += Fraction(2 * correct, kept + len(reference))
    return THRESHOLDS[max(range(len(sums)), key=sums.__getitem__)]


def evaluate_fold(
    validation: list[tuple[Alignment, Alignment]],
    test_prediction: Alignment,
    test_gold: Alignment,
) -> dict:
    """Calibrate on validation (greedy prediction, gold) pairs; score one held-out pair."""
    threshold = _choose_threshold(validation)
    calibrated = above(test_prediction, threshold)
    raw = evaluate_1to1(test_prediction, test_gold)
    filtered = (
        raw
        if calibrated.match_count == test_prediction.match_count
        else evaluate_1to1(calibrated, test_gold)
    )
    return {
        "threshold": threshold,
        "raw": asdict(raw),
        "calibrated": asdict(filtered),
        "matches": [
            [m.source_id, m.target_id, float(m.confidence)]
            for m in test_prediction.matches
        ],
    }
