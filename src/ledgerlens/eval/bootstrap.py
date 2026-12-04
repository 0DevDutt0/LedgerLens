"""Micro-F1 from outcome counts and a seeded paired document bootstrap (phase 03, design D14).

An outcome count row has five columns: correct, wrong, missing, flagged, extra. Micro precision, recall
and F1 follow the phase 02 scorer (docs/evaluation/phase02-scoring.md): precision = correct / (correct +
wrong + extra), recall = correct / (correct + wrong + missing + flagged), each 0 when its denominator is 0.

The bootstrap resamples documents once per draw and applies the same draw to both systems, so the
difference is paired. Documents within a template are correlated, so the interval it gives is narrower
than the truth; the report says so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

COLUMNS = ("correct", "wrong", "missing", "flagged", "extra")


def counts_from_outcomes(outcomes_list: Sequence[Mapping[str, str]]) -> np.ndarray:
    """One row per document: how many fields had each scored outcome. both_absent and unscored are not counted."""
    rows = np.zeros((len(outcomes_list), len(COLUMNS)), dtype=np.int64)
    for index, outcomes in enumerate(outcomes_list):
        for outcome in outcomes.values():
            if outcome in COLUMNS:
                rows[index, COLUMNS.index(outcome)] += 1
    return rows


def micro_f1_from_counts(counts: np.ndarray) -> float:
    totals = counts.sum(axis=0) if counts.ndim == 2 else counts
    correct, wrong, missing, flagged, extra = (int(value) for value in totals)
    precision_denominator = correct + wrong + extra
    recall_denominator = correct + wrong + missing + flagged
    precision = correct / precision_denominator if precision_denominator else 0.0
    recall = correct / recall_denominator if recall_denominator else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def paired_bootstrap_difference(
    counts_a: np.ndarray, counts_b: np.ndarray, resamples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """(mean difference, 2.5th percentile, 97.5th percentile) of micro-F1(a) minus micro-F1(b) over paired resamples."""
    counts_a, counts_b = np.asarray(counts_a), np.asarray(counts_b)
    if counts_a.shape != counts_b.shape or len(counts_a) == 0:
        raise ValueError("both count arrays need the same non-zero number of documents")
    n = len(counts_a)
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples)
    for draw in range(resamples):
        weights = np.bincount(rng.integers(0, n, size=n), minlength=n)
        differences[draw] = micro_f1_from_counts(weights @ counts_a) - micro_f1_from_counts(weights @ counts_b)
    return float(differences.mean()), float(np.percentile(differences, 2.5)), float(np.percentile(differences, 97.5))
