import numpy as np
from ledgerlens.eval.bootstrap import counts_from_outcomes, micro_f1_from_counts, paired_bootstrap_difference
from ledgerlens.eval.scorer import summarise

OUTCOMES = ("correct", "wrong", "missing", "flagged", "extra", "both_absent", "unscored")


def _outcome_dicts(n, seed):
    rng = np.random.default_rng(seed)
    return [{f"f{j}": OUTCOMES[rng.integers(0, len(OUTCOMES))] for j in range(6)} for _ in range(n)]


def test_counts_from_outcomes_ignores_both_absent_and_unscored():
    counts = counts_from_outcomes([{"a": "correct", "b": "both_absent", "c": "unscored", "d": "flagged"}, {"a": "extra"}])
    assert counts.tolist() == [[1, 0, 0, 1, 0], [0, 0, 0, 0, 1]]  # columns: correct, wrong, missing, flagged, extra


def test_micro_f1_from_counts_matches_the_phase_02_summarise():
    for seed in range(5):
        outcomes = _outcome_dicts(40, seed)
        assert micro_f1_from_counts(counts_from_outcomes(outcomes)) == summarise(outcomes)["micro"]["f1"]


def test_micro_f1_is_zero_when_every_denominator_is_zero():
    assert micro_f1_from_counts(np.zeros((3, 5), dtype=int)) == 0.0


def test_identical_inputs_give_a_zero_difference_and_a_zero_width_interval():
    counts = counts_from_outcomes(_outcome_dicts(50, 1))
    mean, low, high = paired_bootstrap_difference(counts, counts)
    assert (mean, low, high) == (0.0, 0.0, 0.0)


def test_a_clear_difference_has_an_interval_above_zero():
    good = counts_from_outcomes([{"a": "correct", "b": "correct", "c": "wrong"} for _ in range(60)])
    bad = counts_from_outcomes([{"a": "correct", "b": "wrong", "c": "missing"} for _ in range(60)])
    mean, low, high = paired_bootstrap_difference(good, bad)
    assert mean > 0 and low > 0 and high >= low
    assert paired_bootstrap_difference(bad, good)[2] < 0


def test_bootstrap_is_deterministic_for_a_seed_and_differs_across_seeds():
    a, b = counts_from_outcomes(_outcome_dicts(80, 2)), counts_from_outcomes(_outcome_dicts(80, 3))
    assert paired_bootstrap_difference(a, b, seed=0) == paired_bootstrap_difference(a, b, seed=0)
    assert paired_bootstrap_difference(a, b, seed=0) != paired_bootstrap_difference(a, b, seed=1)
