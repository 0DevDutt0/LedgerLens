import dataclasses

import pytest
from ledgerlens.vlm.selection import (
    LATENCY_CAP_S,
    PROBE_HEADROOM_BYTES,
    TIE_DELTA,
    ConfigScore,
    best_mode_per_model,
    choose,
    partition,
    rank,
    score_of,
    size_billion_of,
)


def _c(model, size, score, p50=5.0, mode="zero_shot", budget="M", reason=None):
    """A config whose three numbers all equal `score`, so score_of is exactly `score`."""
    return ConfigScore(model, size, mode, budget, score, score, score, p50, reason)


def test_constants_match_the_design():
    assert (LATENCY_CAP_S, TIE_DELTA, PROBE_HEADROOM_BYTES) == (20.0, 0.02, 3 * 1024**3)


def test_score_of_is_the_mean_of_the_three_numbers():
    config = ConfigScore("m", 4, "zero_shot", "M", 0.6, 0.3, 0.9, 5.0)
    assert score_of(config) == pytest.approx(0.6)


def test_size_from_the_model_name():
    assert [size_billion_of(n) for n in ("qwen3.5-4b", "qwen3-vl-4b", "qwen3.5-2b", "qwen3-vl-2b", "qwen3.5-0.8b")] == [4, 4, 2, 2, 0.8]
    with pytest.raises(ValueError):
        size_billion_of("mystery")


def test_best_mode_per_model_keeps_the_higher_score():
    zero, few = _c("a", 4, 0.50), _c("a", 4, 0.60, mode="few_shot")
    other = _c("b", 2, 0.40)
    assert best_mode_per_model([zero, few, other]) == [few, other]
    slower, faster = _c("c", 4, 0.5, p50=9.0), _c("c", 4, 0.5, p50=4.0, mode="few_shot")
    assert best_mode_per_model([slower, faster]) == [faster]  # equal score: the lower p50


def test_highest_mean_score_ranks_first():
    ranking = rank([_c("a", 4, 0.50), _c("b", 4, 0.70), _c("c", 4, 0.60)])
    assert [c.model for c in ranking] == ["b", "c", "a"]


def test_models_within_0_02_tie_to_the_smaller_then_the_lower_p50():
    near = rank([_c("big", 4, 0.700, p50=9.0), _c("small", 2, 0.685, p50=5.0)])
    assert [c.model for c in near] == ["small", "big"]
    far = rank([_c("big", 4, 0.700), _c("small", 2, 0.678)])
    assert [c.model for c in far] == ["big", "small"]
    same_size = rank([_c("slow", 4, 0.700, p50=12.0), _c("fast", 4, 0.690, p50=6.0)])
    assert [c.model for c in same_size] == ["fast", "slow"]
    exactly = rank([_c("big", 4, 0.70), _c("small", 2, 0.68)])
    assert [c.model for c in exactly] == ["small", "big"]  # a gap of exactly 0.02 is a tie


def test_the_tie_group_is_measured_from_the_best_remaining_score():
    ranking = rank([_c("a", 4, 0.70), _c("b", 2, 0.69), _c("c", 0.8, 0.68), _c("d", 4, 0.50)])
    assert [c.model for c in ranking] == ["c", "b", "a", "d"]  # a, b and c are all within 0.02 of 0.70; smallest first


def test_latency_over_20_s_is_ineligible_unless_every_configuration_is():
    fast, slow = _c("fast", 2, 0.50, p50=8.0), _c("slow", 4, 0.70, p50=25.0)
    eligible, ineligible = partition([fast, slow])
    assert eligible == [fast] and ineligible[0].model == "slow" and "20" in ineligible[0].ineligible_reason
    assert [c.model for c in rank([fast, slow])] == ["fast"]
    both_slow = partition([_c("a", 4, 0.6, p50=30.0), _c("b", 2, 0.5, p50=25.0)])
    assert len(both_slow[0]) == 2 and both_slow[1] == []
    assert all("cap" in (c.note or "") for c in both_slow[0])  # the cap is dropped and the report says so


def test_a_candidate_already_marked_ineligible_never_ranks():
    broken = _c("broken", 4, 0.9, reason="could not load")
    eligible, ineligible = partition([broken, _c("ok", 2, 0.5)])
    assert [c.model for c in eligible] == ["ok"] and ineligible == [broken]


def test_choose_runs_down_the_ranking_until_a_probe_passes():
    ranking = rank([_c("a", 4, 0.9), _c("b", 4, 0.8), _c("c", 2, 0.5)])
    calls = []

    def probe(config):
        calls.append(config.model)
        return config.model != "a"

    primary, _ = choose(ranking, probe)
    assert primary.model == "b" and calls[:2] == ["a", "b"]


def test_fallback_is_the_highest_ranked_passing_2b_class_model():
    ranking = rank([_c("big", 4, 0.9), _c("mid", 4, 0.8), _c("two-a", 2, 0.6), _c("two-b", 2, 0.5)])
    primary, fallback = choose(ranking, lambda c: c.model != "two-a")
    assert (primary.model, fallback.model) == ("big", "two-b")


def test_fallback_is_the_next_passing_candidate_when_the_primary_is_2b_class():
    ranking = rank([_c("two", 2, 0.9), _c("big", 4, 0.7), _c("tiny", 0.8, 0.5)])
    primary, fallback = choose(ranking, lambda c: c.model != "big")
    assert (primary.model, fallback.model) == ("two", "tiny")


def test_choose_returns_none_when_nothing_passes_and_a_primary_alone_has_no_fallback():
    assert choose(rank([_c("a", 4, 0.5)]), lambda c: False) == (None, None)
    primary, fallback = choose(rank([_c("a", 4, 0.5)]), lambda c: True)
    assert primary.model == "a" and fallback is None


def test_config_score_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        _c("a", 4, 0.5).model = "b"
