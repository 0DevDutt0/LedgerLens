"""The pre-registered model selection rule (phase 03, design D15 with amendment A1; plan Task 13).

Score: the mean of three numbers from the screening runs, weighted equally: synthetic header micro-F1,
synthetic priced-line F1 (invoices and purchase orders only; goods-receipt lines can never match in the
phase 02 scorer) and FATURA-subset header micro-F1. Each model counts with its better prompt mode.

Eligibility: a configuration whose warm p50 latency per page is over the cap is ineligible, unless every
configuration is, in which case the cap is dropped and each keeps a note that says so. A configuration
the caller already marked ineligible never ranks.

Ranking: take the best remaining score; everything within TIE_DELTA of it forms a group; the group's
smallest model (then the lower warm p50) ranks next; repeat on the rest. choose() then runs the fit probe
down the ranking: the first passing candidate is the primary, and the fallback is the highest-ranked passing
2B-class model (or, when the primary is itself 2B-class, the next passing candidate).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

LATENCY_CAP_S = 20.0
TIE_DELTA = 0.02
PROBE_HEADROOM_BYTES = 3 * 1024**3
SMALL_MODEL_BILLION = 2.0
_EPSILON = 1e-9


@dataclass(frozen=True)
class ConfigScore:
    model: str
    size_billion: float
    mode: str
    budget: str
    synthetic_header_f1: float
    synthetic_priced_line_f1: float
    fatura_header_f1: float
    warm_p50_s: float
    ineligible_reason: str | None = None
    note: str | None = None


def size_billion_of(model_name: str) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)b$", model_name)
    if match is None:
        raise ValueError(f"no size in the model name {model_name!r}")
    return float(match.group(1))


def score_of(config: ConfigScore) -> float:
    return (config.synthetic_header_f1 + config.synthetic_priced_line_f1 + config.fatura_header_f1) / 3


def best_mode_per_model(configs: Sequence[ConfigScore]) -> list[ConfigScore]:
    best: list[ConfigScore] = []
    for model in dict.fromkeys(config.model for config in configs):
        group = [config for config in configs if config.model == model]
        best.append(max(group, key=lambda c: (score_of(c), -c.warm_p50_s, c.mode)))
    return best


def partition(
    configs: Sequence[ConfigScore], latency_cap_s: float = LATENCY_CAP_S
) -> tuple[list[ConfigScore], list[ConfigScore]]:
    """(eligible, ineligible). The latency cap is dropped, with a note, when every usable configuration is over it."""
    usable = [config for config in configs if config.ineligible_reason is None]
    broken = [config for config in configs if config.ineligible_reason is not None]
    over = [config for config in usable if config.warm_p50_s > latency_cap_s]
    if usable and len(over) == len(usable):
        note = f"latency cap of {latency_cap_s:g} s dropped: every candidate is over it"
        return [replace(config, note=note) for config in usable], broken
    flagged = [
        replace(config, ineligible_reason=f"warm p50 {config.warm_p50_s:.1f} s is over the {latency_cap_s:g} s cap")
        for config in over
    ]
    return [config for config in usable if config.warm_p50_s <= latency_cap_s], broken + flagged


def rank(
    configs: Sequence[ConfigScore], latency_cap_s: float = LATENCY_CAP_S, tie_delta: float = TIE_DELTA
) -> list[ConfigScore]:
    eligible, _ = partition(best_mode_per_model(configs), latency_cap_s)
    remaining = list(eligible)
    ranking: list[ConfigScore] = []
    while remaining:
        top = max(score_of(config) for config in remaining)
        group = [config for config in remaining if top - score_of(config) <= tie_delta + _EPSILON]
        pick = min(group, key=lambda c: (c.size_billion, c.warm_p50_s, c.model))
        ranking.append(pick)
        remaining.remove(pick)
    return ranking


def choose(
    ranking: Sequence[ConfigScore], probe_passes: Callable[[ConfigScore], bool]
) -> tuple[ConfigScore | None, ConfigScore | None]:
    """(primary, fallback). The probe runs only as far down the ranking as needed, once per candidate."""
    results: dict[str, bool] = {}

    def passes(config: ConfigScore) -> bool:
        if config.model not in results:
            results[config.model] = bool(probe_passes(config))
        return results[config.model]

    primary = next((config for config in ranking if passes(config)), None)
    if primary is None:
        return None, None
    later = [config for config in ranking if config is not primary]
    if primary.size_billion <= SMALL_MODEL_BILLION:
        after = ranking[list(ranking).index(primary) + 1 :]
        fallback = next((config for config in after if passes(config)), None)
    else:
        fallback = next((config for config in later if config.size_billion <= SMALL_MODEL_BILLION and passes(config)), None)
    return primary, fallback
