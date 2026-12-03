"""Deterministic keyword classifier with abstention (phase 02, decision D9).

A score is the number of distinct keywords of a class that occur in the normalised text (lower
case, whitespace collapsed). A label is given only when the top class scores at least 2 and leads
the runner-up by at least 1. Otherwise the result is `unknown`, which is an abstention. Abstention
must never pick a kind (CONTRACTS C2: unknown evidence goes to review).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Label = Literal["invoice", "po", "gr", "unknown"]

KEYWORDS: dict[str, tuple[str, ...]] = {
    "invoice": ("invoice", "invoice no", "invoice number", "amount due", "bill to"),
    "po": ("purchase order", "po number", "po no", "ship to", "buyer"),
    "gr": ("goods receipt", "gr number", "gr no", "received by", "receipt"),
}
MIN_SCORE = 2
MIN_MARGIN = 1


@dataclass(frozen=True)
class ClassResult:
    label: Label
    scores: dict[str, int]


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def classify(text: str) -> ClassResult:
    """Label the document kind, or abstain with `unknown`."""
    normalised = _normalise(text)
    scores = {kind: sum(1 for keyword in keywords if keyword in normalised) for kind, keywords in KEYWORDS.items()}
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    (top_kind, top_score), (_, runner_score) = ranked[0], ranked[1]
    if top_score >= MIN_SCORE and top_score - runner_score >= MIN_MARGIN:
        return ClassResult(label=top_kind, scores=scores)  # type: ignore[arg-type]
    return ClassResult(label="unknown", scores=scores)
