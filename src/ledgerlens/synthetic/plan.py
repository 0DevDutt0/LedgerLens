"""Scenario plan: which labels each transaction carries (phase 01).

Drawn from its own seeded stream, separate from the document generator, so the label mix is
reproducible and can be changed without touching document content.
"""

from __future__ import annotations

import random

from ledgerlens.synthetic.rng import derive_seed

PLAN_ERRORS = (
    "overbilling",
    "price_mismatch",
    "total_error",
    "tax_error",
    "missing_po_reference",
    "currency_mismatch",
    "ambiguous_currency",
    "unsupported_credit_note",
    "duplicate_invoice",
)
PLAN_STRUCTURAL = ("partial_receipt", "multiple_receipts", "multiple_invoices")
CLEAN_SHARE = 0.55


def scenario_plan(global_seed: str, index: int) -> frozenset[str]:
    rng = random.Random(derive_seed(global_seed, "scenario-plan", index))
    if rng.random() < CLEAN_SHARE:
        return frozenset()
    labels = {PLAN_ERRORS[rng.randrange(len(PLAN_ERRORS))]}
    if rng.random() < 0.3:
        labels.add(PLAN_STRUCTURAL[rng.randrange(len(PLAN_STRUCTURAL))])
    return frozenset(labels)
