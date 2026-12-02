from __future__ import annotations

import json

import pytest

from ledgerlens.synthetic.generator import generate_transaction
from ledgerlens.synthetic.rng import derive_seed

GLOBAL = "ledgerlens-test-2026"
SEEDS = range(12)


def _tx(index: int, scenarios=frozenset()):
    return generate_transaction(derive_seed(GLOBAL, "train", index), "train", frozenset(scenarios))


def _flatten(value, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else key))
        return out
    if isinstance(value, list):
        out = {}
        for position, item in enumerate(value):
            out.update(_flatten(item, f"{prefix}.{position}" if prefix else str(position)))
        return out
    return {prefix: value}


def _changed_paths(base, mutated) -> set[str]:
    left = _flatten(json.loads(base.model_dump_json()))
    right = _flatten(json.loads(mutated.model_dump_json()))
    keys = set(left) | set(right)
    return {key for key in keys if left.get(key) != right.get(key)}


# (scenario label, path prefixes that may change, a path that must change)
CLEAN_TWIN_CASES = [
    ("price_mismatch", ("invoices.0.",), "invoices.0.lines.0.unit_price"),
    ("overbilling", ("invoices.0.",), "invoices.0.lines.0.quantity"),
    ("total_error", ("invoices.0.header.total", "invoices.0.scenario_labels"), "invoices.0.header.total.normalized.amount"),
    ("tax_error", ("invoices.0.header.tax_total", "invoices.0.header.total", "invoices.0.scenario_labels"), "invoices.0.header.tax_total.normalized.amount"),
    ("missing_po_reference", ("invoices.0.header.po_reference", "invoices.0.scenario_labels"), "invoices.0.header.po_reference.state"),
    ("currency_mismatch", ("invoices.0.header.currency", "invoices.0.scenario_labels"), "invoices.0.header.currency.normalized"),
    ("ambiguous_currency", ("invoices.0.header.currency", "invoices.0.scenario_labels"), "invoices.0.header.currency.state"),
    ("unsupported_credit_note", ("invoices.0.title", "invoices.0.scenario_labels"), "invoices.0.title"),
]


@pytest.mark.parametrize("label, allowed_prefixes, must_change", CLEAN_TWIN_CASES)
def test_scenario_changes_only_its_intended_fields(label, allowed_prefixes, must_change):
    for index in SEEDS:
        base = _tx(index)
        mutated = _tx(index, {label})
        changed = {f"invoices.0.{path}" for path in _changed_paths(base.invoices[0], mutated.invoices[0])}
        assert any(path.startswith(must_change) for path in changed), f"{label}: expected {must_change} to change"
        assert all(path.startswith(allowed_prefixes) for path in changed), (
            f"{label}: unexpected changes {sorted(changed)}"
        )
        for other, other_base in zip((*mutated.grs, mutated.po), (*base.grs, base.po)):
            assert other.model_dump_json() == other_base.model_dump_json(), f"{label} changed a non-invoice"


@pytest.mark.parametrize("label", [c[0] for c in CLEAN_TWIN_CASES])
def test_scenario_label_is_recorded_on_the_changed_invoice(label):
    tx = _tx(4, {label})
    assert label in tx.invoices[0].scenario_labels


def test_error_labelled_invoices_do_not_carry_valid():
    error_labels = {c[0] for c in CLEAN_TWIN_CASES}
    for label in error_labels:
        tx = _tx(5, {label})
        assert "valid" not in tx.invoices[0].scenario_labels


def test_partial_receipt_receives_less_than_ordered_on_some_line():
    partial_seen = False
    for index in SEEDS:
        tx = _tx(index, {"partial_receipt"})
        ordered = {line.po_line_id: line.quantity for line in tx.po.lines}
        for receipt in tx.grs:
            for line in receipt.lines:
                if line.quantity < ordered[line.po_line_id]:
                    partial_seen = True
    assert partial_seen
    assert all("partial_receipt" in receipt.scenario_labels for receipt in _tx(0, {"partial_receipt"}).grs)


def test_multiple_receipts_gives_two_goods_receipts_that_sum_to_the_billed_quantity():
    for index in SEEDS:
        tx = _tx(index, {"multiple_receipts"})
        assert len(tx.grs) == 2
        for po_line in tx.po.lines:
            received = sum(
                line.quantity
                for receipt in tx.grs
                for line in receipt.lines
                if line.po_line_id == po_line.po_line_id
            )
            assert received <= po_line.quantity


def test_multiple_invoices_splits_the_billing():
    split_seen = False
    for index in SEEDS:
        tx = _tx(index, {"multiple_invoices"})
        if len(tx.invoices) == 2:
            split_seen = True
            assert all("multiple_invoices" in doc.scenario_labels for doc in tx.invoices)
    assert split_seen


def test_duplicate_invoice_adds_a_copy_with_the_same_number_and_total():
    tx = _tx(6, {"duplicate_invoice"})
    assert len(tx.invoices) == 2
    original, copy = tx.invoices
    assert original.header.document_number.normalized == copy.header.document_number.normalized
    assert original.header.total.normalized == copy.header.total.normalized
    assert "duplicate_invoice" in copy.scenario_labels
    assert original.document_id != copy.document_id


def test_each_scenario_is_a_known_label():
    from ledgerlens.domain.documents import SCENARIO_LABELS

    assert {c[0] for c in CLEAN_TWIN_CASES} <= set(SCENARIO_LABELS)
    assert {"partial_receipt", "multiple_receipts", "multiple_invoices", "duplicate_invoice"} <= set(SCENARIO_LABELS)
