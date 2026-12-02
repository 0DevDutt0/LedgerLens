from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from ledgerlens.synthetic.generator import generate_transaction
from ledgerlens.synthetic.layout import layout_document
from ledgerlens.synthetic.render_pdf import render_pdf
from ledgerlens.synthetic.render_raster import render_png
from ledgerlens.synthetic.rng import derive_seed

GLOBAL = "ledgerlens-test-2026"
CENT = Decimal("0.01")


def _tx(index: int, split: str = "train", scenarios=frozenset()):
    return generate_transaction(derive_seed(GLOBAL, split, index), split, frozenset(scenarios))


def test_derive_seed_is_stable_and_depends_on_split_and_index():
    assert derive_seed(GLOBAL, "train", 1) == derive_seed(GLOBAL, "train", 1)
    assert derive_seed(GLOBAL, "train", 1) != derive_seed(GLOBAL, "validation", 1)
    assert derive_seed(GLOBAL, "train", 1) != derive_seed(GLOBAL, "train", 2)


def test_same_seed_gives_identical_ground_truth_bytes():
    first, second = _tx(7), _tx(7)
    assert [doc.model_dump_json() for doc in first.documents] == [
        doc.model_dump_json() for doc in second.documents
    ]


def test_same_seed_gives_identical_rendered_bytes():
    first, second = _tx(7), _tx(7)
    layout_a = layout_document(first.invoices[0], first.vendor)
    layout_b = layout_document(second.invoices[0], second.vendor)
    assert render_png(layout_a.pages[0]) == render_png(layout_b.pages[0])
    assert render_pdf(layout_a) == render_pdf(layout_b)


def test_different_seeds_give_different_documents():
    assert _tx(1).documents[0].model_dump_json() != _tx(2).documents[0].model_dump_json()


def test_line_totals_and_header_totals_follow_the_arithmetic():
    for index in range(20):
        tx = _tx(index)
        for doc in (tx.po, *tx.invoices):
            subtotal = Decimal("0")
            tax = Decimal("0")
            for line in doc.lines:
                expected = (line.quantity * line.unit_price.amount).quantize(CENT, rounding=ROUND_HALF_UP)
                assert line.line_total.amount == expected
                subtotal += line.line_total.amount
                tax += line.tax_amount.amount
            assert doc.header.subtotal.normalized.amount == subtotal
            assert doc.header.tax_total.normalized.amount == tax
            assert doc.header.total.normalized.amount == subtotal + tax


def test_invoices_and_receipts_reference_the_purchase_order():
    for index in range(10):
        tx = _tx(index)
        po_number = tx.po.header.document_number.normalized
        for doc in (*tx.grs, *tx.invoices):
            assert doc.header.po_reference.normalized == po_number


def test_group_keys_are_shared_by_every_document_in_a_transaction():
    tx = _tx(3)
    keys = {(doc.group_keys.vendor_id, doc.group_keys.transaction_id) for doc in tx.documents}
    assert keys == {(tx.vendor.vendor_id, tx.transaction_id)}


def test_base_documents_are_valid_and_labelled_valid():
    for index in range(10):
        tx = _tx(index)
        for doc in tx.documents:
            assert "valid" in doc.scenario_labels
