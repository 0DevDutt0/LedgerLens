from datetime import datetime, timezone
from decimal import Decimal

from ledgerlens.domain.geometry import BoundingBox
from ledgerlens.domain.values import FieldState
from ledgerlens.extract.header import EvidenceContext, extract_header
from ledgerlens.extract.lines import extract_lines
from ledgerlens.extract.tokens import Token

CTX = EvidenceContext(
    document_sha256="a" * 64,
    route="native_text",
    created_at=datetime(2026, 12, 3, tzinfo=timezone.utc),
    model_revision=None,
)


def tok(text, x0, y0, x1, y1):
    return Token(text=text, box=BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1), page_index=0, source="native_text", score=None)


def table_tokens():
    # Header row at y=300: Description, Qty, Unit, Price, Amount.
    # Item rows at y=320 (Widget, qty 2, EA, 10.00, 20.00) and y=340 (Gadget, qty 1, EA, 5.00, 5.00).
    # Summary row at y=360: "Subtotal" 25.00.
    return [
        tok("Description", 10, 300, 70, 312), tok("Qty", 200, 300, 220, 312), tok("Unit", 260, 300, 290, 312),
        tok("Price", 330, 300, 365, 312), tok("Amount", 420, 300, 470, 312),
        tok("Widget", 10, 320, 60, 332), tok("2", 200, 320, 210, 332), tok("EA", 260, 320, 275, 332),
        tok("10.00", 330, 320, 370, 332), tok("20.00", 420, 320, 460, 332),
        tok("Gadget", 10, 340, 60, 352), tok("1", 200, 340, 210, 352), tok("EA", 260, 340, 275, 352),
        tok("5.00", 330, 340, 365, 352), tok("5.00", 420, 340, 455, 352),
        tok("Subtotal", 300, 360, 380, 372), tok("25.00", 420, 360, 460, 372),
    ]


def test_subtotal_is_not_total():
    # "Subtotal" 1,000.00 on the row above "Total" 1,100.00; "Currency" "USD" on its own row.
    tokens = [tok("Subtotal", 300, 700, 380, 712), tok("1,000.00", 450, 700, 500, 712),
              tok("Total", 300, 720, 340, 732), tok("1,100.00", 450, 720, 500, 732),
              tok("Currency", 10, 40, 60, 52), tok("USD", 70, 40, 100, 52)]
    h = extract_header(tokens, "invoice", CTX)
    assert h.total.state is FieldState.PRESENT and h.total.normalized.amount == Decimal("1100.00")
    assert h.subtotal.normalized.amount == Decimal("1000.00")
    assert h.currency.normalized == "USD"


def test_two_totals_with_different_values_are_ambiguous():
    tokens = [tok("Total", 300, 720, 340, 732), tok("1,100.00", 450, 720, 500, 732),
              tok("Total", 300, 760, 340, 772), tok("1,150.00", 450, 760, 500, 772)]
    assert extract_header(tokens, "invoice", CTX).total.state is FieldState.AMBIGUOUS


def test_summary_rows_are_not_lines():
    lines = extract_lines(table_tokens(), CTX, "USD")
    assert len(lines) == 2
    assert lines[0].description.normalized == "Widget" and lines[0].quantity.normalized == "2"
    assert lines[1].line_ref == "L002"


def test_po_number_on_invoice_is_po_reference():
    tokens = [tok("PO Number:", 10, 40, 80, 52), tok("PO-77", 100, 40, 140, 52)]
    h = extract_header(tokens, "invoice", CTX)
    assert h.po_reference.normalized == "PO-77" and h.document_number.state is FieldState.NULL


def test_missing_label_gives_null():
    h = extract_header([tok("Invoice", 10, 10, 50, 22), tok("Total", 300, 720, 340, 732)], "invoice", CTX)
    assert h.due_date.state is FieldState.NULL


def test_evidence_carries_the_page_index():
    page_two = Token(text="Invoice No: INV-9", box=BoundingBox(x0=10, y0=40, x1=140, y1=52), page_index=1,
                     source="native_text", score=None)
    h = extract_header([page_two], "invoice", CTX)
    assert h.document_number.normalized == "INV-9"
    assert h.document_number.evidence[0].page_index == 1


def test_value_below_the_label_is_used_in_its_column_band():
    tokens = [tok("Supplier", 10, 40, 70, 52), tok("ACME", 12, 60, 50, 72), tok("Far", 300, 60, 330, 72)]
    h = extract_header(tokens, "invoice", CTX)
    assert h.supplier_name.state is FieldState.PRESENT and h.supplier_name.normalized == "ACME"


def test_long_description_stays_in_the_description_column_and_line_total_is_read():
    # Header: SKU, Description, Qty, Unit, Unit price (price), Tax %, Line total (total).
    tokens = [
        tok("SKU", 10, 300, 40, 312), tok("Description", 60, 300, 130, 312), tok("Qty", 200, 300, 220, 312),
        tok("Unit", 250, 300, 280, 312), tok("price", 330, 300, 365, 312), tok("Tax", 380, 300, 400, 312),
        tok("%", 405, 300, 415, 312), tok("Line", 430, 300, 455, 312), tok("total", 458, 300, 490, 312),
        tok("FLT-239", 10, 320, 60, 332), tok("Filter", 60, 320, 95, 332), tok("cartridge", 100, 320, 150, 332),
        tok("steel", 160, 320, 190, 332), tok("3/8in", 195, 320, 230, 332), tok("40", 200, 320, 215, 332),
        tok("PK", 250, 320, 265, 332), tok("209.99", 330, 320, 365, 332), tok("20", 405, 320, 415, 332),
        tok("8,399.60", 440, 320, 490, 332),
        tok("Subtotal", 300, 360, 380, 372), tok("8,399.60", 440, 360, 490, 372),
    ]
    lines = extract_lines(tokens, CTX, "USD")
    assert len(lines) == 1
    line = lines[0]
    assert line.sku.normalized == "FLT-239"
    assert line.description.normalized == "Filter cartridge steel 3/8in"
    assert line.quantity.normalized == "40" and line.unit.normalized == "PK"
    assert line.unit_price.normalized.amount == Decimal("209.99")
    assert line.line_total.normalized.amount == Decimal("8399.60")
    assert line.tax_rate_percent.normalized == "20"
