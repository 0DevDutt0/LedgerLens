from datetime import date
from decimal import Decimal

from ledgerlens.domain.values import FieldState, Money
from ledgerlens.vlm.mapping import (
    KIND_BY_TYPE,
    MONTH_NAME_FORMATS,
    map_output,
    read_currency,
    read_date,
    read_money,
)
from ledgerlens.vlm.schema import HEADER_STRING_FIELDS, VlmLine, VlmOutput


def _gbp(amount):
    return Money(amount=Decimal(amount), currency="GBP", exponent=2)


def test_month_name_formats_are_the_four_printed_forms():
    assert MONTH_NAME_FORMATS == ("%d-%b-%Y", "%d-%B-%Y", "%d %b %Y", "%d %B %Y")


def test_dates():
    assert (read_date("2026-06-03").state, read_date("2026-06-03").normalized) == (FieldState.PRESENT, date(2026, 6, 3))
    assert read_date("03-Jan-1994").normalized == date(1994, 1, 3)
    assert read_date("3 January 1994").normalized == date(1994, 1, 3)
    assert read_date("31/12/2021").normalized == date(2021, 12, 31)
    assert read_date("03/04/2021").state is FieldState.AMBIGUOUS
    assert read_date("2021-02-30").state is FieldState.INVALID
    assert read_date("not a date").state is FieldState.INVALID
    assert read_date("").state is FieldState.NULL and read_date(None).state is FieldState.NULL
    assert read_date("  2026-06-03 ").raw == "2026-06-03"


def test_currency():
    assert read_currency("GBP").state is FieldState.PRESENT and read_currency("GBP").normalized == "GBP"
    assert read_currency("$").state is FieldState.INVALID
    assert read_currency("€").state is FieldState.INVALID
    assert read_currency("gbp").state is FieldState.INVALID
    assert read_currency("GB").state is FieldState.INVALID
    assert read_currency(None).state is FieldState.NULL and read_currency(" ").state is FieldState.NULL


def test_money_follows_the_phase_02_rule():
    own_code = read_money("GBP 13,327.45", None)
    assert (own_code.state, own_code.normalized, own_code.raw) == (FieldState.PRESENT, _gbp("13327.45"), "GBP 13,327.45")
    assert read_money("13,327.45", "GBP").normalized == _gbp("13327.45")
    assert read_money("EUR 5.00", "USD").normalized == Money(amount=Decimal("5.00"), currency="EUR", exponent=2)
    assert read_money("€1.234,50", "EUR").normalized == Money(amount=Decimal("1234.50"), currency="EUR", exponent=2)
    for raw in ("$ 13,327.45", "13,327.45", "CHF 10.00"):
        unknown = read_money(raw, None)
        assert unknown.state is FieldState.UNKNOWN and unknown.raw == raw and unknown.normalized is None
    assert read_money("10.00", "CHF").state is FieldState.UNSUPPORTED
    assert read_money("", "GBP").state is FieldState.NULL and read_money(None, "GBP").state is FieldState.NULL


def test_an_unparseable_amount_is_invalid_never_zero():
    value = read_money("abc", "GBP")
    assert value.state is FieldState.INVALID and value.normalized is None and value.raw == "abc"


def test_header_text_fields_are_present_with_the_printed_text():
    mapped = map_output(
        VlmOutput(supplier_name=" Halvex Industrial Inc ", supplier_tax_id="TX698061471", document_number="INV-787840-1", po_reference="PO-787840")
    )
    header = mapped.header
    assert (header.supplier_name.state, header.supplier_name.normalized, header.supplier_name.raw) == (
        FieldState.PRESENT, "Halvex Industrial Inc", "Halvex Industrial Inc",
    )  # fmt: skip
    assert header.supplier_tax_id.normalized == "TX698061471"
    assert header.document_number.normalized == "INV-787840-1"
    assert header.po_reference.normalized == "PO-787840"


def test_header_money_uses_the_header_currency_and_dates_are_read():
    mapped = map_output(
        VlmOutput(
            currency="GBP", subtotal="13,327.45", tax_total="GBP 925.88", total="14,253.33",
            document_date="2026-06-03", due_date="03-Jul-2026",
        )
    )  # fmt: skip
    header = mapped.header
    assert header.currency.normalized == "GBP"
    assert header.subtotal.normalized == _gbp("13327.45")
    assert header.tax_total.normalized == _gbp("925.88")
    assert header.total.normalized == _gbp("14253.33")
    assert header.document_date.normalized == date(2026, 6, 3) and header.due_date.normalized == date(2026, 7, 3)


def test_a_symbol_is_never_turned_into_a_code():
    mapped = map_output(VlmOutput(currency="£", total="13.00"))
    assert mapped.header.currency.state is FieldState.INVALID
    assert mapped.header.total.state is FieldState.UNKNOWN


def test_lines_follow_the_phase_02_rule():
    line = VlmLine(sku="VLV-669", description="Seal ring std 12V", quantity="10", unit="KG", unit_price="605.65", tax_rate_percent="7", line_total="6,056.50", tax_amount="423.96")
    other = VlmLine(quantity="1,5", unit="kg", description="Second")
    mapped = map_output(VlmOutput(currency="GBP", lines=(line, other)))
    first, second = mapped.lines
    assert (first.line_ref, second.line_ref) == ("L001", "L002")
    assert (first.quantity.state, first.quantity.normalized) == (FieldState.PRESENT, "10")
    assert first.unit.normalized == "KG" and first.sku.normalized == "VLV-669"
    assert first.unit_price.normalized == _gbp("605.65") and first.line_total.normalized == _gbp("6056.50")
    assert first.tax_amount.normalized == _gbp("423.96") and first.tax_rate_percent.normalized == "7"
    assert second.quantity.state is FieldState.INVALID and second.unit.state is FieldState.INVALID
    assert second.line_total.state is FieldState.NULL and second.sku.state is FieldState.NULL


def test_line_money_takes_the_header_currency_only():
    line = VlmLine(line_total="GBP 6,056.50")
    assert map_output(VlmOutput(lines=(line,))).lines[0].line_total.state is FieldState.UNKNOWN
    assert map_output(VlmOutput(currency="GBP", lines=(line,))).lines[0].line_total.normalized == _gbp("6056.50")


def test_quantities_are_canonical_decimal_strings_and_zero_is_a_real_value():
    mapped = map_output(VlmOutput(lines=(VlmLine(quantity="7.50"), VlmLine(quantity="0"), VlmLine(quantity="12"))))
    assert [line.quantity.normalized for line in mapped.lines] == ["7.5", "0", "12"]
    assert map_output(VlmOutput(lines=(VlmLine(),))).lines[0].quantity.state is FieldState.NULL


def test_kind_mapping():
    assert KIND_BY_TYPE == {"invoice": "invoice", "purchase_order": "po", "goods_receipt": "gr", "other": "unknown", None: "unknown"}
    for document_type, kind in KIND_BY_TYPE.items():
        assert map_output(VlmOutput(document_type=document_type)).kind == kind


def test_missing_fields_become_null_never_zero():
    mapped = map_output(VlmOutput())
    for field in HEADER_STRING_FIELDS:
        value = getattr(mapped.header, field)
        assert value.state is FieldState.NULL and value.normalized is None and value.raw is None
    assert mapped.lines == () and mapped.kind == "unknown"
    assert map_output(VlmOutput(total="")).header.total.state is FieldState.NULL
    assert map_output(VlmOutput(total="   ")).header.total.state is FieldState.NULL


def test_an_empty_lines_list_gives_no_lines():
    assert map_output(VlmOutput(document_type="invoice", lines=())).lines == ()


def test_no_evidence_and_unverified():
    full = VlmOutput(
        document_type="invoice", supplier_name="A", supplier_tax_id="B", document_number="C", document_date="2026-06-03",
        due_date="2026-07-03", po_reference="D", currency="GBP", subtotal="1.00", tax_total="0.20", total="1.20",
        lines=(VlmLine(sku="S", description="D", quantity="1", unit="EA", unit_price="1.00", tax_rate_percent="20", line_total="1.00", tax_amount="0.20"),),
    )  # fmt: skip
    mapped = map_output(full)
    values = [getattr(mapped.header, f) for f in HEADER_STRING_FIELDS]
    values += [getattr(mapped.lines[0], f) for f in ("sku", "description", "quantity", "unit", "unit_price", "tax_rate_percent", "line_total", "tax_amount")]
    assert all(value.state is FieldState.PRESENT for value in values)
    assert all(value.evidence == () and value.verification == "unverified" for value in values)
