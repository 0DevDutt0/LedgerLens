"""VlmOutput to the phase 02 canonical types, by deterministic code (phase 03, design D7).

The model proposes strings; this module decides what they mean, with the same rules the OCR route uses
(src/ledgerlens/extract/header.py and lines.py):
- empty, whitespace or missing text is NULL, never zero;
- a header money value takes the three-letter code inside its own string if parse_money supports it,
  otherwise the header currency, otherwise it is UNKNOWN with the raw text kept (rulings R21 and R33);
- the header currency is PRESENT only when it is exactly three capital letters, else INVALID;
- symbols are never turned into codes, so a bare "$" or euro sign gives no currency;
- line money cells take the header currency only;
- quantities and tax rates must be plain decimals, units two to four capitals.
Dates also read month-name forms such as 03-Jan-1994; extract/dates.py is left unchanged so the phase 02
baselines stay reproducible. No field gets evidence: a VLM gives no boxes (C2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from ledgerlens.domain.documents import Header
from ledgerlens.domain.values import FieldState, FieldValue
from ledgerlens.extract.dates import parse_date
from ledgerlens.extract.header import CURRENCY_CODE
from ledgerlens.extract.money import EXPONENTS, parse_money
from ledgerlens.extract.schema import ExtractedLine
from ledgerlens.vlm.schema import VlmOutput

MONTH_NAME_FORMATS = ("%d-%b-%Y", "%d-%B-%Y", "%d %b %Y", "%d %B %Y")
KIND_BY_TYPE: dict[str | None, str] = {
    "invoice": "invoice",
    "purchase_order": "po",
    "goods_receipt": "gr",
    "other": "unknown",
    None: "unknown",
}
_CURRENCY = re.compile(r"[A-Z]{3}")
_QUANTITY = re.compile(r"^\d+(?:\.\d{1,3})?$")
_UNIT = re.compile(r"^[A-Z]{2,4}$")


@dataclass(frozen=True)
class MappedDocument:
    kind: str
    header: Header
    lines: tuple[ExtractedLine, ...]


def _text(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def _null() -> FieldValue:
    return FieldValue(state=FieldState.NULL)


def _plain(raw: str | None) -> FieldValue:
    text = _text(raw)
    return _null() if text is None else FieldValue(state=FieldState.PRESENT, raw=text, normalized=text)


def read_date(raw: str | None) -> FieldValue:
    text = _text(raw)
    if text is None:
        return _null()
    for fmt in MONTH_NAME_FORMATS:
        try:
            return FieldValue(state=FieldState.PRESENT, raw=text, normalized=datetime.strptime(text, fmt).date())
        except ValueError:
            continue
    return parse_date(text)


def read_currency(raw: str | None) -> FieldValue:
    text = _text(raw)
    if text is None:
        return _null()
    if _CURRENCY.fullmatch(text):
        return FieldValue(state=FieldState.PRESENT, raw=text, normalized=text)
    return FieldValue(state=FieldState.INVALID, raw=text)


def read_money(raw: str | None, header_currency: str | None) -> FieldValue:
    text = _text(raw)
    if text is None:
        return _null()
    embedded = CURRENCY_CODE.findall(text)
    code = embedded[0] if embedded and embedded[0] in EXPONENTS else header_currency
    if code is None:
        return FieldValue(state=FieldState.UNKNOWN, raw=text)
    return parse_money(text, code)


def _line_money(raw: str | None, header_currency: str | None) -> FieldValue:
    text = _text(raw)
    if text is None:
        return _null()
    if header_currency is None:
        return FieldValue(state=FieldState.UNKNOWN, raw=text)
    return parse_money(text, header_currency)


def _quantity(raw: str | None) -> FieldValue:
    text = _text(raw)
    if text is None:
        return _null()
    if not _QUANTITY.match(text):
        return FieldValue(state=FieldState.INVALID, raw=text)
    return FieldValue(state=FieldState.PRESENT, raw=text, normalized=format(Decimal(text).normalize(), "f"))


def _unit(raw: str | None) -> FieldValue:
    text = _text(raw)
    if text is None:
        return _null()
    if not _UNIT.match(text):
        return FieldValue(state=FieldState.INVALID, raw=text)
    return FieldValue(state=FieldState.PRESENT, raw=text, normalized=text)


def map_output(output: VlmOutput) -> MappedDocument:
    currency = read_currency(output.currency)
    header_currency = currency.normalized if currency.state is FieldState.PRESENT else None
    header = Header(
        supplier_name=_plain(output.supplier_name),
        supplier_tax_id=_plain(output.supplier_tax_id),
        document_number=_plain(output.document_number),
        document_date=read_date(output.document_date),
        due_date=read_date(output.due_date),
        po_reference=_plain(output.po_reference),
        currency=currency,
        subtotal=read_money(output.subtotal, header_currency),
        tax_total=read_money(output.tax_total, header_currency),
        total=read_money(output.total, header_currency),
    )
    lines = tuple(
        ExtractedLine(
            line_ref=f"L{index:03d}",
            sku=_plain(line.sku),
            description=_plain(line.description),
            quantity=_quantity(line.quantity),
            unit=_unit(line.unit),
            unit_price=_line_money(line.unit_price, header_currency),
            tax_rate_percent=_quantity(line.tax_rate_percent),
            line_total=_line_money(line.line_total, header_currency),
            tax_amount=_line_money(line.tax_amount, header_currency),
        )
        for index, line in enumerate(output.lines, start=1)
    )
    return MappedDocument(kind=KIND_BY_TYPE[output.document_type], header=header, lines=lines)
