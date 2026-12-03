"""Line-item extraction from word tokens (phase 02, decision D10).

The header row is the first row with at least two column words. Each column's x-centre comes from
its header word. A row that holds a summary word (subtotal, total, tax, vat, balance) ends the table.
Within each row:
- a SKU-shaped word goes to the sku column;
- a two-to-four capital-letter word goes to the unit column;
- a numeric word goes to the nearest numeric column by x-centre (quantity, unit price, tax amount,
  tax rate, line total);
- every other word is description text, kept in left-to-right order.

This keeps a long description in one column while numbers still find their own column. Lines are
numbered L001, L002, and so on. Money cells take the header currency, or are UNKNOWN when there is
none (ruling R21).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal

from ledgerlens.domain.geometry import BoundingBox
from ledgerlens.domain.values import Evidence, FieldState, FieldValue
from ledgerlens.extract.header import EvidenceContext, transforms_for
from ledgerlens.extract.labels import COLUMN_WORDS, SUMMARY_WORDS
from ledgerlens.extract.money import parse_money
from ledgerlens.extract.rows import Word, group_rows, words_from_tokens
from ledgerlens.extract.schema import ExtractedLine
from ledgerlens.extract.tokens import Token

QUANTITY = re.compile(r"^\d+(?:\.\d{1,3})?$")
UNIT = re.compile(r"^[A-Z]{2,4}$")
SKU_SHAPE = re.compile(r"^[A-Z]{2,5}-?\d{2,6}$")
NUMERIC_CELL = re.compile(r"^-?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?$|^-?\d+(?:[.,]\d+)?$")
NUMERIC_COLUMNS = ("quantity", "unit_price", "tax_amount", "tax_rate_percent", "line_total")
MONEY_COLUMNS = frozenset({"unit_price", "line_total", "tax_amount"})
QUANTITY_COLUMNS = frozenset({"quantity", "tax_rate_percent"})


def _x_centre(word: Word) -> float:
    return (word.box.x0 + word.box.x1) / 2


def _union(boxes: Sequence[BoundingBox]) -> BoundingBox:
    return BoundingBox(
        x0=min(b.x0 for b in boxes),
        y0=min(b.y0 for b in boxes),
        x1=max(b.x1 for b in boxes),
        y1=max(b.y1 for b in boxes),
    )


def _evidence(box: BoundingBox, page_index: int, context: EvidenceContext) -> Evidence:
    return Evidence(
        document_sha256=context.document_sha256,
        page_index=page_index,
        box=box,
        coordinate_convention="px_topleft_v1",
        transform_chain=transforms_for(context, page_index),
        extraction_route=context.route,
        model_revision=context.model_revision,
        created_at=context.created_at,
    )


def _cell_value(column: str, words: list[Word], context: EvidenceContext, currency: str | None) -> FieldValue:
    if not words:
        return FieldValue(state=FieldState.NULL)
    text = " ".join(word.text for word in words)
    box = _union([word.box for word in words])
    if column in MONEY_COLUMNS:
        if currency is None:
            return FieldValue(state=FieldState.UNKNOWN, raw=text)
        parsed = parse_money(text, currency)
    elif column in QUANTITY_COLUMNS:
        if not QUANTITY.match(text):
            return FieldValue(state=FieldState.INVALID, raw=text)
        parsed = FieldValue(state=FieldState.PRESENT, raw=text, normalized=format(Decimal(text).normalize(), "f"))
    elif column == "unit":
        parsed = (
            FieldValue(state=FieldState.PRESENT, raw=text, normalized=text)
            if UNIT.match(text)
            else FieldValue(state=FieldState.INVALID, raw=text)
        )
    else:
        parsed = FieldValue(state=FieldState.PRESENT, raw=text, normalized=text)
    if parsed.state is not FieldState.PRESENT:
        return parsed
    return FieldValue(
        state=FieldState.PRESENT,
        raw=parsed.raw,
        normalized=parsed.normalized,
        evidence=(_evidence(box, words[0].page_index, context),),
    )


def _assign(row: list[Word], columns: dict[str, float]) -> dict[str, list[Word]]:
    cells: dict[str, list[Word]] = {column: [] for column in columns}
    numeric = [column for column in NUMERIC_COLUMNS if column in columns]
    text_words: list[Word] = []
    sku_taken = False
    for word in row:
        if "sku" in columns and not sku_taken and SKU_SHAPE.match(word.text):
            cells["sku"].append(word)
            sku_taken = True
        elif "unit" in columns and UNIT.match(word.text):
            cells["unit"].append(word)
        elif numeric and NUMERIC_CELL.match(word.text):
            nearest = min(numeric, key=lambda column: abs(_x_centre(word) - columns[column]))
            cells[nearest].append(word)
        else:
            text_words.append(word)
    if "description" in columns:
        cells["description"].extend(text_words)
    return cells


def extract_lines(tokens: Sequence[Token], context: EvidenceContext, currency: str | None) -> tuple[ExtractedLine, ...]:
    rows = group_rows(words_from_tokens(tokens))
    header_index = next(
        (index for index, row in enumerate(rows) if sum(1 for word in row if word.norm in COLUMN_WORDS) >= 2),
        None,
    )
    if header_index is None:
        return ()
    columns: dict[str, float] = {}
    for word in rows[header_index]:
        column = COLUMN_WORDS.get(word.norm)
        if column is not None and column not in columns:
            columns[column] = _x_centre(word)
    lines: list[ExtractedLine] = []
    for row in rows[header_index + 1 :]:
        if any(word.norm in SUMMARY_WORDS for word in row):
            break
        cells = _assign(row, columns)
        if not any(cells.values()):
            continue
        values = {column: _cell_value(column, words, context, currency) for column, words in cells.items()}
        absent = FieldValue(state=FieldState.NULL)
        lines.append(
            ExtractedLine(
                line_ref=f"L{len(lines) + 1:03d}",
                sku=values.get("sku", absent),
                description=values.get("description", absent),
                quantity=values.get("quantity", absent),
                unit=values.get("unit", absent),
                unit_price=values.get("unit_price", absent),
                tax_rate_percent=values.get("tax_rate_percent", absent),
                line_total=values.get("line_total", absent),
                tax_amount=values.get("tax_amount", absent),
            )
        )
    return tuple(lines)
