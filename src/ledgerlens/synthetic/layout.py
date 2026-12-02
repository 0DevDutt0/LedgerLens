"""Layout: turns a ground-truth document into pages of text runs and rules.

Coordinates are PDF points on a 612 x 792 page, origin at the top-left. The raster and PDF
renderers draw the same layout, so one set of boxes applies to both outputs.

Boxes built here are ground-truth annotations. They are not extraction evidence: evidence
belongs to extraction outputs (phase 06). Raw strings are the text as printed on the page.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from reportlab.pdfbase import pdfmetrics

from ledgerlens.domain.annotations import AnnotatedField, AnnotationDocument, PageSize
from ledgerlens.domain.documents import GroundTruthDocument
from ledgerlens.domain.geometry import BoundingBox
from ledgerlens.domain.values import FieldState, FieldValue
from ledgerlens.synthetic.fonts import pdf_font_name, register_fonts
from ledgerlens.synthetic.generator import SYMBOLS
from ledgerlens.synthetic.vendors import Vendor

DPI = 150
PX_PER_PT = DPI / 72.0
PAGE_W_PT = 612.0
PAGE_H_PT = 792.0
PAGE_W_PX = round(PAGE_W_PT * PX_PER_PT)
PAGE_H_PX = round(PAGE_H_PT * PX_PER_PT)
ASCENT = 0.72
DESCENT = 0.24
CELL_PAD = 4.0
HEADER_FIELDS = (
    "supplier_name",
    "supplier_tax_id",
    "document_number",
    "document_date",
    "due_date",
    "po_reference",
    "currency",
    "subtotal",
    "tax_total",
    "total",
)
RIGHT_BLOCK = (
    ("document_number", "Number"),
    ("document_date", "Date"),
    ("due_date", "Due"),
    ("po_reference", "PO reference"),
    ("currency", "Currency"),
)
TOTAL_ROWS = (("subtotal", "Subtotal"), ("tax_total", "Tax"), ("total", "Total"))
PRICED_COLUMNS = (
    ("sku", 70.0, "left"),
    ("description", None, "left"),
    ("qty", 46.0, "right"),
    ("unit", 40.0, "left"),
    ("unit_price", 62.0, "right"),
    ("tax_rate", 40.0, "right"),
    ("line_total", 66.0, "right"),
)
RECEIPT_COLUMNS = (
    ("sku", 70.0, "left"),
    ("description", None, "left"),
    ("qty", 46.0, "right"),
    ("unit", 40.0, "left"),
)


@dataclass(frozen=True)
class Style:
    family: str
    align: str
    date_format: str
    currency_style: str
    margin: float
    rules: bool


def style_for(template_index: int) -> Style:
    return Style(
        family=("Sans", "Serif", "Mono")[template_index % 3],
        align="left" if template_index % 2 == 0 else "right",
        date_format=("ISO", "US", "EU")[(template_index // 2) % 3],
        currency_style="code" if (template_index // 3) % 2 == 0 else "symbol",
        margin=(36.0, 42.0, 48.0)[(template_index // 4) % 3],
        rules=template_index % 2 == 0,
    )


@dataclass(frozen=True)
class Run:
    text: str
    x: float
    baseline: float
    size: float
    family: str
    bold: bool
    page_index: int
    box: tuple[float, float, float, float]
    field: str | None = None


@dataclass(frozen=True)
class Rule:
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class PageLayout:
    index: int
    runs: tuple[Run, ...]
    rules: tuple[Rule, ...]
    width_pt: float = PAGE_W_PT
    height_pt: float = PAGE_H_PT


@dataclass(frozen=True)
class LayoutResult:
    pages: tuple[PageLayout, ...]
    field_runs: dict[str, Run]


class _Builder:
    def __init__(self, page_count: int) -> None:
        self.runs: list[list[Run]] = [[] for _ in range(page_count)]
        self.rules: list[list[Rule]] = [[] for _ in range(page_count)]
        self.field_runs: dict[str, Run] = {}

    def text(
        self,
        page: int,
        x: float,
        baseline: float,
        text: str,
        size: float,
        family: str,
        *,
        bold: bool = False,
        align: str = "left",
        field: str | None = None,
    ) -> None:
        width = pdfmetrics.stringWidth(text, pdf_font_name(family, bold), size)
        left = x - width if align == "right" else x
        box = (left, baseline - ASCENT * size, left + width, baseline + DESCENT * size)
        run = Run(text, left, baseline, size, family, bold, page, box, field)
        self.runs[page].append(run)
        if field is not None:
            self.field_runs[field] = run

    def rule(self, page: int, x0: float, y0: float, x1: float, y1: float) -> None:
        self.rules[page].append(Rule(x0, y0, x1, y1))

    def result(self) -> LayoutResult:
        pages = tuple(
            PageLayout(index=index, runs=tuple(runs), rules=tuple(self.rules[index]))
            for index, runs in enumerate(self.runs)
        )
        return LayoutResult(pages=pages, field_runs=dict(self.field_runs))


def _format_date(value: date, style: Style) -> str:
    if style.date_format == "ISO":
        return value.isoformat()
    if style.date_format == "US":
        return value.strftime("%m/%d/%Y")
    return value.strftime("%d.%m.%Y")


def _format_money(amount: Decimal, currency: str, style: Style) -> str:
    number = f"{amount:,.2f}"
    if style.currency_style == "code":
        return f"{currency} {number}"
    return f"{SYMBOLS[currency]}{number}"


def _format_quantity(quantity: Decimal) -> str:
    return str(int(quantity)) if quantity == quantity.to_integral_value() else str(quantity)


def _header_value(document: GroundTruthDocument, name: str, style: Style) -> str | None:
    field: FieldValue = getattr(document.header, name)
    if field.state is FieldState.NULL:
        return None
    if field.state is FieldState.AMBIGUOUS:
        return field.raw
    value = field.normalized
    if name in ("document_date", "due_date") and isinstance(value, date):
        return _format_date(value, style)
    if name in ("subtotal", "tax_total", "total"):
        return _format_money(value.amount, value.currency, style)
    if name == "currency":
        return str(value)
    return str(value)


def _columns_for(document: GroundTruthDocument) -> tuple[tuple[str, float | None, str], ...]:
    return PRICED_COLUMNS if document.document_kind != "gr" else RECEIPT_COLUMNS


def layout_document(document: GroundTruthDocument, vendor: Vendor) -> LayoutResult:
    register_fonts()
    style = style_for(vendor.template_index)
    builder = _Builder(document.page_count)
    margin = style.margin
    right_edge = PAGE_W_PT - margin
    avail = PAGE_W_PT - 2 * margin
    family = style.family

    title_x = margin if style.align == "left" else right_edge
    builder.text(0, title_x, margin + 28, document.title, 18, family, bold=True, align=style.align)

    supplier = document.header.supplier_name.normalized
    builder.text(0, margin, margin + 52, str(supplier), 11, family, bold=True, field="supplier_name")
    tax_id = document.header.supplier_tax_id.normalized
    builder.text(0, margin, margin + 67, str(tax_id), 9, family, field="supplier_tax_id")

    row_y = margin + 52
    label_x = right_edge - 170
    for name, label in RIGHT_BLOCK:
        printed = _header_value(document, name, style)
        if printed is None:
            continue
        builder.text(0, label_x, row_y, label, 9.5, family)
        builder.text(0, right_edge, row_y, printed, 9.5, family, align="right", field=name)
        row_y += 14

    table_y = max(row_y, margin + 67) + 26
    columns = _columns_for(document)
    fixed = sum(width for _, width, _ in columns if width is not None)
    description_width = avail - fixed
    edges: list[tuple[str, float, float, str]] = []
    left = margin
    for name, width, align in columns:
        span = description_width if width is None else width
        edges.append((name, left, left + span, align))
        left += span

    def cell_x(left_edge: float, right_edge_cell: float, align: str) -> float:
        return right_edge_cell - CELL_PAD if align == "right" else left_edge + CELL_PAD

    for name, left_edge, right_edge_cell, align in edges:
        label = {
            "sku": "SKU", "description": "Description", "qty": "Qty", "unit": "Unit",
            "unit_price": "Unit price", "tax_rate": "Tax %", "line_total": "Line total",
        }[name]  # fmt: skip
        if document.document_kind == "gr" and name == "qty":
            label = "Qty received"
        builder.text(
            0, cell_x(left_edge, right_edge_cell, align), table_y, label, 8.5, family, bold=True,
            align="right" if align == "right" else "left",
        )  # fmt: skip
    if style.rules:
        builder.rule(0, margin, table_y + 4, PAGE_W_PT - margin, table_y + 4)

    line_y = table_y
    for index, line in enumerate(document.lines, start=1):
        line_y += 15
        cells = {
            "sku": line.sku,
            "description": line.description,
            "qty": _format_quantity(line.quantity),
            "unit": line.unit,
        }
        if document.document_kind != "gr":
            cells["unit_price"] = f"{line.unit_price.amount:,.2f}"
            cells["tax_rate"] = str(line.tax_rate_percent)
            cells["line_total"] = f"{line.line_total.amount:,.2f}"
        field_for = {"qty": "quantity"}
        for name, left_edge, right_edge_cell, align in edges:
            text = cells[name]
            builder.text(
                0,
                cell_x(left_edge, right_edge_cell, align),
                line_y,
                text,
                8.5,
                family,
                align="right" if align == "right" else "left",
                field=f"line_{index}_{field_for.get(name, name)}",
            )
    if style.rules:
        builder.rule(0, margin, line_y + 6, PAGE_W_PT - margin, line_y + 6)

    if document.document_kind != "gr":
        totals_page = 1 if document.page_count == 2 else 0
        if totals_page == 1:
            builder.text(0, margin, PAGE_H_PT - margin - 10, "Continued on the next page", 8.5, family)
        totals_y = margin + 40 if totals_page == 1 else line_y + 34
        for name, label in TOTAL_ROWS:
            field = getattr(document.header, name)
            if field.state is not FieldState.PRESENT:
                continue
            value = _format_money(field.normalized.amount, field.normalized.currency, style)
            builder.text(totals_page, right_edge - 110, totals_y, label, 9.5, family, bold=name == "total", align="right")
            builder.text(totals_page, right_edge, totals_y, value, 9.5, family, bold=name == "total", align="right", field=name)
            totals_y += 15

    return builder.result()


def _annotation_value(document: GroundTruthDocument, name: str, run: Run) -> FieldValue:
    if name.startswith("line_"):
        _, number, cell = name.split("_", 2)
        line = document.lines[int(number) - 1]
        normalized = {
            "sku": line.sku,
            "description": line.description,
            "quantity": _format_quantity(line.quantity),
            "unit": line.unit,
            "unit_price": line.unit_price,
            "tax_rate": str(line.tax_rate_percent) if line.tax_rate_percent is not None else None,
            "line_total": line.line_total,
        }[cell]
        return FieldValue(state=FieldState.PRESENT, raw=run.text, normalized=normalized)
    header: FieldValue = getattr(document.header, name)
    return FieldValue(state=header.state, raw=run.text, normalized=header.normalized)


def build_annotations(document: GroundTruthDocument, layout: LayoutResult) -> AnnotationDocument:
    fields = []
    for name, run in layout.field_runs.items():
        x0, y0, x1, y1 = run.box
        box = BoundingBox(x0=x0 * PX_PER_PT, y0=y0 * PX_PER_PT, x1=x1 * PX_PER_PT, y1=y1 * PX_PER_PT)
        fields.append(
            AnnotatedField(
                name=name,
                page_index=run.page_index,
                box=box,
                value=_annotation_value(document, name, run),
            )
        )
    pages = tuple(PageSize(width_px=PAGE_W_PX, height_px=PAGE_H_PX) for _ in layout.pages)
    return AnnotationDocument(schema_version=1, page_dpi=DPI, pages=pages, fields=tuple(fields))
