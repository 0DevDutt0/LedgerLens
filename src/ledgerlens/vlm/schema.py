"""Strict, bounded output schema for the VLM reply (phase 03, design D6; CONTRACTS C2 and C6).

The model is asked for one JSON object. Every value is a string copied as printed, or null. The models are
strict (a number is not a string), forbid unknown keys, and bound every string and the number of lines.
A key the model leaves out reads as None, which the mapping turns into a NULL field, never a zero.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ledgerlens.extract.schema import MAX_LINES

MAX_STRING_CHARS = 200
MAX_OUTPUT_CHARS = 32768
MAX_JSON_DEPTH = 4

HEADER_STRING_FIELDS = (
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
LINE_STRING_FIELDS = (
    "sku",
    "description",
    "quantity",
    "unit",
    "unit_price",
    "tax_rate_percent",
    "line_total",
    "tax_amount",
)

OptionalText = Annotated[str | None, Field(max_length=MAX_STRING_CHARS)]
DocumentType = Literal["invoice", "purchase_order", "goods_receipt", "other"]


class VlmLine(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    sku: OptionalText = None
    description: OptionalText = None
    quantity: OptionalText = None
    unit: OptionalText = None
    unit_price: OptionalText = None
    tax_rate_percent: OptionalText = None
    line_total: OptionalText = None
    tax_amount: OptionalText = None


class VlmOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    document_type: DocumentType | None = None
    supplier_name: OptionalText = None
    supplier_tax_id: OptionalText = None
    document_number: OptionalText = None
    document_date: OptionalText = None
    due_date: OptionalText = None
    po_reference: OptionalText = None
    currency: OptionalText = None
    subtotal: OptionalText = None
    tax_total: OptionalText = None
    total: OptionalText = None
    lines: tuple[VlmLine, ...] = Field(default=(), max_length=MAX_LINES)
