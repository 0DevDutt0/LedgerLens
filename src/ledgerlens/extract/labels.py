"""Fixed label vocabulary for header fields (phase 02, decision D10).

Phrases are generic invoice terms. They are not copied from the synthetic generator's templates.
A phrase matches a run of whole words, ignoring case and a trailing colon. The `po number` phrase
belongs to document_number for purchase orders and goods receipts, and to po_reference for invoices.
For unknown documents it belongs to neither (ruling R1).
"""

from __future__ import annotations

HEADER_FIELDS: tuple[str, ...] = (
    "document_number",
    "po_reference",
    "document_date",
    "due_date",
    "currency",
    "subtotal",
    "tax_total",
    "total",
    "supplier_name",
    "supplier_tax_id",
)

LABELS: dict[str, tuple[str, ...]] = {
    "document_number": ("invoice no", "invoice number", "invoice #", "document no", "document number", "gr number", "gr no"),
    "po_reference": ("po reference", "purchase order", "po no"),
    "document_date": ("invoice date", "order date", "receipt date", "issue date"),
    "due_date": ("due date", "payment due"),
    "currency": ("currency",),
    "subtotal": ("subtotal", "sub total"),
    "tax_total": ("tax total", "total tax", "vat total", "sales tax"),
    "total": ("total", "total due", "amount due", "grand total"),
    "supplier_name": ("supplier", "vendor", "seller"),
    "supplier_tax_id": ("tax id", "vat number", "vat no"),
}

PO_NUMBER = "po number"
PO_NUMBER_FIELD = {"invoice": "po_reference", "po": "document_number", "gr": "document_number", "unknown": None}

SUMMARY_WORDS: frozenset[str] = frozenset({"subtotal", "total", "tax", "vat", "balance"})
COLUMN_WORDS: dict[str, str] = {
    "description": "description",
    "item": "description",
    "sku": "sku",
    "qty": "quantity",
    "quantity": "quantity",
    "unit": "unit",
    "price": "unit_price",
    "amount": "line_total",
    "total": "line_total",
    "tax": "tax_amount",
    "%": "tax_rate_percent",
}


def phrase_owners(kind: str) -> dict[str, tuple[str, ...]]:
    """The phrases each field accepts for a document of this kind."""
    owners = {field: tuple(phrases) for field, phrases in LABELS.items()}
    target = PO_NUMBER_FIELD[kind]
    if target is not None:
        owners[target] = owners[target] + (PO_NUMBER,)
    return owners
