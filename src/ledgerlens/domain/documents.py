"""Ground-truth documents: header fields, line items and scenario labels (phase 01).

Header fields are FieldValue objects, so an absent field is NULL and an unreadable one is AMBIGUOUS.
Scenario labels describe what is wrong with a document (or what structure it has); they are not
decisions. Decisions belong to the policy engine (phase 07).
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ledgerlens.domain.values import FieldState, FieldValue, Money

SCENARIO_LABELS: tuple[str, ...] = (
    "valid",
    "partial_receipt",
    "multiple_receipts",
    "multiple_invoices",
    "duplicate_invoice",
    "overbilling",
    "price_mismatch",
    "total_error",
    "tax_error",
    "missing_po_reference",
    "currency_mismatch",
    "ambiguous_currency",
    "unsupported_credit_note",
)
ScenarioLabel = Literal[
    "valid",
    "partial_receipt",
    "multiple_receipts",
    "multiple_invoices",
    "duplicate_invoice",
    "overbilling",
    "price_mismatch",
    "total_error",
    "tax_error",
    "missing_po_reference",
    "currency_mismatch",
    "ambiguous_currency",
    "unsupported_credit_note",
]
DocumentKind = Literal["invoice", "po", "gr"]
ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


def _absent() -> FieldValue:
    return FieldValue(state=FieldState.NULL)


class Header(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    supplier_name: FieldValue = Field(default_factory=_absent)
    supplier_tax_id: FieldValue = Field(default_factory=_absent)
    document_number: FieldValue = Field(default_factory=_absent)
    document_date: FieldValue = Field(default_factory=_absent)
    due_date: FieldValue = Field(default_factory=_absent)
    po_reference: FieldValue = Field(default_factory=_absent)
    currency: FieldValue = Field(default_factory=_absent)
    subtotal: FieldValue = Field(default_factory=_absent)
    tax_total: FieldValue = Field(default_factory=_absent)
    total: FieldValue = Field(default_factory=_absent)


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    line_id: str = Field(pattern=r"^L[0-9]{3}$")
    po_line_id: str = Field(pattern=r"^L[0-9]{3}$")
    sku: str = Field(pattern=r"^[A-Z0-9-]{3,20}$")
    description: str = Field(min_length=1, max_length=200)
    quantity: Decimal
    unit: str = Field(pattern=r"^[A-Z]{2,4}$")
    unit_price: Money | None = None
    tax_rate_percent: Decimal | None = None
    line_total: Money | None = None
    tax_amount: Money | None = None

    @model_validator(mode="after")
    def _quantity_and_pricing(self) -> Self:
        if not self.quantity.is_finite() or self.quantity <= 0:
            raise ValueError("quantity must be positive")
        if -self.quantity.as_tuple().exponent > 3:
            raise ValueError("quantity allows at most 3 decimal places")
        priced = (self.unit_price, self.line_total, self.tax_amount)
        if any(value is not None for value in priced) and not all(value is not None for value in priced):
            raise ValueError("a priced line needs unit_price, line_total and tax_amount together")
        return self


class GroupKeys(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    vendor_id: str = Field(pattern=r"^V[0-9]{6}$")
    transaction_id: str = Field(pattern=ID_PATTERN)


class GroundTruthDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    document_id: str = Field(pattern=ID_PATTERN)
    document_kind: DocumentKind
    title: str = Field(min_length=1, max_length=80)
    header: Header
    lines: tuple[LineItem, ...] = Field(min_length=1, max_length=50)
    scenario_labels: tuple[ScenarioLabel, ...] = Field(default=(), max_length=8)
    group_keys: GroupKeys
    page_count: int = Field(ge=1, le=2)
    source_kind: Literal["synthetic"] = "synthetic"
    annotation_schema_version: Literal[1] = 1

    @model_validator(mode="after")
    def _labels_unique(self) -> Self:
        if len(set(self.scenario_labels)) != len(self.scenario_labels):
            raise ValueError("scenario labels must be unique")
        return self
