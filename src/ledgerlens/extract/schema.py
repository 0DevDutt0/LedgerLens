"""Extraction output types (phase 02, CONTRACTS C2).

Every field is a phase 01 FieldValue, so absence is an explicit state and never a zero. Lines and
the document carry a fixed size bound. Provenance records the engine revision, the render DPI,
the time (timezone aware) and the transform chain.

Quantity and tax rate are stored as canonical decimal strings in `normalized`, because the phase 01
FieldValue does not accept Decimal. The scorer converts them with Decimal().
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ledgerlens.domain.documents import Header
from ledgerlens.domain.geometry import Transform
from ledgerlens.domain.values import FieldState, FieldValue

SHA256_PATTERN = r"^[0-9a-f]{64}$"
MAX_LINES = 50


def _absent() -> FieldValue:
    return FieldValue(state=FieldState.NULL)


class ExtractedLine(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    line_ref: str = Field(pattern=r"^L[0-9]{3}$")
    sku: FieldValue = Field(default_factory=_absent)
    description: FieldValue = Field(default_factory=_absent)
    quantity: FieldValue = Field(default_factory=_absent)
    unit: FieldValue = Field(default_factory=_absent)
    unit_price: FieldValue = Field(default_factory=_absent)
    tax_rate_percent: FieldValue = Field(default_factory=_absent)
    line_total: FieldValue = Field(default_factory=_absent)
    tax_amount: FieldValue = Field(default_factory=_absent)


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    engine_revision: str | None = Field(default=None, max_length=80)
    dpi: int = Field(ge=72, le=600)
    created_at: datetime
    transform_chain: tuple[Transform, ...] = Field(default=(), max_length=8)

    @field_validator("created_at")
    @classmethod
    def _timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware (UTC)")
        return value


class ExtractedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    document_sha256: str = Field(pattern=SHA256_PATTERN)
    route: Literal["native_text", "ocr", "vlm", "none"]
    kind: Literal["invoice", "po", "gr", "unknown"]
    header: Header
    lines: tuple[ExtractedLine, ...] = Field(default=(), max_length=MAX_LINES)
    provenance: Provenance
