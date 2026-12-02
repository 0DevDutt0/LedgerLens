"""Canonical value types: field states, money, evidence and field values (CONTRACTS C2, C3).

Null is never replaced by zero: a field that is not PRESENT carries no normalized value.
Money uses Decimal only, with an explicit exponent per currency (precision rules for policy live in phase 07).
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ledgerlens.domain.geometry import BoundingBox, Transform

SHA256_PATTERN = r"^[0-9a-f]{64}$"
CURRENCY_PATTERN = r"^[A-Z]{3}$"


class FieldState(str, Enum):
    PRESENT = "present"
    NULL = "null"
    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"
    INVALID = "invalid"
    UNSUPPORTED = "unsupported"


class Money(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    amount: Decimal
    currency: str = Field(pattern=CURRENCY_PATTERN)
    exponent: Literal[0, 2, 3]

    @model_validator(mode="after")
    def _precision(self) -> Self:
        if not self.amount.is_finite():
            raise ValueError("money amount must be finite")
        places = -self.amount.as_tuple().exponent
        if places != self.exponent:
            raise ValueError(f"money must have exactly {self.exponent} decimal places, got {places}")
        return self


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    document_sha256: str = Field(pattern=SHA256_PATTERN)
    page_index: int = Field(ge=0, le=999)
    box: BoundingBox
    coordinate_convention: Literal["px_topleft_v1"]
    transform_chain: tuple[Transform, ...] = Field(default=(), max_length=8)
    extraction_route: Literal["ground_truth", "native_text", "ocr", "vlm"]
    model_revision: str | None = Field(default=None, max_length=80)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware (UTC)")
        return value


class FieldValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    state: FieldState
    raw: str | None = Field(default=None, max_length=500)
    normalized: Money | str | date | None = None
    evidence: tuple[Evidence, ...] = Field(default=(), max_length=16)
    verification: Literal["unverified", "verified", "rejected"] = "unverified"

    @model_validator(mode="after")
    def _state_rules(self) -> Self:
        if self.state is FieldState.PRESENT:
            if self.normalized is None:
                raise ValueError("PRESENT requires a normalized value")
        elif self.normalized is not None:
            raise ValueError(
                f"{self.state.value} must not carry a normalized value; zero is never substituted for null"
            )
        return self
