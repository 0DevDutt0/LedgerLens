"""Annotation format, schema version 1: fields with boxes on pages (CONTRACTS C2 evidence rules).

A PRESENT field must have a box on an existing page. A NULL field must have no box, because
absence is not located on the page. Other states may keep a box where the ambiguous or unknown
text sits. Every box must lie inside its page.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ledgerlens.domain.geometry import BoundingBox, inside_page
from ledgerlens.domain.values import FieldState, FieldValue

FIELD_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
MAX_PAGES = 8


class PageSize(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    width_px: int = Field(ge=1, le=5000)
    height_px: int = Field(ge=1, le=5000)


class AnnotatedField(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    name: str = Field(pattern=FIELD_NAME_PATTERN)
    page_index: int | None = Field(default=None, ge=0, le=MAX_PAGES - 1)
    box: BoundingBox | None = None
    value: FieldValue

    @model_validator(mode="after")
    def _box_rules(self) -> Self:
        state = self.value.state
        if state is FieldState.PRESENT and self.box is None:
            raise ValueError("a PRESENT field needs a box")
        if state is FieldState.NULL and self.box is not None:
            raise ValueError("a NULL field must not carry a box")
        if (self.box is None) != (self.page_index is None):
            raise ValueError("page_index and box must be given together")
        return self


class AnnotationDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    schema_version: Literal[1]
    page_dpi: Literal[150]
    pages: tuple[PageSize, ...] = Field(min_length=1, max_length=MAX_PAGES)
    fields: tuple[AnnotatedField, ...] = Field(default=(), max_length=500)

    @model_validator(mode="after")
    def _boxes_inside_pages(self) -> Self:
        for field in self.fields:
            if field.box is None:
                continue
            if field.page_index >= len(self.pages):
                raise ValueError(f"field {field.name} refers to page {field.page_index}, which does not exist")
            page = self.pages[field.page_index]
            if not inside_page(field.box, page.width_px, page.height_px):
                raise ValueError(f"box for field {field.name} lies outside page {field.page_index}")
        return self
