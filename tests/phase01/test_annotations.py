from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from ledgerlens.domain.annotations import AnnotatedField, AnnotationDocument, PageSize
from ledgerlens.domain.geometry import BoundingBox
from ledgerlens.domain.values import Evidence, FieldState, FieldValue

SHA = "b" * 64
PAGE = PageSize(width_px=1275, height_px=1650)


def _evidence(box: BoundingBox, page_index: int = 0) -> Evidence:
    return Evidence(
        document_sha256=SHA,
        page_index=page_index,
        box=box,
        coordinate_convention="px_topleft_v1",
        transform_chain=(),
        extraction_route="ground_truth",
        model_revision=None,
        created_at=datetime(2026, 12, 3, tzinfo=timezone.utc),
    )


def _present(box: BoundingBox, page_index: int = 0, text: str = "INV-1") -> FieldValue:
    return FieldValue(state=FieldState.PRESENT, raw=text, normalized=text, evidence=(_evidence(box, page_index),))


def _document(fields, pages=(PAGE,), schema_version=1, page_dpi=150) -> AnnotationDocument:
    return AnnotationDocument(schema_version=schema_version, page_dpi=page_dpi, pages=pages, fields=fields)


def test_valid_document_is_accepted():
    box = BoundingBox(x0=10, y0=10, x1=200, y1=60)
    doc = _document((AnnotatedField(name="invoice_number", page_index=0, box=box, value=_present(box)),))
    assert doc.fields[0].name == "invoice_number"


def test_schema_version_is_pinned_to_one():
    with pytest.raises(ValidationError):
        _document((), schema_version=2)


def test_page_dpi_is_fixed_at_150():
    with pytest.raises(ValidationError):
        _document((), page_dpi=300)


def test_box_outside_its_page_is_rejected():
    box = BoundingBox(x0=1200, y0=10, x1=1300, y1=60)  # x1 exceeds the 1275 px page width
    with pytest.raises(ValidationError):
        _document((AnnotatedField(name="total", page_index=0, box=box, value=_present(box)),))


def test_box_on_a_page_that_does_not_exist_is_rejected():
    box = BoundingBox(x0=10, y0=10, x1=20, y1=20)
    with pytest.raises(ValidationError):
        _document((AnnotatedField(name="total", page_index=1, box=box, value=_present(box, page_index=1)),))


def test_present_field_requires_a_box():
    with pytest.raises(ValidationError):
        AnnotatedField(
            name="total",
            page_index=None,
            box=None,
            value=FieldValue(state=FieldState.PRESENT, raw="1", normalized="1"),
        )


def test_null_field_must_not_carry_a_box():
    box = BoundingBox(x0=0, y0=0, x1=5, y1=5)
    with pytest.raises(ValidationError):
        AnnotatedField(name="due_date", page_index=0, box=box, value=FieldValue(state=FieldState.NULL))


def test_ambiguous_field_may_keep_its_box_without_a_value():
    box = BoundingBox(x0=0, y0=0, x1=50, y1=20)
    field = AnnotatedField(
        name="currency", page_index=0, box=box, value=FieldValue(state=FieldState.AMBIGUOUS, raw="$")
    )
    assert field.box == box


def test_a_box_needs_a_page_index():
    box = BoundingBox(x0=0, y0=0, x1=5, y1=5)
    with pytest.raises(ValidationError):
        AnnotatedField(name="currency", page_index=None, box=box, value=FieldValue(state=FieldState.UNKNOWN))


@pytest.mark.parametrize("name", ["Total Amount", "1total", "TOTAL", "x" * 65, ""])
def test_field_names_must_be_lower_snake_case(name):
    with pytest.raises(ValidationError):
        AnnotatedField(name=name, value=FieldValue(state=FieldState.NULL))


def test_more_than_eight_pages_is_rejected():
    with pytest.raises(ValidationError):
        _document((), pages=tuple(PAGE for _ in range(9)))


@given(st.floats(min_value=0, max_value=1200), st.floats(min_value=0, max_value=1600))
def test_property_any_one_pixel_box_inside_the_page_is_accepted(x, y):
    box = BoundingBox(x0=x, y0=y, x1=x + 1.0, y1=y + 1.0)
    doc = _document((AnnotatedField(name="total", page_index=0, box=box, value=_present(box)),))
    assert doc.fields[0].box == box
