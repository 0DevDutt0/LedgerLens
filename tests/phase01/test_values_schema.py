from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from ledgerlens.domain.geometry import BoundingBox
from ledgerlens.domain.values import Evidence, FieldState, FieldValue, Money

SHA = "a" * 64
NON_PRESENT = [s for s in FieldState if s is not FieldState.PRESENT]


def _evidence() -> Evidence:
    return Evidence(
        document_sha256=SHA,
        page_index=0,
        box=BoundingBox(x0=1, y0=2, x1=30, y1=40),
        coordinate_convention="px_topleft_v1",
        transform_chain=(),
        extraction_route="ground_truth",
        model_revision=None,
        created_at=datetime(2026, 12, 3, tzinfo=timezone.utc),
    )


def test_present_value_with_a_normalized_value_is_accepted():
    value = FieldValue(state=FieldState.PRESENT, raw="INV-001", normalized="INV-001")
    assert value.state is FieldState.PRESENT
    assert value.verification == "unverified"


def test_present_without_a_normalized_value_is_rejected():
    with pytest.raises(ValidationError):
        FieldValue(state=FieldState.PRESENT, raw="x", normalized=None)


@pytest.mark.parametrize("state", NON_PRESENT)
def test_null_like_states_never_carry_a_value_so_zero_is_not_substituted(state):
    with pytest.raises(ValidationError):
        FieldValue(state=state, raw=None, normalized=Money(amount=Decimal("0.00"), currency="USD", exponent=2))


@given(st.sampled_from(NON_PRESENT))
def test_property_every_non_present_state_rejects_any_normalized_value(state):
    for normalized in ("text", date(2026, 1, 1)):
        with pytest.raises(ValidationError):
            FieldValue(state=state, normalized=normalized)


def test_null_state_without_a_value_is_accepted():
    value = FieldValue(state=FieldState.NULL)
    assert value.normalized is None


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        FieldValue(state=FieldState.NULL, surprise=True)


def test_raw_text_is_bounded_to_500_characters():
    with pytest.raises(ValidationError):
        FieldValue(state=FieldState.UNKNOWN, raw="x" * 501)


def test_evidence_count_is_bounded_to_16():
    with pytest.raises(ValidationError):
        FieldValue(state=FieldState.PRESENT, normalized="A", evidence=tuple(_evidence() for _ in range(17)))


def test_money_accepts_exact_two_place_decimals_and_zero_when_present():
    assert Money(amount=Decimal("10.00"), currency="USD", exponent=2).amount == Decimal("10.00")
    assert Money(amount=Decimal("0.00"), currency="EUR", exponent=2).amount == Decimal("0.00")


def test_money_rejects_a_third_decimal_place():
    with pytest.raises(ValidationError):
        Money(amount=Decimal("10.005"), currency="USD", exponent=2)


def test_money_rejects_float_amounts_in_strict_mode():
    with pytest.raises(ValidationError):
        Money(amount=10.0, currency="USD", exponent=2)


@pytest.mark.parametrize("code", ["usd", "US", "USDX", "U5D"])
def test_money_currency_must_be_three_upper_case_letters(code):
    with pytest.raises(ValidationError):
        Money(amount=Decimal("1.00"), currency=code, exponent=2)


def test_evidence_requires_a_sha256_hex_digest():
    with pytest.raises(ValidationError):
        Evidence(
            document_sha256="not-a-digest",
            page_index=0,
            box=BoundingBox(x0=0, y0=0, x1=1, y1=1),
            coordinate_convention="px_topleft_v1",
            transform_chain=(),
            extraction_route="ground_truth",
            model_revision=None,
            created_at=datetime(2026, 12, 3, tzinfo=timezone.utc),
        )


def test_evidence_timestamp_must_be_timezone_aware():
    with pytest.raises(ValidationError):
        Evidence(
            document_sha256=SHA,
            page_index=0,
            box=BoundingBox(x0=0, y0=0, x1=1, y1=1),
            coordinate_convention="px_topleft_v1",
            transform_chain=(),
            extraction_route="ground_truth",
            model_revision=None,
            created_at=datetime(2026, 12, 3),
        )
