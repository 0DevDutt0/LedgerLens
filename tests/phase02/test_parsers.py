from datetime import date, datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from ledgerlens.domain.values import FieldState, Money
from ledgerlens.extract.dates import parse_date
from ledgerlens.extract.money import parse_money
from ledgerlens.extract.schema import ExtractedLine, Provenance


def test_money_forms():
    assert parse_money("1,250.00", "USD").normalized == Money(amount=Decimal("1250.00"), currency="USD", exponent=2)
    assert parse_money("1.250,00", "EUR").normalized.amount == Decimal("1250.00")
    assert parse_money("1,250", "USD").normalized.amount == Decimal("1250.00")
    assert parse_money("12.5", "USD").normalized.amount == Decimal("12.50")


def test_money_strips_codes_and_symbols():
    assert parse_money("USD 1,250.00", "USD").normalized.amount == Decimal("1250.00")
    assert parse_money("$1,250.00", "USD").normalized.amount == Decimal("1250.00")


def test_money_states():
    assert parse_money("abc", "USD").state is FieldState.INVALID
    assert parse_money("", "USD").state is FieldState.NULL
    assert parse_money("1.00", "XYZ").state is FieldState.UNSUPPORTED


def test_dates():
    assert parse_date("2026-12-03").normalized == date(2026, 12, 3)
    assert parse_date("13/12/2026").normalized == date(2026, 12, 13)
    assert parse_date("12/13/2026").normalized == date(2026, 12, 13)
    assert parse_date("03/12/2026").state is FieldState.AMBIGUOUS
    assert parse_date("31/02/2026").state is FieldState.INVALID


def test_dotted_dates_follow_the_same_two_reading_rule():
    assert parse_date("31.12.2026").normalized == date(2026, 12, 31)
    assert parse_date("03.12.2026").state is FieldState.AMBIGUOUS


def test_line_reference_pattern_is_enforced():
    with pytest.raises(ValidationError):
        ExtractedLine(line_ref="L1")


def test_provenance_requires_timezone_aware_time():
    with pytest.raises(ValidationError):
        Provenance(dpi=150, created_at=datetime(2026, 12, 3))
    Provenance(dpi=150, created_at=datetime(2026, 12, 3, tzinfo=timezone.utc))
