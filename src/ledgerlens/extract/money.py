"""Money parsing into phase 01 FieldValue (decision D10).

Decimal only. The decimal separator is the last `.` or `,` followed by one or two digits. A
single separator followed by three digits is a thousands separator. Currency codes and symbols
are removed before parsing, and the raw text is kept on every non-NULL result. The currency
exponent is explicit, and only the currencies in EXPONENTS are supported.
"""

from __future__ import annotations

import re
from decimal import Decimal

from ledgerlens.domain.values import FieldState, FieldValue, Money

EXPONENTS: dict[str, int] = {"USD": 2, "EUR": 2, "GBP": 2, "TRY": 2}
_NUMBER = re.compile(r"^-?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?$|^-?\d+(?:[.,]\d{1,2})?$")
_SPLIT = re.compile(r"^(?P<int>.*?)(?:[.,](?P<frac>\d{1,2}))?$")


def parse_money(raw: str, currency: str) -> FieldValue:
    if raw.strip() == "":
        return FieldValue(state=FieldState.NULL)
    if currency not in EXPONENTS:
        return FieldValue(state=FieldState.UNSUPPORTED, raw=raw)
    cleaned = re.sub(r"[A-Za-z]{3}", "", raw)
    cleaned = re.sub(r"[^\d.,\-]", "", cleaned)
    if not _NUMBER.match(cleaned):
        return FieldValue(state=FieldState.INVALID, raw=raw)
    negative = cleaned.startswith("-")
    match = _SPLIT.match(cleaned.lstrip("-"))
    integer_text = match.group("int").replace(".", "").replace(",", "")
    fraction = (match.group("frac") or "").ljust(2, "0")
    amount = Decimal(f"{integer_text}.{fraction}")
    if negative:
        amount = -amount
    money = Money(amount=amount, currency=currency, exponent=EXPONENTS[currency])
    return FieldValue(state=FieldState.PRESENT, raw=raw, normalized=money)
