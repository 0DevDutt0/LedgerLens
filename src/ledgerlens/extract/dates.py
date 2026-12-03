"""Date parsing into phase 01 FieldValue (decision D10).

Accepted forms are ISO (YYYY-MM-DD), and day-month-year or month-day-year written with slashes or
dots. A slash or dot date is read both ways. When both readings are valid and differ, the result
is AMBIGUOUS, never a guess (CLAUDE.md: ambiguity goes to review). When only one reading is valid,
that reading is used. When neither is valid, the result is INVALID.
"""

from __future__ import annotations

import re
from datetime import date

from ledgerlens.domain.values import FieldState, FieldValue

_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_SLASH_OR_DOT = re.compile(r"^(\d{1,2})[/.](\d{1,2})[/.](\d{4})$")


def _valid(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date(raw: str) -> FieldValue:
    text = raw.strip()
    if text == "":
        return FieldValue(state=FieldState.NULL)
    iso = _ISO.match(text)
    if iso:
        value = _valid(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        if value is None:
            return FieldValue(state=FieldState.INVALID, raw=raw)
        return FieldValue(state=FieldState.PRESENT, raw=raw, normalized=value)
    match = _SLASH_OR_DOT.match(text)
    if match is None:
        return FieldValue(state=FieldState.INVALID, raw=raw)
    first, second, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    day_first = _valid(year, second, first)
    month_first = _valid(year, first, second)
    if day_first is not None and month_first is not None and day_first != month_first:
        return FieldValue(state=FieldState.AMBIGUOUS, raw=raw)
    chosen = day_first if day_first is not None else month_first
    if chosen is None:
        return FieldValue(state=FieldState.INVALID, raw=raw)
    return FieldValue(state=FieldState.PRESENT, raw=raw, normalized=chosen)
