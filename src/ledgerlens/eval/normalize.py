"""Normalisation rules, fixed before any baseline run (phase 02, decision D11).

Text: NFKC, casefold, whitespace collapsed, stripped. Identifiers: NFKC, casefold, then only the
characters a-z and 0-9 are kept, so `inv-1`, `INV 1` and `Inv1` compare equal.
"""

from __future__ import annotations

import re
import unicodedata


def norm_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def norm_identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", value).casefold())
