"""The token type shared by the native-text and OCR routes (phase 02, decisions D2 and D7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ledgerlens.domain.geometry import BoundingBox


@dataclass(frozen=True)
class Token:
    text: str
    box: BoundingBox
    page_index: int
    source: Literal["native_text", "ocr"]
    score: float | None
