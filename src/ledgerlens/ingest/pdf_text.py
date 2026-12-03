"""Native text from a PDF text layer, on the px_topleft_v1 grid (phase 02, decision D2).

pypdfium2 gives each character with its box in PDF points. The boxes are loose font-bounds boxes
(`loose=True`): they are contiguous along a line and span the full font height, so the grouping
rules below work on punctuation and narrow glyphs. Tight ink boxes leave side-bearing gaps and let
a comma fall outside its line. The boxes are converted to pixels at the render DPI and clamped to
the page raster.

Characters are grouped into lines by vertical overlap. Words are split at spaces and at horizontal
gaps wider than GAP_FACTOR times the mean character width of the line. `native_lines` returns lines
(top to bottom). `native_word_tokens` returns the words as extraction tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

from ledgerlens.domain.geometry import BoundingBox
from ledgerlens.extract.tokens import Token
from ledgerlens.ingest.coords import pdf_point_to_px
from ledgerlens.ingest.limits import DPI

GAP_FACTOR = 0.3
OVERLAP_FRACTION = 0.5


@dataclass(frozen=True)
class NativeLine:
    text: str
    box: BoundingBox


@dataclass(frozen=True)
class _Glyph:
    text: str
    box: BoundingBox | None
    space: bool


def _clamped_box(
    left: float, bottom: float, right: float, top: float, height_pt: float, dpi: int, width_px: float, height_px: float
) -> BoundingBox | None:
    x0, y0 = pdf_point_to_px(left, top, height_pt, dpi)
    x1, y1 = pdf_point_to_px(right, bottom, height_pt, dpi)
    x0, x1 = (min(max(value, 0.0), width_px) for value in (x0, x1))
    y0, y1 = (min(max(value, 0.0), height_px) for value in (y0, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def _read_glyphs(pdf_path: Path, page_index: int, dpi: int) -> list[_Glyph]:
    document = pdfium.PdfDocument(str(pdf_path))
    try:
        page = document[page_index]
        width_pt, height_pt = page.get_size()
        width_px = width_pt * dpi / 72
        height_px = height_pt * dpi / 72
        textpage = page.get_textpage()
        glyphs: list[_Glyph] = []
        for index in range(textpage.count_chars()):
            text = textpage.get_text_range(index, 1)
            left, bottom, right, top = textpage.get_charbox(index, loose=True)
            space = text.strip() == ""
            box = None
            if right > left and top > bottom:
                box = _clamped_box(left, bottom, right, top, height_pt, dpi, width_px, height_px)
            if box is None and not space:
                continue
            glyphs.append(_Glyph(text=text, box=box, space=space))
        textpage.close()
        page.close()
        return glyphs
    finally:
        document.close()


def _group_lines(glyphs: list[_Glyph]) -> list[list[_Glyph]]:
    lines: list[list[_Glyph]] = []
    spans: list[tuple[float, float]] = []
    for glyph in glyphs:
        if glyph.box is None:
            continue
        top, bottom = glyph.box.y0, glyph.box.y1
        for index, (line_top, line_bottom) in enumerate(spans):
            overlap = min(bottom, line_bottom) - max(top, line_top)
            if overlap > OVERLAP_FRACTION * min(bottom - top, line_bottom - line_top):
                lines[index].append(glyph)
                spans[index] = (min(top, line_top), max(bottom, line_bottom))
                break
        else:
            lines.append([glyph])
            spans.append((top, bottom))
    return lines


def _words(members: list[_Glyph]) -> list[list[_Glyph]]:
    """Word groups of one line, left to right. Spaces and wide gaps separate words."""
    ordered = sorted(members, key=lambda glyph: glyph.box.x0)
    visible = [glyph for glyph in ordered if not glyph.space]
    if not visible:
        return []
    mean_width = sum(glyph.box.x1 - glyph.box.x0 for glyph in visible) / len(visible)
    words: list[list[_Glyph]] = []
    current: list[_Glyph] = []
    previous_right: float | None = None
    for glyph in ordered:
        if glyph.space:
            if current:
                words.append(current)
            current = []
            previous_right = None
            continue
        gap = glyph.box.x0 - previous_right if previous_right is not None else 0.0
        if current and gap > GAP_FACTOR * mean_width:
            words.append(current)
            current = []
        current.append(glyph)
        previous_right = glyph.box.x1
    if current:
        words.append(current)
    return words


def _envelope(glyphs: list[_Glyph]) -> BoundingBox:
    boxes = [glyph.box for glyph in glyphs if not glyph.space and glyph.box is not None]
    return BoundingBox(
        x0=min(box.x0 for box in boxes),
        y0=min(box.y0 for box in boxes),
        x1=max(box.x1 for box in boxes),
        y1=max(box.y1 for box in boxes),
    )


def native_lines(pdf_path: Path, page_index: int, dpi: int = DPI) -> list[NativeLine]:
    """Text lines of one PDF page, top to bottom, with boxes on the px_topleft_v1 grid."""
    lines: list[NativeLine] = []
    for members in _group_lines(_read_glyphs(pdf_path, page_index, dpi)):
        words = _words(members)
        if not words:
            continue
        text = " ".join("".join(glyph.text for glyph in word) for word in words)
        visible = [glyph for word in words for glyph in word]
        lines.append(NativeLine(text=text, box=_envelope(visible)))
    lines.sort(key=lambda line: line.box.y0)
    return lines


def native_word_tokens(pdf_path: Path, page_index: int, dpi: int = DPI) -> list[Token]:
    """Words of one PDF page as extraction tokens (source native_text, no score)."""
    tokens: list[Token] = []
    for members in _group_lines(_read_glyphs(pdf_path, page_index, dpi)):
        for word in _words(members):
            text = "".join(glyph.text for glyph in word)
            tokens.append(Token(text=text, box=_envelope(word), page_index=page_index, source="native_text", score=None))
    return tokens
