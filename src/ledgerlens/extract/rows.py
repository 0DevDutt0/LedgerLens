"""Word rows for extraction (phase 02, decision D10).

Extraction works on word tokens. Each token's text is split on whitespace, and every word keeps the
box and the page index of its token. Words are grouped into rows by vertical centre, within half the
median token height, and rows never span two pages. Each row is sorted left to right.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from ledgerlens.domain.geometry import BoundingBox
from ledgerlens.extract.tokens import Token


@dataclass(frozen=True)
class Word:
    text: str
    norm: str
    box: BoundingBox
    page_index: int


def fold(text: str) -> str:
    """Case- and whitespace-insensitive comparison form (NFKC, casefold, single spaces)."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def words_from_tokens(tokens: Sequence[Token]) -> list[Word]:
    words: list[Word] = []
    for token in tokens:
        for piece in token.text.split():
            norm = fold(piece).rstrip(":")
            if norm:
                words.append(Word(text=piece, norm=norm, box=token.box, page_index=token.page_index))
    return words


def _centre(word: Word) -> float:
    return (word.box.y0 + word.box.y1) / 2


def group_rows(words: Sequence[Word]) -> list[list[Word]]:
    if not words:
        return []
    tolerance = median(word.box.y1 - word.box.y0 for word in words) / 2
    rows: list[list[Word]] = []
    for word in sorted(words, key=lambda item: (item.page_index, _centre(item))):
        if rows:
            last = rows[-1]
            row_centre = sum(_centre(w) for w in last) / len(last)
            if last[0].page_index == word.page_index and abs(_centre(word) - row_centre) <= tolerance:
                last.append(word)
                continue
        rows.append([word])
    for row in rows:
        row.sort(key=lambda item: item.box.x0)
    return rows
