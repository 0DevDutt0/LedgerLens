"""Duplicate checks (phase 01, design D9).

Exact duplicates: identical bytes (SHA-256). Near duplicates: a page counts as a near duplicate
only when BOTH tests agree. A 64-bit difference hash (dHash) of the rendered page must be within
4 bits, and the normalized word-shingle Jaccard of the page text must be at least 0.9. Text-heavy
pages from the same layout can share a dHash, so the image test alone would over-merge.
"""

from __future__ import annotations

import io
import re
from collections.abc import Mapping

from PIL import Image

NEAR_HAMMING = 4
NEAR_JACCARD = 0.9


def dhash(png_bytes: bytes) -> int:
    image = Image.open(io.BytesIO(png_bytes)).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = image.load()
    bits = 0
    for row in range(8):
        for column in range(8):
            left = pixels[column, row]
            right = pixels[column + 1, row]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(first: int, second: int) -> int:
    return (first ^ second).bit_count()


def shingles(text: str, size: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not words:
        return set()
    if len(words) < size:
        return {tuple(words)}
    return {tuple(words[index : index + size]) for index in range(len(words) - size + 1)}


def shingle_jaccard(first: str, second: str, size: int = 3) -> float:
    left, right = shingles(first, size), shingles(second, size)
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def is_near_duplicate(png_first: bytes, png_second: bytes, text_first: str, text_second: str) -> bool:
    close_image = hamming(dhash(png_first), dhash(png_second)) <= NEAR_HAMMING
    close_text = shingle_jaccard(text_first, text_second) >= NEAR_JACCARD
    return close_image and close_text


def exact_duplicates(sha_by_document: Mapping[str, str]) -> list[list[str]]:
    groups: dict[str, list[str]] = {}
    for document, digest in sha_by_document.items():
        groups.setdefault(digest, []).append(document)
    return sorted(sorted(members) for members in groups.values() if len(members) > 1)
