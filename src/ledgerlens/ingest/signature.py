"""Content-based kind detection and the file-size check (phase 02, design D4).

The claimed file extension is never used for routing. Only the leading bytes decide the kind.
"""

from __future__ import annotations

from typing import Literal

from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.limits import MAX_FILE_BYTES

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE = b"\xff\xd8\xff"
PDF_MARKER = b"%PDF-"
PDF_SEARCH_WINDOW_BYTES = 1024


def detect_kind(data: bytes) -> Literal["pdf", "png", "jpeg"]:
    """Return the kind named by the content, or raise IngestError."""
    if not data:
        raise IngestError(IngestCode.EMPTY_FILE, "file is empty")
    if data.startswith(PNG_SIGNATURE):
        return "png"
    if data.startswith(JPEG_SIGNATURE):
        return "jpeg"
    if PDF_MARKER in data[:PDF_SEARCH_WINDOW_BYTES]:
        return "pdf"
    raise IngestError(IngestCode.UNSUPPORTED_TYPE, "content is not a supported PDF, PNG or JPEG")


def check_size(size: int) -> None:
    """Raise TOO_LARGE when the file is over the contract limit."""
    if size > MAX_FILE_BYTES:
        raise IngestError(IngestCode.TOO_LARGE, f"file exceeds the {MAX_FILE_BYTES}-byte limit")
