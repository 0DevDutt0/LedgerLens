"""Controlled ingestion errors (phase 02).

Messages are fixed text chosen by the caller. They never carry file bytes, paths or tracebacks
(CONTRACTS C6: redacted errors).
"""

from __future__ import annotations

from enum import Enum


class IngestCode(str, Enum):
    UNSUPPORTED_TYPE = "UNSUPPORTED_TYPE"
    TOO_LARGE = "TOO_LARGE"
    TOO_MANY_PAGES = "TOO_MANY_PAGES"
    TOO_MANY_PIXELS = "TOO_MANY_PIXELS"
    PARSE_FAILED = "PARSE_FAILED"
    TIMEOUT = "TIMEOUT"
    EMPTY_FILE = "EMPTY_FILE"
    PATH_REJECTED = "PATH_REJECTED"


class IngestError(Exception):
    """A controlled ingestion failure with a stable code and fixed detail text."""

    def __init__(self, code: IngestCode, detail: str) -> None:
        super().__init__(f"{code.value}: {detail}")
        self.code = code
        self.detail = detail
