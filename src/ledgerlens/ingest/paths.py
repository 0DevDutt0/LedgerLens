"""Safe input resolution for untrusted files (phase 02, design D5).

An input must be a regular file inside the allowed root. Any link or reparse point on the way
from the root to the input is rejected, including the input itself.
"""

from __future__ import annotations

import os
from pathlib import Path

from ledgerlens.ingest.errors import IngestCode, IngestError

FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def _is_link_or_reparse(path: Path) -> bool:
    if path.is_symlink():
        return True
    attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    return bool(attributes & FILE_ATTRIBUTE_REPARSE_POINT)


def resolve_input(path: str | Path, allowed_root: Path) -> Path:
    """Return the resolved input path, or raise PATH_REJECTED."""
    root = Path(allowed_root).resolve(strict=True)
    raw = Path(path)
    if not raw.is_absolute():
        raw = root / raw
    if not raw.exists():
        raise IngestError(IngestCode.PATH_REJECTED, "input path does not exist")
    if raw.is_dir():
        raise IngestError(IngestCode.PATH_REJECTED, "input path is a directory")
    resolved = raw.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise IngestError(IngestCode.PATH_REJECTED, "input path is outside the allowed root")
    try:
        parts = raw.absolute().relative_to(root).parts
    except ValueError:
        raise IngestError(IngestCode.PATH_REJECTED, "input path is outside the allowed root") from None
    cursor = root
    for part in parts:
        cursor = cursor / part
        if _is_link_or_reparse(cursor):
            raise IngestError(IngestCode.PATH_REJECTED, "input path contains a link or reparse point")
    return resolved
