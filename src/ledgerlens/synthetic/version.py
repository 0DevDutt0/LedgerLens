"""Generator version: a SHA-256 over every source file that shapes the synthetic output.

If any listed file changes, the version changes, so manifests always say which code made the data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = (
    "ledgerlens/domain/annotations.py",
    "ledgerlens/domain/documents.py",
    "ledgerlens/domain/geometry.py",
    "ledgerlens/domain/values.py",
    "ledgerlens/synthetic/fonts.py",
    "ledgerlens/synthetic/generator.py",
    "ledgerlens/synthetic/layout.py",
    "ledgerlens/synthetic/render_pdf.py",
    "ledgerlens/synthetic/render_raster.py",
    "ledgerlens/synthetic/rng.py",
    "ledgerlens/synthetic/vendors.py",
)


def generator_version() -> str:
    digest = hashlib.sha256()
    for relative in SOURCE_FILES:
        digest.update(relative.encode("utf-8"))
        digest.update((SRC_ROOT / relative).read_bytes())
    return digest.hexdigest()
