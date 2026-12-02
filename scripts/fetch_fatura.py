"""Acquire, verify and extract FATURA v2 (Zenodo 10371464, CC BY 4.0). Approved 2026-12-03.

Steps: download to data/raw/fatura (if missing or incomplete), verify the byte count against the
Zenodo record, compute SHA-256, extract safely to data/interim/fatura, and write
artifacts/phase01/fatura-extraction.json. The request uses a generic User-Agent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ledgerlens.datasets.archive import extract_safely  # noqa: E402

URL = "https://zenodo.org/api/records/10371464/files/FATURA2.zip/content"
EXPECTED_BYTES = 690717658
RAW = PROJECT_ROOT / "data" / "raw" / "fatura" / "FATURA2.zip"
INTERIM = PROJECT_ROOT / "data" / "interim" / "fatura"
REPORT = PROJECT_ROOT / "artifacts" / "phase01" / "fatura-extraction.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(destination: Path) -> None:
    if destination.exists() and destination.stat().st_size == EXPECTED_BYTES:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "dataset-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as output:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            output.write(block)


def main() -> int:
    download(RAW)
    size = RAW.stat().st_size
    if size != EXPECTED_BYTES:
        raise SystemExit(f"FATURA2.zip is {size} bytes; the Zenodo record says {EXPECTED_BYTES}")
    digest = _sha256(RAW)
    files = extract_safely(RAW, INTERIM)
    report = {
        "source": URL,
        "doi": "10.5281/zenodo.10371464",
        "licence": "CC-BY-4.0",
        "archive": RAW.name,
        "bytes": size,
        "sha256": digest,
        "files_extracted": files,
        "extracted_to": "data/interim/fatura (git-ignored)",
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"bytes": size, "sha256": digest, "files_extracted": files}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
