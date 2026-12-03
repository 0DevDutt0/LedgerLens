"""Download the pinned RapidOCR ONNX models once and verify each SHA-256 (phase 02, Task 1).

Each file is written to a temporary name, verified against its pin, and renamed into place only
when the hash matches. Run once during setup. Inference and tests never download anything.

Usage: LedgerLens/Scripts/python.exe scripts/fetch_ocr_models.py [--dest models/rapidocr]
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ledgerlens.ocr.pins import MODEL_PINS, verify_model_file  # noqa: E402

CHUNK_BYTES = 1024 * 1024
TIMEOUT_S = 120


def fetch(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for pin in MODEL_PINS:
        target = dest / pin.filename
        if target.exists():
            verify_model_file(target, pin.sha256)
            print(f"ok {pin.filename}: already present, hash verified")
            continue
        handle, temp_name = tempfile.mkstemp(dir=dest, suffix=".part")
        os.close(handle)
        temp_path = Path(temp_name)
        try:
            with urllib.request.urlopen(pin.source_url, timeout=TIMEOUT_S) as response:
                with temp_path.open("wb") as out:
                    while chunk := response.read(CHUNK_BYTES):
                        out.write(chunk)
            verify_model_file(temp_path, pin.sha256)
            os.replace(temp_path, target)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        print(f"ok {pin.filename}: downloaded, hash verified")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=PROJECT_ROOT / "models" / "rapidocr")
    args = parser.parse_args()
    fetch(args.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
