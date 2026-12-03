"""OCR smoke check: real CPU inference on three rendered text lines.

Prints the engine revision, the onnxruntime providers, the recognised lines with scores and boxes,
and whether every line was read exactly. Exit code 0 only when all three lines are read exactly.
Run: LedgerLens\\Scripts\\python.exe scripts\\ocr_smoke.py
"""

from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import onnxruntime  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ledgerlens.ocr.engine import ENGINE_REVISION, LineOcr  # noqa: E402

FONT = REPO / "assets" / "fonts" / "liberation" / "LiberationSans-Regular.ttf"
MODEL_DIR = REPO / "models" / "rapidocr"
LINES = ["INVOICE 12345", "Total 1,250.00 USD", "Due date 2026-12-31"]


def main() -> int:
    image = Image.new("RGB", (1000, 420), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT), 36)
    for index, text in enumerate(LINES):
        draw.text((40, 40 + index * 70), text, fill="black", font=font)

    print(f"timestamp {dt.datetime.now().astimezone().isoformat(timespec='seconds')}")
    print(f"engine_revision {ENGINE_REVISION}")
    print(f"onnxruntime_providers {onnxruntime.get_available_providers()}")

    engine = LineOcr(MODEL_DIR)
    started = time.perf_counter()
    lines = engine.recognize(image)
    print(f"recognize: {len(lines)} lines in {time.perf_counter() - started:.3f}s")
    for line in lines:
        box = line.box
        print(f"{line.text!r} {line.score:.4f} [{box.x0:.1f}, {box.y0:.1f}, {box.x1:.1f}, {box.y1:.1f}]")

    words = engine.recognize_words(image, page_index=0)
    print(f"recognize_words: {len(words)} words {[word.text for word in words]}")

    exact = [line.text for line in lines] == LINES
    print(f"lines_read_exactly {exact}")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
