"""Shared helpers for phase 02 tests (fixtures are built in code; no sealed or private data)."""

from __future__ import annotations

import io
import json
import struct
import zlib
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "models" / "rapidocr"


def make_png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def png_header_only(width: int, height: int) -> bytes:
    """A PNG whose IHDR declares the size but which has no pixel data (a pixel-bomb probe)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    chunk = struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr
    chunk += struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk


def make_pdf(pages: int = 1) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for index in range(pages):
        pdf.drawString(72, 700, f"Page {index + 1}")
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def make_text_pdf(tmp_path: Path, lines, name: str = "doc.pdf") -> Path:
    """One A4 page with each (x, y, text) drawn in PDF points. An empty list gives a blank page."""
    path = tmp_path / name
    pdf = canvas.Canvas(str(path), pagesize=A4)
    for x, y, text in lines:
        pdf.drawString(x, y, text)
    pdf.showPage()
    pdf.save()
    return path


def run_job(tmp_path: Path, data: bytes, kind: str) -> dict:
    """Write the source and job files into tmp_path, run the worker in-process, return its JSON."""
    from ledgerlens.ingest.worker import main

    source = tmp_path / "source.bin"
    source.write_bytes(data)
    job_file = tmp_path / "job.json"
    job_file.write_text(
        json.dumps({"source": str(source), "kind": kind, "job_dir": str(tmp_path), "dpi": 150}),
        encoding="utf-8",
    )
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        rc = main(job_file)
    payload = json.loads(buffer.getvalue())
    payload["rc"] = rc
    return payload


INVOICE_LINES = [
    (72, 760, "INVOICE"),
    (72, 730, "Invoice No: INV-100234"),
    (72, 710, "Invoice Date: 2026-12-01"),
    (72, 690, "Due Date: 2026-12-31"),
    (72, 670, "Total: 1,250.00 USD"),
]


def make_invoice_pdf(tmp_path: Path) -> Path:
    return make_text_pdf(tmp_path, INVOICE_LINES, name="invoice.pdf")


def make_invoice_png(tmp_path: Path) -> Path:
    """The invoice page rendered at 150 dpi with pypdfium2, saved as a PNG."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(make_invoice_pdf(tmp_path)))
    try:
        image = pdf[0].render(scale=150 / 72).to_pil().convert("RGB")
    finally:
        pdf.close()
    path = tmp_path / "invoice.png"
    image.save(path, format="PNG")
    return path


def make_scanned_pdf(tmp_path: Path) -> Path:
    """The invoice page rendered to pixels and saved as a PDF with no text layer, like a scanned page."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(make_invoice_pdf(tmp_path)))
    try:
        image = pdf[0].render(scale=150 / 72).to_pil().convert("RGB")
    finally:
        pdf.close()
    path = tmp_path / "scanned.pdf"
    image.save(path, format="PDF", resolution=150.0)
    return path
