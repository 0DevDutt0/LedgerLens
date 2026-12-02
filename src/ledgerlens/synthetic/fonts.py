"""Font files for rendering and PDF text layers (SIL OFL 1.1, Liberation 2.1.5; see assets/fonts/liberation/PROVENANCE.md)."""

from __future__ import annotations

from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FONT_DIR = PROJECT_ROOT / "assets" / "fonts" / "liberation"
FAMILIES = ("Sans", "Serif", "Mono")
_FILES = {
    ("Sans", False): "LiberationSans-Regular.ttf",
    ("Sans", True): "LiberationSans-Bold.ttf",
    ("Serif", False): "LiberationSerif-Regular.ttf",
    ("Serif", True): "LiberationSerif-Bold.ttf",
    ("Mono", False): "LiberationMono-Regular.ttf",
    ("Mono", True): "LiberationMono-Bold.ttf",
}
_registered = False


def font_path(family: str, bold: bool) -> Path:
    return FONT_DIR / _FILES[(family, bold)]


def pdf_font_name(family: str, bold: bool) -> str:
    return f"Lib{family}{'Bold' if bold else ''}"


def register_fonts() -> None:
    global _registered
    if _registered:
        return
    for family, bold in _FILES:
        pdfmetrics.registerFont(TTFont(pdf_font_name(family, bold), str(font_path(family, bold))))
    _registered = True
