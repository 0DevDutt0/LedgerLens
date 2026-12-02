"""Raster renderer: a PageLayout becomes a grayscale PNG or JPEG at 150 dpi (Pillow)."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from ledgerlens.synthetic.fonts import font_path
from ledgerlens.synthetic.layout import PAGE_H_PX, PAGE_W_PX, PX_PER_PT, PageLayout


@lru_cache(maxsize=64)
def _font(family: str, bold: bool, size_pt: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path(family, bold)), size=size_pt * PX_PER_PT)


def _draw(page: PageLayout) -> Image.Image:
    image = Image.new("L", (PAGE_W_PX, PAGE_H_PX), 255)
    draw = ImageDraw.Draw(image)
    for rule in page.rules:
        draw.line(
            [(rule.x0 * PX_PER_PT, rule.y0 * PX_PER_PT), (rule.x1 * PX_PER_PT, rule.y1 * PX_PER_PT)],
            fill=0,
            width=2,
        )
    for run in page.runs:
        draw.text(
            (run.x * PX_PER_PT, run.baseline * PX_PER_PT),
            run.text,
            font=_font(run.family, run.bold, run.size),
            fill=0,
            anchor="ls",
        )
    return image


def render_png(page: PageLayout) -> bytes:
    buffer = BytesIO()
    _draw(page).save(buffer, format="PNG")
    return buffer.getvalue()


def render_jpeg(page: PageLayout) -> bytes:
    buffer = BytesIO()
    _draw(page).save(buffer, format="JPEG", quality=90, subsampling=2)
    return buffer.getvalue()
