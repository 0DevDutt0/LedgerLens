"""Page rasters from PDFs and images (phase 02, decisions D2 and D4).

Every size check runs before decoding or rendering. Failures raise IngestError with a fixed
message and never include file bytes.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from ledgerlens.ingest.errors import IngestCode, IngestError
from ledgerlens.ingest.limits import (
    MAX_PAGES,
    MAX_PIXELS_PER_PAGE,
    MAX_RENDER_HEIGHT,
    MAX_RENDER_WIDTH,
)
from ledgerlens.ingest.signature import PNG_SIGNATURE


@dataclass(frozen=True)
class PageRaster:
    index: int
    width_px: int
    height_px: int
    png: Path


def _check_page(width_px: int, height_px: int) -> None:
    too_wide = width_px > MAX_RENDER_WIDTH or height_px > MAX_RENDER_HEIGHT
    if too_wide or width_px * height_px > MAX_PIXELS_PER_PAGE:
        raise IngestError(IngestCode.TOO_MANY_PIXELS, "page exceeds the pixel limit")


def render_pdf(path: Path, dpi: int, out_dir: Path) -> list[PageRaster]:
    """Render every page of a PDF to a PNG in out_dir at `dpi` (page count is checked first)."""
    try:
        document = pdfium.PdfDocument(str(path))
    except Exception:
        raise IngestError(IngestCode.PARSE_FAILED, "PDF could not be opened") from None
    try:
        page_count = len(document)
        if page_count > MAX_PAGES:
            raise IngestError(IngestCode.TOO_MANY_PAGES, f"PDF has more than {MAX_PAGES} pages")
        scale = dpi / 72
        rasters: list[PageRaster] = []
        for index in range(page_count):
            page = document[index]
            width_pt, height_pt = page.get_size()
            _check_page(round(width_pt * scale), round(height_pt * scale))
            bitmap = page.render(scale=scale)
            image = bitmap.to_pil().convert("RGB")
            target = out_dir / f"page-{index}.png"
            image.save(target, format="PNG")
            rasters.append(PageRaster(index=index, width_px=image.width, height_px=image.height, png=target))
            bitmap.close()
            page.close()
        return rasters
    except IngestError:
        raise
    except Exception:
        raise IngestError(IngestCode.PARSE_FAILED, "PDF page could not be rendered") from None
    finally:
        document.close()


def _png_header_size(path: Path) -> tuple[int, int] | None:
    """Width and height from the PNG IHDR chunk, read without decoding. None if the header is not PNG."""
    with path.open("rb") as handle:
        head = handle.read(24)
    if len(head) < 24 or head[:8] != PNG_SIGNATURE or head[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", head[16:24])
    return width, height


def load_image(path: Path, out_dir: Path) -> list[PageRaster]:
    """Read a PNG or JPEG as one page. The size is taken from the header before any decoding."""
    size = _png_header_size(path)
    if size is None:
        try:
            with Image.open(path) as probe:
                size = probe.size
        except Image.DecompressionBombError:
            raise IngestError(IngestCode.TOO_MANY_PIXELS, "image exceeds the decoder pixel limit") from None
        except Exception:
            raise IngestError(IngestCode.PARSE_FAILED, "image header could not be read") from None
    width, height = size
    _check_page(width, height)
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb.load()
    except Exception:
        raise IngestError(IngestCode.PARSE_FAILED, "image could not be decoded") from None
    target = out_dir / "page-0.png"
    rgb.save(target, format="PNG")
    return [PageRaster(index=0, width_px=rgb.width, height_px=rgb.height, png=target)]
