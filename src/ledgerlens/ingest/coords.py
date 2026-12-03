"""Coordinate conversions for the px_topleft_v1 convention (phase 02, decision D3).

PDF points have their origin at the bottom-left, with y growing upward. Pixels on a raster rendered
at `dpi` have their origin at the top-left, with y growing downward. Conversions apply no rounding.
"""

from __future__ import annotations

from collections.abc import Sequence

from ledgerlens.domain.geometry import BoundingBox


def pdf_point_to_px(x: float, y: float, page_height_pt: float, dpi: int = 150) -> tuple[float, float]:
    scale = dpi / 72
    return (x * scale, (page_height_pt - y) * scale)


def px_point_to_pdf(x_px: float, y_px: float, page_height_pt: float, dpi: int = 150) -> tuple[float, float]:
    scale = dpi / 72
    return (x_px / scale, page_height_pt - y_px / scale)


def pdf_box_to_px(
    x0: float, y0: float, x1: float, y1: float, page_height_pt: float, dpi: int = 150
) -> BoundingBox:
    """Convert a PDF box (bottom-left, top-right corners) to a px_topleft_v1 box."""
    left, top = pdf_point_to_px(x0, y1, page_height_pt, dpi)
    right, bottom = pdf_point_to_px(x1, y0, page_height_pt, dpi)
    return BoundingBox(x0=left, y0=top, x1=right, y1=bottom)


def quad_to_box(quad: Sequence[tuple[float, float]]) -> BoundingBox:
    """Axis-aligned envelope of an OCR quadrilateral, in the same pixel grid."""
    xs = [point[0] for point in quad]
    ys = [point[1] for point in quad]
    return BoundingBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))
