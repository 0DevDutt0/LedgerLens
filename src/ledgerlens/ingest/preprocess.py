"""Orientation transform and skew estimate for page rasters (phase 02, decision D8).

Orientation: a page that the text-line classifier reports as upside down gets one rotate180
transform. Skew: a projection-profile estimate. It is used only by the deskew ablation unless the
pre-registered rule in Task 14 enables it.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from ledgerlens.domain.geometry import Transform

SKEW_LIMIT_DEG = 5.0
SKEW_STEP_DEG = 0.1
INK_THRESHOLD = 128
# Set from the pre-registered deskew ablation (artifacts/phase02/ablation-deskew.json, decision
# "enabled"): on rotated invoices, mean line F1 rose from 0.0 to the clean level with no loss on clean
# pages. The baseline OCR route applies deskew to every page it recognises.
DESKEW_ENABLED = True
MIN_DESKEW_DEG = 0.05


def orientation_chain(is_upside_down: bool, width: int, height: int) -> tuple[Transform, ...]:
    """Transform chain for orientation. A 180-degree turn keeps the size, so width and height are not used."""
    del width, height
    if is_upside_down:
        return (Transform(kind="rotate180"),)
    return ()


def estimate_skew_degrees(gray: np.ndarray) -> float:
    """Estimate skew in degrees. A positive value means the content is rotated counter-clockwise.

    Each candidate turn rotates the page; the turn that makes the row profile of ink pixels
    sharpest (largest variance) is the one that straightens the text. The estimate is its negation.
    """
    image = Image.fromarray(np.asarray(gray, dtype=np.uint8))
    steps = round(SKEW_LIMIT_DEG / SKEW_STEP_DEG)
    best_turn, best_score = 0.0, -1.0
    for step in range(-steps, steps + 1):
        turn = step * SKEW_STEP_DEG
        rotated = np.asarray(image.rotate(turn, resample=Image.BILINEAR, fillcolor=255))
        profile = (rotated < INK_THRESHOLD).sum(axis=1)
        score = float(np.var(profile))
        if score > best_score:
            best_turn, best_score = turn, score
    return -best_turn


def deskew_page(image: Image.Image, skew_deg: float) -> tuple[Image.Image, Transform]:
    """Turn the page by -skew_deg, keeping its size (the measured ablation variant).

    Returns the turned image and the forward transform from the input page to the turned page.
    Content turned past the edge is cropped, and the transform records that for the geometry.
    """
    fill = (255, 255, 255) if image.mode == "RGB" else 255
    turned = image.rotate(-skew_deg, resample=Image.Resampling.BILINEAR, fillcolor=fill)
    return turned, Transform(kind="rotate_deg", params=(-skew_deg,))
