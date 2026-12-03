"""Box overlap for localisation scoring (phase 02, CONTRACTS C4).

A predicted box counts as localised when its IoU with the annotated box is at least IOU_THRESHOLD.
"""

from __future__ import annotations

from ledgerlens.domain.geometry import BoundingBox

IOU_THRESHOLD = 0.5


def iou(a: BoundingBox, b: BoundingBox) -> float:
    """Intersection over union of two boxes. Returns 0.0 when the union has no area."""
    inter_width = min(a.x1, b.x1) - max(a.x0, b.x0)
    inter_height = min(a.y1, b.y1) - max(a.y0, b.y0)
    intersection = max(0.0, inter_width) * max(0.0, inter_height)
    area_a = (a.x1 - a.x0) * (a.y1 - a.y0)
    area_b = (b.x1 - b.x0) * (b.y1 - b.y0)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0
