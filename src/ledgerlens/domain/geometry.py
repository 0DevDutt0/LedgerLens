"""Pixel geometry for annotations (coordinate convention px_topleft_v1).

The origin is the top-left corner of the page, x grows to the right and y grows downward.
Transforms describe how a page changes: rotate90 is clockwise, rotate270 is counter-clockwise.
Each transform maps points forward and has an exact inverse, so boxes can be moved to a
rendered page and back again.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

TransformKind = Literal["rotate90", "rotate180", "rotate270", "scale", "crop", "rotate_deg"]
PARAMETER_COUNT = {"rotate90": 0, "rotate180": 0, "rotate270": 0, "scale": 2, "crop": 4, "rotate_deg": 1}
MAX_SKEW_DEG = 15.0
EDGE_TOLERANCE = 1e-9


class BoundingBox(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _check(self) -> Self:
        values = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("box coordinates must be finite")
        if min(self.x0, self.y0) < 0:
            raise ValueError("box coordinates must be non-negative")
        if not (self.x0 < self.x1 and self.y0 < self.y1):
            raise ValueError("box must have positive area: x0 < x1 and y0 < y1")
        return self


class Transform(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: TransformKind
    params: tuple[float, ...] = Field(default=(), max_length=4)

    @model_validator(mode="after")
    def _check(self) -> Self:
        expected = PARAMETER_COUNT[self.kind]
        if len(self.params) != expected:
            raise ValueError(f"{self.kind} takes {expected} parameter(s), got {len(self.params)}")
        if not all(math.isfinite(value) for value in self.params):
            raise ValueError("transform parameters must be finite")
        if self.kind == "scale" and any(value <= 0 for value in self.params):
            raise ValueError("scale factors must be positive")
        if self.kind == "crop" and any(value < 0 for value in self.params):
            raise ValueError("crop margins must be non-negative")
        if self.kind == "rotate_deg" and abs(self.params[0]) > MAX_SKEW_DEG:
            raise ValueError(f"rotate_deg is limited to {MAX_SKEW_DEG} degrees")
        return self


def inside_page(box: BoundingBox, width: float, height: float) -> bool:
    return (
        box.x0 >= -EDGE_TOLERANCE
        and box.y0 >= -EDGE_TOLERANCE
        and box.x1 <= width + EDGE_TOLERANCE
        and box.y1 <= height + EDGE_TOLERANCE
    )


def _size_after(transform: Transform, width: float, height: float) -> tuple[float, float]:
    kind = transform.kind
    if kind == "rotate90" or kind == "rotate270":
        return (height, width)
    if kind == "rotate180":
        return (width, height)
    if kind == "rotate_deg":
        return (width, height)
    if kind == "scale":
        return (width * transform.params[0], height * transform.params[1])
    left, top, right, bottom = transform.params
    new_width, new_height = width - left - right, height - top - bottom
    if new_width <= 0 or new_height <= 0:
        raise ValueError("crop removes the whole page")
    return (new_width, new_height)


def _rotate_about_centre(x: float, y: float, width: float, height: float, degrees: float) -> tuple[float, float]:
    """Counter-clockwise turn on screen (y down) about the page centre, as PIL's rotate() does.

    The page keeps its size, so content turned past the edge is cropped, as with PIL expand=False.
    """
    theta = math.radians(degrees)
    centre_x, centre_y = width / 2.0, height / 2.0
    dx, dy = x - centre_x, y - centre_y
    return (
        centre_x + dx * math.cos(theta) + dy * math.sin(theta),
        centre_y - dx * math.sin(theta) + dy * math.cos(theta),
    )


def _point_forward(transform: Transform, x: float, y: float, width: float, height: float) -> tuple[float, float]:
    kind = transform.kind
    if kind == "rotate90":
        return (height - y, x)
    if kind == "rotate180":
        return (width - x, height - y)
    if kind == "rotate270":
        return (y, width - x)
    if kind == "rotate_deg":
        return _rotate_about_centre(x, y, width, height, transform.params[0])
    if kind == "scale":
        return (x * transform.params[0], y * transform.params[1])
    left, top = transform.params[0], transform.params[1]
    return (x - left, y - top)


def _point_inverse(transform: Transform, x: float, y: float, width: float, height: float) -> tuple[float, float]:
    """Inverse of _point_forward. width and height are the page sizes before the transform."""
    kind = transform.kind
    if kind == "rotate90":
        return (y, height - x)
    if kind == "rotate180":
        return (width - x, height - y)
    if kind == "rotate270":
        return (width - y, x)
    if kind == "rotate_deg":
        return _rotate_about_centre(x, y, width, height, -transform.params[0])
    if kind == "scale":
        return (x / transform.params[0], y / transform.params[1])
    left, top = transform.params[0], transform.params[1]
    return (x + left, y + top)


def _clean(value: float) -> float:
    """Clamp float noise just below zero (within the edge tolerance) to zero."""
    return 0.0 if -EDGE_TOLERANCE <= value < 0 else value


def _map_box(box: BoundingBox, point: Callable[[float, float], tuple[float, float]]) -> BoundingBox:
    corners = [point(box.x0, box.y0), point(box.x1, box.y0), point(box.x0, box.y1), point(box.x1, box.y1)]
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    return BoundingBox(
        x0=_clean(min(xs)), y0=_clean(min(ys)), x1=_clean(max(xs)), y1=_clean(max(ys))
    )


def apply_chain(
    box: BoundingBox, chain: list[Transform] | tuple[Transform, ...], width: float, height: float
) -> tuple[BoundingBox, float, float]:
    """Map a box through the chain. Returns the mapped box and the final page size."""
    current, w, h = box, float(width), float(height)
    for transform in chain:
        def point(x: float, y: float, t: Transform = transform, cw: float = w, ch: float = h):
            return _point_forward(t, x, y, cw, ch)

        current = _map_box(current, point)
        w, h = _size_after(transform, w, h)
        if not inside_page(current, w, h):
            raise ValueError(f"box lies outside the page after {transform.kind}")
    return current, w, h


def invert_chain(
    box: BoundingBox, chain: list[Transform] | tuple[Transform, ...], width: float, height: float
) -> BoundingBox:
    """Map a box back through the chain. width and height are the page sizes before the chain."""
    sizes = [(float(width), float(height))]
    for transform in chain:
        w, h = sizes[-1]
        sizes.append(_size_after(transform, w, h))
    current = box
    for index in range(len(chain) - 1, -1, -1):
        transform = chain[index]
        w, h = sizes[index]

        def point(x: float, y: float, t: Transform = transform, cw: float = w, ch: float = h):
            return _point_inverse(t, x, y, cw, ch)

        current = _map_box(current, point)
    return current
