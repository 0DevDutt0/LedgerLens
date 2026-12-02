"""FATURA v2 adapter (phase 01).

FATURA annotation boxes are PDF-style points on a page whose raster is also in points (72 dpi).
Their y axis points up, and the two corner points come in no fixed order. This adapter:
  * normalises the corners to x0 < x1 and y0 < y1,
  * flips y to the top-left convention px_topleft_v1 (checked against the COCO annotation of the same region),
  * clips boxes to the page and counts the clipped ones,
  * drops boxes that lie wholly outside the page and counts them,
  * maps each source class through configs/fatura_label_map.json (mapped, unsupported or container).

Pages are kept in native 72-dpi pixels. They are not rescaled, so every box maps one-to-one onto the
provided image. The adapter record is separate from the synthetic annotation format, which is fixed at 150 dpi.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ledgerlens.datasets.splits import assign_split
from ledgerlens.domain.geometry import EDGE_TOLERANCE, BoundingBox, inside_page

MAX_TEXT = 500
MAX_REGIONS = 500


class FaturaRegion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    source_class: str = Field(min_length=1, max_length=40)
    status: Literal["mapped", "unsupported", "container"]
    canonical_field: str | None = Field(default=None, max_length=40)
    box: BoundingBox
    raw_text: str | None = Field(default=None, max_length=MAX_TEXT)
    clipped: bool


class FaturaDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    document_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    source: Literal["fatura-v2"]
    template: str = Field(pattern=r"^Template[0-9]{1,2}$")
    page_dpi: Literal[72]
    width_px: int = Field(ge=1, le=5000)
    height_px: int = Field(ge=1, le=5000)
    regions: tuple[FaturaRegion, ...] = Field(default=(), max_length=MAX_REGIONS)
    dropped_outside: int = Field(ge=0)
    truncated_text: int = Field(ge=0)

    @model_validator(mode="after")
    def _boxes_inside_page(self) -> Self:
        for region in self.regions:
            if not inside_page(region.box, self.width_px, self.height_px):
                raise ValueError(f"region {region.name} lies outside the page")
        return self


def load_label_map(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def flip_box(points: list[list[float]], height: float) -> tuple[float, float, float, float]:
    """Convert FATURA points (y up, corners in any order) to top-left (x0, y0, x1, y1)."""
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return (min(xs), height - max(ys), max(xs), height - min(ys))


def _clip(box: tuple[float, float, float, float], width: float, height: float) -> tuple[tuple[float, float, float, float] | None, bool]:
    x0, y0, x1, y1 = box
    clipped = (
        max(0.0, x0),
        max(0.0, y0),
        min(width, x1),
        min(height, y1),
    )
    if clipped[2] - clipped[0] <= EDGE_TOLERANCE or clipped[3] - clipped[1] <= EDGE_TOLERANCE:
        return None, True
    return clipped, clipped != (x0, y0, x1, y1)


def _entries(value: object) -> Iterator[dict]:
    if isinstance(value, dict):
        if "bbox" in value:
            yield value
        return
    if isinstance(value, list):
        for item in value:
            yield from _entries(item)


def _name_for(source_class: str, canonical: str | None) -> str:
    if canonical:
        return canonical
    return re.sub(r"[^a-z0-9]+", "_", source_class.lower()).strip("_")


def split_templates(templates: list[str], seed: str, proportions: Mapping[str, float]) -> dict[str, str]:
    return {template: assign_split(template, seed, proportions) for template in templates}


def convert_document(
    document_id: str,
    classes: Mapping[str, object],
    width: int,
    height: int,
    label_map: Mapping[str, object],
) -> FaturaDocument:
    template = document_id.split("_", 1)[0]
    mapping: Mapping[str, Mapping[str, str]] = label_map["classes"]  # type: ignore[assignment]
    regions: list[FaturaRegion] = []
    used_names: dict[str, int] = {}
    dropped = 0
    truncated = 0
    for source_class, value in classes.items():
        entry_map = mapping.get(source_class, {"status": "unsupported", "reason": "class not in the label map"})
        status = entry_map["status"]
        canonical = entry_map.get("canonical_field")
        for entry in _entries(value):
            points = entry["bbox"]
            box, clipped_flag = _clip(flip_box(points, height), width, height)
            if box is None:
                dropped += 1
                continue
            text = entry.get("text")
            raw_text = None
            if isinstance(text, str):
                if len(text) > MAX_TEXT:
                    truncated += 1
                raw_text = text[:MAX_TEXT]
            base = _name_for(source_class, canonical)
            count = used_names.get(base, 0) + 1
            used_names[base] = count
            name = base if count == 1 else f"{base}_{count}"
            regions.append(
                FaturaRegion(
                    name=name,
                    source_class=source_class,
                    status=status,
                    canonical_field=canonical if status == "mapped" else None,
                    box=BoundingBox(x0=box[0], y0=box[1], x1=box[2], y1=box[3]),
                    raw_text=raw_text,
                    clipped=clipped_flag,
                )
            )
    return FaturaDocument(
        document_id=document_id,
        source="fatura-v2",
        template=template,
        page_dpi=72,
        width_px=width,
        height_px=height,
        regions=tuple(regions),
        dropped_outside=dropped,
        truncated_text=truncated,
    )
