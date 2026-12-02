"""Fictional vendors for the synthetic generator.

Names are assembled from invented word lists, so no real company or person is named.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

PREFIXES = (
    "Quorva", "Halvex", "Brimlo", "Tessaro", "Pelvane", "Ostrine",
    "Lumarq", "Vexmoor", "Kerrowen", "Dunavel", "Sorrath", "Mirelle",
)  # fmt: skip
SUFFIXES = ("Supply Co", "Components LLC", "Trading Ltd", "Industrial Inc", "Parts Group", "Fabrication GmbH")
TEMPLATE_COUNT = 12


@dataclass(frozen=True)
class Vendor:
    vendor_id: str
    name: str
    tax_id: str
    template_index: int


def make_vendor(rng: random.Random) -> Vendor:
    prefix = PREFIXES[rng.randrange(len(PREFIXES))]
    suffix = SUFFIXES[rng.randrange(len(SUFFIXES))]
    number = rng.randint(100000, 999999)
    tax_number = rng.randint(100000000, 999999999)
    template_index = rng.randrange(TEMPLATE_COUNT)
    return Vendor(
        vendor_id=f"V{number:06d}",
        name=f"{prefix} {suffix}",
        tax_id=f"TX{tax_number}",
        template_index=template_index,
    )
