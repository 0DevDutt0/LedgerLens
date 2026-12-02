"""Seed derivation for the synthetic generator (phase 01).

SHA-256 gives seeds that do not depend on Python's hash randomisation, so the same inputs
always give the same documents on any machine.
"""

from __future__ import annotations

import hashlib


def derive_seed(global_seed: str, split: str, index: int) -> int:
    digest = hashlib.sha256(f"{global_seed}|{split}|{index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")
