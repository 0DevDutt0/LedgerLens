"""Group-aware splits (phase 01, design D8).

A group never crosses splits. Documents that share a vendor, a transaction, or a near-duplicate
link are merged into one group before assignment. Each group is assigned by hashing
seed|group, so the assignment is reproducible and needs no stored random state.
Augmentations inherit the split of their parent document.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence


def _unit_interval(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_split(group_key: str, seed: str, proportions: Mapping[str, float]) -> str:
    total = sum(proportions.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split proportions must sum to 1, got {total}")
    point = _unit_interval(f"{seed}|{group_key}")
    cumulative = 0.0
    for name, share in proportions.items():
        cumulative += share
        if point < cumulative:
            return name
    return next(reversed(proportions))


class _UnionFind:
    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self._parent.setdefault(item, item)
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def union(self, first: str, second: str) -> None:
        root_first, root_second = self.find(first), self.find(second)
        if root_first != root_second:
            self._parent[max(root_first, root_second)] = min(root_first, root_second)


def split_documents(
    doc_keys: Mapping[str, Sequence[str]],
    seed: str,
    proportions: Mapping[str, float],
    near_pairs: Iterable[tuple[str, str]] = (),
) -> dict[str, str]:
    """Map each document to a split. doc_keys maps a document id to its group keys (vendor, transaction)."""
    forest = _UnionFind()
    for keys in doc_keys.values():
        for key in keys[1:]:
            forest.union(keys[0], key)
    for first, second in near_pairs:
        forest.union(doc_keys[first][0], doc_keys[second][0])
    return {
        doc: assign_split(forest.find(keys[0]), seed, proportions)
        for doc, keys in doc_keys.items()
    }


def inherit_split(parent_split: str) -> str:
    return parent_split
