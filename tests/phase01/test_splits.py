from __future__ import annotations

from collections import Counter

from ledgerlens.datasets.splits import assign_split, inherit_split, split_documents

PROPORTIONS = {"train": 0.75, "validation": 0.125, "calibration": 0.125}


def test_assign_split_is_deterministic_and_close_to_the_target_shares():
    keys = [f"V{number:06d}" for number in range(20000)]
    counts = Counter(assign_split(key, "dev-seed", PROPORTIONS) for key in keys)
    assert assign_split("V000001", "dev-seed", PROPORTIONS) == assign_split("V000001", "dev-seed", PROPORTIONS)
    for name, share in PROPORTIONS.items():
        assert abs(counts[name] / len(keys) - share) < 0.01, (name, counts[name])


def test_documents_of_one_vendor_share_a_split_even_across_transactions():
    doc_keys = {"d1": ("V000001", "TX1"), "d2": ("V000001", "TX2"), "d3": ("V000009", "TX3")}
    splits = split_documents(doc_keys, "dev-seed", PROPORTIONS)
    assert splits["d1"] == splits["d2"]


def test_a_near_duplicate_pair_forces_both_groups_into_one_split():
    doc_keys = {"d1": ("V000001", "TX1"), "d2": ("V000002", "TX2")}
    apart = split_documents(doc_keys, "dev-seed", PROPORTIONS)
    together = split_documents(doc_keys, "dev-seed", PROPORTIONS, near_pairs=[("d1", "d2")])
    assert together["d1"] == together["d2"]
    assert apart["d1"] in PROPORTIONS and apart["d2"] in PROPORTIONS


def test_no_group_spans_two_splits_over_many_documents():
    doc_keys = {f"d{number}": (f"V{number % 97:06d}", f"TX{number}") for number in range(500)}
    splits = split_documents(doc_keys, "dev-seed", PROPORTIONS)
    by_vendor: dict[str, set[str]] = {}
    for doc, keys in doc_keys.items():
        by_vendor.setdefault(keys[0], set()).add(splits[doc])
    assert all(len(assigned) == 1 for assigned in by_vendor.values())


def test_augmentations_inherit_their_parent_split():
    assert inherit_split("train") == "train"
    assert inherit_split("validation") == "validation"


def test_only_declared_splits_are_used():
    doc_keys = {f"d{number}": (f"V{number:06d}", f"TX{number}") for number in range(200)}
    assert set(split_documents(doc_keys, "dev-seed", PROPORTIONS).values()) <= set(PROPORTIONS)
