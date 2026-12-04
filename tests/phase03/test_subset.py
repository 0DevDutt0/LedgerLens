import collections

import make_screening_subset as subset
import pytest
import run_baseline


def _validation_rows():
    return [row for row in run_baseline._read_index(run_baseline.FATURA_INDEX) if row["split"] == "validation"]


def test_25_per_template_across_8_templates():
    rows = subset.select_screening_subset(_validation_rows())
    assert len(rows) == 200
    counts = collections.Counter(row["transaction_id"] for row in rows)
    assert len(counts) == 8 and set(counts.values()) == {25}


def test_selection_is_deterministic_and_sorted():
    first = subset.select_screening_subset(_validation_rows())
    assert [r["document_id"] for r in first] == [r["document_id"] for r in subset.select_screening_subset(_validation_rows())]
    assert [r["document_id"] for r in first] == sorted(r["document_id"] for r in first)
    other_seed = subset.select_screening_subset(_validation_rows(), seed=1)
    assert [r["document_id"] for r in other_seed] != [r["document_id"] for r in first]
    assert len({r["document_id"] for r in first}) == 200  # no duplicates


def test_every_selected_row_is_a_validation_row():
    rows = subset.select_screening_subset(_validation_rows())
    assert all(row["split"] == "validation" for row in rows)
    ids = {row["document_id"] for row in _validation_rows()}
    assert {row["document_id"] for row in rows} <= ids


def test_too_few_rows_in_a_template_raises_value_error():
    rows = [{"document_id": f"T1_{i}", "transaction_id": "T1", "split": "validation"} for i in range(24)]
    with pytest.raises(ValueError):
        subset.select_screening_subset(rows)
    assert len(subset.select_screening_subset(rows, per_template=24)) == 24


def test_the_script_refuses_rows_from_other_splits():
    rows = [{"document_id": f"T1_{i}", "transaction_id": "T1", "split": "train"} for i in range(30)]
    with pytest.raises(ValueError):
        subset.select_screening_subset(rows)
