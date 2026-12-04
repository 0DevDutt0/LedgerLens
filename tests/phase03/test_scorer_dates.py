"""Regression tests for the phase 02 scorer's date comparison (found by the phase 03 oracle round trip).

Ground-truth dates load from JSON as strings, extracted dates are datetime.date objects. The documented
rule (docs/evaluation/phase02-scoring.md) is equality of the parsed calendar date, so the two must compare equal.
"""

import pathlib
from datetime import date

from ledgerlens.domain.documents import GroundTruthDocument, Header
from ledgerlens.domain.values import FieldState, FieldValue
from ledgerlens.eval.scorer import score_header

REPO = pathlib.Path(__file__).resolve().parents[2]


def _header(normalized):
    return Header(document_date=FieldValue(state=FieldState.PRESENT, raw="x", normalized=normalized))


def test_a_correct_date_scores_correct_whether_the_truth_date_is_a_string_or_a_date():
    predicted = _header(date(2026, 7, 10))
    assert score_header(predicted, _header("2026-07-10"))["document_date"] == "correct"
    assert score_header(predicted, _header(date(2026, 7, 10)))["document_date"] == "correct"
    assert score_header(_header("2026-07-10"), _header(date(2026, 7, 10)))["document_date"] == "correct"


def test_a_different_date_is_wrong():
    predicted = _header(date(2026, 7, 11))
    assert score_header(predicted, _header("2026-07-10"))["document_date"] == "wrong"
    assert score_header(predicted, _header(date(2026, 7, 10)))["document_date"] == "wrong"


def test_an_unreadable_date_string_never_matches():
    assert score_header(_header(date(2026, 7, 10)), _header("not-a-date"))["document_date"] == "wrong"
    assert score_header(_header("not-a-date"), _header("not-a-date"))["document_date"] == "wrong"


def test_ground_truth_loaded_from_json_compares_with_a_parsed_date():
    path = REPO / "data" / "synthetic" / "train" / "TX-ANY-101402" / "TX-ANY-101402-GR1" / "ground_truth.json"
    assert path.exists(), "the phase 01 train document is missing"
    truth = GroundTruthDocument.model_validate_json(path.read_text(encoding="utf-8"))
    assert isinstance(truth.header.document_date.normalized, str)  # the reason the comparison used to fail
    assert score_header(_header(date(2026, 7, 10)), truth.header)["document_date"] == "correct"
