"""Header and line scoring against ground truth (phase 02, CONTRACTS C4 and decision D11).

Header outcomes per field:
- PRESENT truth, PRESENT equal prediction: correct. PRESENT truth, PRESENT different: wrong.
- PRESENT truth, NULL or UNKNOWN prediction: missing.
- PRESENT truth, AMBIGUOUS, INVALID or UNSUPPORTED prediction: flagged.
- NULL truth, PRESENT prediction: extra. NULL truth, other prediction: both_absent.
- Any other truth state: unscored, and excluded from the micro metrics.

Micro precision = correct / (correct + wrong + extra). Micro recall = correct / (correct + wrong +
missing + flagged). Each is 0 when its denominator is 0. F1 is their harmonic mean.

Line alignment: similarity = 0.5 * SequenceMatcher(desc_pred, desc_truth) + 0.5 * amount_match,
where amount_match is 1 when the line totals are equal. The Hungarian assignment maximises total
similarity. A pair is accepted only at similarity >= ACCEPT_THRESHOLD (0.75).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal
from difflib import SequenceMatcher

import numpy as np
from scipy.optimize import linear_sum_assignment

from ledgerlens.domain.documents import Header, LineItem
from ledgerlens.domain.values import FieldState, FieldValue
from ledgerlens.eval.normalize import norm_identifier, norm_text
from ledgerlens.extract.schema import ExtractedLine

ACCEPT_THRESHOLD = 0.75
OUTCOMES = ("correct", "wrong", "missing", "flagged", "extra", "both_absent", "unscored")
IDENTIFIER_FIELDS = frozenset({"document_number", "po_reference", "supplier_tax_id"})
TEXT_FIELDS = frozenset({"supplier_name"})
DATE_FIELDS = frozenset({"document_date", "due_date"})
MONEY_FIELDS = frozenset({"subtotal", "tax_total", "total"})


def _as_date(value: object) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def _values_equal(field: str, predicted: FieldValue, truth: FieldValue) -> bool:
    if field in IDENTIFIER_FIELDS:
        return norm_identifier(predicted.normalized) == norm_identifier(truth.normalized)
    if field in TEXT_FIELDS:
        return norm_text(predicted.normalized) == norm_text(truth.normalized)
    if field == "currency":
        return predicted.normalized.upper() == truth.normalized.upper()
    if field in DATE_FIELDS:
        # Ground-truth dates load from JSON as ISO strings and extracted dates are date objects, so both are
        # coerced to a calendar date first. An unreadable value never matches (phase 03 fix; no phase 02 result changes).
        left, right = _as_date(predicted.normalized), _as_date(truth.normalized)
        return left is not None and left == right
    if field in MONEY_FIELDS:
        return (
            predicted.normalized.currency == truth.normalized.currency
            and predicted.normalized.amount == truth.normalized.amount
        )
    return predicted.normalized == truth.normalized


def _outcome(field: str, predicted: FieldValue, truth: FieldValue) -> str:
    if truth.state is FieldState.PRESENT:
        if predicted.state is FieldState.PRESENT:
            return "correct" if _values_equal(field, predicted, truth) else "wrong"
        if predicted.state in (FieldState.NULL, FieldState.UNKNOWN):
            return "missing"
        return "flagged"
    if truth.state is FieldState.NULL:
        return "extra" if predicted.state is FieldState.PRESENT else "both_absent"
    return "unscored"


def score_header(pred: Header, gt: Header) -> dict[str, str]:
    return {field: _outcome(field, getattr(pred, field), getattr(gt, field)) for field in Header.model_fields}


def summarise(outcomes_list: Sequence[Mapping[str, str]]) -> dict:
    fields: dict[str, dict[str, int]] = {}
    totals = {outcome: 0 for outcome in OUTCOMES}
    for outcomes in outcomes_list:
        for field, outcome in outcomes.items():
            fields.setdefault(field, {name: 0 for name in OUTCOMES})[outcome] += 1
            totals[outcome] += 1
    correct, wrong, missing = totals["correct"], totals["wrong"], totals["missing"]
    flagged, extra = totals["flagged"], totals["extra"]
    precision_denominator = correct + wrong + extra
    recall_denominator = correct + wrong + missing + flagged
    precision = correct / precision_denominator if precision_denominator else 0.0
    recall = correct / recall_denominator if recall_denominator else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"micro": {"precision": precision, "recall": recall, "f1": f1, **totals}, "fields": fields}


def _description(line: ExtractedLine) -> str:
    return line.description.normalized if line.description.state is FieldState.PRESENT else ""


def _amount_matches(pred: ExtractedLine, truth: LineItem) -> float:
    if pred.line_total.state is not FieldState.PRESENT or truth.line_total is None:
        return 0.0
    return 1.0 if pred.line_total.normalized == truth.line_total else 0.0


def _similarity(pred: ExtractedLine, truth: LineItem) -> float:
    text = SequenceMatcher(None, norm_text(_description(pred)), norm_text(truth.description)).ratio()
    return 0.5 * text + 0.5 * _amount_matches(pred, truth)


def _line_fields_equal(pred: ExtractedLine, truth: LineItem) -> bool:
    if norm_text(_description(pred)) != norm_text(truth.description):
        return False
    quantity_ok = pred.quantity.state is FieldState.PRESENT and Decimal(pred.quantity.normalized) == truth.quantity
    return quantity_ok and _amount_matches(pred, truth) == 1.0


def score_lines(pred: Sequence[ExtractedLine], gt: Sequence[LineItem]) -> dict:
    if not pred or not gt:
        return {"tp": 0, "fp": len(pred), "fn": len(gt), "field_accuracy": 0.0}
    matrix = np.array([[_similarity(p, g) for g in gt] for p in pred], dtype=float)
    rows, cols = linear_sum_assignment(-matrix)
    matched = [(int(i), int(j)) for i, j in zip(rows, cols) if matrix[i, j] >= ACCEPT_THRESHOLD]
    tp = len(matched)
    fields_right = sum(1 for i, j in matched if _line_fields_equal(pred[i], gt[j]))
    return {
        "tp": tp,
        "fp": len(pred) - tp,
        "fn": len(gt) - tp,
        "field_accuracy": fields_right / tp if tp else 0.0,
    }
