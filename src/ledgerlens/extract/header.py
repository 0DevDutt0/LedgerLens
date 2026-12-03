"""Header extraction from word tokens (phase 02, decision D10 and CONTRACTS C2).

A label is a run of words from the vocabulary in labels.py, matched on whole words. Its value is the
words to its right on the same row, up to the next label or the end of the row. A label with no
value on its row takes the first row below it, on the same page, that has words inside the label's
column band.

Candidates for each field are resolved as follows. No candidate gives NULL. Candidates that agree
give PRESENT, with Evidence built from the value words' box and page. Candidates that disagree give
AMBIGUOUS. A money value takes its currency from its own code, else from the header currency. When
no currency can be determined, the money field is UNKNOWN with the raw text kept (ruling R21).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Sequence

from ledgerlens.domain.documents import Header
from ledgerlens.domain.geometry import BoundingBox, Transform
from ledgerlens.domain.values import Evidence, FieldState, FieldValue
from ledgerlens.extract.dates import parse_date
from ledgerlens.extract.labels import HEADER_FIELDS, phrase_owners
from ledgerlens.extract.money import EXPONENTS, parse_money
from ledgerlens.extract.rows import Word, group_rows, words_from_tokens
from ledgerlens.extract.tokens import Token

DATE_FIELDS = frozenset({"document_date", "due_date"})
MONEY_FIELDS = frozenset({"subtotal", "tax_total", "total"})
CURRENCY_CODE = re.compile(r"\b([A-Z]{3})\b")
TOTAL_EXCLUSIONS = frozenset({"sub", "subtotal", "tax", "vat"})


@dataclass(frozen=True)
class EvidenceContext:
    document_sha256: str
    route: Literal["native_text", "ocr"]
    created_at: datetime
    model_revision: str | None
    # Transforms from the original page to the frame each token was read in, per page index.
    page_transforms: tuple[tuple[int, tuple[Transform, ...]], ...] = ()


def transforms_for(context: EvidenceContext, page_index: int) -> tuple[Transform, ...]:
    return dict(context.page_transforms).get(page_index, ())


@dataclass(frozen=True)
class _Candidate:
    value: str
    box: BoundingBox
    page_index: int


def _union(boxes: Sequence[BoundingBox]) -> BoundingBox:
    return BoundingBox(
        x0=min(b.x0 for b in boxes),
        y0=min(b.y0 for b in boxes),
        x1=max(b.x1 for b in boxes),
        y1=max(b.y1 for b in boxes),
    )


def _accepted_matches(row: list[Word], owners: dict[str, tuple[str, ...]]) -> list[tuple[int, int, str, str]]:
    """Label matches on one row, longest first at each position, with overlaps removed."""
    found: list[tuple[int, int, str, str]] = []
    norms = [word.norm for word in row]
    for field, phrases in owners.items():
        for phrase in phrases:
            parts = phrase.split()
            for start in range(len(row) - len(parts) + 1):
                if norms[start : start + len(parts)] == parts:
                    found.append((start, start + len(parts), field, phrase))
    found.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    accepted: list[tuple[int, int, str, str]] = []
    for item in found:
        if all(item[0] >= kept[1] or item[1] <= kept[0] for kept in accepted):
            accepted.append(item)
    return accepted


def _value_below(
    rows: list[list[Word]], index: int, label_words: list[Word]
) -> _Candidate | None:
    """The first row below the label, on the same page, with words inside the label's column band."""
    label_box = _union([word.box for word in label_words])
    band_left = label_box.x0
    band_right = label_box.x1 + (label_box.x1 - label_box.x0)
    page = label_words[0].page_index
    for row in rows[index + 1 :]:
        if row[0].page_index != page:
            continue
        inside = [word for word in row if word.box.x0 < band_right and word.box.x1 > band_left]
        if inside:
            return _Candidate(" ".join(word.text for word in inside), _union([w.box for w in inside]), page)
    return None


def _collect(tokens: Sequence[Token], kind: str) -> dict[str, list[_Candidate]]:
    rows = group_rows(words_from_tokens(tokens))
    owners = phrase_owners(kind)
    collected: dict[str, list[_Candidate]] = {field: [] for field in HEADER_FIELDS}
    for index, row in enumerate(rows):
        row_norms = {word.norm for word in row}
        accepted = _accepted_matches(row, owners)
        for position, (start, end, field, phrase) in enumerate(accepted):
            if field == "total" and phrase == "total" and row_norms & TOTAL_EXCLUSIONS:
                continue
            stop = accepted[position + 1][0] if position + 1 < len(accepted) else len(row)
            value_words = row[end:stop]
            if value_words:
                candidate = _Candidate(
                    " ".join(word.text for word in value_words),
                    _union([word.box for word in value_words]),
                    value_words[0].page_index,
                )
            else:
                candidate = _value_below(rows, index, row[start:end])
            if candidate is not None and candidate.value.strip():
                collected[field].append(candidate)
    return collected


def _evidence(candidate: _Candidate, context: EvidenceContext) -> Evidence:
    return Evidence(
        document_sha256=context.document_sha256,
        page_index=candidate.page_index,
        box=candidate.box,
        coordinate_convention="px_topleft_v1",
        transform_chain=transforms_for(context, candidate.page_index),
        extraction_route=context.route,
        model_revision=context.model_revision,
        created_at=context.created_at,
    )


def _single(field: str, candidate: _Candidate, context: EvidenceContext, currency: str | None) -> FieldValue:
    value = candidate.value.strip()
    if field in DATE_FIELDS:
        parsed = parse_date(value)
    elif field in MONEY_FIELDS:
        embedded = CURRENCY_CODE.findall(value)
        code = embedded[0] if embedded and embedded[0] in EXPONENTS else currency
        if code is None:
            return FieldValue(state=FieldState.UNKNOWN, raw=value)
        parsed = parse_money(value, code)
    elif field == "currency":
        parsed = (
            FieldValue(state=FieldState.PRESENT, raw=value, normalized=value)
            if re.fullmatch(r"[A-Z]{3}", value)
            else FieldValue(state=FieldState.INVALID, raw=value)
        )
    else:
        parsed = FieldValue(state=FieldState.PRESENT, raw=value, normalized=value)
    if parsed.state is not FieldState.PRESENT:
        return parsed
    return FieldValue(
        state=FieldState.PRESENT,
        raw=parsed.raw,
        normalized=parsed.normalized,
        evidence=(_evidence(candidate, context),),
    )


def _resolve(field: str, candidates: list[_Candidate], context: EvidenceContext, currency: str | None) -> FieldValue:
    if not candidates:
        return FieldValue(state=FieldState.NULL)
    singles = [_single(field, candidate, context, currency) for candidate in candidates]
    if len(singles) == 1:
        return singles[0]
    all_present = all(value.state is FieldState.PRESENT for value in singles)
    if all_present and len({value.normalized for value in singles}) == 1:
        return singles[0]
    return FieldValue(state=FieldState.AMBIGUOUS, raw="; ".join(sorted({value.raw or "" for value in singles})))


def extract_header(
    tokens: Sequence[Token],
    kind: Literal["invoice", "po", "gr", "unknown"],
    context: EvidenceContext,
) -> Header:
    collected = _collect(tokens, kind)
    currency = _resolve("currency", collected["currency"], context, None)
    header_currency = currency.normalized if currency.state is FieldState.PRESENT else None
    values: dict[str, FieldValue] = {"currency": currency}
    for field in HEADER_FIELDS:
        if field != "currency":
            values[field] = _resolve(field, collected[field], context, header_currency)
    return Header(**values)
