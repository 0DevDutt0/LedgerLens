"""Instruction text, gold answers, exemplars and chat messages (phase 03, design D8 and D10).

INSTRUCTION is a draft until it is frozen in the protocol document (plan Task 17); the protocol embeds
its full text and hash. Gold answers for few-shot exemplars come from the printed (raw) annotation values,
not from derived ground-truth values: they show the model what is on the page. A currency is gold only
when a three-letter code is printed, matching the instruction, and tax_amount is null because synthetic
pages do not print it.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PIL import Image

from ledgerlens.domain.annotations import AnnotationDocument
from ledgerlens.vlm.parse import ParseCode
from ledgerlens.vlm.schema import HEADER_STRING_FIELDS, LINE_STRING_FIELDS

EXEMPLAR_SEED = 0

INSTRUCTION = """Read the document in the image or images and return its fields as one JSON object.

Rules:
- Copy every value exactly as printed on the page. Do not calculate, convert, correct, translate or guess.
- Use null for a field that is not printed or cannot be read. Never use 0, "N/A", "unknown" or an empty string for a missing field.
- Every value is a string or null. Numbers and dates stay strings, in the form printed.
- Reply with the JSON object only: no text before or after it and no code fence.

Fields:
- "document_type": "invoice", "purchase_order", "goods_receipt" or "other".
- "supplier_name": the company that issued the document.
- "supplier_tax_id": that company's tax or VAT number.
- "document_number": the number that identifies this document itself: the invoice number, the purchase order number or the goods receipt number.
- "document_date": the date of the document, as printed.
- "due_date": the payment due date, as printed. null when there is none.
- "po_reference": the purchase order number that this document refers to. null on a purchase order itself and when none is referenced.
- "currency": the three-letter code (for example GBP, EUR, USD) when one is printed. null when only a symbol such as $ or € is shown.
- "subtotal", "tax_total", "total": the amounts as printed, with any currency code, symbol and thousands separators. null when absent.
- "lines": one object per line item, in printed order. Each object has the keys "sku", "description", "quantity", "unit", "unit_price", "tax_rate_percent", "line_total" and "tax_amount", each a string or null. Use null for a column the document does not print. Use [] when there are no line items.

Shape:
{"document_type": null, "supplier_name": null, "supplier_tax_id": null, "document_number": null, "document_date": null, "due_date": null, "po_reference": null, "currency": null, "subtotal": null, "tax_total": null, "total": null, "lines": [{"sku": null, "description": null, "quantity": null, "unit": null, "unit_price": null, "tax_rate_percent": null, "line_total": null, "tax_amount": null}]}"""

_LINE_FIELD = re.compile(r"^line_(\d+)_([a-z_]+)$")
_LINE_KEY = {
    "sku": "sku",
    "description": "description",
    "quantity": "quantity",
    "unit": "unit",
    "unit_price": "unit_price",
    "tax_rate": "tax_rate_percent",
    "line_total": "line_total",
}
_TYPE_BY_KIND = {"invoice": "invoice", "po": "purchase_order", "gr": "goods_receipt"}
_CODE = re.compile(r"[A-Z]{3}")
_RETRY_REASON = {
    ParseCode.EMPTY: "it was empty",
    ParseCode.TOO_LARGE: "it was far too long",
    ParseCode.TRUNCATED: "it was cut off before the JSON object was complete",
    ParseCode.NOT_JSON: "it was not JSON",
    ParseCode.PROSE_AROUND_JSON: "it had text around the JSON object",
    ParseCode.MULTIPLE_BLOCKS: "it held more than one block",
    ParseCode.DUPLICATE_KEY: "it repeated a key",
    ParseCode.TOO_DEEP: "it nested values too deeply",
    ParseCode.SCHEMA: "it did not match the schema",
}


@dataclass(frozen=True)
class Exemplar:
    document_id: str
    kind: str
    pages: tuple[Image.Image, ...]
    answer: str


def instruction_hash() -> str:
    return hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest()


def prompt_fingerprint(exemplar_ids: Sequence[str]) -> str:
    material = INSTRUCTION + "\n--exemplars--\n" + "\n".join(exemplar_ids)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def gold_json(annotations: AnnotationDocument, document_kind: str) -> str:
    """The exemplar answer: the printed (raw) annotation values in the instruction's schema, null where nothing is printed."""
    printed = {field.name: field.value.raw for field in annotations.fields if field.value.raw}
    header = {name: printed.get(name) for name in HEADER_STRING_FIELDS}
    if header["currency"] is not None and not _CODE.fullmatch(header["currency"]):
        header["currency"] = None  # only a symbol is printed, and the instruction says null in that case
    rows: dict[int, dict[str, str]] = {}
    for name, raw in printed.items():
        match = _LINE_FIELD.match(name)
        if match and match.group(2) in _LINE_KEY:
            rows.setdefault(int(match.group(1)), {})[_LINE_KEY[match.group(2)]] = raw
    lines = [{field: rows[index].get(field) for field in LINE_STRING_FIELDS} for index in sorted(rows)]
    return json.dumps({"document_type": _TYPE_BY_KIND[document_kind], **header, "lines": lines}, ensure_ascii=False)


def select_exemplar_ids(
    train_rows: Sequence[dict], line_count_of: Callable[[dict], int], seed: int = EXEMPLAR_SEED
) -> tuple[str, str, str]:
    """One invoice, one purchase order, one goods receipt: single page, 3 or 4 lines, a clean scenario, distinct vendors."""
    rng = random.Random(seed)
    vendors: set[str] = set()
    chosen: dict[str, str] = {}
    for kind in ("invoice", "po", "gr"):
        pool = sorted(
            (
                row
                for row in train_rows
                if row["document_kind"] == kind
                and row["split"] == "train"
                and row["page_count"] == 1
                and row["scenario_labels"] == ["valid"]
            ),
            key=lambda row: row["document_id"],
        )
        rng.shuffle(pool)
        for row in pool:
            vendor = row["group_keys"]["vendor_id"]
            if vendor not in vendors and line_count_of(row) in (3, 4):
                vendors.add(vendor)
                chosen[kind] = row["document_id"]
                break
        else:
            raise ValueError(f"no {kind} exemplar meets the rules")
    return chosen["invoice"], chosen["po"], chosen["gr"]


def retry_instruction(code: ParseCode) -> str:
    return (
        f"Your previous reply was rejected ({code.value}): {_RETRY_REASON[code]}. "
        "Return only the JSON object described above, with every value a string or null, and no other text."
    )


def _user_turn(pages: Sequence[Image.Image], retry_code: ParseCode | None = None) -> dict:
    content: list[dict] = [{"type": "image", "image": page} for page in pages]
    content.append({"type": "text", "text": INSTRUCTION})
    if retry_code is not None:
        content.append({"type": "text", "text": retry_instruction(retry_code)})
    return {"role": "user", "content": content}


def build_messages(
    pages: Sequence[Image.Image], exemplars: Sequence[Exemplar] = (), retry_code: ParseCode | None = None
) -> list[dict]:
    messages: list[dict] = []
    for exemplar in exemplars:
        messages.append(_user_turn(exemplar.pages))
        messages.append({"role": "assistant", "content": [{"type": "text", "text": exemplar.answer}]})
    messages.append(_user_turn(pages, retry_code))
    return messages
