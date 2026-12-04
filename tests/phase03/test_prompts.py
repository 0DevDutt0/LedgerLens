import json
import pathlib
from decimal import Decimal

import pytest
from ledgerlens.domain.annotations import AnnotationDocument
from ledgerlens.domain.documents import GroundTruthDocument
from ledgerlens.domain.values import FieldState
from ledgerlens.eval.scorer import score_header, score_lines
from ledgerlens.vlm.mapping import map_output
from ledgerlens.vlm.parse import ParseCode, parse_output
from ledgerlens.vlm.prompts import (
    EXEMPLAR_SEED,
    INSTRUCTION,
    Exemplar,
    build_messages,
    gold_json,
    instruction_hash,
    prompt_fingerprint,
    retry_instruction,
    select_exemplar_ids,
)
from ledgerlens.vlm.schema import HEADER_STRING_FIELDS, LINE_STRING_FIELDS
from PIL import Image

REPO = pathlib.Path(__file__).resolve().parents[2]
TRAIN_INDEX = REPO / "manifests" / "index" / "dev_synthetic_train.jsonl"
TRAIN_ROOT = REPO / "data" / "synthetic" / "train"
DATE_FIELDS = ("document_date", "due_date")


def _rows():
    assert TRAIN_INDEX.exists(), "the phase 01 train index is missing"
    return [json.loads(line) for line in TRAIN_INDEX.read_text(encoding="utf-8").splitlines() if line.strip()]


def _folder(row):
    folder = TRAIN_ROOT / row["transaction_id"] / row["document_id"]
    assert folder.exists(), f"missing train document folder {folder}"
    return folder


def _annotations(row):
    return AnnotationDocument.model_validate_json((_folder(row) / "annotations.json").read_text(encoding="utf-8"))


def _truth(row):
    return GroundTruthDocument.model_validate_json((_folder(row) / "ground_truth.json").read_text(encoding="utf-8"))


def _line_count(row):
    return len(_truth(row).lines)


def _by_id(document_id):
    return next(row for row in _rows() if row["document_id"] == document_id)


def test_instruction_names_every_schema_key_and_the_rules():
    for key in (*HEADER_STRING_FIELDS, *LINE_STRING_FIELDS, "document_type", "lines"):
        assert f'"{key}"' in INSTRUCTION, key
    for phrase in ("exactly as printed", "null", "three-letter code", "symbol"):
        assert phrase in INSTRUCTION, phrase


def test_instruction_hash_is_stable():
    assert instruction_hash() == instruction_hash()
    assert len(instruction_hash()) == 64 and set(instruction_hash()) <= set("0123456789abcdef")


def test_prompt_fingerprint_changes_with_the_exemplar_ids():
    assert prompt_fingerprint(["a", "b", "c"]) == prompt_fingerprint(["a", "b", "c"])
    assert prompt_fingerprint(["a", "b", "c"]) != prompt_fingerprint(["a", "b", "d"])
    assert prompt_fingerprint(["a", "b", "c"]) != instruction_hash()


def test_select_exemplar_ids_is_deterministic_and_valid():
    rows = _rows()
    ids = select_exemplar_ids(rows, _line_count)
    assert EXEMPLAR_SEED == 0 and ids == select_exemplar_ids(rows, _line_count)
    by_id = {row["document_id"]: row for row in rows}
    assert [by_id[i]["document_kind"] for i in ids] == ["invoice", "po", "gr"]
    for i in ids:
        row = by_id[i]
        assert row["split"] == "train" and row["page_count"] == 1 and _line_count(row) in (3, 4)
        assert row["scenario_labels"] == ["valid"]
    assert len({by_id[i]["group_keys"]["vendor_id"] for i in ids}) == 3
    assert select_exemplar_ids(rows, _line_count, seed=1) != ids


def test_gold_json_uses_printed_values():
    row = _by_id("TX-ANY-787840-INV1")
    out = parse_output(gold_json(_annotations(row), "invoice"))
    assert out.document_type == "invoice" and out.currency == "GBP"
    assert out.total == "GBP 14,253.33" and out.document_date == "2026-06-03"
    assert len(out.lines) == 3
    assert out.lines[0].line_total == "6,056.50" and out.lines[0].tax_rate_percent == "7"
    assert out.lines[0].tax_amount is None  # not printed on the page, so not in the gold answer


def test_gold_json_follows_each_document_kind():
    rows = _rows()
    po = next(r for r in rows if r["document_kind"] == "po" and r["scenario_labels"] == ["valid"])
    gr = next(r for r in rows if r["document_kind"] == "gr" and r["scenario_labels"] == ["valid"])
    po_out = parse_output(gold_json(_annotations(po), "po"))
    gr_out = parse_output(gold_json(_annotations(gr), "gr"))
    assert po_out.document_type == "purchase_order" and po_out.po_reference is None and po_out.due_date is None
    assert po_out.total is not None
    assert gr_out.document_type == "goods_receipt" and gr_out.po_reference is not None
    assert gr_out.currency is None and gr_out.subtotal is None and gr_out.total is None
    assert all(line.unit_price is None and line.line_total is None for line in gr_out.lines)


@pytest.mark.parametrize("kind", ["invoice", "po", "gr"])
def test_oracle_round_trip_scores_correct_wherever_the_page_decides_the_value(kind):
    rows = sorted(
        (r for r in _rows() if r["document_kind"] == kind and r["scenario_labels"] == ["valid"]),
        key=lambda r: r["document_id"],
    )[:4]
    assert len(rows) == 4
    for row in rows:
        truth, annotations = _truth(row), _annotations(row)
        mapped = map_output(parse_output(gold_json(annotations, kind)))
        assert mapped.kind == kind
        outcomes = score_header(mapped.header, truth.header)
        for field, outcome in outcomes.items():
            if outcome == "flagged":  # a numeric date that reads both ways is flagged by design, never guessed
                assert field in DATE_FIELDS and getattr(mapped.header, field).state is FieldState.AMBIGUOUS, (row["document_id"], field)
            else:
                assert outcome in ("correct", "both_absent", "unscored"), (row["document_id"], field, outcome)
        assert sum(o == "correct" for o in outcomes.values()) >= 3
        assert len(mapped.lines) == len(truth.lines)
        if kind == "gr":  # unpriced truth lines can never match in the phase 02 scorer; compare the columns directly
            for line, expected in zip(mapped.lines, truth.lines):
                assert line.description.normalized == expected.description
                assert line.quantity.normalized == format(expected.quantity.normalize(), "f")
        else:
            result = score_lines(mapped.lines, truth.lines)
            assert (result["tp"], result["fp"], result["fn"]) == (len(truth.lines), 0, 0), row["document_id"]


def test_symbol_only_currency_documents_are_never_guessed():
    row = _by_id("TX-ANY-100696-INV1")  # scenario ambiguous_currency: a symbol on the currency line, "$27,920.70" as the total
    assert row["scenario_labels"] == ["ambiguous_currency"]
    gold = gold_json(_annotations(row), "invoice")
    out = parse_output(gold)
    assert out.currency is None and out.total == "$27,920.70"
    mapped = map_output(out)
    assert mapped.header.currency.state is FieldState.NULL
    assert mapped.header.total.state is FieldState.UNKNOWN and mapped.header.total.normalized is None
    outcomes = score_header(mapped.header, _truth(row).header)
    assert outcomes["currency"] == "unscored" and outcomes["total"] == "missing"


def test_build_messages_shapes():
    page = Image.new("RGB", (8, 8))
    zero = build_messages([page])
    assert len(zero) == 1 and zero[0]["role"] == "user"
    assert [item["type"] for item in zero[0]["content"]] == ["image", "text"]
    assert zero[0]["content"][0]["image"] is page and zero[0]["content"][1]["text"] == INSTRUCTION
    assert [item["type"] for item in build_messages([page, page])[0]["content"]] == ["image", "image", "text"]

    exemplars = [Exemplar(f"d{i}", "invoice", (page,), f'{{"total": "{i}"}}') for i in range(3)]
    few = build_messages([page], exemplars)
    assert [m["role"] for m in few] == ["user", "assistant"] * 3 + ["user"]
    assert few[1]["content"] == [{"type": "text", "text": '{"total": "0"}'}]
    assert few[0]["content"][-1]["text"] == INSTRUCTION and few[-1]["content"][-1]["text"] == INSTRUCTION

    retried = build_messages([page], retry_code=ParseCode.TRUNCATED)
    assert len(retried[0]["content"]) == 3
    assert "truncated" in retried[0]["content"][2]["text"] and "JSON object" in retried[0]["content"][2]["text"]


def test_retry_instruction_names_the_code_and_asks_for_the_object_alone():
    for code in ParseCode:
        text = retry_instruction(code)
        assert code.value in text and "JSON object" in text and "no other text" in text
    assert len({retry_instruction(code) for code in ParseCode}) == len(list(ParseCode))


PROTOCOL = REPO / "docs" / "evaluation" / "phase03-protocol.md"


def test_instruction_matches_the_protocol_document():
    """The pre-registration embeds the exact frozen instruction, its hash, the exemplar ids and the subset hash."""
    import hashlib
    import re

    assert PROTOCOL.exists(), "the protocol document is missing"
    text = PROTOCOL.read_text(encoding="utf-8")
    blocks = re.findall(r"```text\n(.*?)\n```", text, re.DOTALL)
    assert blocks and blocks[0] == INSTRUCTION  # the first text block is the instruction, character for character
    assert instruction_hash() in text
    ids = select_exemplar_ids(_rows(), _line_count)
    for exemplar_id in ids:
        assert exemplar_id in text
    assert prompt_fingerprint(ids) in text and prompt_fingerprint(()) in text
    subset = REPO / "manifests" / "index" / "phase03_fatura_screening.jsonl"
    assert hashlib.sha256(subset.read_bytes()).hexdigest() in text


def test_protocol_records_the_pixel_test_and_one_frozen_budget():
    """The budget in the protocol must follow from the numbers printed beside it, under the rule the protocol states."""
    import json
    import re

    import vlm_dev
    from ledgerlens.vlm.runtime import BUDGETS

    text = PROTOCOL.read_text(encoding="utf-8")
    frozen = re.findall(r"^Frozen budget: ([SML])$", text, re.MULTILINE)
    assert len(frozen) == 1 and frozen[0] in BUDGETS  # one decision, stated once
    table = re.findall(r"^\| ([SML]) \| (\d\.\d{4}) \| (\d\.\d{4}) \| (\d\.\d{4}) \| (\d+) \|$", text, re.MULTILINE)
    assert [row[0] for row in table] == ["S", "M", "L"]  # all three budgets were tested and are printed
    mean_f1 = {row[0]: float(row[3]) for row in table}
    tokens = {row[0]: float(row[4]) for row in table}
    assert all(abs((float(row[1]) + float(row[2])) / 2 - float(row[3])) < 2e-4 for row in table)  # the mean is the mean, within print rounding
    assert vlm_dev.choose_budget(mean_f1, tokens) == frozen[0]
    saved = REPO / "artifacts" / "phase03" / "pixel-test.json"
    if saved.exists():  # git-ignored evidence: when present, the document must agree with it
        assert json.loads(saved.read_text(encoding="utf-8"))["decision"] == frozen[0]
