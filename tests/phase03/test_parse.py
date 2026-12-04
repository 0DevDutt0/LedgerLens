import pytest
from ledgerlens.vlm.parse import ParseCode, VlmParseError, parse_output
from ledgerlens.vlm.schema import (
    HEADER_STRING_FIELDS,
    LINE_STRING_FIELDS,
    MAX_JSON_DEPTH,
    MAX_OUTPUT_CHARS,
    MAX_STRING_CHARS,
)


def _code(text, truncated=False):
    with pytest.raises(VlmParseError) as info:
        parse_output(text, truncated=truncated)
    return info.value.code


def test_schema_constants_match_the_design():
    assert (MAX_STRING_CHARS, MAX_OUTPUT_CHARS, MAX_JSON_DEPTH) == (200, 32768, 4)
    assert HEADER_STRING_FIELDS == (
        "supplier_name", "supplier_tax_id", "document_number", "document_date", "due_date",
        "po_reference", "currency", "subtotal", "tax_total", "total",
    )  # fmt: skip
    assert LINE_STRING_FIELDS == (
        "sku", "description", "quantity", "unit", "unit_price", "tax_rate_percent", "line_total", "tax_amount",
    )  # fmt: skip


def test_valid_object_parses():
    out = parse_output('{"document_type": "invoice", "total": "GBP 14,253.33", "lines": []}')
    assert out.document_type == "invoice"
    assert out.total == "GBP 14,253.33"
    assert out.lines == ()


def test_a_full_line_parses():
    line = '{"sku": "VLV-669", "description": "Seal ring", "quantity": "10", "unit": "KG", "unit_price": "605.65", "tax_rate_percent": "7", "line_total": "6,056.50", "tax_amount": null}'
    out = parse_output('{"lines": [' + line + "]}")
    assert out.lines[0].line_total == "6,056.50" and out.lines[0].tax_amount is None


def test_omitted_keys_are_none():
    out = parse_output("{}")
    assert all(getattr(out, field) is None for field in HEADER_STRING_FIELDS)
    assert out.document_type is None and out.lines == ()


def test_one_fenced_block_is_accepted_and_two_are_not():
    assert parse_output('```json\n{"total": null}\n```').total is None
    assert parse_output('```\n{"total": "1.00"}\n```').total == "1.00"
    assert _code('```json\n{"total": null}\n```\n```json\n{}\n```') is ParseCode.MULTIPLE_BLOCKS


def test_prose_around_json_is_rejected():
    assert _code('Sure! {"total": null}') is ParseCode.PROSE_AROUND_JSON
    assert _code('{"a": "1"} {"b": "2"}') is ParseCode.PROSE_AROUND_JSON
    assert _code('Here you go:\n```json\n{}\n```') is ParseCode.PROSE_AROUND_JSON
    assert _code('```json\n{}\n``` and that is all') is ParseCode.PROSE_AROUND_JSON


def test_non_object_and_non_json():
    assert _code("[]") is ParseCode.SCHEMA
    assert _code("hello") is ParseCode.NOT_JSON


def test_duplicate_key_is_rejected():
    assert _code('{"total": "1", "total": "2"}') is ParseCode.DUPLICATE_KEY


@pytest.mark.parametrize(
    "text",
    [
        '{"bogus": "x"}',
        '{"total": 1234.5}',
        '{"lines": [{"quantity": 3}]}',
        '{"lines": [{"bogus": "x"}]}',
        '{"document_type": "receipt"}',
        '{"lines": "none"}',
    ],
)
def test_unknown_keys_wrong_types_and_bad_enums_are_schema_errors(text):
    assert _code(text) is ParseCode.SCHEMA


def test_bounds():
    assert _code('{"total": "' + "x" * (MAX_STRING_CHARS + 1) + '"}') is ParseCode.SCHEMA
    assert parse_output('{"total": "' + "x" * MAX_STRING_CHARS + '"}').total == "x" * MAX_STRING_CHARS
    assert _code('{"lines": [' + ",".join(["{}"] * 51) + "]}") is ParseCode.SCHEMA
    assert len(parse_output('{"lines": [' + ",".join(["{}"] * 50) + "]}").lines) == 50
    assert _code("x" * 40000) is ParseCode.TOO_LARGE
    assert _code('{"lines": [[[[[]]]]]}') is ParseCode.TOO_DEEP


def test_extreme_nesting_is_too_deep_not_a_crash():
    assert _code("[" * 5000 + "]" * 5000) is ParseCode.TOO_DEEP


def test_truncated_reply_is_invalid_even_when_it_parses():
    assert _code('{"total": null}', truncated=True) is ParseCode.TRUNCATED
    assert _code("") is ParseCode.EMPTY
    assert _code("  \n ") is ParseCode.EMPTY


def test_error_messages_never_contain_reply_text():
    for text in ('{"bogus_SECRET": "x"}', '{"total": 1, "SECRET": "y"}', 'SECRET prose {"a"', '{"lines": [{"SECRET": 1}]}'):
        with pytest.raises(VlmParseError) as info:
            parse_output(text)
        assert "SECRET" not in str(info.value)


def test_unicode_and_escapes_survive():
    out = parse_output('{"supplier_name": "M\\u00fcller GmbH \\u00e9"}')
    assert out.supplier_name == "Müller GmbH é"
