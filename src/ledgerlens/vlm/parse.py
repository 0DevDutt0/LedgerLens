"""Reply text to a validated VlmOutput, with fixed failure codes (phase 03, design D6 and D10).

The reply is untrusted (CONTRACTS C6). It is checked in a fixed order: the truncation flag, emptiness,
size, fences, JSON syntax with a duplicate-key guard, nesting depth, then the strict schema. Every failure
raises VlmParseError with a code from ParseCode and a message of fixed wording: the message never carries
reply text, and a key name is shown only when it is one of the schema's own names. The code, not the
message, goes into the retry instruction.
"""

from __future__ import annotations

import json
import re
from enum import Enum

from pydantic import ValidationError

from ledgerlens.vlm.schema import (
    HEADER_STRING_FIELDS,
    LINE_STRING_FIELDS,
    MAX_JSON_DEPTH,
    MAX_OUTPUT_CHARS,
    VlmOutput,
)

_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL | re.IGNORECASE)
_KNOWN_NAMES = frozenset(HEADER_STRING_FIELDS) | frozenset(LINE_STRING_FIELDS) | {"document_type", "lines"}


class ParseCode(str, Enum):
    EMPTY = "empty"
    TOO_LARGE = "too_large"
    TRUNCATED = "truncated"
    NOT_JSON = "not_json"
    PROSE_AROUND_JSON = "prose_around_json"
    MULTIPLE_BLOCKS = "multiple_blocks"
    DUPLICATE_KEY = "duplicate_key"
    TOO_DEEP = "too_deep"
    SCHEMA = "schema"


class VlmParseError(ValueError):
    def __init__(self, code: ParseCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class _DuplicateKey(Exception):
    pass


def _reject_duplicates(pairs: list[tuple[str, object]]) -> dict:
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey
    return dict(pairs)


def _depth(value: object) -> int:
    deepest = 0
    stack = [(value, 1)]
    while stack:
        item, level = stack.pop()
        deepest = max(deepest, level)
        children = item.values() if isinstance(item, dict) else item if isinstance(item, list) else ()
        stack.extend((child, level + 1) for child in children if isinstance(child, (dict, list)))
    return deepest


def _schema_message(exc: ValidationError) -> str:
    first = exc.errors()[0]
    where = ".".join(str(part) if isinstance(part, int) or part in _KNOWN_NAMES else "?" for part in first["loc"])
    return f"the reply does not match the schema ({first['type']}) at {where or 'the top level'}"


def parse_output(text: str, truncated: bool = False) -> VlmOutput:
    if truncated:
        raise VlmParseError(ParseCode.TRUNCATED, "the reply stopped at the token limit")
    stripped = text.strip()
    if not stripped:
        raise VlmParseError(ParseCode.EMPTY, "the reply is empty")
    if len(text) > MAX_OUTPUT_CHARS:
        raise VlmParseError(ParseCode.TOO_LARGE, f"the reply is longer than {MAX_OUTPUT_CHARS} characters")

    body = stripped
    if stripped.startswith("```"):
        blocks = list(_FENCE.finditer(stripped))
        if len(blocks) > 1:
            raise VlmParseError(ParseCode.MULTIPLE_BLOCKS, "the reply holds more than one fenced block")
        if len(blocks) != 1 or blocks[0].span() != (0, len(stripped)):
            raise VlmParseError(ParseCode.PROSE_AROUND_JSON, "the reply has text outside its fenced block")
        body = blocks[0].group(1)

    try:
        loaded = json.loads(body, object_pairs_hook=_reject_duplicates)
    except _DuplicateKey:
        raise VlmParseError(ParseCode.DUPLICATE_KEY, "the reply repeats a key") from None
    except RecursionError:
        raise VlmParseError(ParseCode.TOO_DEEP, "the reply nests too deeply") from None
    except json.JSONDecodeError:
        if "{" in body:
            raise VlmParseError(ParseCode.PROSE_AROUND_JSON, "the reply has text around its JSON or is not one object") from None
        raise VlmParseError(ParseCode.NOT_JSON, "the reply is not JSON") from None

    if _depth(loaded) > MAX_JSON_DEPTH:
        raise VlmParseError(ParseCode.TOO_DEEP, f"the reply nests deeper than {MAX_JSON_DEPTH} levels")
    try:
        return VlmOutput.model_validate_json(body)
    except ValidationError as exc:
        raise VlmParseError(ParseCode.SCHEMA, _schema_message(exc)) from None
