# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locate structural errors without replacing the serving or task submission parser.

Diagnostics describe sampled text, including repairs a production parser may tolerate.
Consumers must preserve the production verdict and gate shaping on the task outcome.
JSON Schema support requires verifyit's ``schema`` extra.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any, Final, Protocol

from jsonschema.validators import validator_for

from verifyit.modes.grade_json_schema import has_nonfinite_number
from verifyit.reasoning_markup import REASONING_DELIMITERS, span_cut_short

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
CLOSURE_VIOLATIONS_KEY: Final = "closure_violations"
_CLOSERS = dict((*REASONING_DELIMITERS, (TOOL_OPEN, TOOL_CLOSE), ("```", "```")))
_MARKERS = re.compile("|".join(re.escape(item) for item in dict.fromkeys((*_CLOSERS, *_CLOSERS.values()))))
_JSON_TOKEN = re.compile(
    r'\s+|"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"|true|false|null|'
    r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|[{}\[\],:]"
)


class Layer(IntEnum):
    MARKUP = 1
    JSON = 2
    SCHEMA = 3


class FailureClass(IntEnum):
    TOOL_IN_REASONING = 1
    UNCLOSED = 2
    SCHEMA = 3
    RAW_JSON = 4
    STRAY = 5


@dataclass(frozen=True)
class StructuralViolation:
    """One error at a character offset; EOF errors belong to the final sampled token.

    A ``raw_json`` error reports as class 4 whatever its underlying class, and its
    layer still sets the weight. It does not create a second penalty.
    """

    failure_class: FailureClass
    layer: Layer
    kind: str
    char_offset: int
    at_eof: bool = False
    raw_json: bool = False
    token_index: int | None = None

    @property
    def reporting_class(self) -> FailureClass:
        """The class the reported counts use: a raw JSON submission always reports as class 4."""
        return FailureClass.RAW_JSON if self.raw_json else self.failure_class


class SampleDecoder(Protocol):
    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool) -> str: ...


@dataclass(frozen=True)
class _Frame:
    opener: str
    payload_start: int


@dataclass(frozen=True)
class _Payload:
    start: int
    end: int
    at_eof: bool


def _markup(
    text: str, stop_reason: str, prompt_reasoning_closer: str | None, raw_start: int | None
) -> tuple[list[StructuralViolation], list[_Payload]]:
    stack = [] if prompt_reasoning_closer is None else [_Frame(prompt_reasoning_closer, 0)]
    violations = []
    payloads = []
    seen_reasoning = prompt_reasoning_closer is not None
    for match in _MARKERS.finditer(text):
        marker = match.group()
        if raw_start is not None and match.start() >= raw_start and _inside_json_string(text[raw_start : match.start()]):
            continue
        # Markup-looking text inside a JSON string is data, not an envelope.
        tool = next((frame for frame in reversed(stack) if frame.opener == TOOL_OPEN), None)
        if tool is not None and _inside_json_string(text[tool.payload_start : match.start()]):
            continue
        if stack and stack[-1].opener == "```" and marker != "```":
            continue
        expected = _CLOSERS.get(stack[-1].opener, stack[-1].opener) if stack else None
        if marker == expected:
            frame = stack.pop()
            if frame.opener == TOOL_OPEN:
                payloads.append(_Payload(frame.payload_start, match.start(), False))
            continue
        if marker in _CLOSERS:
            if marker == TOOL_OPEN and any(frame.opener != "```" and frame.opener != TOOL_OPEN for frame in stack):
                violations.append(
                    StructuralViolation(FailureClass.TOOL_IN_REASONING, Layer.MARKUP, "tool_in_reasoning", match.start())
                )
            if any(frame.opener == marker for frame in stack) or (
                marker in dict(REASONING_DELIMITERS) and seen_reasoning
            ):
                violations.append(StructuralViolation(FailureClass.STRAY, Layer.MARKUP, "doubled_open", match.start()))
            if marker in dict(REASONING_DELIMITERS):
                seen_reasoning = True
            stack.append(_Frame(marker, match.end()))
        else:
            violations.append(
                StructuralViolation(
                    FailureClass.STRAY, Layer.MARKUP, "mismatched_close" if stack else "stray_close", match.start()
                )
            )
    for frame in stack:
        if frame.opener == TOOL_OPEN:
            payloads.append(_Payload(frame.payload_start, len(text), True))
        if not span_cut_short(stop_reason):
            violations.append(
                StructuralViolation(FailureClass.UNCLOSED, Layer.MARKUP, "unclosed", len(text), at_eof=True)
            )
    return violations, payloads


def _inside_json_string(text: str) -> bool:
    quoted = False
    escaped = False
    for char in text:
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
    return quoted


def _json_tokens(text: str) -> list[re.Match[str]]:
    """Incrementally lex JSON, retaining exact spans up to the first invalid token."""
    tokens = []
    position = 0
    while position < len(text):
        match = _JSON_TOKEN.match(text, position)
        if match is None:
            break
        if not match.group().isspace():
            tokens.append(match)
        position = match.end()
    return tokens


def _json_paths(tokens: Sequence[re.Match[str]]) -> dict[tuple[str | int, ...], int]:
    """Map paths in an already parsed document to their value's lexical start."""
    paths = {}

    def visit(index: int, path: tuple[str | int, ...]) -> int:
        paths[path] = tokens[index].start()
        opener = tokens[index].group()
        if opener not in ("{", "["):
            return index + 1
        index += 1
        child = 0
        while tokens[index].group() not in ("}", "]"):
            key = json.loads(tokens[index].group()) if opener == "{" else child
            index = visit(index + 2 if opener == "{" else index, (*path, key))
            child += 1
            if tokens[index].group() == ",":
                index += 1
        return index + 1

    visit(0, ())
    return paths


def _json_error_at_eof(text: str, error: json.JSONDecodeError) -> bool:
    if error.pos >= len(text.rstrip()):
        return True
    if error.msg.startswith("Unterminated string"):
        return True
    tail = text[error.pos :].strip()
    if error.msg.startswith("Invalid \\u") and re.fullmatch(r"u[0-9a-fA-F]{0,3}", tail):
        return True
    if tail in (".", "e", "E", "e+", "e-", "E+", "E-") and error.pos and text[error.pos - 1].isdigit():
        return True
    return bool(tail) and any(value.startswith(tail) for value in ("true", "false", "null"))


def _json_unclosed_kinds(source: str, error: json.JSONDecodeError) -> list[str]:
    stack = []
    for token in _json_tokens(source):
        marker = token.group()
        if marker in ("{", "["):
            stack.append(marker)
        elif marker in ("}", "]") and stack:
            stack.pop()
    kinds = ["unclosed_object" if marker == "{" else "unclosed_array" for marker in stack]
    if error.msg.startswith(("Unterminated string", "Invalid \\u")):
        kinds.append("unclosed_string")
    return kinds or ["json_syntax"]


def _schema_violations(
    value: Any, schema: dict[str, Any], paths: dict[tuple[str | int, ...], int], start: int, raw_json: bool
) -> list[StructuralViolation]:
    validator_class = validator_for(schema)
    validator_class.check_schema(schema)
    # pyrefly: ignore[bad-instantiation, missing-argument]  # validator_for returns a concrete validator.
    validator = validator_class(schema)
    violations = []
    for error in validator.iter_errors(value):
        # Alternative schemas can report an error at the root. Retain one
        # deepest failing witness rather than charging every rejected branch.
        while error.context:
            error = max(error.context, key=lambda child: len(child.absolute_path))
        path = tuple(error.absolute_path)
        offset = paths.get(path, 0)
        error_schema, instance = error.schema, error.instance
        if (
            error.validator == "additionalProperties"
            and isinstance(error_schema, dict)
            and error_schema.get("additionalProperties") is False
            and isinstance(instance, dict)
        ):
            known = error_schema.get("properties", {})
            patterns = error_schema.get("patternProperties", {})
            unexpected = [
                key for key in instance if key not in known and not any(re.search(pattern, key) for pattern in patterns)
            ]
            if unexpected:
                offset = paths[(*path, unexpected[0])]
        # An absent key belongs to the containing object; there is no sampled value.
        violations.append(
            StructuralViolation(
                FailureClass.SCHEMA, Layer.SCHEMA, str(error.validator), start + offset, raw_json=raw_json
            )
        )
    return violations


def _compile_payload(
    text: str, payload: _Payload, stop_reason: str, tools: Sequence[dict[str, Any]], schema: dict[str, Any] | None
) -> list[StructuralViolation]:
    raw_json = schema is not None
    source = text[payload.start : payload.end]
    try:
        value = json.loads(source)
    except json.JSONDecodeError as error:
        at_eof = payload.at_eof and _json_error_at_eof(source, error)
        if at_eof and span_cut_short(stop_reason):
            return []
        if at_eof:
            return [
                StructuralViolation(
                    FailureClass.RAW_JSON if raw_json else FailureClass.UNCLOSED,
                    Layer.JSON,
                    kind,
                    len(text),
                    at_eof=True,
                    raw_json=raw_json,
                )
                for kind in _json_unclosed_kinds(source, error)
            ]
        return [
            StructuralViolation(
                FailureClass.RAW_JSON if raw_json else FailureClass.UNCLOSED,
                Layer.JSON,
                "json_syntax",
                payload.start + error.pos,
                raw_json=raw_json,
            )
        ]
    if has_nonfinite_number(value):
        return [
            StructuralViolation(
                FailureClass.RAW_JSON if raw_json else FailureClass.UNCLOSED,
                Layer.JSON,
                "nonfinite_number",
                payload.start,
                raw_json=raw_json,
            )
        ]
    paths = _json_paths(_json_tokens(source))
    if schema is not None:
        return _schema_violations(value, schema, paths, payload.start, True)
    envelope = {
        "type": "object",
        "required": ["name", "arguments"],
        "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
    }
    violations = _schema_violations(value, envelope, paths, payload.start, False)
    if violations or not tools:
        return violations
    advertised = {tool["function"]["name"]: tool["function"] for tool in tools}
    if value["name"] not in advertised:
        return [StructuralViolation(FailureClass.SCHEMA, Layer.SCHEMA, "unknown_tool", payload.start + paths[("name",)])]
    argument_paths = {path[1:]: offset for path, offset in paths.items() if path and path[0] == "arguments"}
    return _schema_violations(
        value["arguments"], advertised[value["name"]].get("parameters", {}), argument_paths, payload.start, False
    )


def compile_structure(
    text: str,
    stop_reason: str,
    *,
    tools: Sequence[dict[str, Any]] = (),
    submission_schema: dict[str, Any] | None = None,
    prompt_reasoning_closer: str | None = None,
) -> tuple[StructuralViolation, ...]:
    """Classify markup, JSON and advertised-schema errors at the sampled character offset.

    An error with no position in the parsed document, such as a nonfinite number, is
    reported at its payload's start. A task schema makes the reply's submission text a
    raw JSON document, reasoning excluded; without one, only tool-call payloads are
    parsed as JSON.
    """
    start = len(text) - len(text.lstrip())
    submission_pending = False
    if submission_schema is not None:
        for opening, closing in REASONING_DELIMITERS:
            if text.startswith(opening, start):
                end_reasoning = text.find(closing, start + len(opening))
                if end_reasoning >= 0:
                    start = end_reasoning + len(closing)
                else:
                    submission_pending = True
                break
        else:
            # A prompt that opened a span ends it at the reply's first matching closer, wherever it falls.
            closer = -1 if prompt_reasoning_closer is None else text.find(prompt_reasoning_closer, start)
            if closer >= 0:
                start = closer + len(prompt_reasoning_closer)
            elif prompt_reasoning_closer is not None:
                submission_pending = True
            else:
                first_object = text.find("{", start)
                for match in _MARKERS.finditer(text, start):
                    if first_object >= 0 and match.start() >= first_object:
                        break
                    if match.group() in dict(REASONING_DELIMITERS).values():
                        start = match.end()
    first_object = text.find("{", start)
    raw_start = first_object if submission_schema is not None and first_object >= 0 else None
    violations, payloads = _markup(text, stop_reason, prompt_reasoning_closer, raw_start)
    if submission_pending:
        return tuple(violations)
    if submission_schema is not None:
        # Reasoning precedes the submission; fenced JSON is accepted by task parsers.
        content = text[start:].strip()
        start += len(text[start:]) - len(text[start:].lstrip())
        if content.startswith("```"):
            newline = text.find("\n", start)
            if newline >= 0:
                start = newline + 1
        end = text.rfind("```") if content.endswith("```") else len(text)
        payloads = [_Payload(start, end, end == len(text))]
    for payload in payloads:
        violations.extend(_compile_payload(text, payload, stop_reason, tools, submission_schema))
    return tuple(sorted(violations, key=lambda error: (error.char_offset, error.layer)))


def localize_sampled_tokens(
    violations: Sequence[StructuralViolation], token_ids: Sequence[int], tokenizer: SampleDecoder
) -> tuple[StructuralViolation, ...]:
    """Locate errors by cumulative decoding of the sampled IDs, never by encoding text.

    Prefix decodes may replace an unfinished Unicode byte sequence. A character
    is attributed to the first prefix that agrees with the final decoded text.
    """
    if not violations or not token_ids:
        return ()
    if all(error.at_eof for error in violations):
        return tuple(replace(error, token_index=len(token_ids) - 1) for error in violations)
    decoded = tokenizer.decode(token_ids, skip_special_tokens=False)
    located: dict[int, int] = {}
    localized = []
    for error in violations:
        if error.at_eof:
            localized.append(replace(error, token_index=len(token_ids) - 1))
            continue
        if error.char_offset not in located:
            located[error.char_offset] = _token_at_offset(decoded, token_ids, tokenizer, error.char_offset)
        localized.append(replace(error, token_index=located[error.char_offset]))
    return tuple(localized)


def _token_at_offset(decoded: str, token_ids: Sequence[int], tokenizer: SampleDecoder, offset: int) -> int:
    """Return the index of the first token whose agreed prefix extends past ``offset``."""
    low, high = 0, len(token_ids) - 1
    while low < high:
        middle = (low + high) // 2
        prefix = tokenizer.decode(token_ids[: middle + 1], skip_special_tokens=False)
        agreed = len(prefix)
        while agreed and not decoded.startswith(prefix[:agreed]):
            agreed -= 1
        if agreed > offset:
            high = middle
        else:
            low = middle + 1
    return low
