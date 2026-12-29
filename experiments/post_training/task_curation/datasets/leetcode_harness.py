# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execution inputs and a restricted value encoding shared by the LeetCode grader's processes.

The candidate runs in a child process, and only the parent evaluates the source's ``check()``.
Values cross the process boundary as JSON trees of built-in data, so the parent never unpickles
a class the candidate defines. Objects are numbered in a flat table rather than nested, so a
linked list of any length costs one table entry per node instead of one JSON level per node; a
node that is shared or part of a cycle is encoded once and referenced. A candidate result that is
not built-in data is rebuilt as :class:`ResultObject`, which serves the source's node helpers
through attribute access but keeps the grader's identity equality rather than any comparison the
candidate defines.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any, TypeVar

CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
MAX_DEPTH = 256
MAX_VALUES = 100_000
MAX_TEXT_CHARS = 1_000_000
"""Limits on one encoded value, so a candidate cannot make encoding exhaust grader memory: at most
MAX_VALUES values, MAX_DEPTH levels of container nesting, and MAX_TEXT_CHARS characters of text in
total. Object attributes live in a flat table, so a node chain spends one entry per node, never one
level per node."""

REFERENCE_TAG = "ref"
"""The tag naming an entry in the object table."""
VALUE_TAG = "value"
OBJECTS_TAG = "objects"

Target = TypeVar("Target")
"""One rebuilt object in the table: the grader's own result type, or a class the source defines."""


class HarnessDefect(Exception):
    """The source harness itself cannot run; an infrastructure error, never a reward."""


@dataclass(frozen=True)
class HarnessConfig:
    """The shipped execution inputs and private source provenance."""

    preamble: str
    entry_point: str
    test_source: str
    starter_code: str
    task_id: str

    @classmethod
    def from_json(cls, text: str) -> "HarnessConfig":
        data = json.loads(text)
        values = {field.name: data.get(field.name) if isinstance(data, dict) else None for field in fields(cls)}
        if not all(isinstance(value, str) and value for value in values.values()):
            raise HarnessDefect(f"The harness configuration requires nonempty {', '.join(values)}")
        return cls(**values)


class ResultObject:
    """A candidate result object rebuilt from plain attributes.

    The grader defines this type, so equality is the grader's identity comparison; a candidate
    cannot supply ``__eq__`` or another dunder that makes a harness assertion pass.
    """

    __slots__ = ("_attributes",)

    def __init__(self, attributes: dict[str, Any]) -> None:
        object.__setattr__(self, "_attributes", attributes)

    def __getattr__(self, name: str) -> Any:
        try:
            return object.__getattribute__(self, "_attributes")[name]
        except KeyError:
            raise AttributeError(name) from None

    def __repr__(self) -> str:
        return f"ResultObject({object.__getattribute__(self, '_attributes')!r})"


class _Budget:
    """The remaining count of values one encoded candidate result may carry."""

    def __init__(self) -> None:
        self.remaining = MAX_VALUES
        self.remaining_chars = MAX_TEXT_CHARS

    def spend(self) -> None:
        self.remaining -= 1
        if self.remaining < 0:
            raise ValueError("The candidate result carries too many values")

    def spend_text(self, text: str) -> None:
        self.remaining_chars -= len(text)
        if self.remaining_chars < 0:
            raise ValueError("The candidate result carries too much text")


def _public_attributes(value: Any) -> dict[str, Any]:
    try:
        attributes = vars(value)
    except TypeError:
        raise ValueError(f"A {type(value).__name__} result carries no readable attributes") from None
    return {name: item for name, item in attributes.items() if not name.startswith("_")}


class _Encoder:
    """One value's tag tree, with every object held once in a flat table instead of nested."""

    def __init__(self) -> None:
        self.budget = _Budget()
        self.objects: list[dict[str, Any]] = []
        self._indices: dict[int, int] = {}
        self._pending: list[tuple[int, Any]] = []

    def encode(self, value: Any) -> Any:
        tree = self._value(value, 0)
        while self._pending:
            index, pending = self._pending.pop()
            attributes = {}
            for name, item in _public_attributes(pending).items():
                self.budget.spend_text(name)
                attributes[name] = self._value(item, 0)
            self.objects[index]["attributes"] = attributes
        return tree

    def _value(self, value: Any, depth: int) -> Any:
        """Encode ``value``'s scalars and containers, naming any object in the table by reference."""
        if depth > MAX_DEPTH:
            raise ValueError("The candidate result is nested too deeply")
        self.budget.spend()
        if value is None or isinstance(value, bool | int | float):
            return value
        if isinstance(value, str):
            self.budget.spend_text(value)
            return value
        if isinstance(value, list):
            return {"list": [self._value(item, depth + 1) for item in value]}
        if isinstance(value, tuple):
            return {"tuple": [self._value(item, depth + 1) for item in value]}
        if isinstance(value, dict):
            return {"dict": [[self._value(key, depth + 1), self._value(item, depth + 1)] for key, item in value.items()]}
        if isinstance(value, set | frozenset):
            return {"set": [self._value(item, depth + 1) for item in value]}
        return self._reference(value)

    def _reference(self, value: Any) -> dict[str, int]:
        known = self._indices.get(id(value))
        if known is not None:
            return {REFERENCE_TAG: known}
        index = len(self.objects)
        self.budget.spend_text(type(value).__name__)
        self.objects.append({"class": type(value).__name__, "attributes": {}})
        self._indices[id(value)] = index
        self._pending.append((index, value))
        return {REFERENCE_TAG: index}


def encode_value(value: Any) -> dict[str, Any]:
    """Encode ``value`` as a JSON-safe envelope: its tag tree and the object table its refs name."""
    encoder = _Encoder()
    tree = encoder.encode(value)
    return {VALUE_TAG: tree, OBJECTS_TAG: encoder.objects}


def _envelope(encoded: Any) -> tuple[Any, list[dict[str, Any]]]:
    """The tag tree and object table of one encoded value."""
    if not isinstance(encoded, dict) or set(encoded) != {VALUE_TAG, OBJECTS_TAG}:
        raise ValueError("The encoded value has no tag tree and object table")
    objects = encoded[OBJECTS_TAG]
    if not isinstance(objects, list) or not all(
        isinstance(record, dict) and set(record) == {"class", "attributes"} for record in objects
    ):
        raise ValueError("The encoded value's object table is malformed")
    return encoded[VALUE_TAG], objects


def _walk(value: Any, objects: list[Any], depth: int = 0) -> Any:
    """Rebuild one tag tree, resolving each reference against the already-built ``objects``."""
    if depth > MAX_DEPTH:
        raise ValueError("The encoded value is nested too deeply")
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError("The encoded value is not a tagged tree")
    tag, body = next(iter(value.items()))
    if tag == REFERENCE_TAG:
        if not isinstance(body, int) or isinstance(body, bool) or not 0 <= body < len(objects):
            raise ValueError("The encoded value names no object in its table")
        return objects[body]
    if tag == "list":
        return [_walk(item, objects, depth + 1) for item in body]
    if tag == "tuple":
        return tuple(_walk(item, objects, depth + 1) for item in body)
    if tag == "dict":
        return {_walk(key, objects, depth + 1): _walk(item, objects, depth + 1) for key, item in body}
    if tag == "set":
        return {_walk(item, objects, depth + 1) for item in body}
    raise ValueError(f"The encoded value has an unknown tag {tag!r}")


def _rebuild(encoded: Any, create: Callable[[str], Target], assign: Callable[[Target, dict[str, Any]], None]) -> Any:
    """The value the tag tree names, with every object graph, cycle and shared node rebuilt once."""
    tree, records = _envelope(encoded)
    objects = [create(record["class"]) for record in records]
    for target, record in zip(objects, records, strict=True):
        attributes = record["attributes"]
        if not isinstance(attributes, dict) or not all(isinstance(name, str) for name in attributes):
            raise ValueError("The encoded object attributes are not named values")
        assign(target, {name: _walk(item, objects) for name, item in attributes.items()})
    return _walk(tree, objects)


def decode_value(encoded: Any) -> Any:
    """Rebuild a candidate result for the grader, never using a candidate-defined type or method."""
    return _rebuild(encoded, lambda _class: ResultObject({}), _assign_attributes)


def _source_instance(class_name: str, classes: dict[str, type]) -> Any:
    source_class = classes.get(class_name)
    if source_class is None:
        return ResultObject({})
    return source_class.__new__(source_class)


def _assign_attributes(target: Any, attributes: dict[str, Any]) -> None:
    if isinstance(target, ResultObject):
        object.__setattr__(target, "_attributes", attributes)
        return
    for name, item in attributes.items():
        setattr(target, name, item)


def rebuild_value(encoded: Any, classes: dict[str, type]) -> Any:
    """Rebuild a caller-supplied argument for the child using the source preamble's own classes."""
    return _rebuild(encoded, lambda class_name: _source_instance(class_name, classes), _assign_attributes)
