# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execution inputs and a restricted value encoding shared by the LeetCode grader's processes.

The candidate runs in a child process, and only the parent evaluates the source's ``check()``.
Values cross the process boundary as JSON trees of built-in data, so the parent never unpickles
a class the candidate defines. A candidate result that is not built-in data is rebuilt as
:class:`ResultObject`, which serves the source's node helpers through attribute access but keeps
the grader's identity equality rather than any comparison the candidate defines.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
MAX_DEPTH = 256
MAX_VALUES = 100_000
MAX_TEXT_CHARS = 1_000_000
"""Limits on one encoded value, so a candidate cannot make encoding exhaust grader memory: at most
MAX_VALUES values, MAX_DEPTH levels, and MAX_TEXT_CHARS characters of text in total."""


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
        required = ("preamble", "entry_point", "test_source", "starter_code", "task_id")
        if not isinstance(data, dict) or not all(isinstance(data.get(field), str) and data[field] for field in required):
            raise HarnessDefect(f"The harness configuration requires nonempty {', '.join(required)}")
        return cls(*(data[field] for field in required))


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


def encode_value(value: Any, budget: _Budget | None = None, depth: int = 0) -> Any:
    """Encode ``value`` as a JSON tree of built-in data, tagged so no plain dict can collide."""
    if depth > MAX_DEPTH:
        raise ValueError("The candidate result is nested too deeply")
    budget = budget if budget is not None else _Budget()
    budget.spend()
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        budget.spend_text(value)
        return value
    if isinstance(value, list):
        return {"list": [encode_value(item, budget, depth + 1) for item in value]}
    if isinstance(value, tuple):
        return {"tuple": [encode_value(item, budget, depth + 1) for item in value]}
    if isinstance(value, dict):
        return {
            "dict": [
                [encode_value(key, budget, depth + 1), encode_value(item, budget, depth + 1)]
                for key, item in value.items()
            ]
        }
    if isinstance(value, set | frozenset):
        return {"set": [encode_value(item, budget, depth + 1) for item in value]}
    budget.spend_text(type(value).__name__)
    attributes = {}
    for name, item in _public_attributes(value).items():
        budget.spend_text(name)
        attributes[name] = encode_value(item, budget, depth + 1)
    return {"object": {"class": type(value).__name__, "attributes": attributes}}


def _object_attributes(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict) or set(body) != {"class", "attributes"}:
        raise ValueError("The encoded object has no class and attributes")
    attributes = body["attributes"]
    if not isinstance(attributes, dict) or not all(isinstance(name, str) for name in attributes):
        raise ValueError("The encoded object attributes are not named values")
    return attributes


def _walk(value: Any, build_object: Callable[[str, dict[str, Any]], Any], depth: int = 0) -> Any:
    """Rebuild one encoded tree, delegating only the object case to ``build_object``."""
    if depth > MAX_DEPTH:
        raise ValueError("The encoded value is nested too deeply")
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError("The encoded value is not a tagged tree")
    tag, body = next(iter(value.items()))
    if tag == "list":
        return [_walk(item, build_object, depth + 1) for item in body]
    if tag == "tuple":
        return tuple(_walk(item, build_object, depth + 1) for item in body)
    if tag == "dict":
        return {_walk(key, build_object, depth + 1): _walk(item, build_object, depth + 1) for key, item in body}
    if tag == "set":
        return {_walk(item, build_object, depth + 1) for item in body}
    if tag != "object":
        raise ValueError(f"The encoded value has an unknown tag {tag!r}")
    attributes = _object_attributes(body)
    return build_object(body["class"], {name: _walk(item, build_object, depth + 1) for name, item in attributes.items()})


def decode_value(value: Any) -> Any:
    """Rebuild a candidate result for the grader, never using a candidate-defined type or method."""
    return _walk(value, lambda _class, attributes: ResultObject(attributes))


def _source_instance(class_name: str, attributes: dict[str, Any], classes: dict[str, type]) -> Any:
    source_class = classes.get(class_name)
    if source_class is None:
        return ResultObject(attributes)
    target = source_class.__new__(source_class)
    for name, item in attributes.items():
        setattr(target, name, item)
    return target


def rebuild_value(value: Any, classes: dict[str, type]) -> Any:
    """Rebuild a caller-supplied argument for the child using the source preamble's own classes."""
    return _walk(value, lambda class_name, attributes: _source_instance(class_name, attributes, classes))
