# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Curation code and task-content identities."""

import re
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import partial
from typing import Any

from pydantic import BaseModel
from verifyit.spec import Mode

from taskcompendium.identity import canonical_sha256
from taskcompendium.models import SCHEMA_VERSION, SUBSET_LABEL, NoGrader, ScriptGrader, TaskSpec, VerifyitGrader
from taskcompendium.pipeline.models import SourceRecipe

NORMALIZATION_STAGE_REVISION = "12"
VERIFICATION_STAGE_REVISION = "5"
"""Bump when a verification change must reach a source whose converter did not change: a bump
rebuilds every admitted source. A new admission check does not get one, because a bump would
re-verify sources whose converters have not declared the format the check wants yet, and every
row it rejects would drop out of the next build. The declaration travels in the converter's own
``version``, which is part of this same identity, so the check reaches a source as that source's
rows are rebuilt. Until then a cached audit and a fresh build can disagree about that source's
rows; that window is the cheaper failure, since a stage bump would eject rows no converter can
repair before its own release."""
REVIEW_STAGE_REVISION = "4"

_PROMPT_WHITESPACE = re.compile(r"\s+")


def _value_identity(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BaseModel):
        kind = type(value)
        return {
            "module": kind.__module__,
            "name": kind.__qualname__,
            "parameters": value.model_dump(mode="json"),
        }
    if is_dataclass(value) and not isinstance(value, type):
        kind = type(value)
        return {
            "module": kind.__module__,
            "name": kind.__qualname__,
            "parameters": {field.name: _value_identity(getattr(value, field.name)) for field in fields(value)},
        }
    if callable(value) and not isinstance(value, type):
        return callable_identity(value)
    if isinstance(value, dict):
        return {str(key): _value_identity(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_value_identity(item) for item in value]
    return value


def callable_identity(function: Callable[..., Any]) -> dict[str, Any]:
    """Name a function, a partial application, or a configured dataclass callable by code and arguments."""
    if isinstance(function, partial):
        return {
            "function": callable_identity(function.func),
            "args": [_value_identity(arg) for arg in function.args],
            "keywords": {key: _value_identity(value) for key, value in sorted(function.keywords.items())},
        }
    if is_dataclass(function) and not isinstance(function, type):
        kind = type(function)
        return {
            "module": kind.__module__,
            "name": kind.__qualname__,
            "parameters": {field.name: _value_identity(getattr(function, field.name)) for field in fields(function)},
        }
    return {"module": function.__module__, "name": function.__qualname__}


def callable_module(function: Callable[..., Any]) -> str:
    """The module defining a function, unwrapping partial applications and dataclass callables."""
    while isinstance(function, partial):
        function = function.func
    if is_dataclass(function) and not isinstance(function, type):
        return type(function).__module__
    return function.__module__


def recipe_code_identity(recipe: SourceRecipe) -> dict[str, str]:
    """Declare which code revisions can change this recipe's audit."""
    return {
        "normalization_stage": NORMALIZATION_STAGE_REVISION,
        "task_schema": SCHEMA_VERSION,
        "family": callable_module(recipe.convert),
        "family_revision": recipe.version,
        "verification_stage": VERIFICATION_STAGE_REVISION,
        "review_stage": REVIEW_STAGE_REVISION,
    }


def semantic_digest(task: TaskSpec, include_reference: bool) -> str:
    """Hash public task semantics, optionally including its private reference."""
    content = task.model_dump(mode="json", exclude={"id": True, "source": True, "labels": {SUBSET_LABEL}})
    # Oracle scripts are executable witnesses, not task semantics.
    content["resources"]["oracle"] = []
    grader = task.grader
    if include_reference and isinstance(grader, VerifyitGrader) and grader.mode in (Mode.MATH, Mode.MCQ):
        # These graders read only their parameters; derivations and provenance are audit evidence.
        content["resources"]["verifier"] = []
    if not include_reference:
        content.pop("grader")
        content["resources"]["verifier"] = []
    return canonical_sha256(content)


def deduplication_key(task: TaskSpec) -> str:
    """Keep opaque graders and closure contracts distinct when private inputs differ."""
    # Closure prefixes and references define continuation contracts. Different
    # private contracts are separate tasks; exact copies still deduplicate.
    grader = task.grader
    private_contract = isinstance(grader, ScriptGrader | NoGrader) or (
        isinstance(grader, VerifyitGrader) and grader.mode in (Mode.SCRIPT, Mode.STRUCTURE_CLOSURE)
    )
    return semantic_digest(task, include_reference=private_contract)


def normalized_prompt_text(text: str) -> str:
    """Collapse whitespace and case so formatting-only prompt variants share one identity."""
    return _PROMPT_WHITESPACE.sub(" ", text.strip()).casefold()


def exact_task_digest(task: TaskSpec) -> str:
    """Hash the whole task, dropping only import identity (``id``, ``source``, ``labels``).

    Every semantic field — prompt, grader, environment, resources — stays in the digest, so a build
    that collapses on it never merges a template prompt whose per-instance grader, files, or mounts
    differ, and prompt whitespace and case are normalized so formatting-only repeats do collapse.
    Importers stamp per-row pool keys into ``labels``, which is why labels are provenance here.
    """
    content = task.model_dump(mode="json", exclude={"id": True, "source": True, "labels": True})
    content["context"]["events"] = [
        {**event, "content": normalized_prompt_text(event["content"])} if event.get("type") == "message" else event
        for event in content["context"]["events"]
    ]
    return canonical_sha256(content)
