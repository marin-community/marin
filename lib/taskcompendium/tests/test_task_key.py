# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for canonical composite task identity keys (<source_id>::<task_id>)."""

import pytest

from taskcompendium import (
    TASK_KEY_SEPARATOR,
    TaskKey,
    format_task_key,
    parse_task_key,
)


@pytest.mark.parametrize(
    ("source_id", "task_id"),
    [
        ("demo/math", "0"),
        ("AI-MO:numina_math", "42"),
        ("AI-MO:numina_math", ":42"),
        ("TaskTrove:tasktrove-nl2bash-rebuilt-v1", "nl2bash/train/0001"),
        ("org/repo@v2:subset", "tests/test_app.py::TestSuite::test_case[a:b/c@d]"),
        ("swebench:verified", "django__django-12345::patch::1"),
    ],
)
def test_task_key_lossless_roundtrip(source_id: str, task_id: str) -> None:
    key = TaskKey(source_id=source_id, task_id=task_id)
    formatted = key.format()
    assert formatted == f"{source_id}{TASK_KEY_SEPARATOR}{task_id}"
    assert format_task_key(source_id, task_id) == formatted

    parsed = parse_task_key(formatted)
    assert parsed == key
    assert TaskKey.parse(formatted) == key
    assert parsed.source_id == source_id
    assert parsed.task_id == task_id


@pytest.mark.parametrize(
    ("source_id", "task_id", "match"),
    [
        ("", "t1", "source_id"),
        ("   ", "t1", "source_id"),
        (" demo/math", "t1", "source_id"),
        ("demo/math ", "t1", "source_id"),
        ("demo::math", "t1", "separator"),
        ("demo/math:", "t1", "separator"),
        ("demo/math", "", "task_id"),
        ("demo/math", "   ", "task_id"),
        ("demo/math", " t1", "task_id"),
        ("demo/math", "t1 ", "task_id"),
    ],
)
def test_task_key_rejects_invalid_components(source_id: str, task_id: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        format_task_key(source_id, task_id)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("", "missing separator"),
        ("demo/math:t1", "missing separator"),
        ("::t1", "source_id"),
        ("demo/math::", "task_id"),
        (" demo/math::t1", "source_id"),
        ("demo/math ::t1", "source_id"),
        ("demo/math:: t1", "task_id"),
        ("demo/math::t1 ", "task_id"),
    ],
)
def test_parse_task_key_rejects_malformed_strings(raw: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_task_key(raw)
