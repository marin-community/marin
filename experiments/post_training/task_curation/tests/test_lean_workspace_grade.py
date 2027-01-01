# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The workspace grader requires a sandbox that can isolate the candidate's compile behind its own uid."""

import errno
import os

import pytest

from experiments.post_training.task_curation.datasets.lean import lean_workspace_grade

lean_grade = lean_workspace_grade.lean_grade


def _raise_eperm(*_args) -> None:
    raise PermissionError(errno.EPERM, "Operation not permitted")


def test_grader_fails_closed_when_the_sandbox_admits_only_one_uid(tmp_path, monkeypatch):
    monkeypatch.setattr(lean_grade, "WORK", tmp_path)
    monkeypatch.setattr(lean_workspace_grade.os, "chown", _raise_eperm)
    with pytest.raises(lean_grade.GraderFailure, match="separate uid"):
        lean_workspace_grade._require_candidate_uid(20123)
    assert list(tmp_path.iterdir()) == []


def test_grader_accepts_a_candidate_uid_that_owns_its_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(lean_grade, "WORK", tmp_path)
    uid = os.getuid()
    monkeypatch.setattr(lean_workspace_grade.os, "chown", lambda *_args: None)
    lean_workspace_grade._require_candidate_uid(uid)
    assert list(tmp_path.iterdir()) == []
