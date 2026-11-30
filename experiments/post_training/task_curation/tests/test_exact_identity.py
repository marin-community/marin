# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact MCQA identity preserves changed questions, options and answer keys."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import EnvironmentRequirements, ResourceGroups, ScriptGrader, TaskSpec, VerifyitGrader
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.tasktrove.qa import MCQA_FORMAT_PREFIX
from experiments.post_training.task_curation.release_stages import exact_identity as exact
from experiments.post_training.task_curation.tests.test_release_identity_backend_compose import _fingerprint
from experiments.post_training.task_curation.tests.test_source_fingerprints import task_document

QUESTION = "Which element?\n\nA: Carbon\nB: Hydrogen"
WRAPPER = MCQA_FORMAT_PREFIX + "'Answer: A/B' (e.g. 'Answer: A').\n\n"


def converted(question=QUESTION, answer="A"):
    task = TaskSpec.model_validate(task_document("copy", question + "\n\nReturn one option letter from A through B."))
    return task.model_copy(update={"grader": VerifyitGrader(mode="mcq", parameters={"expected": answer, "options": 2})})


def native(question=QUESTION, answer="A"):
    prompt = WRAPPER + question
    task = TaskSpec.model_validate(task_document("original", prompt))
    contract = {
        "native_row": {
            "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
            "expected_answer": answer,
        }
    }
    return task.model_copy(
        update={
            "grader": ScriptGrader(
                argv=("python", "/tests/grade.py"),
                environment=EnvironmentRequirements(command_semantics="linux_process", packages_lock="fixture.lock"),
            ),
            "resources": ResourceGroups(verifier=(inline_resource("contract.json", json.dumps(contract).encode()),)),
        }
    )


def test_cross_grader_identity_ignores_only_declared_delivery_wrappers():
    key = exact.choice_identity(converted())
    assert key == exact.choice_identity(native("Which element?\n\nA: Carbon  \nB: Hydrogen"))
    assert key != exact.choice_identity(native(answer="B"))
    assert key != exact.choice_identity(native(QUESTION.replace("Carbon", "Nitrogen")))
    assert key != exact.choice_identity(native(QUESTION.replace("Which", "WHICH")))
    task = native()
    foreign = task.model_copy(update={"context": converted().context})
    with pytest.raises(ValueError, match="differs from its grader contract"):
        exact.choice_identity(foreign)


def test_census_measures_multiplicity_and_verifies_bytes(tmp_path, monkeypatch):
    tasks = [converted(), native(), converted(answer="B")]
    path = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist([{"task_spec": t.model_dump_json()} for t in tasks]), path)
    uri = "s3://regional-bucket/tasks.parquet"
    fingerprint = _fingerprint("Test:A").model_copy(
        update={"task_count": 3, "inputs": {uri: hashlib.sha256(path.read_bytes()).hexdigest()}}
    )
    original_open = StoragePath.open
    monkeypatch.setattr(
        StoragePath,
        "open",
        lambda self, *a, **k: path.open(*a, **k) if str(self) == uri else original_open(self, *a, **k),
    )
    left = exact.census(fingerprint, "regional-bucket")
    right_key = canonical_sha256((exact.choice_identity(native()).question, "A"))
    right = exact.IdentityCensus(
        1,
        exact.Counter({right_key: 1}),
        exact.Counter({canonical_sha256(exact.choice_identity(native()).question): 1}),
        "right",
    )
    result = exact.compare(left, right)
    assert result["left_rows"] == 3
    assert result["left_unique"] == 2
    assert result["exact_shared_unique"] == 1
    assert result["exact_shared_occurrences"] == 1
    assert result["left_rows_matching_right"] == 2
    with pytest.raises(ValueError, match="digest differs"):
        exact.census(fingerprint.model_copy(update={"inputs": {uri: "0" * 64}}), "regional-bucket")
    with pytest.raises(ValueError, match="count differs"):
        exact.census(fingerprint.model_copy(update={"task_count": 4}), "regional-bucket")
