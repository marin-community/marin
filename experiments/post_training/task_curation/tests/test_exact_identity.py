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
from experiments.post_training.task_curation.release_stages import __main__ as entrypoint
from experiments.post_training.task_curation.release_stages import exact_identity as exact
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, seal_json
from experiments.post_training.task_curation.tests.test_release_identity_backend_compose import _fingerprint
from experiments.post_training.task_curation.tests.test_source_fingerprints import task_document

QUESTION = "Which element?\n\nA: Carbon\nB: Hydrogen"
WRAPPER = MCQA_FORMAT_PREFIX + "'Answer: A/B' (e.g. 'Answer: A').\n\n"


def converted(question=QUESTION, answer="A"):
    task = TaskSpec.model_validate(task_document("copy", question + "\n\nReturn one option letter from A through B."))
    return task.model_copy(update={"grader": VerifyitGrader(mode="mcq", parameters={"expected": answer, "options": 2})})


def native(question=QUESTION, answer="A", wrapper=WRAPPER):
    prompt = wrapper + question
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
    # Identity counts malformed questions too; eligibility is a separate check.
    assert (
        exact.choice_identity(native("Question without labeled options")).question == "Question without labeled options"
    )
    task = native()
    foreign = task.model_copy(update={"context": converted().context})
    with pytest.raises(ValueError, match="differs from its grader contract"):
        exact.choice_identity(foreign)


def test_generic_native_header_preserves_the_exact_question_and_answer():
    header = (
        MCQA_FORMAT_PREFIX + "'Answer: \\boxed{X}' where X is the correct option "
        "(e.g. 'Answer: \\boxed{A}', 'Answer: \\boxed{1}', 'Answer: \\boxed{E}')."
    )
    question = "Question?\n\nA: One\nI: Nine"
    key = exact.choice_identity(native(question, "I", header + "\n\n"))
    assert key == exact.ChoiceIdentity("Question? A: One I: Nine", "I")
    assert key != exact.choice_identity(native(question, "A", header + "\n\n"))
    with pytest.raises(ValueError, match="Unrecognized native MCQA delivery header"):
        exact.choice_identity(native(question, "I", header.replace("correct option", "arbitrary option") + "\n\n"))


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


def test_maintained_cli_executes_the_frozen_exact_census(tmp_path, monkeypatch):
    plan = seal_json(str(tmp_path / "plan.json"), {"release_id": "fixture"})
    inputs = exact.ExactIdentityInputs(
        plan=plan,
        release_id="fixture",
        source_revision="a" * 40,
        fingerprints={s: _fingerprint(s) for s in ("Test:A", "Test:B")},
        producer_revision="b" * 40,
        cluster="cw-us-east-02a",
        artifact_root=str(tmp_path / "exact"),
    )
    reference = seal_json(str(tmp_path / "inputs.json"), inputs.model_dump(mode="json"))
    local = tmp_path / "input-ref.json"
    local.write_text(reference.model_dump_json())
    measured = []

    def worker(ref, *, repo_root):
        measured.append(ref)
        return ArtifactRef(uri="receipt", sha256="c" * 64)

    monkeypatch.setattr(exact, "run_exact", worker)
    monkeypatch.setattr(entrypoint, "materialize_job_credentials", lambda: None)
    assert (
        entrypoint.main(
            [
                "--version",
                "fixture",
                "--plan",
                plan.uri,
                "identity-exact",
                "--action",
                "run",
                "--inputs",
                str(local),
            ]
        )
        == 0
    )
    assert measured == [reference]


def test_unrecognized_contracts_are_counted_as_unavailable_without_hiding_later_rows(tmp_path, monkeypatch):
    tasks = [converted(), native().model_copy(update={"context": converted().context}), converted(answer="B")]
    path = tmp_path / "population.parquet"
    pq.write_table(pa.Table.from_pylist([{"task_spec": t.model_dump_json()} for t in tasks]), path)
    uri = "s3://regional-bucket/tasks.parquet"
    fingerprint = _fingerprint("Test:A").model_copy(
        update={"task_count": 3, "inputs": {uri: hashlib.sha256(path.read_bytes()).hexdigest()}}
    )
    original_open = StoragePath.open
    monkeypatch.setattr(
        StoragePath,
        "open",
        lambda self, *a, **kw: path.open(*a, **kw) if str(self) == uri else original_open(self, *a, **kw),
    )
    measured = exact.census(fingerprint, "regional-bucket")
    assert measured.rows == 3
    assert sum(measured.keys.values()) == 2
    assert len(measured.unavailable) == 1
    assert measured.unavailable[0].status == "UNAVAILABLE"
    result = exact.compare(measured, measured)
    assert result["complete"] is False
    assert result["exact_shared_unique"] is None
    assert result["known_shared_unique_lower_bound"] == 2
    stale = WRAPPER.replace("(e.g. 'Answer: A')", "(e.g. 'Answer: G')")
    task = native().model_copy(
        update={"context": TaskSpec.model_validate(task_document("stale", stale + QUESTION)).context}
    )
    diagnostic = exact.extraction_unavailable(task, ValueError("format"))
    assert diagnostic.safe_format == stale.strip()
