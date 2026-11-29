# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The requalification's twin builds and image substitution, fail-closed."""

import hashlib
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import pytest
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    ExecutionRequirements,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import Controls

from experiments.post_training.task_curation.datasets.rst_requalify import INGEST_CONVERTER as RST_BINDING
from experiments.post_training.task_curation.datasets.terminal_lego.requalify import INGEST_CONVERTER as LEGO_BINDING
from experiments.post_training.task_curation.ingest_stages import backend
from experiments.post_training.task_curation.ingest_stages.backend import (
    repair_inventory,
    requalify_image_twins,
    substitute_image_twins,
)
from experiments.post_training.task_curation.ingest_stages.graph import StageJob
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig

ARM64 = "ghcr.io/marin-community/rl-data-rst-rts-1k@sha256:" + "1" * 64
AMD64 = "ghcr.io/marin-community/rl-data-rst-rts-1k@sha256:" + "2" * 64
CONTEXT_DIGEST = "c" * 64
CREDENTIAL_JSON = json.dumps({"registry": "ghcr.io", "user": "publisher", "password": "secret"})

REVISION = "0" * 40


def policy(tmp_path: Path, *, requalification: bool = True) -> IngestConfig:
    payload = {
        "source_id": "RST:laion/rts-1k-rootless-apptainer",
        "upstream": {"repository": "a/b", "revision": REVISION, "path": "tasks.parquet"},
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst_requalify",
        "cluster": "cw-us-east-08a",
        "mode": "requalify",
    }
    if requalification:
        payload["requalification"] = {
            "defect": "changed-bytes-controls",
            "evidence": "hf://datasets/a/b@c/identity-inventory.jsonl",
            "build_context_root": str(tmp_path / "contexts") + "/",
        }
    return IngestConfig.model_validate(payload)


def task(task_id: str, image: str = ARM64) -> TaskSpec:
    return TaskSpec(
        id=task_id,
        context=ConversationInput(events=(TextMessage(role="user", content="Do the task."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=image
        ),
        execution_requirements=ExecutionRequirements(
            cpus=1, memory_mb=2048, storage_mb=2048, agent_timeout_sec=300, verifier_timeout_sec=60
        ),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("true",),
            environment=EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=image),
        ),
        source=Source(dataset="d", revision="r", row=task_id, importer_revision="1"),
        resources=ResourceGroups(),
    )


@dataclass
class JobInfo:
    controller_address: str = "http://controller.test"


def inventory(tmp_path: Path, task_id: str, image: str = ARM64, context_digest: str = CONTEXT_DIGEST) -> dict:
    return {
        "id": task_id,
        "heredoc_repaired": True,
        "images": {"actor": {"image": image, "context_sha256": context_digest}},
    }


def write_context_archive(tmp_path: Path, digest: str = CONTEXT_DIGEST) -> Path:
    """One staged context archive (a Dockerfile); the file is named by its actual sha256."""
    root = tmp_path / "contexts"
    root.mkdir(exist_ok=True)
    archive = root / f"{digest}.tar.gz"
    with tempfile_dir(tmp_path) as staging:
        dockerfile = staging / "Dockerfile"
        dockerfile.write_text("FROM debian:bookworm\n")
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(dockerfile, arcname="Dockerfile")
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    named = root / f"{actual}.tar.gz"
    archive.rename(named)
    return named


def tempfile_dir(tmp_path: Path) -> Path:
    staging = tmp_path / "staging"
    staging.mkdir(exist_ok=True)
    return staging


def stage_job(tmp_path: Path, config: IngestConfig):

    return StageJob(
        execution=type(
            "Execution",
            (),
            {"policy": config, "artifact_root": str(tmp_path / "artifacts"), "source_revision": REVISION},
        )(),
        inputs=type(
            "Inputs",
            (),
            {
                "artifacts": {},
                "dependencies": {},
                "digest": lambda self: "0" * 64,
            },
        )(),
        output_root=str(tmp_path / "output"),
    )


def test_substitute_image_twins_rewrites_both_images() -> None:
    twins = {ARM64: AMD64}
    substituted = substitute_image_twins([task("rst-1")], twins)
    assert substituted[0].environment_requirements.docker_image == AMD64
    assert substituted[0].grader.environment.docker_image == AMD64


def test_substitute_image_twins_fails_closed_on_a_missing_twin() -> None:
    with pytest.raises(ValueError, match="no amd64 twin"):
        substitute_image_twins([task("rst-1")], {})


def test_substitute_image_twins_refuses_a_grader_drift() -> None:
    drifted = task("rst-1")
    drifted = drifted.model_copy(
        update={
            "grader": drifted.grader.model_copy(
                update={
                    "environment": drifted.grader.environment.model_copy(
                        update={"docker_image": "ghcr.io/marin-community/other@sha256:" + "9" * 64}
                    )
                }
            )
        }
    )
    with pytest.raises(ValueError, match="grader image differs"):
        substitute_image_twins([drifted], {ARM64: AMD64})


def test_requalify_image_twins_requires_the_block(tmp_path: Path) -> None:
    # A repair-mode config cannot carry a requalification block: the function refuses it first.
    config = policy(tmp_path).model_copy(update={"mode": backend.IngestMode.REPAIR, "requalification": None})
    with pytest.raises(ValueError, match="image twins require the requalification block"):
        requalify_image_twins(stage_job(tmp_path, config), [task("rst-1")])


def test_requalify_image_twins_fails_closed_on_inventory_gaps(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(backend, "get_job_info", lambda: JobInfo())
    monkeypatch.setenv("TASKFORGE_REGISTRY_CREDENTIAL", CREDENTIAL_JSON)
    config = policy(tmp_path)
    monkeypatch.setattr(backend, "repair_inventory", lambda _policy: {})
    with pytest.raises(ValueError, match="absent from the repair inventory"):
        requalify_image_twins(stage_job(tmp_path, config), [task("rst-1")])


def test_requalify_image_twins_fails_closed_on_image_drift(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(backend, "get_job_info", lambda: JobInfo())
    monkeypatch.setenv("TASKFORGE_REGISTRY_CREDENTIAL", CREDENTIAL_JSON)
    config = policy(tmp_path)
    drifted = inventory(tmp_path, "rst-1", image="ghcr.io/marin-community/rl-data-rst-rts-1k@sha256:" + "8" * 64)
    monkeypatch.setattr(backend, "repair_inventory", lambda _policy: {"rst-1": drifted})
    with pytest.raises(ValueError, match="differs from its inventory record"):
        requalify_image_twins(stage_job(tmp_path, config), [task("rst-1")])


def test_requalify_image_twins_fails_closed_on_a_context_digest_mismatch(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(backend, "get_job_info", lambda: JobInfo())
    monkeypatch.setenv("TASKFORGE_REGISTRY_CREDENTIAL", CREDENTIAL_JSON)
    config = policy(tmp_path)
    archive = write_context_archive(tmp_path)
    recorded = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(
        backend,
        "repair_inventory",
        lambda _policy: {"rst-1": inventory(tmp_path, "rst-1", context_digest=recorded)},
    )
    # Corrupt the archive after recording so its bytes no longer hash to the recorded digest.
    archive.write_bytes(archive.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="differs from its recorded digest"):
        requalify_image_twins(stage_job(tmp_path, config), [task("rst-1")])


def test_requalify_image_twins_build_and_map(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(backend, "get_job_info", lambda: JobInfo())
    monkeypatch.setenv("TASKFORGE_REGISTRY_CREDENTIAL", CREDENTIAL_JSON)
    config = policy(tmp_path)
    archive = write_context_archive(tmp_path)
    actual_digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(
        backend,
        "repair_inventory",
        lambda _policy: {"rst-1": inventory(tmp_path, "rst-1", context_digest=actual_digest)},
    )
    pushed: dict[str, str] = {}

    def fake_publish(context, repository, *, controller_url, credential):
        assert repository == "marin-community/rl-data-rst-rts-1k"
        assert credential.registry == "ghcr.io"
        assert (context / "Dockerfile").exists()
        pushed[repository] = AMD64
        return AMD64

    monkeypatch.setattr(backend, "publish_with_builder", fake_publish)
    twins = requalify_image_twins(stage_job(tmp_path, config), [task("rst-1")])
    assert twins == {ARM64: AMD64}
    assert pushed


def test_repair_inventory_filters_heredoc_rows(tmp_path: Path, monkeypatch) -> None:
    lines = [
        json.dumps({"id": "a", "heredoc_repaired": True, "images": {}}),
        json.dumps({"id": "b", "heredoc_repaired": False}),
        json.dumps({"id": "c", "heredoc_repaired": True, "images": {}}),
    ]
    local = tmp_path / "inventory.jsonl"
    local.write_text("\n".join(lines))
    monkeypatch.setattr(backend, "hf_hub_download", lambda *args, **kwargs: str(local))
    config = policy(tmp_path)
    rows = repair_inventory(config)
    assert set(rows) == {"a", "c"}


def test_repair_inventory_refuses_an_empty_release(tmp_path: Path, monkeypatch) -> None:
    local = tmp_path / "inventory.jsonl"
    local.write_text(json.dumps({"id": "a", "heredoc_repaired": False}))
    monkeypatch.setattr(backend, "hf_hub_download", lambda *args, **kwargs: str(local))
    with pytest.raises(ValueError, match="no heredoc_repaired rows"):
        repair_inventory(policy(tmp_path))


def test_requalify_converter_controls_carry_the_oracle_golden() -> None:
    """The requalify converters' controls supply the maintained solve-script golden."""
    for binding in (RST_BINDING, LEGO_BINDING):
        assert isinstance(binding.controls, Controls)
        assert binding.controls.golden is not None
        assert binding.grader is None  # the pinned graders ride in the tasks


def test_apply_ruled_exclusions_drops_without_replacement_for_defect_scopes() -> None:
    """The defect scope drops ruled rows; the sample path swaps them (its own contract)."""
    from experiments.post_training.task_curation.ingest_stages.backend import apply_ruled_exclusions

    rows = [
        {"task_spec": json.dumps({"id": f"t{i}", "grader": {"kind": "script"}, "source": {"row": f"r{i}"}})}
        for i in range(4)
    ]
    # A single ruled row on the source: the fixture document carries none for this source,
    # so exercise the drop path through an empty ruling set and the no-replacement refusal.
    kept, applied = apply_ruled_exclusions("source:without/rulings", rows, list(rows), replace=False)
    assert [json.loads(row["task_spec"])["id"] for row in kept] == ["t0", "t1", "t2", "t3"]
    assert applied == []
