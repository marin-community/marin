# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Atlas Harbor cohort declarations lower packages through the Harbor importer."""

import base64
import hashlib
import io
import json
import subprocess
import tarfile
from collections.abc import Mapping
from pathlib import Path

import pytest
from finestore.rl.curation import SourceUse
from finestore.rl.licenses import LicenseCheckVerdict, check_license
from rigging.filesystem.storage_path import StoragePath
from shellbox.image import ObjectFile, write_resource
from shellbox.machine import NetworkPolicy
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets import harbor_cohorts
from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    NORMALIZED_CPUS,
    NORMALIZED_MEMORY_MB,
    NORMALIZED_STORAGE_MB,
    OVERLAY_ARCHIVE,
    OVERLAY_SCRIPT,
    RTS_UPSTREAM,
    RTS_UPSTREAM_REVISION,
    RTS_UPSTREAM_SOURCE,
    OverlayFallback,
    convert_package,
    convert_package_with_shared_bases,
    convert_scale_swe,
    scale_swe_package,
)
from experiments.post_training.task_curation.environment_fidelity import SETUP_ROOT, PackageOverlay
from experiments.post_training.task_curation.harbor_packages import staged_package_dirs, staged_tar_package_rows
from experiments.post_training.task_curation.pipeline import HarborRepoSource
from experiments.post_training.task_curation.source import TaskFormat
from experiments.post_training.task_curation.tests.conversion import converted_task

DIGEST = "sha256:" + "a" * 64
IMAGE = f"example.test/fixture@{DIGEST}"
SERVED_IDS = frozenset(
    {
        "FWeindel:validated-tasks/facet_v2",
        "FWeindel:validated-tasks/facet_v3",
        "FWeindel:validated-tasks/fineenvs_v2",
        "FWeindel:validated-tasks/fineenvs_v3",
        "PrimeIntellect:PrimeIntellect/Scale-SWE-Verified",
        "OpenAthena:pdbthink-coordinate-tasks",
        "RST:laion/rts-1k-rootless-apptainer",
        RTS_UPSTREAM_SOURCE,
    }
)
PACKAGE = {
    "instruction.md": "Write the fixture report.\n",
    "task.toml": (
        'version = "1.0"\n\n[verifier]\ntimeout_sec = 90.0\n\n[agent]\ntimeout_sec = 30.0\n\n'
        f'[environment]\nworkdir = "/task"\ndocker_image = "{IMAGE}"\n'
    ),
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
    "solution/solve.sh": "#!/bin/sh\necho solution\n",
}
SCALE_SWE_ROW = {
    "instance_id": "fixture_repo_pr1",
    "workdir": "/workspace/fixture-repo",
    "image_url": IMAGE,
    "patch": "diff --git a/module.py b/module.py\n",
    "problem_statement": "# Title\nFix the failure.\n",
    "f2p_patch": "",
    "f2p_script": "import pytest\n\ndef test_fail_to_pass():\n    assert True\n",
    "FAIL_TO_PASS": json.dumps(["test_fail_to_pass.py::test_fail_to_pass"]),
    "PASS_TO_PASS": json.dumps(["tests/test_existing.py::test_existing"]),
    "pre_commands": "git checkout -f 0123456789abcdef\n",
    "parent_commit": "0123456789abcdef",
}
SOURCE = Source(dataset="fixture", revision="1", row="package", importer_revision="1")


def archive(files: Mapping[str, bytes], *, compress: bool = True) -> bytes:
    """One package archive with its files at the root, as a cohort row carries it."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz" if compress else "w") as package:
        for name, content in sorted(files.items()):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            package.addfile(member, io.BytesIO(content))
    return buffer.getvalue()


def package_row(files: Mapping[str, str], *, name: str = "task_000010", compress: bool = True) -> RawRow:
    archive_bytes = archive({name: content.encode() for name, content in files.items()}, compress=compress)
    return RawRow(name, SOURCE, {"name": name, "archive": archive_bytes})


def cohort_row(source) -> dict:
    """A raw row in the shape the source's own reader and decoder produce for it."""
    if source.config.convert is convert_scale_swe:
        return SCALE_SWE_ROW
    if isinstance(source.config.source, HarborRepoSource) or source.config.source.read is staged_tar_package_rows:
        return {"name": "task_000010", "archive": package_row(PACKAGE).data["archive"]}
    return {"path": "task_000010", "task_binary": package_row(PACKAGE).data["archive"]}


def dockerfile(task: TaskSpec) -> str:
    build = task.environment_requirements.docker_build
    assert build is not None
    resource = next(file for file in build.files if file.path == "Dockerfile")
    return base64.b64decode(resource.source.content_base64).decode()


def test_the_eight_cohort_ids_are_the_served_catalog_ids():
    sources = harbor_cohorts.sources()

    assert {source.info.id for source in sources} == SERVED_IDS
    for source in sources:
        assert source.declaration.status == "Available"
        assert source.info.task_format is TaskFormat.HARBOR


def test_the_rts_upstream_declares_train_use_and_its_cc_by_licence_at_the_pin():
    source = next(source for source in harbor_cohorts.sources() if source.info.id == RTS_UPSTREAM_SOURCE)
    receipt = source.info.license_receipt

    source.require_license()
    assert source.config.intended_use is IntendedUse.TRAIN
    assert source.intended_use is SourceUse.TRAIN
    assert receipt is not None
    assert (receipt.dataset_id, receipt.revision) == (RTS_UPSTREAM, RTS_UPSTREAM_REVISION)
    assert receipt.license_ids == ("cc-by-4.0",)
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


@pytest.mark.parametrize("source", harbor_cohorts.sources(), ids=lambda source: source.info.id)
def test_each_cohort_lowers_the_package_rows_its_release_carries(source):
    task = converted_task(source.config, cohort_row(source))

    instruction = (
        SCALE_SWE_ROW["problem_statement"] if source.config.convert is convert_scale_swe else PACKAGE["instruction.md"]
    )
    assert instruction in task.context.events[0].content
    assert "test.sh" in [resource.path for resource in task.resources.verifier]
    assert "/logs/verifier/reward.json" in [file.path for file in task.grader.reward.files]


def test_a_package_archive_is_lowered_with_the_package_itself():
    task = convert_package(package_row(PACKAGE), ConversionContext({}, None))

    assert task.context.events[0].content == PACKAGE["instruction.md"]
    assert task.environment_requirements.working_directory == "/task"
    assert task.environment_requirements.network is NetworkPolicy.ALLOW
    assert [resource.path for resource in task.resources.verifier] == ["test.sh"]
    assert [resource.path for resource in task.resources.oracle] == ["solution/solve.sh"]
    assert task.grader.reward.files[0].path == "/logs/verifier/reward.json"


def test_an_uncompressed_package_archive_is_read_as_well():
    """The FWeindel releases stage an uncompressed tar in the row's archive column."""
    task = convert_package(package_row(PACKAGE, compress=False), ConversionContext({}, None))

    assert task.context.events[0].content == PACKAGE["instruction.md"]


def test_a_shard_tar_is_read_as_one_package_archive_per_directory(tmp_path):
    """A sharded release keeps every package under the tar's own top-level ``tasks`` directory."""
    shard = tmp_path / "tasks-00000.tar"
    members = [("tasks/rts_task_b", PACKAGE), ("tasks/rts_task_a", PACKAGE)]
    with tarfile.open(shard, mode="w") as archive:
        for path, content in [("tasks/README.md", "shard notes\n")] + [
            (f"{package}/{file}", content) for package, files in members for file, content in sorted(files.items())
        ]:
            payload = content.encode()
            member = tarfile.TarInfo(path)
            member.size = len(payload)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(payload))

    rows = list(staged_tar_package_rows(StoragePath(str(shard)), ConversionContext({}, None)))

    assert [row["name"] for row in rows] == [package.removeprefix("tasks/") for package, _ in members]
    task = convert_package(RawRow("0", SOURCE, rows[0]), ConversionContext({}, None))
    assert task.context.events[0].content == PACKAGE["instruction.md"]


def test_a_shard_tar_rejects_a_member_that_escapes_the_staging_root(tmp_path):
    shard = tmp_path / "tasks-00000.tar"
    with tarfile.open(shard, mode="w") as archive:
        for path in ("tasks/rts_task/../escape.txt", "tasks/rts_task/instruction.md"):
            payload = b"escaped\n"
            member = tarfile.TarInfo(path)
            member.size = len(payload)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(payload))

    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(ValueError, match="escapes the package staging root"):
        list(staged_package_dirs(StoragePath(str(shard)), staging))
    assert list(staging.iterdir()) == []
    assert not (tmp_path / "escape.txt").exists()


def test_a_package_with_an_unsupported_feature_is_deferred():
    rejection = convert_package(
        package_row({**PACKAGE, "task.toml": PACKAGE["task.toml"] + "gpus = 1\n"}), ConversionContext({}, None)
    )

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"


def test_an_unpinned_image_is_pinned_to_the_digest_the_registry_serves(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    files = {
        **PACKAGE,
        "task.toml": PACKAGE["task.toml"].replace(f'\ndocker_image = "{IMAGE}"', "").replace('\nworkdir = "/task"', ""),
        "environment/Dockerfile": "FROM ubuntu:22.04\nWORKDIR /task\n",
    }

    task = convert_package(package_row(files), ConversionContext({}, None))

    assert f"FROM ubuntu:22.04@{DIGEST}" in dockerfile(task)


def test_a_scale_swe_row_becomes_the_package_its_harness_describes(tmp_path):
    package = scale_swe_package(RawRow("fixture", SOURCE, SCALE_SWE_ROW), tmp_path / "fixture_repo_pr1")

    config = json.loads((package / "tests/config.json").read_text())
    assert json.loads(config["tests"]) == [
        *json.loads(SCALE_SWE_ROW["FAIL_TO_PASS"]),
        *json.loads(SCALE_SWE_ROW["PASS_TO_PASS"]),
    ]
    assert config["parent_commit"] == SCALE_SWE_ROW["parent_commit"]
    assert (package / "solution/solution.patch").read_text() == SCALE_SWE_ROW["patch"]
    assert (package / "instruction.md").read_text().endswith(SCALE_SWE_ROW["problem_statement"])


def package_without_image(dockerfile: str, context: Mapping[str, bytes] | None = None) -> RawRow:
    files = {
        **PACKAGE,
        "task.toml": PACKAGE["task.toml"].replace(f'\ndocker_image = "{IMAGE}"', "").replace('\nworkdir = "/task"', ""),
        "environment/Dockerfile": dockerfile,
        **{f"environment/{path}": content.decode() for path, content in (context or {}).items()},
    }
    return package_row(files)


def run_overlay(task: TaskSpec, tmp_path: Path) -> Path:
    worker = {resource.path: resource for resource in task.resources.worker}
    stage_root = tmp_path / "setup_files"
    stage_root.mkdir()
    for name in (OVERLAY_ARCHIVE, OVERLAY_SCRIPT):
        (stage_root / name).write_bytes(base64.b64decode(worker[f"setup_files/{name}"].source.content_base64))
    script = (stage_root / OVERLAY_SCRIPT).read_text().replace(SETUP_ROOT, str(stage_root))
    subprocess.run(["sh"], input=script, text=True, check=True)
    return stage_root


def test_rts_packages_consolidate_onto_a_pinned_base_with_a_setup_overlay(monkeypatch, tmp_path):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    workdir = tmp_path / "task"
    config_target = workdir / "config" / "config.sh"
    dockerfile = (
        "FROM ubuntu:22.04\n"
        "ENV DEBIAN_FRONTEND=noninteractive\n"
        f"WORKDIR {workdir}\n"
        "RUN printf 'ran\\n' > run.txt\n"
        f"COPY data/config.sh {config_target}\n"
    )
    task = convert_package_with_shared_bases(
        package_without_image(dockerfile, {"data/config.sh": b"#!/bin/sh\necho fixture\n"}),
        ConversionContext({}, None),
    )

    assert not isinstance(task, ImportRejection)
    requirements = task.environment_requirements
    assert requirements.docker_build is None
    assert requirements.docker_image == f"ubuntu:22.04@{DIGEST}"
    assert requirements.working_directory == str(workdir)
    assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (
        NORMALIZED_CPUS,
        NORMALIZED_MEMORY_MB,
        NORMALIZED_STORAGE_MB,
    )
    assert requirements.setup_commands[0] == f"sh /setup_files/{OVERLAY_SCRIPT}"
    assert requirements.environment_variables["DEBIAN_FRONTEND"] == "noninteractive"
    worker = {resource.path: resource for resource in task.resources.worker}
    assert f"setup_files/{OVERLAY_ARCHIVE}" in worker
    assert f"setup_files/{OVERLAY_SCRIPT}" in worker
    stage_root = run_overlay(task, tmp_path)
    assert (workdir / "run.txt").read_text() == "ran\n"
    assert config_target.read_bytes() == b"#!/bin/sh\necho fixture\n"
    assert config_target.stat().st_mode & 0o111
    assert not stage_root.exists()
    assert [resource.path for resource in task.resources.verifier] == ["test.sh"]
    assert [resource.path for resource in task.resources.oracle] == ["solution/solve.sh"]


def test_packages_differing_only_in_dockerfile_share_one_snapshot_identity(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    first = convert_package_with_shared_bases(
        package_without_image("FROM ubuntu:22.04\nWORKDIR /task\nRUN echo first\n"),
        ConversionContext({}, None),
    )
    second = convert_package_with_shared_bases(
        package_without_image("FROM ubuntu:22.04\nWORKDIR /other\nRUN echo second\n"),
        ConversionContext({}, None),
    )

    assert not isinstance(first, ImportRejection) and not isinstance(second, ImportRejection)
    for task in (first, second):
        requirements = task.environment_requirements
        assert requirements.docker_image == f"ubuntu:22.04@{DIGEST}"
        assert requirements.docker_build is None
        assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (
            NORMALIZED_CPUS,
            NORMALIZED_MEMORY_MB,
            NORMALIZED_STORAGE_MB,
        )


def test_the_overlay_replays_before_the_package_setup_command(monkeypatch):
    """Harbor runs [environment].setup after building the image, so the replay leads the setup list."""
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    plain = convert_package(package_row(PACKAGE), ConversionContext({}, None))
    assert not isinstance(plain, ImportRejection)
    requirements = plain.environment_requirements.model_copy(
        update={"setup_commands": (*plain.environment_requirements.setup_commands, "mkdir -p /task/configured")}
    )
    overlay = PackageOverlay(
        base_reference="ubuntu:22.04",
        workdir="/task",
        environment_variables={},
        setup_script="#!/bin/sh\n",
        fixture_files={},
    )

    task = harbor_cohorts._overlay_task(plain.model_copy(update={"environment_requirements": requirements}), overlay)

    assert task.environment_requirements.setup_commands == (
        f"sh {SETUP_ROOT}/{OVERLAY_SCRIPT}",
        *requirements.setup_commands,
    )


def test_overlay_fixtures_preserve_bytes_and_executable_mode(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    dockerfile = "FROM ubuntu:22.04\nWORKDIR /app\nCOPY run.sh /usr/local/bin/run.sh\n"
    task = convert_package_with_shared_bases(
        package_without_image(dockerfile, {"run.sh": b"#!/bin/sh\necho ok\n"}),
        ConversionContext({}, None),
    )

    assert not isinstance(task, ImportRejection)
    archive_resource = next(
        resource for resource in task.resources.worker if resource.path == f"setup_files/{OVERLAY_ARCHIVE}"
    )
    archive = base64.b64decode(archive_resource.source.content_base64)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as fixtures:
        member = fixtures.getmember("run.sh")
        assert member.mode == 0o755
        assert fixtures.extractfile(member).read() == b"#!/bin/sh\necho ok\n"


@pytest.mark.parametrize(
    ("dockerfile", "reason"),
    [
        ("FROM ubuntu:22.04\nCOPY missing /app/missing\n", "missing_source:missing"),
        ("FROM ubuntu:22.04 AS build\nFROM ubuntu:22.04\n", "requires_multistage_support"),
        ("FROM ubuntu:22.04\nARG 1BAD=value\n", "requires_arg_support"),
        (
            "FROM ubuntu:22.04\nCOPY --from=example.test/base@sha256:" + "b" * 64 + " /a /b\n",
            "requires_external_image_copy_support",
        ),
        (
            "FROM ubuntu:22.04\nCOPY --link a /b\n",
            "requires_copy_flags_support",
        ),
        (
            "FROM ubuntu:22.04\nRUN --mount=type=cache,target=/root/.cache pip install fixture\n",
            "requires_run_flags_support",
        ),
        (
            "FROM ubuntu:22.04\nRUN --network=none pip install fixture\n",
            "requires_run_flags_support",
        ),
        ("FROM ubuntu:22.04\nONBUILD RUN echo later\n", "requires_instruction_support:onbuild"),
    ],
)
def test_an_unreplayable_dockerfile_step_defers_with_its_reason(monkeypatch, dockerfile, reason):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    rejection = convert_package_with_shared_bases(package_without_image(dockerfile), ConversionContext({}, None))

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"
    assert reason in rejection.detail


def test_multistage_with_distinct_bases_keeps_the_complete_pinned_build_context(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    dockerfile_text = (
        "FROM golang:1.24-bookworm AS build\n"
        "COPY main.go /src/main.go\n"
        "RUN go build -o /src/app /src/main.go\n"
        "FROM debian:bookworm-slim\n"
        "COPY --from=build /src/app /usr/local/bin/app\n"
        "COPY data.txt /app/data.txt\n"
    )
    task = convert_package_with_shared_bases(
        package_without_image(dockerfile_text, {"main.go": b"package main\n", "data.txt": b"fixture\n"}),
        ConversionContext({}, None),
        overlay_fallback=OverlayFallback.KEEP_PINNED_BUILD,
    )

    assert isinstance(task, TaskSpec)
    build = task.environment_requirements.docker_build
    assert build is not None
    assert {resource.path for resource in build.files} == {"Dockerfile", "main.go", "data.txt"}
    rendered = dockerfile(task)
    assert "FROM golang:1.24-bookworm@" in rendered
    assert "FROM debian:bookworm-slim@" in rendered


def test_multistage_copy_of_a_path_onto_itself_is_a_noop(monkeypatch, tmp_path):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    shared = tmp_path / "mod"
    dockerfile_text = (
        "FROM ubuntu:22.04 AS build\n"
        f"RUN mkdir -p {shared} && echo ok > {shared}/file\n"
        "FROM ubuntu:22.04\n"
        f"COPY --from=build {shared} {shared}\n"
    )
    task = convert_package_with_shared_bases(
        package_without_image(dockerfile_text, {"seed.txt": b"fixture\n"}),
        ConversionContext({}, None),
    )

    assert isinstance(task, TaskSpec)
    run_overlay(task, tmp_path)
    assert (shared / "file").read_text() == "ok\n"


def test_multistage_copy_expands_args_globs_and_user_on_the_shared_base(monkeypatch, tmp_path):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    build = tmp_path / "build"
    workdir = tmp_path / "task"
    dockerfile = (
        "FROM ubuntu:22.04 AS build\n"
        "ARG VERSION=1\n"
        f"WORKDIR {build}\n"
        "COPY run-*.sh ./out-$VERSION/\n"
        "FROM ubuntu:22.04\n"
        "USER nobody\n"
        f"WORKDIR {workdir}\n"
        f"COPY --from=build {build}/out-1/run-a.sh ./result.sh\n"
    )
    task = convert_package_with_shared_bases(
        package_without_image(
            dockerfile,
            {"run-a.sh": b"#!/bin/sh\necho a\n", "run-b.sh": b"#!/bin/sh\necho b\n"},
        ),
        ConversionContext({}, None),
    )

    assert isinstance(task, TaskSpec)
    requirements = task.environment_requirements
    assert requirements.docker_image == f"ubuntu:22.04@{DIGEST}"
    assert requirements.execution_user == "nobody"
    assert requirements.working_directory == str(workdir)
    run_overlay(task, tmp_path)
    assert (workdir / "result.sh").read_bytes() == b"#!/bin/sh\necho a\n"
    assert (build / "out-1" / "run-b.sh").is_file()


class _LocalBlobs:
    """A content-addressed publisher over one temporary directory."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def publish(self, data: bytes):
        digest = hashlib.sha256(data).hexdigest()
        target = self._root / digest
        if not target.exists():
            target.write_bytes(data)
        return ObjectFile(uri=str(target), sha256=digest, size=len(data))


def run_context_overlay(task: TaskSpec, tmp_path: Path) -> Path:
    stage_root = tmp_path / "setup_files"
    for resource in task.resources.worker:
        target = stage_root / resource.path.removeprefix("setup_files/")
        target.parent.mkdir(parents=True, exist_ok=True)
        write_resource(resource, target)
    script = (stage_root / OVERLAY_SCRIPT).read_text().replace(SETUP_ROOT, str(stage_root))
    subprocess.run(["sh"], input=script, text=True, check=True)
    return stage_root


def test_an_overlay_staged_as_context_files_installs_the_same_tree(monkeypatch, tmp_path):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    blobs = _LocalBlobs(tmp_path / "blobs")
    blobs._root.mkdir()
    workdir = tmp_path / "task"
    config_target = workdir / "config" / "config.sh"
    dockerfile = (
        "FROM ubuntu:22.04\n"
        "ENV DEBIAN_FRONTEND=noninteractive\n"
        f"WORKDIR {workdir}\n"
        "RUN printf 'ran\\n' > run.txt\n"
        f"COPY data/config.sh {config_target}\n"
    )

    task = convert_package_with_shared_bases(
        package_without_image(dockerfile, {"data/config.sh": b"#!/bin/sh\necho fixture\n"}),
        ConversionContext({}, None, blobs=blobs),
        blobs=blobs,
    )

    assert isinstance(task, TaskSpec)
    assert "setup_files/context/data/config.sh" in {resource.path for resource in task.resources.worker}
    stage_root = run_context_overlay(task, tmp_path)
    assert (workdir / "run.txt").read_text() == "ran\n"
    assert config_target.read_bytes() == b"#!/bin/sh\necho fixture\n"
    assert config_target.stat().st_mode & 0o111
    assert not stage_root.exists()


def test_a_context_staged_package_publishes_one_blob_per_distinct_fixture(tmp_path):
    blobs = _LocalBlobs(tmp_path)
    dockerfile = "FROM ubuntu:22.04\nCOPY data/config.sh /workspace/config.sh\n"

    first = convert_package_with_shared_bases(
        package_without_image(dockerfile, {"data/config.sh": b"fixture\n"}),
        ConversionContext({}, None, blobs=blobs),
        blobs=blobs,
    )
    second = convert_package_with_shared_bases(
        package_without_image(dockerfile, {"data/config.sh": b"fixture\n"}),
        ConversionContext({}, None, blobs=blobs),
        blobs=blobs,
    )

    assert isinstance(first, TaskSpec) and isinstance(second, TaskSpec)
    first_source = next(r.source for r in first.resources.worker if r.path.endswith("data/config.sh"))
    second_source = next(r.source for r in second.resources.worker if r.path.endswith("data/config.sh"))
    assert first_source == second_source
    assert len(list(tmp_path.iterdir())) == 1
