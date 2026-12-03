# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The rebuild lowers native tasks onto the fixed bases with setup-at-start."""

import gzip
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("harbor_config", reason="Requires the isolated vendor/harbor runtime")

from taskcompendium.models import CommandSemantics
from taskcompendium.runtime.staging import resource_files

from experiments.post_training.task_curation.calibforge_fixtures import SETUP_ROOT
from experiments.post_training.task_curation.calibforge_rebuild import (
    SOURCE_TEST_SH,
    DeferredRebuild,
    lowered_task_spec,
    parse_instructions,
    rebuild_task,
)
from experiments.post_training.task_curation.tests.task_tar_fixtures import pack_tar as native_task_bytes


def native_task(dockerfile: str, files: dict[str, bytes] | None = None) -> bytes:
    """Build a gzip task tar in the native release layout."""
    members = {
        "environment/Dockerfile": dockerfile.encode(),
        "instruction.md": b"Solve the task.\n",
        "tests/test.sh": b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n",
        "tests/test_outputs.py": b"def test_placeholder():\n    assert True\n",
    }
    members["task.toml"] = b'[task]\nid = "fixture"\n\n[environment]\nworkdir = "/app"\n'
    for name, content in (files or {"data/input.csv": b"a,b\n1,2\n"}).items():
        members[f"environment/{name}"] = content
    return native_task_bytes(members)


def unpack(task_binary: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(task_binary))) as archive:
        return {
            name: archive.extractfile(member).read()
            for name, member in ((m.name, m) for m in archive.getmembers() if m.isfile())
        }


def test_unmapped_and_unsupported_recipes_defer_with_reasons():
    with pytest.raises(DeferredRebuild, match="unmapped_base"):
        rebuild_task(native_task("FROM registry.example/weird:latest\nWORKDIR /app\n"))
    with pytest.raises(DeferredRebuild, match="heredoc"):
        rebuild_task(native_task("FROM ubuntu:24.04\nRUN <<EOF\necho hi\nEOF\n"))
    with pytest.raises(DeferredRebuild, match="unsupported_run"):
        rebuild_task(native_task("FROM ubuntu:24.04\nRUN service nginx start\n"))
    with pytest.raises(DeferredRebuild, match="env_support"):
        rebuild_task(native_task("FROM ubuntu:24.04\nENV TZ\nWORKDIR /app\n"))


def test_instruction_level_run_flags_still_defer():
    with pytest.raises(DeferredRebuild, match="run_flags_support"):
        rebuild_task(native_task("FROM ubuntu:24.04\nRUN --mount=type=cache apt-get update\n"))


def test_multistage_and_missing_sources_defer():
    with pytest.raises(DeferredRebuild, match="multistage"):
        rebuild_task(native_task("FROM python:3.11-slim-bookworm AS build\nFROM python:3.11-slim-bookworm\n"))
    with pytest.raises(DeferredRebuild, match="missing_source"):
        rebuild_task(native_task("FROM ubuntu:24.04\nCOPY files/absent.csv /app/\n"))


def test_parse_instructions_handles_continuations_comments_and_json_run():
    instructions = parse_instructions(
        'FROM ubuntu:24.04\n# comment\nRUN echo one \\\n  two\nRUN ["apt-get", "install", "-y", "jq"]\n'
    )
    assert [item.command for item in instructions] == ["from", "run", "run"]
    assert instructions[1].args == ["echo", "one", "two"]
    assert instructions[2].json_form and instructions[2].args == ["apt-get", "install", "-y", "jq"]


def test_a_task_declaring_more_than_the_normalized_shape_defers():
    members = {
        "environment/Dockerfile": b"FROM ubuntu:24.04\nWORKDIR /app\n",
        "task.toml": b'[task]\nid = "fixture"\n\n[environment]\nworkdir = "/app"\nmemory = "8G"\n',
    }
    with pytest.raises(DeferredRebuild, match="larger_machine_shape"):
        rebuild_task(native_task_bytes(members))


def test_every_run_segment_executes_during_setup(tmp_path):
    workdir = tmp_path / "work"
    rebuilt = rebuild_task(native_task(f"FROM ubuntu:24.04\nWORKDIR {workdir}\nRUN touch first && touch second\n"))
    files = unpack(rebuilt.task_binary)
    stage = tmp_path / "setup_files"
    stage.mkdir()
    for name, content in files.items():
        if name.startswith("setup_files/"):
            (stage / name.removeprefix("setup_files/")).write_bytes(content)
    script = files["setup_files/calibforge-initialize.sh"].decode().replace(SETUP_ROOT, str(stage))
    subprocess.run(["sh"], input=script, text=True, check=True)
    assert {path.name for path in workdir.iterdir()} == {"first", "second"}
    assert not stage.exists()


def test_a_lowered_spec_stages_fixtures_through_setup_commands():
    """The rollout runner installs resources then runs setup_commands; both are present."""
    rebuilt = rebuild_task(
        native_task(
            "FROM ubuntu:24.04\nWORKDIR /app\nCOPY files/ /app/files/\n",
            {"files/input.csv": b"a\n1\n"},
        )
    )
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    requirements = spec.task.environment_requirements
    assert requirements.setup_commands == ("sh /setup_files/calibforge-initialize.sh",)
    assert requirements.docker_image == rebuilt.base_ref
    assert requirements.command_semantics == CommandSemantics.LINUX_PROCESS
    staged = {resource.path for resource in spec.task.resources.all}
    assert staged == {"setup_files/calibforge-fixtures.tar.gz", "setup_files/calibforge-initialize.sh"}
    assert {resource.path for resource in spec.task.resources.verifier} == {
        "test.sh",
        SOURCE_TEST_SH,
        "test_outputs.py",
    }


def test_verifier_resources_stage_where_the_grader_reads_them():
    """The graded script path must exist after staging; missing it is the exit-127 failure."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = {file.path for file in resource_files(spec.task.resources.verifier, "/tests")}
    assert spec.task.grader.argv[1] in staged


def test_staging_preserves_the_archive_verifier_bytes():
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    contents = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    assert contents[f"/tests/{SOURCE_TEST_SH}"] == b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n"


def run_wrapper(
    staged: dict[str, bytes], verifier: str, tmp_path: Path, shadowed_bin: Path | None = None
) -> tuple[int, Path]:
    """Run the staged wrapper against a stub verifier, with /logs redirected to a test directory."""
    logs = tmp_path / "logs"
    logs.mkdir()
    # Redirect the container's verifier logs to the test directory.
    wrapper = staged["/tests/test.sh"].decode().replace("/logs/verifier", str(logs))
    (tmp_path / "test.sh").write_text(wrapper)
    (tmp_path / SOURCE_TEST_SH).write_text(verifier)
    env = None
    if shadowed_bin is not None:
        # A bin directory holding only the tools the wrapper may legitimately need,
        # with python3 replaced by a script that records its own invocation.
        shadowed_bin.mkdir()
        marker = tmp_path / "python3-ran"
        for tool in ("bash", "dirname", "head", "grep", "sed", "mkdir"):
            os.symlink(shutil.which(tool), shadowed_bin / tool)
        (shadowed_bin / "python3").write_text(f"#!/bin/bash\nprintf x > {marker}\n")
        (shadowed_bin / "python3").chmod(0o755)
        env = {"PATH": str(shadowed_bin)}
    run = subprocess.run(["bash", str(tmp_path / "test.sh")], capture_output=True, text=True, timeout=120, env=env)
    return run.returncode, logs


def test_the_wrapper_runs_its_verifier_and_writes_the_receipt(tmp_path):
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    stub = (
        "#!/bin/bash\n"
        f"echo 0.5 > {tmp_path}/logs/reward.txt\n"
        f'printf \'{{"results": {{"summary": {{"tests": 8}}}}}}\' > {tmp_path}/logs/ctrf.json\n'
        "exit 7\n"
    )
    status, logs = run_wrapper(staged, stub, tmp_path)
    assert status == 7
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt == {"reward": 0.5, "total": 8}


def test_the_wrapper_writes_no_receipt_when_the_verifier_crashes(tmp_path):
    """A crashed verifier must stay a MISSING_REWARD grading failure, not a graded 0.0."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    status, logs = run_wrapper(staged, "#!/bin/bash\nexit 127\n", tmp_path)
    assert status == 127
    assert not (logs / "reward.json").exists()
    assert not (logs / "reward.txt").exists()


def test_the_wrapper_passes_a_fractional_reward_through_the_receipt(tmp_path):
    """A verifier that writes 1.0 must grade 1.0, not have it replaced by zero."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    stub = f"#!/bin/bash\necho 1.0 > {tmp_path}/logs/reward.txt\n"
    status, logs = run_wrapper(staged, stub, tmp_path)
    assert status == 0
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt["reward"] == 1.0


def test_the_wrapper_writes_no_receipt_for_an_unparseable_reward(tmp_path):
    """A reward the fallback would reject as INVALID_REWARD must not be replaced by zero."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    stub = f"#!/bin/bash\nprintf 'nan\\\\n' > {tmp_path}/logs/reward.txt\n"
    status, logs = run_wrapper(staged, stub, tmp_path)
    assert status == 0
    assert not (logs / "reward.json").exists()


def test_the_wrapper_reads_the_ctrf_count_without_an_interpreter(tmp_path):
    """The executed-test count must not depend on python3: three pinned bases ship none."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    # A minified CTRF document with other "tests" keys: the summary count is what reads.
    ctrf = '{"results":{"tool":{"name":"pytest"},"summary":{"tests":41,"failed":2},"tests":[1,2,3]}}'
    stub = (
        "#!/bin/bash\n"
        f"echo 0 > {tmp_path}/logs/reward.txt\n"
        f"printf '%s' '{ctrf}' > {tmp_path}/logs/ctrf.json\n"
        "exit 0\n"
    )
    status, logs = run_wrapper(staged, stub, tmp_path, shadowed_bin=tmp_path / "bin")
    assert status == 0
    assert not (tmp_path / "python3-ran").exists()
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt["total"] == 41


def test_the_wrapper_reports_zero_tests_when_no_ctrf_report_exists(tmp_path):
    """A verifier that writes no CTRF receipt reports total 0, an unverified execution."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    stub = f"#!/bin/bash\necho 0 > {tmp_path}/logs/reward.txt\n"
    status, logs = run_wrapper(staged, stub, tmp_path)
    assert status == 0
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt == {"reward": 0, "total": 0}
