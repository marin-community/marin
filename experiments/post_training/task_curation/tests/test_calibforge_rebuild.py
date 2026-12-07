# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The rebuild lowers native tasks onto the fixed bases with setup-at-start."""

import gzip
import io
import json
import os
import shlex
import shutil
import subprocess
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("harbor_config", reason="Requires the isolated vendor/harbor runtime")

from shellbox.machine import CommandSemantics
from taskcompendium.models import AnswerType, ArtifactKind
from taskcompendium.runtime.shell import ShellToolConfig, resolve_shell_tool
from taskcompendium.runtime.staging import resource_files

from experiments.post_training.task_curation.calibforge_fixtures import SETUP_ROOT
from experiments.post_training.task_curation.calibforge_rebuild import (
    DEFAULT_VERIFIER_TIMEOUT,
    EXCLUDED_PRE_SOLVED,
    EXCLUDED_SETUP_FAILURE,
    EXCLUDED_VERIFIER_FAILURE,
    REBUILT,
    SOURCE_TEST_SH,
    VERIFIER_FAILURES,
    VERIFIER_STDOUT_TAIL_BYTES,
    WORKSPACE_ARCHIVE,
    DeferredRebuild,
    _rebuild_cohort,
    lowered_task_spec,
    parse_instructions,
    rebuild_task,
)
from experiments.post_training.task_curation.tests.task_tar_fixtures import pack_tar as native_task_bytes


def native_task(dockerfile: str, files: dict[str, bytes] | None = None, task_toml: bytes | None = None) -> bytes:
    """Build a gzip task tar in the native release layout."""
    members = {
        "environment/Dockerfile": dockerfile.encode(),
        "instruction.md": b"Solve the task.\n",
        "tests/test.sh": b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n",
        "tests/test_outputs.py": b"def test_placeholder():\n    assert True\n",
    }
    members["task.toml"] = task_toml or b'[task]\nid = "fixture"\n\n[environment]\nworkdir = "/app"\n'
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
    task = lowered_fixture_spec().task
    assert task.grader.argv[1] in staged_fixture()


def test_staging_preserves_the_archive_verifier_bytes():
    assert staged_fixture()[f"/tests/{SOURCE_TEST_SH}"] == b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n"


def staged_fixture() -> dict[str, bytes]:
    """The staged verifier files of the standard fixture task, keyed by guest path."""
    spec = lowered_task_spec("fixture", rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n")).task_binary)
    return {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}


def run_wrapper(
    staged: dict[str, bytes],
    verifier: str,
    tmp_path: Path,
    shadowed_bin: Path | None = None,
    workspace: tuple[Path, Path] | None = None,
) -> tuple[int, Path, str]:
    """Run the staged wrapper against a stub verifier the way the grader does.

    The wrapper's guest paths are redirected into ``tmp_path``: verifier logs to a
    test directory, the collected archive and the workspace it replaces to test
    paths. The wrapper runs with its working directory at the workspace being
    replaced, because that is how ``ScriptGrader.cwd`` invokes it. ``workspace``
    overrides the default empty archive and fresh directory.
    """
    logs = tmp_path / "logs"
    logs.mkdir()
    if workspace is None:
        workdir = tmp_path / "app"
        workdir.mkdir()
        archive = tmp_path / "workspace.tar"
        with tarfile.open(archive, "w") as workspace_archive:
            workspace_archive.addfile(tarfile.TarInfo("placeholder.txt"), io.BytesIO(b""))
    else:
        archive, workdir = workspace
        workdir.mkdir(parents=True, exist_ok=True)
    wrapper = (
        staged["/tests/test.sh"]
        .decode()
        .replace("/logs/verifier", str(logs))
        .replace(WORKSPACE_ARCHIVE, str(archive))
        .replace(shlex.quote("/app"), shlex.quote(str(workdir)))
    )
    (tmp_path / "test.sh").write_text(wrapper)
    (tmp_path / SOURCE_TEST_SH).write_text(verifier)
    env = None
    if shadowed_bin is not None:
        # A bin directory holding only the tools the wrapper may legitimately need,
        # with python3 replaced by a script that records its own invocation.
        shadowed_bin.mkdir()
        marker = tmp_path / "python3-ran"
        for tool in ("bash", "dirname", "head", "grep", "sed", "mkdir", "rm", "tar"):
            os.symlink(shutil.which(tool), shadowed_bin / tool)
        (shadowed_bin / "python3").write_text(f"#!/bin/bash\nprintf x > {marker}\n")
        (shadowed_bin / "python3").chmod(0o755)
        env = {"PATH": str(shadowed_bin)}
    run = subprocess.run(
        ["bash", str(tmp_path / "test.sh")], capture_output=True, text=True, timeout=120, env=env, cwd=workdir
    )
    return run.returncode, logs, run.stdout


def run_receipt_wrapper(staged: dict[str, bytes], verifier: str, tmp_path: Path) -> tuple[int, Path]:
    """Run the wrapper for a receipt assertion, discarding stdout."""
    status, logs, _ = run_wrapper(staged, verifier, tmp_path)
    return status, logs


def test_the_wrapper_runs_its_verifier_and_writes_the_receipt(tmp_path):
    staged = staged_fixture()
    stub = (
        "#!/bin/bash\n"
        f"echo 0.5 > {tmp_path}/logs/reward.txt\n"
        f'printf \'{{"results": {{"summary": {{"tests": 8}}}}}}\' > {tmp_path}/logs/ctrf.json\n'
        "exit 7\n"
    )
    status, logs = run_receipt_wrapper(staged, stub, tmp_path)
    assert status == 7
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt == {"reward": 0.5, "total": 8, "report": 1}


def test_the_wrapper_writes_no_receipt_when_the_verifier_crashes(tmp_path):
    """A crashed verifier must stay a MISSING_REWARD grading failure, not a graded 0.0."""
    staged = staged_fixture()
    status, logs = run_receipt_wrapper(staged, "#!/bin/bash\nexit 127\n", tmp_path)
    assert status == 127
    assert not (logs / "reward.json").exists()
    assert not (logs / "reward.txt").exists()


def test_the_wrapper_passes_a_fractional_reward_through_the_receipt(tmp_path):
    """A verifier that writes 1.0 must grade 1.0, not have it replaced by zero."""
    staged = staged_fixture()
    stub = f"#!/bin/bash\necho 1.0 > {tmp_path}/logs/reward.txt\n"
    status, logs = run_receipt_wrapper(staged, stub, tmp_path)
    assert status == 0
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt["reward"] == 1.0


def test_the_wrapper_writes_no_receipt_for_an_unparseable_reward(tmp_path):
    """A reward the fallback would reject as INVALID_REWARD must not be replaced by zero."""
    staged = staged_fixture()
    stub = f"#!/bin/bash\nprintf 'nan\\\\n' > {tmp_path}/logs/reward.txt\n"
    status, logs = run_receipt_wrapper(staged, stub, tmp_path)
    assert status == 0
    assert not (logs / "reward.json").exists()


def test_the_wrapper_reads_the_ctrf_count_without_an_interpreter(tmp_path):
    """The executed-test count must not depend on python3: three pinned bases ship none."""
    staged = staged_fixture()
    # A minified CTRF document with other "tests" keys: the summary count is what reads.
    ctrf = '{"results":{"tool":{"name":"pytest"},"summary":{"tests":41,"failed":2},"tests":[1,2,3]}}'
    stub = (
        "#!/bin/bash\n"
        f"echo 0 > {tmp_path}/logs/reward.txt\n"
        f"printf '%s' '{ctrf}' > {tmp_path}/logs/ctrf.json\n"
        "exit 0\n"
    )
    status, logs, _ = run_wrapper(staged, stub, tmp_path, shadowed_bin=tmp_path / "bin")
    assert status == 0
    assert not (tmp_path / "python3-ran").exists()
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt["total"] == 41


def test_the_wrapper_reports_zero_tests_when_no_ctrf_report_exists(tmp_path):
    """A verifier that writes no CTRF receipt reports total 0, report 0, an unverified execution."""
    staged = staged_fixture()
    stub = f"#!/bin/bash\necho 0 > {tmp_path}/logs/reward.txt\n"
    status, logs = run_receipt_wrapper(staged, stub, tmp_path)
    assert status == 0
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt == {"reward": 0, "total": 0, "report": 0}


def lowered_fixture_spec():
    """A lowered spec for the standard fixture task."""
    return lowered_task_spec("fixture", rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n")).task_binary)


def test_a_lowered_task_advertises_the_shell_capability():
    """The shell harness binds its tool only for tasks that declare the capability.

    V2 lowered these tasks with no capabilities, so resolve_shell_tool returned None,
    no rollout ever made a tool call, and the agent could not touch the workspace.
    """
    task = lowered_fixture_spec().task
    assert task.environment_requirements.capabilities == ("shell", "filesystem")
    assert resolve_shell_tool(task, ShellToolConfig()) is not None


def test_a_lowered_task_grades_the_workspace_state():
    """The answer is the machine's final workspace, carried to a fresh grading machine.

    V2 lowered these tasks as text answers with host-side output capture: the submission
    gate rejected tool-call replies, and four tasks' workspaces crashed the capture's
    per-file limit. The artifact path carries the workspace instead.
    """
    task = lowered_fixture_spec().task
    grader = task.grader
    assert task.answer_type == AnswerType.WORKSPACE_STATE
    assert task.output_paths == ()
    assert grader.answer_path is None
    placement = grader.placement
    assert placement.collect and placement.artifacts
    (collect,) = placement.collect
    assert collect.argv == ("tar", "-cf", WORKSPACE_ARCHIVE, "-C", "/app", "--", ".")
    (artifact,) = placement.artifacts
    assert artifact.source == artifact.target == WORKSPACE_ARCHIVE
    assert artifact.kind == ArtifactKind.FILE


def test_a_lowered_task_honors_the_archive_verifier_timeout():
    """The archive's own verifier timeout replaces the lowering's flat default."""
    document = b'[task]\nid = "fixture"\n\n[verifier]\ntimeout_sec = 900.0\n\n[environment]\nworkdir = "/app"\n'
    spec = lowered_task_spec(
        "fixture", rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n", task_toml=document)).task_binary
    )
    assert spec.task.grader.timeout == 900.0
    assert lowered_fixture_spec().task.grader.timeout == DEFAULT_VERIFIER_TIMEOUT


def test_a_nonnumeric_verifier_timeout_defers_the_task():
    """A declared timeout that is not a number defers the task rather than silently defaulting."""
    document = b'[task]\nid = "fixture"\n\n[verifier]\ntimeout_sec = "600"\n\n[environment]\nworkdir = "/app"\n'
    with pytest.raises(DeferredRebuild, match="requires_numeric_verifier_timeout"):
        lowered_task_spec(
            "fixture", rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n", task_toml=document)).task_binary
        )


def test_the_wrapper_replaces_the_grading_workspace_with_the_agents(tmp_path):
    """Setup-provisioned files the agent deleted must stay deleted at grading time.

    The grading machine provisions the task's own fixtures through setup; a plain
    overlay would re-create whatever the agent removed. The grader runs the wrapper
    with its working directory at the workspace being replaced, so the wrapper must
    leave that directory before removing it and re-enter the replaced one before
    the verifier runs: the stub verifier asserts both its own working directory and
    the workspace's contents.
    """
    staged = staged_fixture()
    # The grading machine's setup left a file the agent's workspace no longer has,
    # and the agent wrote its own answer file.
    workdir = tmp_path / "app"
    workdir.mkdir()
    (workdir / "setup-leftover.txt").write_text("from setup")
    (tmp_path / "agents-answer.py").write_text("print('done')\n")
    archive = tmp_path / "workspace.tar"
    with tarfile.open(archive, "w") as workspace:
        workspace.add(tmp_path / "agents-answer.py", "answer.py")
    stub = (
        "#!/bin/bash\n"
        f'test "$(pwd)" = {shlex.quote(str(workdir))} || exit 6\n'
        f"test ! -e {shlex.quote(str(workdir / 'setup-leftover.txt'))} || exit 3\n"
        f"test -f {shlex.quote(str(workdir / 'answer.py'))} || exit 4\n"
        f"echo 1 > {tmp_path}/logs/reward.txt\n"
    )
    status, logs, _ = run_wrapper(staged, stub, tmp_path, workspace=(archive, workdir))
    assert status == 0
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt == {"reward": 1, "total": 0, "report": 0}


def test_the_wrapper_fails_closed_on_a_missing_archive(tmp_path):
    """A missing or corrupt workspace archive must not grade the provisioned fixtures.

    The archive is the only record of the agent's work: without it the verifier would
    grade the machine's initial fixtures as a legitimate attempt and report reward 0.
    """
    staged = staged_fixture()
    workdir = tmp_path / "app"
    workdir.mkdir()
    (workdir / "setup-leftover.txt").write_text("from setup")
    archive = tmp_path / "workspace.tar"
    archive.write_bytes(b"not a tar archive")
    stub = f"#!/bin/bash\necho 1 > {tmp_path}/logs/reward.txt\n"
    status, logs, _ = run_wrapper(staged, stub, tmp_path, workspace=(archive, workdir))
    assert status == 1
    assert not (logs / "reward.json").exists()


def test_the_wrapper_emits_the_verifier_tail_inside_the_capture(tmp_path):
    """The grader's stdout capture keeps its head: the log tail keeps the summary inside it.

    The archive verifier's apt-get noise must not consume the capture budget before
    pytest's summary prints. The wrapper redirects the verifier's own output to a log
    and emits only its trailing bytes after the receipt.
    """
    staged = staged_fixture()
    noise = "apt-get: downloading package data\n" * 2000
    summary = "==== 3 failed, 7 passed in 0.05s ====\n"
    stub = (
        "#!/bin/bash\n" f"printf '%s' '{noise}'\n" f"printf '%s' '{summary}'\n" f"echo 0 > {tmp_path}/logs/reward.txt\n"
    )
    status, logs, stdout = run_wrapper(staged, stub, tmp_path)
    assert status == 0
    # The emitted stdout is exactly the trailing slice of the verifier's own output:
    # the capture keeps its head, so the summary lands inside it and the bulk noise
    # (68 KB here) does not.
    assert len(stdout) == VERIFIER_STDOUT_TAIL_BYTES
    assert stdout.endswith(summary)
    assert stdout.count("apt-get") < 2000
    # The full output stays in the log beside the receipt for the diagnostics record.
    assert (logs / "test-stdout.txt").read_text().endswith(summary)


def test_rebuild_cohort_excludes_verifier_failures_and_pre_solved_tasks(tmp_path):
    """The defect evidence from #105's and v3's controls excludes those tasks from the rebuilt cohort."""
    cohort = tmp_path / "cohort.parquet"
    verifier_failed = "contrastive_solver/mathematics_20260507_170244_001"
    pre_solved = "multi_solver/software-engineering_20260416_020953_009"
    setup_failed = "contrastive_solver/software-engineering_20260507_093408_007"
    verifier_timed_out = "contrastive_solver/software-engineering_20260509_154924_024"
    no_ctrf = "contrastive_solver/system-administration_20260604_194036_001"
    healthy = "contrastive_solver/data-processing_20260420_020307_004"
    payload = native_task("FROM ubuntu:24.04\nWORKDIR /app\n")
    rows = [
        {"path": verifier_failed, "source": verifier_failed, "task_binary": payload},
        {"path": pre_solved, "source": pre_solved, "task_binary": payload},
        {"path": setup_failed, "source": setup_failed, "task_binary": payload},
        {"path": verifier_timed_out, "source": verifier_timed_out, "task_binary": payload},
        {"path": no_ctrf, "source": no_ctrf, "task_binary": payload},
        {"path": healthy, "source": healthy, "task_binary": payload},
    ]
    schema = pa.schema([("path", pa.string()), ("source", pa.string()), ("task_binary", pa.binary())])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), cohort)
    outcome = _rebuild_cohort(cohort, set())
    statuses = {row.task_id: row for row in outcome.evidence}
    assert statuses[verifier_failed].status == EXCLUDED_VERIFIER_FAILURE
    assert statuses[verifier_failed].reason == VERIFIER_FAILURES[verifier_failed]
    assert statuses[pre_solved].status == EXCLUDED_PRE_SOLVED
    assert statuses[setup_failed].status == EXCLUDED_SETUP_FAILURE
    assert statuses[verifier_timed_out].status == EXCLUDED_VERIFIER_FAILURE
    assert statuses[verifier_timed_out].reason == VERIFIER_FAILURES[verifier_timed_out]
    assert statuses[no_ctrf].status == EXCLUDED_VERIFIER_FAILURE
    assert statuses[no_ctrf].reason == VERIFIER_FAILURES[no_ctrf]
    assert statuses[healthy].status == REBUILT
    assert [row["path"] for row in outcome.lowered] == [healthy]
