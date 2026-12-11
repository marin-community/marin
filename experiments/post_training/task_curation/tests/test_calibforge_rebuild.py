# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The rebuild lowers native tasks onto the fixed bases with setup-at-start."""

import gzip
import io
import json
import os
import re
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
from taskcompendium.models import ScriptGrader
from taskcompendium.runtime.shell import ShellToolConfig, resolve_shell_tool
from taskcompendium.runtime.staging import resource_files

from experiments.post_training.task_curation.calibforge_fixtures import SETUP_ROOT
from experiments.post_training.task_curation.calibforge_rebuild import (
    DEFAULT_VERIFIER_TIMEOUT,
    DEFERRED,
    EXCLUDED_PRE_SOLVED,
    EXCLUDED_SETUP_FAILURE,
    EXCLUDED_VERIFIER_FAILURE,
    REBUILT,
    TB2_VERIFIER_PYTHON,
    TEST_SOURCE_PATH,
    TEST_WRAPPER_PATH,
    VERIFIER_DEP_BUILD_RECIPES,
    VERIFIER_FAILURES,
    VERIFIER_LOG_DIR,
    VERIFIER_STDOUT_TAIL_BYTES,
    DeferredRebuild,
    _evidence_manifest,
    _rebuild_cohort,
    bake_recipe_dockerfile,
    lowered_task_spec,
    parse_instructions,
    rebuild_task,
)
from experiments.post_training.task_curation.tests.task_tar_fixtures import pack_tar as native_task_bytes

_INSTALL_TOOLING = frozenset(
    {
        "pip3",
        "pip",
        "uv",
        "install",
        "--python",
        TB2_VERIFIER_PYTHON,
        "apt-get",
        "apt",
        "update",
        "&&",
        "--index-url",
        "--extra-index-url",
    }
)
"""Tokens of a verifier-dependency install that are tooling, index flags or their arguments."""


def _install_tokens(install: str) -> list[str]:
    """The meaningful tokens of one install line, with flag arguments and tooling dropped."""
    tokens = []
    skip_next = False
    for token in install.split():
        if skip_next:
            skip_next = False
            continue
        if token in ("--index-url", "--extra-index-url"):
            skip_next = True
            continue
        tokens.append(token)
    return tokens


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
    spec = lowered_task_spec("fixture", rebuilt.task_binary, rebuilt.dependency_commands)
    requirements = spec.task.environment_requirements
    assert requirements.setup_commands == ("sh /setup_files/calibforge-initialize.sh",)
    assert requirements.docker_image == rebuilt.base_ref
    assert requirements.command_semantics == CommandSemantics.LINUX_PROCESS
    staged = {resource.path for resource in spec.task.resources.all}
    assert staged == {"setup_files/calibforge-fixtures.tar.gz", "setup_files/calibforge-initialize.sh"}
    assert {resource.path for resource in spec.task.resources.verifier} == {
        TEST_WRAPPER_PATH,
        TEST_SOURCE_PATH,
        "test_outputs.py",
    }


def lowered_fixture_spec():
    """A lowered spec for the standard fixture task."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    return lowered_task_spec("fixture", rebuilt.task_binary, rebuilt.dependency_commands)


def staged_fixture() -> dict[str, bytes]:
    """The staged verifier files of the standard fixture task, keyed by guest path."""
    return {file.path: file.data for file in resource_files(lowered_fixture_spec().task.resources.verifier, "/tests")}


def test_verifier_resources_stage_where_the_grader_reads_them():
    """The graded script path must exist after staging; missing it is the exit-127 failure."""
    task = lowered_fixture_spec().task
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.argv[1] in staged_fixture()
    assert staged_fixture()[f"/tests/{TEST_SOURCE_PATH}"] == b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n"


def run_wrapper(
    staged: dict[str, bytes],
    verifier: str,
    tmp_path: Path,
    shadowed_bin: Path | None = None,
) -> tuple[int, Path, str]:
    """Run the staged in-place wrapper against a stub verifier the way the grader does."""
    logs = tmp_path / "logs"
    logs.mkdir()
    workdir = tmp_path / "app"
    workdir.mkdir()
    wrapper = (
        staged["/tests/test.sh"]
        .decode()
        .replace(VERIFIER_LOG_DIR, str(logs))
        .replace(shlex.quote("/app"), shlex.quote(str(workdir)))
    )
    (tmp_path / TEST_WRAPPER_PATH).write_text(wrapper)
    (tmp_path / TEST_SOURCE_PATH).write_text(verifier)
    env = None
    if shadowed_bin is not None:
        shadowed_bin.mkdir()
        marker = tmp_path / "python3-ran"
        for tool in ("bash", "dirname", "head", "grep", "sed", "mkdir", "tail"):
            tool_path = shutil.which(tool)
            assert tool_path is not None
            os.symlink(tool_path, shadowed_bin / tool)
        (shadowed_bin / "python3").write_text(f"#!/bin/bash\nprintf x > {marker}\n")
        (shadowed_bin / "python3").chmod(0o755)
        env = {"PATH": str(shadowed_bin)}
    run = subprocess.run(
        ["bash", str(tmp_path / TEST_WRAPPER_PATH)], capture_output=True, text=True, timeout=120, env=env, cwd=workdir
    )
    return run.returncode, logs, run.stdout


def test_the_wrapper_runs_its_verifier_and_writes_the_receipt(tmp_path):
    staged = staged_fixture()
    stub = (
        "#!/bin/bash\n"
        f"echo 0.5 > {tmp_path}/logs/reward.txt\n"
        f'printf \'{{"results": {{"summary": {{"tests": 8}}}}}}\' > {tmp_path}/logs/ctrf.json\n'
        "exit 7\n"
    )
    status, logs, _ = run_wrapper(staged, stub, tmp_path)
    assert status == 7
    assert json.loads((logs / "reward.json").read_text()) == {"reward": 0.5, "total": 8, "report": 1}


def test_the_wrapper_writes_no_receipt_on_crash_or_unparseable_reward(tmp_path):
    staged = staged_fixture()
    crash_dir = tmp_path / "crash"
    crash_dir.mkdir()
    status, logs, _ = run_wrapper(staged, "#!/bin/bash\nexit 127\n", crash_dir)
    assert status == 127
    assert not (logs / "reward.json").exists()

    nan_dir = tmp_path / "nan"
    nan_dir.mkdir()
    status, logs, _ = run_wrapper(staged, f"#!/bin/bash\nprintf 'nan\\n' > {nan_dir}/logs/reward.txt\n", nan_dir)
    assert status == 0
    assert not (logs / "reward.json").exists()


def test_the_wrapper_reads_ctrf_without_python3_and_handles_missing_ctrf(tmp_path):
    staged = staged_fixture()
    ctrf = '{"results":{"tool":{"name":"pytest"},"summary":{"tests":41,"failed":2},"tests":[1,2,3]}}'
    with_ctrf = tmp_path / "with_ctrf"
    with_ctrf.mkdir()
    stub = (
        "#!/bin/bash\n"
        f"echo 1.0 > {with_ctrf}/logs/reward.txt\n"
        f"printf '%s' '{ctrf}' > {with_ctrf}/logs/ctrf.json\n"
        "exit 0\n"
    )
    status, logs, _ = run_wrapper(staged, stub, with_ctrf, shadowed_bin=with_ctrf / "bin")
    assert status == 0
    assert not (with_ctrf / "python3-ran").exists()
    assert json.loads((logs / "reward.json").read_text()) == {"reward": 1.0, "total": 41, "report": 1}

    no_ctrf = tmp_path / "no_ctrf"
    no_ctrf.mkdir()
    status, logs, _ = run_wrapper(staged, f"#!/bin/bash\necho 0 > {no_ctrf}/logs/reward.txt\n", no_ctrf)
    assert status == 0
    assert json.loads((logs / "reward.json").read_text()) == {"reward": 0, "total": 0, "report": 0}


def test_the_wrapper_emits_the_verifier_tail_inside_the_capture(tmp_path):
    staged = staged_fixture()
    noise = "apt-get: downloading package data\n" * 2000
    summary = "==== 3 failed, 7 passed in 0.05s ====\n"
    stub = (
        "#!/bin/bash\n" f"printf '%s' '{noise}'\n" f"printf '%s' '{summary}'\n" f"echo 0 > {tmp_path}/logs/reward.txt\n"
    )
    status, logs, stdout = run_wrapper(staged, stub, tmp_path)
    assert status == 0
    assert len(stdout) == VERIFIER_STDOUT_TAIL_BYTES
    assert stdout.endswith(summary)
    assert stdout.count("apt-get") < 2000
    assert (logs / "test-stdout.txt").read_text().endswith(summary)


def test_the_wrapper_sees_deliverables_outside_workdir(tmp_path):
    """In-place grading exposes system-state deliverables written outside /app."""
    staged = staged_fixture()
    outside_etc = tmp_path / "etc" / "service.conf"
    outside_etc.parent.mkdir()
    outside_etc.write_text("enabled=true\n")
    workdir_quoted = shlex.quote(str(tmp_path / "app"))
    outside_quoted = shlex.quote(str(outside_etc))
    stub = (
        "#!/bin/bash\n"
        f'if [ "$(cat {outside_quoted})" = "enabled=true" ] && [ "$(pwd)" = {workdir_quoted} ]; then\n'
        f"  echo 1.0 > {tmp_path}/logs/reward.txt\n"
        f'  printf \'{{"results": {{"summary": {{"tests": 1}}}}}}\' > {tmp_path}/logs/ctrf.json\n'
        "  exit 0\n"
        "fi\n"
        f"echo 0.0 > {tmp_path}/logs/reward.txt\n"
        "exit 1\n"
    )
    status, logs, _ = run_wrapper(staged, stub, tmp_path)
    assert status == 0
    assert json.loads((logs / "reward.json").read_text()) == {"reward": 1.0, "total": 1, "report": 1}


def test_a_lowered_task_advertises_shell_tool():
    task = lowered_fixture_spec().task
    assert resolve_shell_tool(task, ShellToolConfig()) is not None


def test_a_lowered_task_honors_archive_verifier_timeout_and_defers_nonnumeric():
    document = b'[task]\nid = "fixture"\n\n[verifier]\ntimeout_sec = 900.0\n\n[environment]\nworkdir = "/app"\n'
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n", task_toml=document))
    spec = lowered_task_spec("fixture", rebuilt.task_binary, rebuilt.dependency_commands)
    assert isinstance(spec.task.grader, ScriptGrader)
    assert spec.task.grader.timeout == 900.0
    default_grader = lowered_fixture_spec().task.grader
    assert isinstance(default_grader, ScriptGrader)
    assert default_grader.timeout == DEFAULT_VERIFIER_TIMEOUT

    bad_doc = b'[task]\nid = "fixture"\n\n[verifier]\ntimeout_sec = "600"\n\n[environment]\nworkdir = "/app"\n'
    with pytest.raises(DeferredRebuild, match="requires_numeric_verifier_timeout"):
        lowered_task_spec(
            "fixture",
            rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n", task_toml=bad_doc)).task_binary,
            (),
        )


def test_rebuild_cohort_excludes_defects_and_records_dep_repairs(tmp_path):
    """Defect evidence excludes failing tasks and records dependency-repaired tasks in the manifest."""
    cohort = tmp_path / "cohort.parquet"
    excluded_file = tmp_path / "excluded.json"
    excluded_file.write_text("[]\n")
    verifier_failed = "contrastive_solver/mathematics_20260507_170244_001"
    pre_solved = "multi_solver/software-engineering_20260416_020953_009"
    setup_failed = "contrastive_solver/software-engineering_20260507_093408_007"
    verifier_timed_out = "contrastive_solver/software-engineering_20260509_154924_024"
    no_ctrf = "contrastive_solver/system-administration_20260604_194036_001"
    dep_repaired = "contrastive_solver/optimization_20260617_051646_001"
    healthy = "contrastive_solver/data-processing_20260420_020307_004"
    nonnumeric_timeout = "contrastive_solver/data-processing_20260420_020307_005"
    payload = native_task("FROM ubuntu:24.04\nWORKDIR /app\n")
    bad_timeout_payload = native_task(
        "FROM ubuntu:24.04\nWORKDIR /app\n",
        task_toml=b'[task]\nid = "fixture"\n\n[verifier]\ntimeout_sec = "600"\n\n[environment]\nworkdir = "/app"\n',
    )
    rows = [
        {"path": verifier_failed, "source": verifier_failed, "task_binary": payload},
        {"path": pre_solved, "source": pre_solved, "task_binary": payload},
        {"path": setup_failed, "source": setup_failed, "task_binary": payload},
        {"path": verifier_timed_out, "source": verifier_timed_out, "task_binary": payload},
        {"path": no_ctrf, "source": no_ctrf, "task_binary": payload},
        {"path": dep_repaired, "source": dep_repaired, "task_binary": payload},
        {"path": healthy, "source": healthy, "task_binary": payload},
        {"path": nonnumeric_timeout, "source": nonnumeric_timeout, "task_binary": bad_timeout_payload},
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
    assert statuses[dep_repaired].status == REBUILT
    assert statuses[dep_repaired].verifier_dep_repaired is True
    assert statuses[healthy].status == REBUILT
    assert statuses[healthy].verifier_dep_repaired is False
    assert statuses[nonnumeric_timeout].status == DEFERRED
    assert statuses[nonnumeric_timeout].reason == "requires_numeric_verifier_timeout"
    assert [row["path"] for row in outcome.lowered] == [dep_repaired, healthy]
    manifest = _evidence_manifest(cohort, excluded_file, outcome.records, outcome.evidence, outcome.base_refs)
    assert manifest["verifier_dep_repaired_count"] == 1
    assert manifest["verifier_failure_count"] == 3
    assert manifest["pre_solved_count"] == 1
    assert manifest["deferred_count"] == 1

    rebuilt = rebuild_task(payload, bake_dependencies=True)
    repaired_spec = lowered_task_spec(dep_repaired, rebuilt.task_binary, rebuilt.dependency_commands)
    requirements = repaired_spec.task.environment_requirements
    build = requirements.docker_build
    assert build is not None and requirements.docker_image is None
    assert requirements.setup_commands == ("sh /setup_files/calibforge-initialize.sh",)
    baked = {file.path: file.data for file in resource_files(build.files, "")}
    expected = bake_recipe_dockerfile(rebuilt.base_ref, rebuilt.workdir, VERIFIER_DEP_BUILD_RECIPES[dep_repaired])
    assert baked["/Dockerfile"] == expected.encode()
    staged_repaired = {f.path: f.data for f in resource_files(repaired_spec.task.resources.verifier, "/tests")}
    assert staged_repaired[f"/tests/{TEST_SOURCE_PATH}"] == b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n"


def test_every_verifier_dependency_bakes_into_an_image_build():
    """The eight dep tasks ship pinned packages in a Docker build, with no start-time install."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"), bake_dependencies=True)
    for task_id in sorted(VERIFIER_DEP_BUILD_RECIPES):
        requirements = lowered_task_spec(
            task_id, rebuilt.task_binary, rebuilt.dependency_commands
        ).task.environment_requirements
        assert requirements.docker_image is None and requirements.docker_build is not None
        recipe = {file.path: file.data for file in resource_files(requirements.docker_build.files, "")}
        lines = recipe["/Dockerfile"].decode().splitlines()
        assert lines[0] == f"FROM {rebuilt.base_ref}"
        assert re.fullmatch(r"FROM \S+@sha256:[0-9a-f]{64}", lines[0])
        for install in VERIFIER_DEP_BUILD_RECIPES[task_id]:
            assert f"RUN {install}" in lines
            for token in _install_tokens(install):
                unpinned = token not in _INSTALL_TOOLING and token != "python3-pip" and not token.startswith("-")
                assert (not unpinned) or "==" in token, f"{task_id}: unpinned {token}"
        assert all("pip install" not in command for command in requirements.setup_commands)
        assert all("apt-get" not in command for command in requirements.setup_commands)


def test_the_bake_also_carries_the_recipes_own_dependency_installs():
    """A dep task whose native recipe installs at build time bakes those RUNs too, out of setup."""
    recipe = "FROM ubuntu:24.04\nWORKDIR /app\nRUN apt-get update && apt-get install -y python3 python3-pip\n"
    recipe += "RUN pip3 install pybind11 numpy\nCOPY files/ /app/files/\n"
    rebuilt = rebuild_task(native_task(recipe, {"files/stage.py": b"print('hi')\n"}), bake_dependencies=True)
    assert rebuilt.dependency_commands == (
        "DEBIAN_FRONTEND=noninteractive apt-get update",
        "DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-pip",
        "pip3 install pybind11 numpy",
    )
    task_id = next(iter(VERIFIER_DEP_BUILD_RECIPES))
    spec = lowered_task_spec(task_id, rebuilt.task_binary, rebuilt.dependency_commands)
    requirements = spec.task.environment_requirements
    recipe_dockerfile = {file.path: file.data for file in resource_files(requirements.docker_build.files, "")}
    lines = recipe_dockerfile["/Dockerfile"].decode().splitlines()
    assert lines[0] == f"FROM {rebuilt.base_ref}" and lines[1] == f"WORKDIR {rebuilt.workdir}"
    assert "RUN DEBIAN_FRONTEND=noninteractive apt-get update" in lines
    assert "RUN DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-pip" in lines
    # The moved pip install carries the bake's pins.
    assert "RUN pip3 install pybind11==2.13.6 numpy==2.2.6" in lines
    for install in VERIFIER_DEP_BUILD_RECIPES[task_id]:
        assert f"RUN {install}" in lines
    staged = {f.path.strip("/"): f.data for f in resource_files(spec.task.resources.all, "")}
    initialize = staged["setup_files/calibforge-initialize.sh"].decode()
    assert "apt-get" not in initialize and "pip3 install" not in initialize
    assert "cp -a" in initialize


def test_tasks_that_do_not_bake_keep_the_recipe_dependency_runs_in_setup():
    """Only verifier-dependency tasks move their recipe's dependency installs into the bake."""
    recipe = "FROM ubuntu:24.04\nWORKDIR /app\nRUN apt-get update && apt-get install -y jq\nCOPY files/ /app/files/\n"
    rebuilt = rebuild_task(native_task(recipe, {"files/x.txt": b"x\n"}))
    assert rebuilt.dependency_commands == ()
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(rebuilt.task_binary))) as archive:
        initialize = archive.extractfile("setup_files/calibforge-initialize.sh").read().decode()
    assert "(cd /app && DEBIAN_FRONTEND=noninteractive apt-get update)" in initialize
    assert "(cd /app && DEBIAN_FRONTEND=noninteractive apt-get install -y jq)" in initialize
