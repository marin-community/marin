# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The rebuild lowers native tasks onto the fixed bases with setup-at-start."""

import base64
import gzip
import io
import json
import os
import shlex
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import NamedTuple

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
    TB2_BASE,
    TEST_SOURCE_PATH,
    TEST_WRAPPER_PATH,
    UV_INSTALL_COMMAND,
    VERIFIER_FAILURES,
    VERIFIER_LOG_DIR,
    VERIFIER_STDOUT_TAIL_BYTES,
    DeferredRebuild,
    GradeTimeNeeds,
    VerifierBakeInput,
    _evidence_manifest,
    _rebuild_cohort,
    _task_bake,
    cohort_offline_bakes,
    grade_time_needs,
    lowered_task_spec,
    parse_instructions,
    rebuild_task,
)
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN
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
        TEST_WRAPPER_PATH,
        TEST_SOURCE_PATH,
        "test_outputs.py",
    }


def lowered_fixture_spec():
    """A lowered spec for the standard fixture task."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    return lowered_task_spec("fixture", rebuilt.task_binary)


def staged_fixture() -> dict[str, bytes]:
    """The staged verifier files of the standard fixture task, keyed by guest path."""
    return {file.path: file.data for file in resource_files(lowered_fixture_spec().task.resources.verifier, "/tests")}


def test_verifier_resources_stage_where_the_grader_reads_them():
    """The graded script path must exist after staging; missing it is the exit-127 failure."""
    task = lowered_fixture_spec().task
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.argv[1] in staged_fixture()
    assert staged_fixture()[f"/tests/{TEST_SOURCE_PATH}"] == b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n"


class WrapperRun(NamedTuple):
    status: int
    logs: Path
    stdout: str


def run_wrapper(
    staged: dict[str, bytes],
    verifier: str,
    tmp_path: Path,
    shadowed_bin: Path | None = None,
) -> WrapperRun:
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
    return WrapperRun(run.returncode, logs, run.stdout)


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
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    assert isinstance(spec.task.grader, ScriptGrader)
    assert spec.task.grader.timeout == 900.0
    default_grader = lowered_fixture_spec().task.grader
    assert isinstance(default_grader, ScriptGrader)
    assert default_grader.timeout == DEFAULT_VERIFIER_TIMEOUT

    bad_doc = b'[task]\nid = "fixture"\n\n[verifier]\ntimeout_sec = "600"\n\n[environment]\nworkdir = "/app"\n'
    with pytest.raises(DeferredRebuild, match="requires_numeric_verifier_timeout"):
        lowered_task_spec(
            "fixture", rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n", task_toml=bad_doc)).task_binary
        )


def test_rebuild_cohort_excludes_defects_and_deferrals(tmp_path):
    """Defect evidence excludes failing tasks and deferral reasons reach the manifest."""
    excluded_file = tmp_path / "excluded.json"
    excluded_file.write_text("[]\n")
    verifier_failed = "contrastive_solver/mathematics_20260507_170244_001"
    pre_solved = "multi_solver/software-engineering_20260416_020953_009"
    setup_failed = "contrastive_solver/software-engineering_20260507_093408_007"
    verifier_timed_out = "contrastive_solver/software-engineering_20260509_154924_024"
    no_ctrf = "contrastive_solver/system-administration_20260604_194036_001"
    defect = "contrastive_solver/security_20260510_062946_005"
    healthy = "contrastive_solver/data-processing_20260420_020307_004"
    nonnumeric_timeout = "contrastive_solver/data-processing_20260420_020307_005"
    payload = native_task("FROM ubuntu:24.04\nWORKDIR /app\n")
    bad_timeout_payload = native_task(
        "FROM ubuntu:24.04\nWORKDIR /app\n",
        task_toml=b'[task]\nid = "fixture"\n\n[verifier]\ntimeout_sec = "600"\n\n[environment]\nworkdir = "/app"\n',
    )
    rows = {
        verifier_failed: payload,
        pre_solved: payload,
        setup_failed: payload,
        verifier_timed_out: payload,
        no_ctrf: payload,
        defect: payload,
        healthy: payload,
        nonnumeric_timeout: bad_timeout_payload,
    }
    cohort = _write_cohort(tmp_path, rows)
    outcome = _rebuild_cohort(cohort, set())
    statuses = {row.task_id: row for row in outcome.evidence}
    assert statuses[verifier_failed].status == EXCLUDED_VERIFIER_FAILURE
    assert statuses[verifier_failed].reason == VERIFIER_FAILURES[verifier_failed]
    assert statuses[pre_solved].status == EXCLUDED_PRE_SOLVED
    assert statuses[setup_failed].status == EXCLUDED_SETUP_FAILURE
    assert statuses[verifier_timed_out].status == EXCLUDED_VERIFIER_FAILURE
    assert statuses[no_ctrf].status == EXCLUDED_VERIFIER_FAILURE
    assert statuses[defect].status == EXCLUDED_VERIFIER_FAILURE
    assert statuses[defect].reason == VERIFIER_FAILURES[defect]
    assert statuses[healthy].status == REBUILT
    assert statuses[nonnumeric_timeout].status == DEFERRED
    assert statuses[nonnumeric_timeout].reason == "requires_numeric_verifier_timeout"
    assert [row["path"] for row in outcome.lowered] == [healthy]
    manifest = _evidence_manifest(cohort, excluded_file, outcome.records, outcome.evidence, outcome.base_refs)
    assert manifest["verifier_failure_count"] == 4
    assert manifest["pre_solved_count"] == 1
    assert manifest["deferred_count"] == 1
    assert manifest["rebuilt_count"] == 1


def test_recipe_agent_pins_stay_out_of_the_bake_and_in_setup():
    """The bake carries only grade-time needs; recipe installs stay in start-time setup."""
    recipe = "FROM ubuntu:24.04\nWORKDIR /app\nRUN apt-get update && apt-get install -y python3 python3-pip\n"
    recipe += "RUN pip3 install pybind11 numpy\nCOPY files/ /app/files/\n"
    task_id = "contrastive_solver/mathematics_20260514_134238_003"
    rebuilt = rebuild_task(native_task(recipe, {"files/stage.py": b"print('hi')\n"}))
    bakes = cohort_offline_bakes([VerifierBakeInput(task_id, rebuilt.base_ref, grade_time_needs(_UBUNTU_DEP_TEST_SH))])
    commands = bakes[rebuilt.base_ref].commands
    apt_command = next(command for command in commands if "apt-get install" in command)
    for package in ("ca-certificates", "curl", "python3-pip"):
        assert f" {package}" in apt_command
    pip_command = next(command for command in commands if "pip3 install" in command)
    assert "pytest==8.4.1" in pip_command and "pytest-json-ctrf==0.3.5" in pip_command
    assert "pybind11" not in pip_command
    initialize = unpack(rebuilt.task_binary)["setup_files/calibforge-initialize.sh"].decode()
    assert "DEBIAN_FRONTEND=noninteractive apt-get install -y python3 python3-pip" in initialize
    assert "pip3 install pybind11 numpy" in initialize


def test_tb2_dependency_tasks_serve_from_a_venv_in_the_shared_image():
    """A tb2 dependency task's packages live in a shared venv; its grader points there."""
    task_a = "contrastive_solver/optimization_20260617_051646_001"
    task_b = "contrastive_solver/machine-learning_20260601_053159_002"
    task_c = "contrastive_solver/data-querying_20260604_194036_001"
    needs = {
        task_a: grade_time_needs(_TB2_NUMPY_TEST_SH),
        task_b: grade_time_needs(_TB2_NUMPY_TEST_SH),
        task_c: grade_time_needs(_TB2_DUCKDB_TEST_SH),
    }
    tb2 = "aweaiteam/calibforge:tb2-verifier-base-v1@x"
    bakes = cohort_offline_bakes(
        [
            VerifierBakeInput(task_a, tb2, needs[task_a]),
            VerifierBakeInput(task_b, tb2, needs[task_b]),
            VerifierBakeInput(task_c, tb2, needs[task_c]),
        ]
    )
    bake = bakes["aweaiteam/calibforge:tb2-verifier-base-v1@x"]
    assert len({venv.name for venv in bake.task_venvs.values()}) == 2
    assert bake.task_venvs[task_a].name == bake.task_venvs[task_b].name != bake.task_venvs[task_c].name
    numpy_venv = next(command for command in bake.commands if "numpy==2.2.6" in command)
    duckdb_venv = next(command for command in bake.commands if "duckdb==1.2.1" in command)
    assert numpy_venv.startswith("uv venv /opt/verifier-deps/deps-")
    assert "uv pip install --python /opt/verifier-deps/deps-" in numpy_venv
    assert numpy_venv != duckdb_venv


@pytest.mark.parametrize("agent_path", [None, "/usr/bin:/opt/verifier/bin"])
def test_tb2_lowering_preserves_the_declared_python_path_for_the_agent(agent_path):
    tb2_dockerfile = "FROM aweaiteam/calibforge:tb2-verifier-base-v1@sha256:" + "0" * 64 + "\nWORKDIR /app\n"
    if agent_path is not None:
        tb2_dockerfile += f'ENV PATH="{agent_path}"\n'
    rebuilt = rebuild_task(native_task(tb2_dockerfile))
    spec = lowered_task_spec("fixture", rebuilt.task_binary, agent_path=rebuilt.agent_path)
    requirements = spec.task.environment_requirements
    assert requirements.environment_variables.get("PATH") == agent_path
    initialize = unpack(rebuilt.task_binary)["setup_files/calibforge-initialize.sh"].decode()
    assert "/opt/agent-python" not in initialize and "/usr/local/bin/python3" not in initialize


def test_the_dependency_venv_points_the_grader_at_its_own_packages():
    task_id = "contrastive_solver/optimization_20260617_051646_001"
    bake = cohort_offline_bakes([VerifierBakeInput(task_id, TB2_BASE + "x", grade_time_needs(_TB2_NUMPY_TEST_SH))])[
        TB2_BASE + "x"
    ]
    venv = bake.task_venvs[task_id]
    members = {
        "environment/Dockerfile": (
            ("FROM aweaiteam/calibforge:tb2-verifier-base-v1@sha256:" + "0" * 64 + "\nWORKDIR /app\n").encode()
        ),
        "instruction.md": b"Solve the task.\n",
        "tests/test.sh": _TB2_NUMPY_TEST_SH.encode(),
        "tests/test_outputs.py": b"def test_placeholder():\n    assert True\n",
        "task.toml": b'[task]\nid = "fixture"\n\n[environment]\nworkdir = "/app"\n',
    }
    rebuilt = rebuild_task(native_task_bytes(members))
    spec = lowered_task_spec(
        task_id,
        rebuilt.task_binary,
        offline_bake=bake.commands,
        verifier_venv=venv,
    )
    requirements = spec.task.environment_requirements
    assert requirements.docker_image is None and requirements.docker_build is not None
    verifier = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    source = verifier[f"/tests/{TEST_SOURCE_PATH}"].decode()
    assert "/opt/verifier/bin/python" not in source
    assert venv.python in source
    initialize = unpack(rebuilt.task_binary)["setup_files/calibforge-initialize.sh"].decode()
    assert venv.prefix not in initialize


def test_the_wrapper_puts_the_verifier_python_back_on_the_verifier_path(tmp_path):
    """The wrapper prefers the verifier's command directory for its subprocess."""
    staged = staged_fixture()
    stub = "#!/bin/bash\nprintf '%s' \"$PATH\" > " + str(tmp_path / "verifier-path.txt") + "\nexit 0\n"
    status, _, _ = run_wrapper(staged, stub, tmp_path)
    assert status == 0
    verifier_path = (tmp_path / "verifier-path.txt").read_text()
    assert verifier_path.startswith("/opt/verifier/bin:")


def test_rebuild_cohort_bakes_uvx_graders_and_shares_recipes(tmp_path):
    """uvx graders bake through a per-base shared build; plain tasks on the base ride it too."""
    members = {
        "environment/Dockerfile": b"FROM ubuntu:24.04\nWORKDIR /app\n",
        "instruction.md": b"Solve the task.\n",
        "tests/test.sh": _UVX_TEST_SH.encode(),
        "tests/test_outputs.py": b"def test_placeholder():\n    assert True\n",
        "task.toml": b'[task]\nid = "fixture"\n\n[environment]\nworkdir = "/app"\n',
    }
    cohort = _write_cohort(
        tmp_path,
        {
            "uvx_task": native_task_bytes(members),
            "plain_task": native_task("FROM ubuntu:24.04\nWORKDIR /app\n"),
        },
    )
    outcome = _rebuild_cohort(cohort, set())
    statuses = {row.task_id: row for row in outcome.evidence}
    assert statuses["uvx_task"].status == REBUILT
    assert statuses["plain_task"].status == REBUILT
    uvx_document = json.loads(
        next(row for row in outcome.lowered if row["path"] == "uvx_task")[LOWERED_TASK_SPEC_COLUMN]
    )
    requirements = uvx_document["task"]["environment_requirements"]
    assert requirements["docker_image"] is None and requirements["docker_build"] is not None
    assert requirements["environment_variables"] == {}
    dockerfile = base64.b64decode(requirements["docker_build"]["files"][0]["source"]["content_base64"]).decode()
    assert dockerfile.startswith(f"FROM {statuses['uvx_task'].base_ref}")
    assert "RUN curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh" in dockerfile
    assert (
        'RUN "$HOME/.local/bin/uvx" -p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 pytest --version' in dockerfile
    )
    # The staged grader resolves uvx from the baked cache only: an online uvx would
    # revalidate its stale PyPI index entries during grading.
    grader = next(
        base64.b64decode(item["source"]["content_base64"]).decode()
        for item in uvx_document["task"]["resources"]["verifier"]
        if item["path"] == "test.source.sh"
    )
    assert "uvx --offline" in grader and "uvx \\" not in grader
    plain_document = json.loads(
        next(row for row in outcome.lowered if row["path"] == "plain_task")[LOWERED_TASK_SPEC_COLUMN]
    )
    plain_requirements = plain_document["task"]["environment_requirements"]
    assert plain_requirements["docker_image"] is None and plain_requirements["docker_build"] is not None
    assert plain_requirements["docker_build"] == requirements["docker_build"]


_UVX_TEST_SH = """#!/bin/bash
apt-get update
apt-get install -y curl

curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh

source $HOME/.local/bin/env

uvx \\
  -p 3.13 \\
  -w pytest==8.4.1 \\
  -w pytest-json-ctrf==0.3.5 \\
  pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA

if [ $? -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
"""

_UBUNTU_DEP_TEST_SH = (
    "#!/bin/bash\napt-get update\napt-get install -y curl python3-pip\n"
    "pip3 install pytest==8.4.1 pytest-json-ctrf==0.3.5 numpy --break-system-packages\n"
    "python3 -m pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA\n"
)

_TB2_NUMPY_TEST_SH = (
    "#!/bin/bash\nuv pip install --python /opt/verifier/bin/python numpy==2.2.6\n"
    'PYTHON=/opt/verifier/bin/python\n"$PYTHON" -m pytest --ctrf /logs/verifier/ctrf.json '
    "/tests/test_outputs.py -rA\n"
)

_TB2_DUCKDB_TEST_SH = (
    "#!/bin/bash\nuv pip install --python /opt/verifier/bin/python duckdb==1.2.1 pyarrow==19.0.1\n"
    'PYTHON=/opt/verifier/bin/python\n"$PYTHON" -m pytest --ctrf /logs/verifier/ctrf.json '
    "/tests/test_outputs.py -rA\n"
)


def test_grade_time_needs_parses_the_uvx_bootstrap():
    needs = grade_time_needs(_UVX_TEST_SH)
    assert needs.apt_packages == frozenset({"curl"})
    assert needs.installs_uv is True
    assert needs.uvx_specs == ("-p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5",)
    assert needs.pip_commands == ()
    # The uvx environment declares its own CTRF plugin; nothing is inferred.
    assert needs.inferred_packages == frozenset()


def test_grade_time_needs_reads_guarded_and_retried_bootstraps():
    retried = _UVX_TEST_SH.replace(
        "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh",
        "for i in 1 2 3; do\n  curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh && break\ndone",
    )
    guarded = "#!/bin/bash\nif ! command -v curl &> /dev/null; then\n  apt-get install -y curl\nfi\n" + _UVX_TEST_SH
    for script in (retried, guarded):
        needs = grade_time_needs(script)
        assert needs.installs_uv is True
        assert needs.uvx_specs == ("-p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5",)


def test_grade_time_needs_parses_pip_and_apt_only_graders():
    pip_only = (
        "#!/bin/bash\npip3 install --no-cache-dir --break-system-packages pytest pytest-json-ctrf\n"
        "python3 -m pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA\n"
    )
    needs = grade_time_needs(pip_only)
    assert needs.pip_commands == ("pip3 install --no-cache-dir --break-system-packages pytest pytest-json-ctrf",)
    assert not needs.apt_packages and not needs.installs_uv and not needs.uvx_specs

    apt_only = (
        "#!/bin/bash\napt-get update\napt-get install -y curl python3-pytest\n"
        "python3 -m pytest /tests/test_outputs.py -rA\n"
    )
    needs = grade_time_needs(apt_only)
    assert needs.apt_packages == frozenset({"curl", "python3-pytest"})


def test_grade_time_needs_resolves_variable_uvx_specs_and_skips_tool_guards():
    variable = (
        "#!/bin/bash\n"
        'readonly CF_PYTHON_RELEASE="3.13"\n'
        'readonly CF_PYTEST_PACKAGE="pytest==8.4.1"\n'
        'readonly CF_CTRF_PACKAGE="pytest-json-ctrf==0.3.5"\n'
        'CF_UVX_BIN="$(command -v uvx 2>/dev/null || true)"\n'
        'if [[ -z "${CF_UVX_BIN}" ]]; then\n'
        "  curl --fail --silent https://astral.sh/uv/0.9.5/install.sh --output /tmp/bootstrap.sh\n"
        "  sh /tmp/bootstrap.sh\n"
        "fi\n"
        '"${CF_UVX_BIN}" \\\n'
        '  -w "${CF_CTRF_PACKAGE}" \\\n'
        '  -p "${CF_PYTHON_RELEASE}" \\\n'
        '  -w "${CF_PYTEST_PACKAGE}" \\\n'
        "  pytest /tests/test_outputs.py -q\n"
    )
    needs = grade_time_needs(variable)
    assert needs.uvx_specs == ("-w pytest-json-ctrf==0.3.5 -p 3.13 -w pytest==8.4.1",)


@pytest.mark.parametrize(("pytest_exit", "tests", "wrapper_exit"), [(1, 3, 0), (2, 3, 2), (1, 0, 1)])
def test_variable_uvx_command_preserves_verified_negative_verdict(tmp_path, pytest_exit, tests, wrapper_exit):
    logs = tmp_path / "logs"
    uvx = tmp_path / "uvx"
    report = json.dumps({"results": {"summary": {"tests": tests}}})
    uvx.write_text(
        '#!/bin/bash\n[ "$1" = --offline ] || exit 5\n'
        f'printf "%s\\n" {shlex.quote(report)} > "$3"\nexit {pytest_exit}\n'
    )
    uvx.chmod(0o755)
    from_image = f"{TB2_BASE}sha256:{'0' * 64}"
    archive = unpack(native_task(f"FROM {from_image}\nWORKDIR /app\n"))
    archive["tests/test.sh"] = (
        f"#!/bin/bash\nexport PATH={shlex.quote(str(tmp_path))}:$PATH\n"
        'CF_UVX_BIN="$(command -v uvx)"\n'
        f'"${{CF_UVX_BIN}}" --ctrf {shlex.quote(str(logs / "ctrf.json"))}\n'
        "CF_TEST_STATUS=$?\n"
        f"echo 0 > {shlex.quote(str(logs / 'reward.txt'))}\n"
        'exit "${CF_TEST_STATUS}"\n'
    ).encode()
    rebuilt = rebuild_task(native_task_bytes(archive))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}

    status, _, _ = run_wrapper(staged, staged[f"/tests/{TEST_SOURCE_PATH}"].decode(), tmp_path)

    assert status == wrapper_exit
    assert json.loads((logs / "reward.json").read_text())["total"] == tests


def test_grade_time_needs_defers_unknown_downloads():
    with pytest.raises(DeferredRebuild, match="requires_offline_bake_support"):
        grade_time_needs("#!/bin/bash\nwget https://example.com/tool.tar.gz && tar xzf tool.tar.gz\n")
    with pytest.raises(DeferredRebuild, match="requires_offline_bake_support"):
        grade_time_needs("#!/bin/bash\nuvx -p 3.13 -w mytool==1.0 mytool --check\n")


def test_grade_time_needs_parses_apt_redirects_and_defers_apt_forms_it_does_not_know():
    redirected = "#!/bin/bash\napt-get install -y curl 2>/dev/null\n"
    assert grade_time_needs(redirected).apt_packages == frozenset({"curl"})
    amp = "#!/bin/bash\napt-get install -y jq &>/dev/null\n"
    assert grade_time_needs(amp).apt_packages == frozenset({"jq"})
    # Shell fragments and apt options are not package names: a token the grammar
    # does not accept defers instead of corrupting the base's shared build.
    piped = "#!/bin/bash\napt-get install -y curl 2>/dev/null | tail -1\n"
    with pytest.raises(DeferredRebuild, match="requires_offline_bake_support:apt"):
        grade_time_needs(piped)
    optioned = "#!/bin/bash\napt-get install -o Dpkg::Options::=--force-confnew -y curl\n"
    with pytest.raises(DeferredRebuild, match="requires_offline_bake_support:apt"):
        grade_time_needs(optioned)
    with pytest.raises(DeferredRebuild, match="requires_offline_bake_support"):
        grade_time_needs("#!/bin/bash\napt-get -y install curl\n")
    with pytest.raises(DeferredRebuild, match="requires_offline_bake_support"):
        grade_time_needs("#!/bin/bash\napt install -y jq\n")
    # An apt statement without an install stays parseable.
    update = "#!/bin/bash\napt-get update && pip3 install --break-system-packages pytest==8.4.1\n"
    assert grade_time_needs(update).apt_packages == frozenset()


def test_grade_time_needs_reads_home_prefixed_uvx_and_one_line_guards():
    home = "#!/bin/bash\n$HOME/.local/bin/uvx -p 3.13 -w pytest==8.4.1 pytest /tests/test_outputs.py -q\n"
    assert grade_time_needs(home).uvx_specs == ("-p 3.13 -w pytest==8.4.1",)
    one_line = (
        "#!/bin/bash\n"
        "if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh; fi\n"
        "apt-get update\n"
        "apt-get install -y curl\n"
        "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh\n"
        "uvx -p 3.13 -w pytest==8.4.1 pytest /tests/test_outputs.py -q\n"
    )
    needs = grade_time_needs(one_line)
    assert needs.apt_packages == frozenset({"curl"})
    assert needs.installs_uv is True
    assert needs.uvx_specs == ("-p 3.13 -w pytest==8.4.1",)


def test_cohort_bakes_share_one_uvx_build_per_base():
    with_numpy = _UVX_TEST_SH.replace("  -w pytest==8.4.1 \\\n", "  -w pytest==8.4.1 \\\n  -w numpy==2.3.2 \\\n")
    ubuntu = "ubuntu:24.04@x"
    slim = "python:3.13-slim-bookworm@x"
    warm = '"$HOME/.local/bin/uvx" -p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 pytest --version'
    heavy_warm = (
        '"$HOME/.local/bin/uvx" -p 3.13 -w pytest==8.4.1 -w numpy==2.3.2 -w pytest-json-ctrf==0.3.5 pytest --version'
    )
    bakes = cohort_offline_bakes(
        [
            VerifierBakeInput("a", ubuntu, grade_time_needs(_UVX_TEST_SH), uvx_warm_batch=(warm,)),
            VerifierBakeInput("b", ubuntu, grade_time_needs(with_numpy), uvx_warm_batch=(warm, heavy_warm)),
            VerifierBakeInput("c", slim, grade_time_needs(_UVX_TEST_SH), uvx_warm_batch=(warm,)),
        ]
    )
    # Tasks a and b share the ubuntu union build; task c builds from its own base.
    assert bakes[ubuntu].commands != bakes[slim].commands
    commands = bakes[ubuntu].commands
    apt = next(command for command in commands if "apt-get install" in command)
    assert {"curl", "ca-certificates"} <= set(shlex.split(apt))
    assert UV_INSTALL_COMMAND in commands
    # Few warms ride the shared bake in one chained RUN: hardlinks keep the
    # interpreter stored once instead of one image layer per warm.
    warm_run = next(command for command in commands if "uvx" in command)
    assert warm in warm_run and heavy_warm in warm_run
    assert warm_run.endswith("pytest --version")
    assert not bakes[ubuntu].uvx_batches and not bakes[ubuntu].task_batches


def test_uvx_warms_split_into_batch_images_when_the_shared_bake_would_bloat():
    """A base with many warm environments splits them; each task rides its batch."""
    ubuntu = "ubuntu:24.04@x"
    inputs = []
    for index in range(24):
        spec = f"-p 3.13 -w pytest==8.4.1 -w tool{index}==1.0.0 -w pytest-json-ctrf==0.3.5"
        warm = f'"$HOME/.local/bin/uvx" {spec} pytest --version'
        inputs.append(VerifierBakeInput(f"task{index}", ubuntu, grade_time_needs(_UVX_TEST_SH), uvx_warm_batch=(warm,)))
    first_task = inputs[0]
    apt_needs = grade_time_needs(_UVX_TEST_SH.replace("install -y curl", "install -y curl libpq-dev"))
    inputs[0] = VerifierBakeInput(first_task.task_id, ubuntu, apt_needs, uvx_warm_batch=first_task.uvx_warm_batch)
    torch_warm = (
        '"$HOME/.local/bin/uvx" -p 3.11 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 '
        "-w numpy==1.26.4 --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match "
        "-w torch==2.2.0 pytest --version"
    )
    inputs.append(VerifierBakeInput("torch_task", ubuntu, grade_time_needs(_UVX_TEST_SH), uvx_warm_batch=(torch_warm,)))
    bakes = cohort_offline_bakes(inputs)
    bake = bakes[ubuntu]
    assert not any("uvx" in command for command in bake.commands)
    # The torch batch rides alone; the remaining 24 warms pack into one batch.
    assert len(bake.uvx_batches) == 2
    torch_key = next(key for key in bake.uvx_batches if any("torch" in warm for warm in key))
    light_key = next(key for key in bake.uvx_batches if not any("torch" in warm for warm in key))
    torch_commands = bake.uvx_batches[torch_key]
    light_commands = bake.uvx_batches[light_key]
    assert light_commands[2].count("uvx") == 24 and "torch" not in light_commands[2]
    assert torch_commands[2] == torch_warm
    assert bake.task_batches["torch_task"] == torch_key
    for index in range(24):
        assert bake.task_batches[f"task{index}"] == light_key
    # Every batch image carries its riders' grade-time apt plus the uv bootstrap.
    assert "libpq-dev" in light_commands[0] and "libpq-dev" not in torch_commands[0]
    assert UV_INSTALL_COMMAND in light_commands


def test_cohort_bakes_merge_pip_packages_per_base_interpreter():
    pip_only = (
        "#!/bin/bash\npip3 install --break-system-packages pytest pytest-json-ctrf\n"
        "python3 -m pytest /tests/test_outputs.py -rA\n"
    )
    ubuntu = "ubuntu:24.04@x"
    bakes = cohort_offline_bakes(
        [
            VerifierBakeInput("apt", ubuntu, grade_time_needs(_UBUNTU_DEP_TEST_SH)),
            VerifierBakeInput("pip", ubuntu, grade_time_needs(pip_only)),
        ]
    )
    commands = bakes[ubuntu].commands
    pip_command = next(command for command in commands if "pip3 install" in command)
    for package in ("pytest==8.4.1", "pytest-json-ctrf==0.3.5", "numpy==2.2.6"):
        assert package in pip_command
    apt_command = next(command for command in commands if "apt-get install" in command)
    assert "python3-pip" in apt_command


def test_conflicting_pins_on_one_base_defer():
    """Two pins for one package on a base cannot share the union build."""
    with pytest.raises(DeferredRebuild, match="requires_conflict_free_verifier_packages:pytest"):
        cohort_offline_bakes(
            [
                VerifierBakeInput("a", "ubuntu:24.04@x", grade_time_needs(_UBUNTU_DEP_TEST_SH)),
                VerifierBakeInput(
                    "b",
                    "ubuntu:24.04@x",
                    grade_time_needs("#!/bin/bash\npip3 install --break-system-packages pytest==8.3.4\n"),
                ),
            ]
        )


def _write_cohort(tmp_path: Path, tasks: dict[str, bytes]) -> Path:
    """One cohort parquet of native task tars, keyed by task path."""
    schema = pa.schema([("path", pa.string()), ("source", pa.string()), ("task_binary", pa.binary())])
    cohort = tmp_path / "cohort.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [{"path": path, "source": path, "task_binary": payload} for path, payload in tasks.items()], schema=schema
        ),
        cohort,
    )
    return cohort


_COHORT_MEMBERS = {
    "environment/Dockerfile": b"FROM ubuntu:24.04\nWORKDIR /app\n",
    "instruction.md": b"Solve the task.\n",
    "tests/test_outputs.py": b"def test_placeholder():\n    assert True\n",
    "task.toml": b'[task]\nid = "fixture"\n\n[environment]\nworkdir = "/app"\n',
}


def test_a_pin_conflict_defers_one_task_and_keeps_the_other(tmp_path):
    """A pin conflict defers only the conflicting task; its base's other tasks still rebuild."""
    conflict = dict(_COHORT_MEMBERS)
    conflict["tests/test.sh"] = (
        b"#!/bin/bash\npip3 install --break-system-packages pytest==8.3.4\n"
        b"python3 -m pytest /tests/test_outputs.py -rA\n"
    )
    healthy = dict(_COHORT_MEMBERS)
    healthy["tests/test.sh"] = (
        b"#!/bin/bash\npip3 install --break-system-packages pytest==8.4.1\n"
        b"python3 -m pytest /tests/test_outputs.py -rA\n"
    )
    cohort = _write_cohort(
        tmp_path,
        {"conflict": native_task_bytes(conflict), "healthy": native_task_bytes(healthy)},
    )
    outcome = _rebuild_cohort(cohort, set())
    deferred = [row for row in outcome.evidence if row.status == DEFERRED]
    rebuilt = [row for row in outcome.evidence if row.status == REBUILT]
    assert len(deferred) == 1 and len(rebuilt) == 1
    assert deferred[0].reason is not None
    assert "requires_conflict_free_verifier_packages:pytest" in deferred[0].reason


def test_a_recipe_without_a_base_defers_instead_of_aborting_the_cohort(tmp_path):
    members = {**_COHORT_MEMBERS, "tests/test.sh": b"", "environment/Dockerfile": b"WORKDIR /app\n"}
    outcome = _rebuild_cohort(_write_cohort(tmp_path, {"no_from": native_task_bytes(members)}), set())
    (row,) = outcome.evidence
    assert row.status == DEFERRED and row.reason == "requires_multistage_support"


def test_a_ctrf_grader_bakes_the_plugin_into_the_interpreter():
    """A --ctrf grader with no declared install still gets the pinned CTRF plugin."""
    slim = "python:3.12-slim-bookworm@x"
    test_sh = "#!/bin/bash\npython3 -m pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA\n"
    needs = grade_time_needs(test_sh)
    assert needs.inferred_packages == frozenset({"pytest-json-ctrf==0.3.5"})
    bakes = cohort_offline_bakes([VerifierBakeInput("ctrf", slim, needs)])
    pip_command = next(command for command in bakes[slim].commands if "pip install" in command)
    assert "pytest-json-ctrf==0.3.5" in pip_command
    # A grader whose tests import pytest gets both pins in the interpreter install.
    imported = GradeTimeNeeds(
        needs.apt_packages,
        needs.installs_uv,
        needs.pip_commands,
        needs.uvx_specs,
        frozenset({"pytest==8.4.1"}),
        needs.inferred_packages,
        needs.targets_verifier_python,
    )
    both = cohort_offline_bakes([VerifierBakeInput("ctrf", slim, imported)])[slim].commands
    merged = next(command for command in both if "pip install" in command)
    assert "pytest==8.4.1" in merged and "pytest-json-ctrf==0.3.5" in merged


def test_a_tb2_grader_needing_only_pytest_gets_a_separate_environment():
    needs = grade_time_needs("#!/bin/bash\n/opt/verifier/bin/python -m pytest /tests/test_outputs.py -rA\n")
    needs = GradeTimeNeeds(
        needs.apt_packages,
        needs.installs_uv,
        needs.pip_commands,
        needs.uvx_specs,
        frozenset({"pytest==8.4.1"}),
        needs.inferred_packages,
        needs.targets_verifier_python,
    )
    bakes = cohort_offline_bakes([VerifierBakeInput("tb2", TB2_BASE + "x", needs)])
    bake = bakes[TB2_BASE + "x"]
    venv = bake.task_venvs["tb2"]
    assert venv.python != venv.base_python
    assert venv.packages == ("pytest-json-ctrf==0.3.5", "pytest==8.4.1")


def test_tb2_system_graders_get_a_distro_python():
    """The tb2 base ships no distro python, so the bake installs one for /usr/bin/python3 graders."""
    grade = (
        "#!/bin/bash\n"
        "PYTHON=/usr/bin/python3\n"
        'if ! "$PYTHON" -c "import pytest" >/dev/null 2>&1; then exit 1; fi\n'
        '"$PYTHON" -m pip install numpy --break-system-packages\n'
        '"$PYTHON" -m pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA\n'
    )
    base = TB2_BASE + "x"
    managed = grade_time_needs("#!/bin/bash\npython3 -m pytest --ctrf /logs/verifier/ctrf.json\n")
    bakes = cohort_offline_bakes(
        [VerifierBakeInput("distro", base, grade_time_needs(grade)), VerifierBakeInput("managed", base, managed)]
    )
    bake = bakes[base]
    distro = bake.distro_layers["distro"]
    assert "numpy==2.2.6" in distro.venv.packages
    assert _task_bake(bake, "distro").commands == (*bake.commands, *distro.commands)
    assert _task_bake(bake, "managed").commands == bake.commands
    assert "distro" not in bake.task_venvs and "managed" not in bake.distro_layers


@pytest.mark.parametrize("interpreter", ["python3", "/usr/bin/python3.12", "/opt/verifier/bin/python"])
def test_tb2_wrapper_selects_the_baked_python_for_the_grader(tmp_path, interpreter):
    from_image = f"{TB2_BASE}sha256:{'0' * 64}"
    grade = f"#!/bin/bash\n{interpreter} -m pytest /tests/test_outputs.py\n"
    bake = cohort_offline_bakes([VerifierBakeInput("fixture", from_image, grade_time_needs(grade))])[from_image]
    task_bake = _task_bake(bake, "fixture")
    selected = task_bake.verifier_venv or task_bake.distro_venv
    assert selected is not None
    archive = unpack(native_task(f"FROM {from_image}\nWORKDIR /app\n"))
    archive["tests/test.sh"] = grade.encode()
    rebuilt = rebuild_task(native_task_bytes(archive))
    spec = lowered_task_spec(
        "fixture",
        rebuilt.task_binary,
        offline_bake=task_bake.commands,
        verifier_venv=task_bake.verifier_venv,
        distro_venv=task_bake.distro_venv,
    )
    bin_dir = tmp_path / "grader" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").write_text('#!/bin/bash\necho grader-python\nprintf "%s\\n" "$PYTEST_ADDOPTS"\n')
    (bin_dir / "python").chmod(0o755)
    (bin_dir / "python3").symlink_to("python")
    staged = {
        file.path: file.data.replace(selected.prefix.encode(), str(bin_dir.parent).encode())
        for file in resource_files(spec.task.resources.verifier, "/tests")
    }
    result, logs, stdout = run_wrapper(
        staged, staged[f"/tests/{TEST_SOURCE_PATH}"].decode(), tmp_path, tmp_path / "agent"
    )

    assert result == 0
    assert stdout.splitlines() == ["grader-python", f"--ctrf {logs / 'ctrf.json'}"]
    assert not (tmp_path / "python3-ran").exists()


def test_cohort_bakes_pin_tb2_torch_to_the_cpu_wheel():
    torch_test = (
        "#!/bin/bash\nuv pip install --python /opt/verifier/bin/python torch==2.5.1\n"
        'PYTHON=/opt/verifier/bin/python\n"$PYTHON" -m pytest --ctrf /logs/verifier/ctrf.json '
        "/tests/test_outputs.py -rA\n"
    )
    bakes = cohort_offline_bakes(
        [VerifierBakeInput("torch", "aweaiteam/calibforge:tb2-verifier-base-v1@x", grade_time_needs(torch_test))]
    )
    (venv,) = bakes["aweaiteam/calibforge:tb2-verifier-base-v1@x"].dedicated.values()
    assert venv.packages == ("pytest-json-ctrf==0.3.5", "pytest==8.4.1", "torch==2.5.1+cpu")
    install_args = shlex.split(venv.install.rsplit("&&", 1)[-1])
    assert "--extra-index-url" not in install_args
    (torch_wheel,) = [arg for arg in install_args if arg.startswith("torch @ ")]
    assert "torch-2.5.1%2Bcpu-cp313-cp313-linux_x86_64.whl#sha256=" in torch_wheel


def test_the_scipy_grader_bakes_its_subprocess_dependencies(tmp_path):
    task_id = "contrastive_solver/data-science_20260606_153537_002"
    from_image = f"{TB2_BASE}sha256:{'0' * 64}"
    raw = native_task(f"FROM {from_image}\nWORKDIR /app\n")
    outcome = _rebuild_cohort(_write_cohort(tmp_path, {task_id: raw, "fixture": raw}), set())
    requirements = {
        row["path"]: json.loads(row[LOWERED_TASK_SPEC_COLUMN])["task"]["environment_requirements"]
        for row in outcome.lowered
    }
    scipy_grader, shared_grader = (requirements[task] for task in (task_id, "fixture"))
    for spec, expected in ((scipy_grader, {"numpy==2.2.6", "scipy==1.15.3"}), (shared_grader, set())):
        dockerfile = base64.b64decode(spec["docker_build"]["files"][0]["source"]["content_base64"]).decode()
        command = next(line for line in dockerfile.splitlines() if "uv pip install --python" in line)
        dependencies = {word for word in shlex.split(command) if word.startswith(("numpy==", "scipy=="))}
        assert dependencies == expected
    assert scipy_grader["setup_commands"] == shared_grader["setup_commands"]
