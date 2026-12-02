# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The rebuild lowers native tasks onto the fixed bases with setup-at-start."""

import gzip
import io
import json
import subprocess
import tarfile

import pytest

pytest.importorskip("harbor_config", reason="Requires the isolated vendor/harbor runtime")

from taskcompendium.models import CommandSemantics, FileReward, RewardFileFormat
from taskcompendium.runtime.staging import resource_files

from experiments.post_training.task_curation.calibforge_fixtures import SETUP_ROOT
from experiments.post_training.task_curation.calibforge_rebuild import (
    REPAIR_IMPORTER_REVISION,
    SOURCE_TEST_SH,
    VERIFIER_RECEIPT_PATH,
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


def test_the_verifier_wrapper_preserves_the_archive_verifier_and_adds_the_receipt():
    """The archive's verifier runs unchanged behind a wrapper that reports a structured receipt."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    contents = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    # The archive's own script is staged unmodified beside the wrapper.
    assert contents[f"/tests/{SOURCE_TEST_SH}"] == b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n"
    wrapper = contents["/tests/test.sh"].decode()
    # The wrapper runs the archive script, preserves its exit status, and writes the
    # receipt the qualification bar reads: reward from the numeric file, executed
    # tests from the CTRF report when it exists.
    assert f'bash "$(dirname "$0")/{SOURCE_TEST_SH}"' in wrapper
    assert 'exit "$status"' in wrapper
    assert VERIFIER_RECEIPT_PATH in wrapper
    assert "/logs/verifier/reward.txt" in wrapper
    assert "/logs/verifier/ctrf.json" in wrapper


def test_the_wrapper_receipt_reports_the_ctrf_executed_test_count(tmp_path):
    """The wrapper's receipt logic reads the CTRF summary: present reports its tests, absent reports zero."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = resource_files(spec.task.resources.verifier, "/tests")
    wrapper = next(file.data.decode() for file in staged if file.path == "/tests/test.sh")
    # Extract the embedded receipt parser and run it against both CTRF shapes.
    parser = wrapper.split("total=$(python3 - \"$total\" <<'PYEOF'\n", 1)[1].split("\nPYEOF", 1)[0]
    write = tmp_path / "ctrf.json"
    write.write_text(json.dumps({"results": {"summary": {"tests": 8, "passed": 0, "failed": 8}}}))
    module = tmp_path / "reader.py"
    module.write_text(
        parser.replace('with open("/logs/verifier/ctrf.json") as handle', f'with open("{write}") as handle')
    )
    counted = subprocess.run(["python3", str(module), "0"], capture_output=True, text=True, timeout=60)
    assert counted.stdout.strip() == "8"
    write.write_text(json.dumps({"results": {"summary": {"tests": "not-a-number"}}}))
    counted = subprocess.run(["python3", str(module), "5"], capture_output=True, text=True, timeout=60)
    assert counted.stdout.strip() == "5"


def test_the_receipt_contract_declares_the_structured_file_first():
    """Qualification reads the executed-test count from the receipt; the numeric file stays the fallback."""
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    reward = spec.task.grader.reward
    assert isinstance(reward, FileReward)
    assert [file.format for file in reward.files] == [RewardFileFormat.JSON_METRICS, RewardFileFormat.NUMBER]


def test_the_wrapper_runs_its_verifier_and_writes_the_receipt(tmp_path):
    """Executing the generated wrapper: exit status propagates, the receipt carries reward and CTRF total.

    The wrapper writes to the container's /logs/verifier; the test rewrites that prefix to a
    temporary directory and runs the generated script unchanged otherwise, against a stub
    verifier that reports one passing case and exits nonzero, as a real verifier does on an
    untouched workspace.
    """
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    staged = {file.path: file.data for file in resource_files(spec.task.resources.verifier, "/tests")}
    logs = tmp_path / "logs"
    logs.mkdir()
    wrapper = staged["/tests/test.sh"].decode().replace("/logs/verifier", str(logs))
    (tmp_path / "test.sh").write_text(wrapper)
    stub = (
        "#!/bin/bash\n"
        f"echo 0 > {logs}/reward.txt\n"
        f'printf \'{{"results": {{"summary": {{"tests": 8}}}}}}\' > {logs}/ctrf.json\n'
        "exit 7\n"
    )
    (tmp_path / SOURCE_TEST_SH).write_text(stub)
    # The wrapper's exit status is the archive script's, not the receipt write's.
    run = subprocess.run(["bash", str(tmp_path / "test.sh")], capture_output=True, text=True, timeout=120)
    assert run.returncode == 7
    receipt = json.loads((logs / "reward.json").read_text())
    assert receipt == {"reward": 0, "total": 8}


def test_repaired_spec_marks_importer_revision_three():
    """The lowered spec declares the repair revision, so v2 rows cannot pass as v1 rows.

    Reads the revision from the module: the regression this guards is a lowering that
    re-ships the native revision and silently mixes the cohorts.
    """
    rebuilt = rebuild_task(native_task("FROM ubuntu:24.04\nWORKDIR /app\n"))
    spec = lowered_task_spec("fixture", rebuilt.task_binary)
    assert spec.task.source.importer_revision == REPAIR_IMPORTER_REVISION
