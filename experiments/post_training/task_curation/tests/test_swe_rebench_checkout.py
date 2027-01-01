# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for base-only SWE-rebench solver checkouts and fail-closed sealed lowering."""

import base64
import hashlib
import json
import os
import shlex
import subprocess
import tomllib
import zlib
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.execution.lazy import run
from pydantic import ValidationError
from taskcompendium.models import AgentMachine, ScriptGrader, TaskSpec
from taskcompendium.pipeline.source_processing import SourceProcessingMode
from taskcompendium.runtime import shared_pytest, shared_source

from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.datasets.swe_rebench_v2 import (
    checkout,
    grader_repair,
    grader_warmup,
    offline_oracle_wave,
    rebuild_release,
    repair_release,
    sealed,
)
from experiments.post_training.task_curation.tests.swe_rebench_fixtures import (
    BASE,
    PROJECT_NAME,
    PROJECT_URL,
    legacy_setup_command,
)

# The fixture's native test command, which leaves a marker when the grader warm-up runs it.
WARMUP_MARKER_COMMAND = '[ -z "${WARMUP_MARKER:-}" ] || touch "$WARMUP_MARKER"'
# Simulate the grader user and deadline in the fixture shell. The workspace copy still runs the
# real test command, while user-level cleanup stays inside the fixture directory.
GRADER_COMMAND_STUBS = (
    'setpriv() { while [ "${1#--}" != "$1" ]; do shift; done; "$@"; }\n'
    'timeout() { shift 3; "$@"; }\n'
    "chown() { :; }\n"
    "pkill() { :; }\n"
    "find() { :; }\n"
    "export -f setpriv timeout\n"
)
IMAGE = "cr.hf.co/open-athena/swe-rebench-go@sha256:" + "1" * 64


@dataclass(frozen=True)
class UpstreamFixture:
    repo: Path
    base: str
    tree: str
    future_commit: str
    future_tree: str
    fixed_blob: str
    reference_bytes: bytes
    env_base: dict[str, str]


def _git(*args: str, cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _source_input(test_command: str, test_env: str = "") -> str:
    native_test = (
        f"#!/bin/bash\nTEST_FILES=(t)\n{test_env}"
        f"IFS= read -r -d '' HARBOR_TEST_CMD <<'HARBOR_TEST_CMD_EOF'\n{test_command}\nHARBOR_TEST_CMD_EOF\n"
    )
    source_input = {"contract": {"grader_uid": 10002}, "tests": {"test.sh": native_test.encode().hex()}}
    return base64.b64encode(zlib.compress(json.dumps(source_input).encode())).decode()


def _pinned_source_input(controller: bytes, shared: bytes) -> str:
    """A shared-source setup payload whose contract pins the two controller hashes."""
    native_test = (
        f"#!/bin/bash\nIFS= read -r -d '' HARBOR_TEST_CMD <<'HARBOR_TEST_CMD_EOF'\n{WARMUP_MARKER_COMMAND}\n"
        f"HARBOR_TEST_CMD_EOF\n"
    )
    source_input = {
        "contract": {
            "grader_uid": 10002,
            "harness_sha256": hashlib.sha256(controller).hexdigest(),
            "native": {"shared_controller_sha256": hashlib.sha256(shared).hexdigest()},
        },
        "tests": {"test.sh": native_test.encode().hex()},
    }
    return base64.b64encode(zlib.compress(json.dumps(source_input).encode())).decode()


def _archived_task(base: str, *, setup_command: str | None = None) -> dict:
    setup = legacy_setup_command(base) if setup_command is None else setup_command
    manifest = (
        'version = "1.0"\n\n'
        '[agent]\ntimeout_sec = 3000.0\nuser = "10001"\n\n'
        "[verifier]\ntimeout_sec = 2400.0\n\n"
        '[environment]\ncpus = 4\nmemory_mb = 8192\nstorage_mb = 10240\nworkdir = "/testbed"\n\n'
        "[environment.setup]\n"
        f"command = {json.dumps(setup)}\n"
        "timeout_sec = 3600.0\n"
    )
    verifier = [
        {
            "path": "task.toml",
            "source": {"kind": "inline_file", "content_base64": base64.b64encode(manifest.encode()).decode()},
        },
        {
            "path": "instruction.md",
            "source": {"kind": "inline_file", "content_base64": base64.b64encode(b"Fix day5.\n").decode()},
        },
        {
            "path": "environment/Dockerfile",
            "source": {
                "kind": "inline_file",
                "content_base64": base64.b64encode(f"FROM {IMAGE}\nWORKDIR /testbed\n".encode()).decode(),
            },
        },
        {
            "path": "tests/test.sh",
            "source": {
                "kind": "inline_file",
                "content_base64": base64.b64encode(b"#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n").decode(),
            },
        },
        {
            "path": grader_warmup.SOURCE_INPUT,
            "source": {"kind": "inline_file", "content_base64": _source_input(WARMUP_MARKER_COMMAND)},
        },
    ]
    return {
        "id": "swe-rebench-v2-1-repaired-fixture",
        "context": {"events": [{"type": "message", "role": "user", "content": "Fix day5."}]},
        "source": {"dataset": "fixture", "revision": "1", "row": "0", "importer_revision": "1"},
        "answer_type": "workspace_state",
        "answer_format": {"kind": "plain_text"},
        "environment_requirements": {"setup_commands": [setup]},
        "resources": {"verifier": verifier},
        "grader": {"kind": "none", "reason": "native harness"},
        "tags": ["harbor"],
    }


def _controller_task(base: str, controller: bytes, shared: bytes) -> dict:
    """An archived task whose package ships a shared-source controller and pins both hashes."""
    repaired = repair_release.repaired_row(_release_row(_archived_task(base)))
    task = json.loads(repaired["task_spec"])
    verifier = task["resources"]["verifier"]
    for name, content in ((grader_repair.CONTROLLER, controller), (grader_repair.SHARED_CONTROLLER, shared)):
        verifier.append(
            {"path": name, "source": {"kind": "inline_file", "content_base64": base64.b64encode(content).decode()}}
        )
    (source_input,) = (entry for entry in verifier if entry["path"] == grader_warmup.SOURCE_INPUT)
    source_input["source"]["content_base64"] = _pinned_source_input(controller, shared)
    return task


def _release_row(task: dict) -> dict:
    encoded = json.dumps(task)
    return {"path": "fixture", "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


@pytest.fixture
def upstream_fixture(tmp_path: Path) -> UpstreamFixture:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git("init", "-q", cwd=upstream)
    _git("config", "user.name", "Fixture", cwd=upstream)
    _git("config", "user.email", "fixture@example.org", cwd=upstream)
    _git("commit", "--allow-empty", "-qm", "release", cwd=upstream)
    _git("tag", "-a", "v1.0", "-m", "release v1.0", cwd=upstream)
    (upstream / "README.md").write_text("base\n")
    (upstream / "run.sh").write_text("#!/bin/sh\necho ok\n")
    (upstream / "run.sh").chmod(0o755)
    (upstream / "link").symlink_to("README.md")
    _git("add", ".", cwd=upstream)
    _git("commit", "-qm", "base", cwd=upstream)
    base = _git("rev-parse", "HEAD", cwd=upstream)
    tree = _git("rev-parse", "HEAD^{tree}", cwd=upstream)

    # Add an 889-byte reference implementation file after the base commit.
    day5 = upstream / "day5"
    day5.mkdir()
    reference_bytes = b"package day5\n// reference fix\n" + b"x" * 858 + b"\n"
    assert len(reference_bytes) == 889
    (day5 / "problem.go").write_bytes(reference_bytes)
    _git("add", ".", cwd=upstream)
    _git("commit", "-qm", "PR #10 reference fix", cwd=upstream)
    future_commit = _git("rev-parse", "HEAD", cwd=upstream)
    future_tree = _git("rev-parse", "HEAD^{tree}", cwd=upstream)
    fixed_blob = _git("rev-parse", "HEAD:day5/problem.go", cwd=upstream)
    _git("tag", "v2.0-later", cwd=upstream)

    env_base = {
        **os.environ,
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.{upstream.as_uri()}.insteadOf",
        "GIT_CONFIG_VALUE_0": PROJECT_URL,
    }
    return UpstreamFixture(
        repo=upstream,
        base=base,
        tree=tree,
        future_commit=future_commit,
        future_tree=future_tree,
        fixed_blob=fixed_blob,
        reference_bytes=reference_bytes,
        env_base=env_base,
    )


def test_invalid_task_prevents_release_publication(tmp_path, monkeypatch):
    task = _archived_task("a" * 40)
    source = tmp_path / "source.parquet"
    destination = tmp_path / "release.parquet"
    rows = [_release_row(task), _release_row({**task, "answer_type": "unknown"})]
    pq.write_table(pa.Table.from_pylist(rows), source)
    monkeypatch.setattr(repair_release, "SOURCE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())

    with pytest.raises(ValidationError, match="answer_type"):
        repair_release.repair_release(source, destination)

    assert not destination.exists()


def test_repaired_row_updates_manifest_and_checksum(upstream_fixture: UpstreamFixture):
    task = _archived_task(upstream_fixture.base)
    row = repair_release.repaired_row(_release_row(task))
    assert hashlib.sha256(row["task_spec"].encode()).hexdigest() == row["task_sha256"]
    repaired = json.loads(row["task_spec"])
    (command,) = repaired["environment_requirements"]["setup_commands"]
    manifest_res = next(r for r in repaired["resources"]["verifier"] if r["path"] == "task.toml")
    manifest = base64.b64decode(manifest_res["source"]["content_base64"]).decode()
    assert tomllib.loads(manifest)["environment"]["setup"]["command"] == command
    assert repaired["id"] == task["id"] and repaired["grader"] == task["grader"] and repaired["tags"] == task["tags"]


def test_repaired_setup_aborts_when_cleanup_fails(tmp_path, upstream_fixture: UpstreamFixture):
    task = _archived_task(upstream_fixture.base)
    row = repair_release.repaired_row(_release_row(task))
    (command,) = json.loads(row["task_spec"])["environment_requirements"]["setup_commands"]
    repaired_checkout = tmp_path / "repaired"
    repaired_cmd = command.replace("/testbed", '"$CHECKOUT"')
    env = {**upstream_fixture.env_base, "CHECKOUT": str(repaired_checkout)}

    _git("clone", "-q", upstream_fixture.repo.as_uri(), str(repaired_checkout), cwd=tmp_path)
    fake_rm = tmp_path / "rm"
    fake_rm.write_text("#!/bin/sh\nexit 1\n")
    fake_rm.chmod(0o755)
    failed = subprocess.run(["sh", "-c", repaired_cmd], env={**env, "PATH": f"{tmp_path}:{env['PATH']}"})
    assert failed.returncode != 0
    assert _git("rev-parse", "HEAD", cwd=repaired_checkout) == upstream_fixture.future_commit


def test_repaired_setup_blocks_reference_fix_and_preserves_base_ancestry(tmp_path, upstream_fixture: UpstreamFixture):
    task = _archived_task(upstream_fixture.base)
    row = repair_release.repaired_row(_release_row(task))
    (command,) = json.loads(row["task_spec"])["environment_requirements"]["setup_commands"]
    repaired_checkout = tmp_path / "repaired"
    repaired_cmd = command.replace("/testbed", '"$CHECKOUT"')
    subprocess.run(
        ["sh", "-c", repaired_cmd],
        env={**upstream_fixture.env_base, "CHECKOUT": str(repaired_checkout)},
        check=True,
    )

    assert _git("rev-parse", "HEAD", cwd=repaired_checkout) == upstream_fixture.base
    assert _git("write-tree", cwd=repaired_checkout) == upstream_fixture.tree
    assert not (repaired_checkout / "day5" / "problem.go").exists()
    assert (repaired_checkout / "link").is_symlink()
    # Non-root solver agents (e.g. UID 10001) need write access to workspace files and .git without dirtying file modes.
    for path in (repaired_checkout, repaired_checkout / ".git", repaired_checkout / "README.md"):
        assert path.stat().st_mode & 0o002, f"Expected world-writable mode on {path}"
    assert not ((repaired_checkout / "README.md").stat().st_mode & 0o111)
    assert (repaired_checkout / "run.sh").stat().st_mode & 0o113 == 0o113
    assert _git("status", "--porcelain", cwd=repaired_checkout) == ""
    assert _git("remote", cwd=repaired_checkout) == ""
    assert _git("stash", "list", cwd=repaired_checkout) == ""
    assert _git("tag", cwd=repaired_checkout) == "v1.0"
    assert _git("describe", "--tags", cwd=repaired_checkout) == _git(
        "describe", "--tags", upstream_fixture.base, cwd=upstream_fixture.repo
    )
    assert _git("rev-list", "--all", "--reflog", f"^{upstream_fixture.base}", cwd=repaired_checkout) == ""
    assert upstream_fixture.future_commit not in _git("log", "--all", "--format=%H", cwd=repaired_checkout).splitlines()
    for obj in (upstream_fixture.future_commit, upstream_fixture.future_tree, upstream_fixture.fixed_blob):
        assert subprocess.run(["git", "cat-file", "-e", obj], cwd=repaired_checkout).returncode != 0

    (repaired_checkout / "README.md").write_text("solver edit\n")
    assert _git("diff", "--name-only", cwd=repaired_checkout) == "README.md"


def test_lowered_base_only_wrapper_preserves_checkout_and_warms_grader(tmp_path, upstream_fixture: UpstreamFixture):
    row = repair_release.repaired_row(_release_row(_archived_task(upstream_fixture.base)))
    lowered = sealed.sealed_task(row["task_spec"]).task
    (checkout_cmd,) = (cmd for cmd in lowered.environment_requirements.setup_commands if "git fetch" in cmd)

    repaired_checkout = tmp_path / "lowered-checkout"
    marker = tmp_path / "warmup-ran"
    subprocess.run(
        ["bash", "-c", GRADER_COMMAND_STUBS + checkout_cmd.replace("/testbed", '"$CHECKOUT"')],
        env={**upstream_fixture.env_base, "CHECKOUT": str(repaired_checkout), "WARMUP_MARKER": str(marker)},
        check=True,
    )
    assert marker.exists()
    assert _git("rev-parse", "HEAD", cwd=repaired_checkout) == upstream_fixture.base
    assert not (repaired_checkout / "day5" / "problem.go").exists()
    assert _git("rev-list", "--all", "--reflog", f"^{upstream_fixture.base}", cwd=repaired_checkout) == ""
    for obj in (upstream_fixture.future_commit, upstream_fixture.future_tree, upstream_fixture.fixed_blob):
        assert subprocess.run(["git", "cat-file", "-e", obj], cwd=repaired_checkout).returncode != 0


def test_sealed_task_rejects_a_wrapper_built_before_the_repair():
    legacy_wrapper = _archived_task(BASE)
    with pytest.raises(ValueError, match="still contains a git clone targeting /testbed"):
        sealed.sealed_task(json.dumps(legacy_wrapper))


def test_sealed_task_records_only_the_grader_warmup_change():
    repaired_row = repair_release.repaired_row(_release_row(_archived_task(BASE)))
    item = sealed.sealed_task(repaired_row["task_spec"])
    released = json.loads(repaired_row["task_spec"])["environment_requirements"]["setup_commands"][0]
    (warmup,) = item.changes
    assert warmup.original == released
    assert warmup.replacement == item.task.environment_requirements.setup_commands[-1]
    assert checkout.base_only_repository(warmup.replacement) == PROJECT_NAME


def test_december_release_exports_only_base_only_tasks_outside_eval_repositories(tmp_path, monkeypatch):
    base = "a" * 40
    kept = repair_release.repaired_row(_release_row(_archived_task(base)))
    eval_wrapper = _archived_task(base, setup_command=legacy_setup_command(base, "https://github.com/Django/django"))
    held_out = repair_release.repaired_row(_release_row({**eval_wrapper, "id": "eval-overlap"}))
    published = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist([kept, held_out]), published)
    (declared,) = sealed.sources()
    config = replace(declared.config, expected_rows=2)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.prebuilt.hf_hub_download", lambda **_kwargs: str(published)
    )
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "artifacts"))
    monkeypatch.setattr("rigging.filesystem.cluster_config.region_from_metadata", lambda: None)

    source = replace(declared, config=config)
    options = PipelineOptions(SourceProcessingMode.FULL, CampaignRuntime())
    artifact = run(sealed.import_sealed_release(source, options))[0]
    manifest = json.loads(Path(artifact.result.evidence["manifest"]).read_text())
    assert (manifest["input_rows"], manifest["converted_rows"], manifest["admitted_rows"]) == (2, 1, 1)
    assert manifest["rejections"] == {"eval_repo_overlap": 1}
    (normalized_path,) = (Path(artifact.result.outputs["normalize"])).glob("*.parquet")
    normalized = pq.read_table(normalized_path).to_pylist()
    assert normalized[1]["task_json"] is None
    assert normalized[1]["normalization_reason"] == "eval_repo_overlap"
    assert "swe-bench-verified" in normalized[1]["normalization_detail"]
    assert normalized[0]["normalization_changes"]
    (final_path,) = (Path(artifact.result.outputs["final"])).glob("*.parquet")
    (admitted,) = pq.read_table(final_path).to_pylist()
    task = TaskSpec.model_validate_json(admitted["task_json"])
    assert task.id == json.loads(kept["task_spec"])["id"]
    assert isinstance(task.grader, ScriptGrader)
    assert (task.grader.placement, task.grader.argv) == (AgentMachine(), ("bash", "/tests/test.sh"))
    assert checkout.base_only_repository(task.environment_requirements.setup_commands[-1]) == PROJECT_NAME


def test_december_release_rejects_a_wrapper_with_a_different_archived_checkout():
    wrapper = _archived_task("a" * 40)
    wrapper["environment_requirements"]["setup_commands"] = [
        checkout.repaired_bash_setup(legacy_setup_command("a" * 40))
    ]
    with pytest.raises(ValueError, match="Archived setup differs"):
        sealed.sealed_task(json.dumps(wrapper))


@pytest.mark.parametrize(
    ("setup_command", "error_match"),
    [
        (
            shlex.join(["bash", "-c", f"git clone {PROJECT_URL} /testbed"]),
            "still contains a git clone targeting /testbed",
        ),
        (
            "bash -c 'unterminated",
            "No closing quotation",
        ),
        (
            shlex.join(
                [
                    "bash",
                    "-c",
                    shlex.split(checkout.repaired_bash_setup(legacy_setup_command(BASE)))[2]
                    + f"\ngit clone {PROJECT_URL} /tmp/extra",
                ]
            ),
            "still contains a git clone",
        ),
    ],
    ids=["unrecognized-testbed-clone", "malformed-shell-quoting", "secondary-target-repo-clone"],
)
def test_sealed_task_fails_closed_on_unsafe_setup(setup_command: str, error_match: str):
    wrapper = _archived_task(BASE, setup_command=setup_command)
    with pytest.raises(ValueError, match=error_match):
        sealed.sealed_task(json.dumps(wrapper))


def test_repaired_bash_setup_preserves_unrelated_fixture_clone():
    base = BASE
    args = shlex.split(legacy_setup_command(base))
    args[2] += "\n( git clone https://github.com/w3c/qt3tests.git test/assets/qt3tests ) || true"
    repaired_with_dep = checkout.repaired_bash_setup(shlex.join(args))
    assert "w3c/qt3tests.git" in repaired_with_dep
    assert (
        f"git fetch --no-write-fetch-head --no-recurse-submodules {PROJECT_URL} {BASE}:refs/heads/base"
        in repaired_with_dep
    )


def test_grader_warmup_runs_the_test_command_as_the_grader_in_a_workspace_copy(tmp_path, monkeypatch):
    workspace = tmp_path / "testbed"
    workspace.mkdir()
    (workspace / "source").write_text("base\n")
    report = tmp_path / "report"
    test_command = (
        f"""printf '%s|%s|%s|%s' "$HOME" "$(cat source)" "$TEST_ENV" 'quoted "$x"' > {report} && touch created"""
        """ && mkdir -p "$CARGO_HOME/registry" && (umask 077 && touch "$CARGO_HOME/registry/crate")"""
    )
    source_input = base64.b64decode(_source_input(test_command, "export TEST_ENV='a b'\n"))
    monkeypatch.setattr(grader_warmup, "TESTBED", str(workspace))
    script = GRADER_COMMAND_STUBS + grader_warmup.warmup_script(grader_warmup.native_grader_test(source_input))

    cargo_home = tmp_path / "cargo"
    cargo_home.mkdir()
    env = {**os.environ, "CARGO_HOME": str(cargo_home)}
    subprocess.run(["bash", "-c", "set -euo pipefail\n" + script], check=True, capture_output=True, env=env)

    assert report.read_text() == f'{grader_warmup.GRADER_HOME}|base|a b|quoted "$x"'
    assert sorted(p.name for p in workspace.iterdir()) == ["source"]
    assert (cargo_home / "config.toml").read_text() == "[net]\noffline = true\n"
    assert (cargo_home / "registry" / "crate").stat().st_mode & 0o777 == 0o666


def _controller_package(tmp_path: Path, controller: bytes, shared: bytes, *, pinned: bytes | None = None) -> Path:
    """A package directory carrying the shared-source controller and its setup payload."""
    package = tmp_path / "package"
    (package / grader_repair.CONTROLLER).parent.mkdir(parents=True)
    (package / grader_repair.CONTROLLER).write_bytes(controller)
    (package / grader_repair.SHARED_CONTROLLER).write_bytes(shared)
    (package / grader_repair.SOURCE_INPUT).parent.mkdir(parents=True)
    payload = {
        "contract": {
            "harness_sha256": hashlib.sha256(controller if pinned is None else pinned).hexdigest(),
            "native": {"shared_controller_sha256": hashlib.sha256(shared).hexdigest()},
        }
    }
    (package / grader_repair.SOURCE_INPUT).write_bytes(zlib.compress(json.dumps(payload).encode()))
    return package


def _contract_hashes(package: Path) -> tuple[str, str]:
    payload = json.loads(zlib.decompress((package / grader_repair.SOURCE_INPUT).read_bytes()))
    return payload["contract"]["harness_sha256"], payload["contract"]["native"]["shared_controller_sha256"]


def test_grader_repair_embeds_the_maintained_controller_and_rebinds_its_hashes(tmp_path):
    package = _controller_package(tmp_path, b"# published controller\n", b"# published shared controller\n")
    installed = Path(shared_source.__file__).read_bytes()
    installed_shared = Path(shared_pytest.__file__).read_bytes()

    grader_repair.repair_embedded_grader(package)

    assert (package / grader_repair.CONTROLLER).read_bytes() == installed
    assert (package / grader_repair.SHARED_CONTROLLER).read_bytes() == installed_shared
    assert _contract_hashes(package) == (
        hashlib.sha256(installed).hexdigest(),
        hashlib.sha256(installed_shared).hexdigest(),
    )
    assert grader_repair.repair_embedded_grader(package) == ()


def test_grader_repair_refuses_a_controller_that_differs_from_its_pin(tmp_path):
    package = _controller_package(tmp_path, b"# installed\n", b"# shared\n", pinned=b"# other\n")
    with pytest.raises(ValueError, match="differs from its contract"):
        grader_repair.repair_embedded_grader(package)


def test_grader_repair_leaves_a_package_without_a_controller_alone(tmp_path):
    package = tmp_path / "package"
    (package / grader_repair.SOURCE_INPUT).parent.mkdir(parents=True)
    source_input = package / grader_repair.SOURCE_INPUT
    source_input.write_bytes(zlib.compress(b'{"contract": {}}'))
    assert grader_repair.repair_embedded_grader(package) == ()
    assert json.loads(zlib.decompress(source_input.read_bytes())) == {"contract": {}}


def test_sealed_task_embeds_the_maintained_grader_and_grades_offline():
    published = b"# published controller\n"
    published_shared = b"# published shared controller\n"
    item = sealed.sealed_task(json.dumps(_controller_task(BASE, published, published_shared)))
    installed = Path(shared_source.__file__).read_bytes()
    installed_shared = Path(shared_pytest.__file__).read_bytes()

    harness, shared = item.changes[:2]
    assert (harness.original, harness.replacement) == (
        hashlib.sha256(published).hexdigest(),
        hashlib.sha256(installed).hexdigest(),
    )
    assert (shared.original, shared.replacement) == (
        hashlib.sha256(published_shared).hexdigest(),
        hashlib.sha256(installed_shared).hexdigest(),
    )
    lowered = item.task
    assert lowered.environment_requirements.offline_after_setup is True
    build = lowered.environment_requirements.docker_build
    assert build is not None
    files = {entry.path: base64.b64decode(entry.source.content_base64) for entry in build.files}
    assert files[grader_repair.CONTROLLER.removeprefix("environment/")] == installed
    assert files[grader_repair.SHARED_CONTROLLER.removeprefix("environment/")] == installed_shared
    (source_input,) = (entry for entry in lowered.resources.worker if entry.path == grader_warmup.SOURCE_INPUT)
    payload = json.loads(zlib.decompress(base64.b64decode(source_input.source.content_base64)))
    assert payload["contract"]["harness_sha256"] == hashlib.sha256(installed).hexdigest()
    assert payload["contract"]["native"]["shared_controller_sha256"] == hashlib.sha256(installed_shared).hexdigest()


@pytest.mark.parametrize("variant", list(offline_oracle_wave.Variant))
def test_offline_wave_uses_the_pinned_image_and_preserves_the_network_policy(variant):
    wrapper = _controller_task(BASE, b"# old\n", b"# shared\n")
    task = offline_oracle_wave.wave_task(json.dumps(wrapper), variant)
    environment = task.environment_requirements
    assert environment.docker_build is None
    assert environment.docker_image == IMAGE
    assert environment.offline_after_setup is (variant is offline_oracle_wave.Variant.REPAIRED)


def _wave_line(path: Path, task_id: str, variant: str, verdict: str, *, online: bool = False) -> None:
    row = {
        "task_id": task_id,
        "variant": variant,
        "online": online,
        "verdict": verdict,
        "reward": 1.0 if verdict == "pass" else 0.0,
        "exit_code": 0,
        "detail": "",
        "seconds": 1.0,
    }
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def test_offline_oracle_wave_report_attributes_failures(tmp_path):
    published = tmp_path / "published.jsonl"
    repaired = tmp_path / "repaired.jsonl"
    online = tmp_path / "online.jsonl"
    for task_id in ("passes", "overwritten", "internet", "broken"):
        _wave_line(repaired, task_id, "repaired", "pass" if task_id in ("passes", "overwritten") else "scored_zero")
        _wave_line(published, task_id, "published", "pass" if task_id == "passes" else "scored_zero")
        _wave_line(online, task_id, "repaired", "scored_zero" if task_id == "broken" else "pass", online=True)

    assert offline_oracle_wave.report([published, repaired, online]) == {
        "tasks": 4,
        "pass_offline": 1,
        "fixed_by_log_append": 1,
        "fails_offline_needs_internet": 1,
        "persistent_failure": 1,
    }


def test_rebuild_release_embeds_the_maintained_grader_and_drops_offline_failures(tmp_path):
    source = tmp_path / "tasks.parquet"
    passing = _controller_task(BASE, b"# old\n", b"# shared\n")
    failing = {**passing, "id": "fixture-offline-failure"}
    rows = [_release_row(passing), _release_row(failing)]
    pq.write_table(pa.Table.from_pylist(rows), source)
    wave = tmp_path / "wave.jsonl"
    _wave_line(wave, "swe-rebench-v2-1-repaired-fixture", "repaired", "pass")
    _wave_line(wave, "fixture-offline-failure", "repaired", "scored_zero")
    output = tmp_path / "rebuilt"
    output.mkdir()

    manifest = rebuild_release.rebuild(source, output, rebuild_release.wave_verdicts(wave))

    assert (manifest.rows, manifest.dropped, manifest.graded, manifest.ungraded) == (1, 1, 2, 0)
    rebuilt = next(pq.ParquetFile(output / "tasks.parquet").iter_batches(batch_size=1)).to_pylist()[0]
    task = json.loads(rebuilt["task_spec"])
    resources = {entry["path"]: entry for entry in task["resources"]["verifier"]}
    installed = Path(shared_source.__file__).read_bytes()
    assert base64.b64decode(resources[grader_repair.CONTROLLER]["source"]["content_base64"]) == installed
    payload = json.loads(
        zlib.decompress(base64.b64decode(resources[grader_repair.SOURCE_INPUT]["source"]["content_base64"]))
    )
    assert payload["contract"]["harness_sha256"] == hashlib.sha256(installed).hexdigest()
    assert hashlib.sha256(rebuilt["task_spec"].encode()).hexdigest() == rebuilt["task_sha256"]


def test_published_sealed_task_keeps_the_release_controller_and_the_declared_network():
    published = b"# published controller\n"
    published_shared = b"# published shared controller\n"
    lowered = sealed.published_sealed_task(json.dumps(_controller_task(BASE, published, published_shared))).task

    assert lowered.environment_requirements.offline_after_setup is False
    build = lowered.environment_requirements.docker_build
    assert build is not None
    files = {entry.path: base64.b64decode(entry.source.content_base64) for entry in build.files}
    assert files[grader_repair.CONTROLLER.removeprefix("environment/")] == published
    assert files[grader_repair.SHARED_CONTROLLER.removeprefix("environment/")] == published_shared
