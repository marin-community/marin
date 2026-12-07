# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Landed-source attestation covers worker code and rejects literal source state."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.guard import (
    BUNDLE_EXCLUDE_PATTERN,
    BUNDLE_SOURCE_ROOTS,
    STAGE_DIRECTORY,
    assert_bundle_allowed,
    assert_checkout_allowed,
    assert_stage_sources_clean,
    bundle_exclude_pattern,
    checkout_witness,
    tree_bundle_roots,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import load_ingest_config
from experiments.post_training.task_curation.ingest_stages.planning import derive_execution
from experiments.post_training.task_curation.ingest_stages.resume import execution_checkout, frozen_execution

CONFIGS = Path(__file__).parents[1] / "ingest_stages/configs"


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    stage = root / STAGE_DIRECTORY / "stage.py"
    stage.parent.mkdir(parents=True)
    stage.write_text("def run(value):\n    return value\n")
    policy = load_ingest_config(CONFIGS / "litmus-train.json")
    converter = root / Path(*policy.converter_module.split(".")).with_suffix(".py")
    converter.parent.mkdir(parents=True)
    converter.write_text("def convert(row, context):\n    return row\n")
    helper = root / "lib/fixture/src/helper.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("VALUE = 1\n")
    (root / "config.json").write_text(policy.model_dump_json(indent=2) + "\n")
    subprocess.run(["git", "init", "-q", "-b", "atlas-env-audit"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Worker"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "worker@example.com"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Seed the worker sources"], cwd=root, check=True)
    return root, policy


def test_checkout_and_copied_bundle_share_verified_source_identity(checkout, tmp_path):
    root, policy = checkout
    execution = derive_execution(root / "config.json", root, ("python", "-m", "worker"), {})
    witness = checkout_witness(root, policy)
    landing = tmp_path / "landings.jsonl"
    landing.write_text(json.dumps({"sha": execution.source_revision}) + "\n")
    assert_checkout_allowed(root, policy, witness, landing)
    bundle = tmp_path / "bundle"
    shutil.copytree(root, bundle, ignore=shutil.ignore_patterns(".git"))

    assert_bundle_allowed(bundle, policy, witness, landing)

    assert not (bundle / ".git").exists()
    assert checkout_witness(root, policy) == witness
    assert execution.source_revision == witness.source_revision


def test_witness_skips_agent_workflow_metadata(checkout):
    """Tracked agent-workflow metadata is harness material, not attested worker source.

    The slimmed ingest bundles carry only the machinery's source roots, so the
    witness must attest the same set: nothing in the worker's import graph reads
    .agents/.claude/.codex/.github, and attesting those files would force them
    into every bundle or fail the container's witness verification.
    """
    root, policy = checkout
    skill = root / ".agents/skills/research-engineering/agents/openai.yaml"
    skill.parent.mkdir(parents=True)
    skill.write_text("agent: openai\n")
    workflow = root / ".github/workflows/ci.yaml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("on: push\n")
    tracked = root / "lib/fixture/src/tracked.json"
    tracked.write_text("{}\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Track the agent metadata"], cwd=root, check=True)
    witness = checkout_witness(root, policy)
    assert ".agents/skills/research-engineering/agents/openai.yaml" not in witness.files
    assert ".github/workflows/ci.yaml" not in witness.files
    assert "lib/fixture/src/tracked.json" in witness.files


def test_witness_drops_trees_iris_collector_drops(checkout):
    """The witness filters identically to iris's bundle collector's base.

    The capability_driven_envs tests package died in-region: the witness
    attested experiments/post_training/capability_driven_envs/tests/__init__.py
    while iris's collector base drops every tests/ tree — the container verify
    required a file the bundle never carried. Both sides now share the same
    exclusion semantics (iris DEFAULT_EXCLUDE + the shared keep-set).
    """
    root, policy = checkout
    dropped = root / "experiments/post_training/capability_driven_envs/tests/__init__.py"
    dropped.parent.mkdir(parents=True, exist_ok=True)
    dropped.write_text("")
    kept = root / "experiments/post_training/capability_driven_envs/machine.py"
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text("VALUE = 1\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Worker"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "worker@example.com"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Track the sibling package"], cwd=root, check=True)
    witness = checkout_witness(root, policy)
    assert "experiments/post_training/capability_driven_envs/tests/__init__.py" not in witness.files
    assert "experiments/post_training/capability_driven_envs/machine.py" in witness.files


@pytest.mark.parametrize("source", ["converter", "helper"])
def test_copied_bundle_refuses_changed_converter_and_shared_helper(checkout, tmp_path, source):
    root, policy = checkout
    witness = checkout_witness(root, policy)
    landing = tmp_path / "landings.jsonl"
    landing.write_text(json.dumps({"sha": witness.source_revision}) + "\n")
    bundle = tmp_path / "bundle"
    shutil.copytree(root, bundle, ignore=shutil.ignore_patterns(".git"))
    relative = (
        Path(*policy.converter_module.split(".")).with_suffix(".py")
        if source == "converter"
        else Path("lib/fixture/src/helper.py")
    )
    (bundle / relative).write_text("CHANGED = True\n")

    with pytest.raises(ValueError, match="worker source bytes differ"):
        assert_bundle_allowed(bundle, policy, witness, landing)


def test_uncommitted_code_cannot_submit_even_with_a_matching_landing_record(checkout, tmp_path):
    root, policy = checkout
    witness = checkout_witness(root, policy)
    landing = tmp_path / "landings.jsonl"
    landing.write_text(json.dumps({"sha": witness.source_revision}) + "\n")
    (root / STAGE_DIRECTORY / "stage.py").write_text("CHANGED = True\n")

    with pytest.raises(ValueError, match="clean committed checkout"):
        assert_checkout_allowed(root, policy, witness, landing)


def test_the_measurement_mode_attests_a_frozen_non_tip_witness(checkout, tmp_path):
    """A held pending source measures from a frozen non-tip worktree without a landed revision.

    The run-mode gate still refuses: the checkout revision is not an ancestor of the landed
    tip and carries no landing record. The measurement mode's attestation (require_landed
    off) accepts the same witness, and the mode's completion never reaches declare or
    landing.
    """
    root, policy = checkout
    witness = checkout_witness(root, policy)
    remote = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    landed = tmp_path / "landed"
    subprocess.run(["git", "init", "-q", "-b", "atlas-env-audit", str(landed)], check=True)
    (landed / "landed.txt").write_text("landed\n")
    subprocess.run(["git", "add", "."], cwd=landed, check=True)
    subprocess.run(["git", "config", "user.name", "Lander"], cwd=landed, check=True)
    subprocess.run(["git", "config", "user.email", "lander@example.com"], cwd=landed, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "An unrelated landed tip"], cwd=landed, check=True)
    subprocess.run(["git", "push", "-q", str(remote), "HEAD:refs/heads/atlas-env-audit"], cwd=landed, check=True)
    subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=root, check=True)
    landing = tmp_path / "landings.jsonl"
    landing.write_text("")

    with pytest.raises(ValueError, match="must land through atlas-push"):
        assert_checkout_allowed(root, policy, witness, landing)
    assert_checkout_allowed(root, policy, witness, landing, require_landed=False)


@pytest.mark.parametrize(
    "literal",
    [
        'INPUT = "s3://fixture/raw-copy/tasks.parquet"',
        'INPUT = "https://example.invalid/datasets/source/train.jsonl"',
        'SOURCE_REVISION = "0123456789abcdef0123456789abcdef01234567"',
        'SNAPSHOT = "r39-source-snapshot"',
        "CENSUS = dict(measured_tasks=47118)",
    ],
)
def test_bundled_stage_literals_refuse_execution_despite_a_landing_record(checkout, tmp_path, literal):
    root, policy = checkout
    (root / STAGE_DIRECTORY / "stage.py").write_text(literal + "\n")
    witness = checkout_witness(root, policy)
    landing = tmp_path / "landings.jsonl"
    landing.write_text(json.dumps({"sha": witness.source_revision}) + "\n")

    with pytest.raises(ValueError, match="ingest stage source guard refused"):
        assert_bundle_allowed(root, policy, witness, landing)


def test_copied_bundle_refuses_new_unattested_stage_code(checkout, tmp_path):
    root, policy = checkout
    witness = checkout_witness(root, policy)
    landing = tmp_path / "landings.jsonl"
    landing.write_text(json.dumps({"sha": witness.source_revision}) + "\n")
    (root / STAGE_DIRECTORY / "new.py").write_text("VALUE = 1\n")

    with pytest.raises(ValueError, match="unattested stage or converter files"):
        assert_bundle_allowed(root, policy, witness, landing)


def test_actual_ingest_stage_sources_pass_the_literal_guard():
    assert_stage_sources_clean(Path(__file__).resolve().parents[4])


def test_resume_preserves_original_worker_bytes_and_sealed_execution(checkout, remote, capfd):
    root, policy = checkout
    original = derive_execution(root / "config.json", root, ("python", "-m", "worker"), {})
    path = StoragePath(original.artifact_root) / "execution.json"
    seal_manifest(original.model_dump(mode="json"), str(path))
    sealed = path.read_bytes()
    helper = root / "lib/fixture/src/helper.py"
    helper.write_text("VALUE = 2\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Change host helper"], cwd=root, check=True)
    current = derive_execution(root / "config.json", root, original.worker_argv, {})
    resumed = frozen_execution(current, original.source_revision, root)
    with execution_checkout(resumed, root) as worker_root:
        assert worker_root != root
        assert (worker_root / "lib/fixture/src/helper.py").read_text() == "VALUE = 1\n"
        assert checkout_witness(worker_root, policy).source_revision == original.source_revision
        assert helper.read_text() == "VALUE = 2\n"
    assert not worker_root.exists()
    assert path.read_bytes() == sealed
    assert resumed == original
    assert current.source_revision == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    assert capfd.readouterr().out == ""


def test_resume_cannot_create_a_missing_execution_or_accept_another_worker(checkout, remote):
    root, _ = checkout
    original = derive_execution(root / "config.json", root, ("python", "-m", "worker"), {})
    with pytest.raises(ValueError, match="existing sealed execution"):
        frozen_execution(original, original.source_revision, root)
    path = StoragePath(original.artifact_root) / "execution.json"
    incompatible = original.model_copy(update={"worker_argv": ("python", "different-worker")})
    path.write_text(incompatible.model_dump_json(), auto_mkdir=True)
    with pytest.raises(ValueError, match="differs from the reviewed policy"):
        frozen_execution(original, original.source_revision, root)


def test_the_worker_bundle_keeps_the_root_config_dir():
    """The slim worker bundle's include pattern keeps the root config/ directory.

    lib/rigging's pyproject force-includes ``../../config`` as ``rigging/clusters``
    (the installed-package cluster-config probe); a bundle without it fails the
    worker's ``uv sync`` at hatchling's forced-include step.
    """
    repo_root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    assert (repo_root / "config").is_dir()
    assert "config/" in BUNDLE_SOURCE_ROOTS
    for path in ("config/marin.yaml", "config/other-cluster.yaml"):
        assert re.search(BUNDLE_EXCLUDE_PATTERN, path) is None, f"the bundle excludes {path}"
    # Root-level files ride with the machinery: hatchling reads the root LICENSE
    # and member READMEs, and the workspace's root metadata (the pyrefly
    # baseline) joined them as build-reader failures.
    assert re.search(BUNDLE_EXCLUDE_PATTERN, "README.md") is None


def test_the_witness_stays_inside_the_worker_bundle(checkout):
    """The witness attests only files the worker bundle carries.

    The worker re-verifies every witness digest against the bundle's checkout
    in-region; a witness file the bundle's exclude drops dies there — the slim
    bundle dropped the repo's tracked skill YAMLs and the openreasoning prepare
    died on .agents/skills in-region. The witness therefore shares the bundle's
    keep-set: tracked source files outside it are not attested.
    """
    root, policy = checkout
    skill = root / ".agents/skills/research-engineering/agents/openai.yaml"
    skill.parent.mkdir(parents=True)
    skill.write_text("agent: default\n")
    workflow = root / ".github/workflows/ci.yaml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("on: push\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Worker"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Add out-of-bundle source files"], cwd=root, check=True)

    witness = checkout_witness(root, policy)

    assert ".agents/skills/research-engineering/agents/openai.yaml" not in witness.files
    assert ".github/workflows/ci.yaml" not in witness.files
    converter = Path(*policy.converter_module.split(".")).with_suffix(".py")
    assert converter.as_posix() in witness.files
    for name in witness.files:
        assert re.search(BUNDLE_EXCLUDE_PATTERN, name) is None, f"witness attests {name} outside the bundle"


def test_resume_witness_uses_the_measured_tree_keep_set(checkout, tmp_path):
    """A resume's witness stays inside the sealed worker's own bundle keep-set.

    A host keep-set can grow past a sealed execution's revision: a
    host-filtered witness would attest files the sealed worker's bundle drops,
    and the worker's in-region verify refuses them. The witness must filter
    with the MEASURED tree's declared roots, not the running host's module
    constant, so the sealed worker only ever receives a witness its own
    revision's keep-set accepts.
    """
    root, policy = checkout
    sealed_guard = root / STAGE_DIRECTORY / "guard.py"
    sealed_guard.parent.mkdir(parents=True, exist_ok=True)
    sealed_guard.write_text(
        'BUNDLE_SOURCE_ROOTS = (\n    "experiments/",\n    "lib/",\n    "infra/",\n    "config/",\n)\n'
    )
    vendored = root / "vendor/harbor/src/harbor/__init__.py"
    vendored.parent.mkdir(parents=True)
    vendored.write_text("VALUE = 1\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Seal the older keep-set with the vendored tree"], cwd=root, check=True)
    sealed_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    # The host grows its keep-set past the sealed revision's.
    guard = root / STAGE_DIRECTORY / "guard.py"
    guard.write_text(
        "BUNDLE_SOURCE_ROOTS = (\n"
        '    "experiments/",\n'
        '    "lib/",\n'
        '    "infra/",\n'
        '    "config/",\n'
        '    "vendor/harbor/src/",\n'
        ")\n"
    )
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Grow the host keep-set"], cwd=root, check=True)

    # The host tree attests the vendored file; the sealed revision's own
    # keep-set drops it, and the resume's witness built from the sealed
    # checkout must agree with the sealed tree, not the host.
    assert "vendor/harbor/src/harbor/__init__.py" in checkout_witness(root, policy).files
    sealed = tmp_path / "sealed-checkout"
    subprocess.run(["git", "worktree", "add", "--detach", str(sealed), sealed_revision], cwd=root, check=True)
    try:
        assert tree_bundle_roots(sealed) == ("experiments/", "lib/", "infra/", "config/")
        witness = checkout_witness(sealed, policy)
        assert "vendor/harbor/src/harbor/__init__.py" not in witness.files
        assert "lib/fixture/src/helper.py" in witness.files
        assert re.search(bundle_exclude_pattern(tree_bundle_roots(sealed)), "vendor/harbor/src/harbor/__init__.py")
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(sealed)], cwd=root, check=True)
