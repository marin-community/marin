# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Filtration changes the active population without inheriting its old admission."""

import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import (
    ContentEvidenceReference,
    OracleFiltrationEvidence,
    OraclePendingExclusion,
    OraclePendingExclusionReason,
    QualifiedSourceDeclaration,
    RuledTaskExclusion,
    TaskControlVerification,
)
from pydantic import TypeAdapter
from taskcompendium.identity import canonical_sha256, task_identity, task_spec_json, task_spec_sha256
from taskcompendium.integrity import SharedDependencyState, SharedIntegrityContract, SourceSharedRunner
from taskcompendium.models import (
    CommandSemantics,
    ConversationInput,
    DockerBuildContext,
    EnvironmentRequirements,
    ExecutionRequirements,
    ResourceGroups,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.models import IntendedUse
from taskcompendium.pipeline.oracle_filter import MechanicalOracleTaskReceipt, OracleExclusionReason, OracleFilterReceipt
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.oracle_release import (
    OracleFilteredReleaseReceipt,
    _context_digest,
    bind_oracle_filtered_release,
    verify_oracle_release,
)
from experiments.post_training.task_curation.retained_release import RETAINED_IMPORT_VERSION
from experiments.post_training.task_curation.source import SourceInfo
from experiments.post_training.task_curation.tests.numbers_pipeline import number_source
from experiments.post_training.task_curation.tests.prebuilt_fixtures import prebuilt_task
from lib.taskcompendium.tests.oracle_filter_fixtures import oracle_receipt


@pytest.fixture
def zero_release(tmp_path):
    source = number_source(tmp_path / "input")
    release = source.current_release.model_copy(
        update={
            "repo": "open-athena/filtered",
            "revision": "f" * 40,
            "url": "https://huggingface.co/datasets/open-athena/filtered/tree/" + "f" * 40,
        }
    )
    evidence = OracleFiltrationEvidence(
        original_release=source.current_release,
        original_cohort=ContentEvidenceReference(uri="s3://test/original.parquet", sha256="a" * 64),
        original_count=source.info.within_source_dedup.unique_count,
        oracle_filter=ContentEvidenceReference(uri="s3://test/oracle-filter.json", sha256="b" * 64),
        oracle_filter_version=3,
        filtered_release=release,
        private=True,
        tasks_parquet=ContentEvidenceReference(uri="s3://test/tasks.parquet", sha256="c" * 64),
        admitted_count=0,
        exclusion_counts={"unpinned_environment": source.info.within_source_dedup.unique_count},
        validation=ContentEvidenceReference(uri="s3://test/validation.json", sha256="d" * 64),
    )
    dedup = source.info.within_source_dedup.model_copy(
        update={
            "source_dataset_id": release.repo,
            "source_revision": release.revision,
            "converter_version": RETAINED_IMPORT_VERSION,
            "raw_count": 0,
            "unique_count": 0,
            "within_source_duplicates": 0,
        }
    )
    receipt = OracleFilteredReleaseReceipt(
        source_id=source.info.id,
        original_pipeline=source.pipeline_reference,
        original_info=source.info,
        filtration=evidence,
        output_dedup=dedup,
    )
    return source, receipt


@pytest.mark.parametrize("intended_use", [IntendedUse.TRAIN, IntendedUse.EVAL])
def test_zero_filtered_pin_is_visible_held_and_preserves_prior_retention(zero_release, intended_use):
    source, receipt = zero_release
    source = replace(source, config=replace(source.config, intended_use=intended_use))
    bound = bind_oracle_filtered_release(source, receipt)
    declaration = bound.catalog_declaration
    assert declaration is not None
    assert declaration.current_release == receipt.filtration.filtered_release
    assert declaration.task_count == 0 and declaration.status == "Excluded"
    assert bound.config.intended_use is intended_use
    assert declaration.daytona_safety is None and declaration.actor_census_input is None
    assert bound.info.oversight is None and bound.info.lexical_contamination is None
    assert any("oracle filtration retained no tasks" in reason for reason in bound.admission_blockers)
    restored = QualifiedSourceDeclaration.model_validate_json(declaration.model_dump_json())
    assert restored.oracle_filtration == receipt.filtration
    with pytest.raises(ValueError, match="cannot remain admitted"):
        QualifiedSourceDeclaration.model_validate({**declaration.model_dump(), "status": "Available"})


def test_filter_binding_rejects_changed_configured_input(zero_release):
    source, receipt = zero_release
    changed = replace(source, config=replace(source.config, version="another-converter"))
    with pytest.raises(ValueError, match="configured conversion"):
        bind_oracle_filtered_release(changed, receipt)


def test_existing_source_records_omit_absent_filtration(zero_release):
    source, _ = zero_release
    assert "oracle_filtration" not in source.declaration.model_dump(mode="json")
    original = TypeAdapter(SourceInfo).dump_python(source.info, mode="json")
    assert "oracle_filtration" not in original
    assert TypeAdapter(SourceInfo).validate_python(original) == source.info


def test_physical_oracle_publication_requires_exact_original_tasks(tmp_path, zero_release):
    _, record = zero_release
    task = TaskSpec.model_validate(json.loads(prebuilt_task("original")["lowered_task_spec"])["task"])
    row = {"id": task.id, "task_spec": task.model_dump_json(), "runtime": "{}"}
    original, output, filtered = (tmp_path / name for name in ("original.parquet", "tasks.parquet", "oracle.json"))
    table = pa.Table.from_pylist([row])
    pq.write_table(table, original)
    pq.write_table(table.slice(0, 0), output)
    oracle = OracleFilterReceipt(
        version=3,
        recipe_identity=None,
        input_cohort_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        input_rows=1,
        conversion_rejections=0,
        tasks={
            task.id: MechanicalOracleTaskReceipt(
                task_sha256=canonical_sha256(task.model_dump(mode="json")),
                runtime_sha256=canonical_sha256({}),
                has_oracle=False,
                exclusion_reason="unpinned_environment",
                evidence=(ContentEvidenceReference(uri="s3://test/proof", sha256="e" * 64),),
            )
        },
    )
    filtered.write_text(oracle.model_dump_json())

    def reference(path):
        return ContentEvidenceReference(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    evidence = OracleFiltrationEvidence.model_validate(
        {
            **record.filtration.model_dump(),
            "original_count": 1,
            "exclusion_counts": {"unpinned_environment": 1},
            "original_cohort": reference(original),
            "oracle_filter": reference(filtered),
            "tasks_parquet": reference(output),
        }
    )
    observed = verify_oracle_release(evidence, original, filtered, output)
    assert observed.tasks[task.id].exclusion_reason == "unpinned_environment"
    changed = task.model_copy(update={"id": "substituted"})
    pq.write_table(pa.Table.from_pylist([{**row, "id": changed.id, "task_spec": changed.model_dump_json()}]), original)
    changed_sha = hashlib.sha256(original.read_bytes()).hexdigest()
    oracle = oracle.model_copy(update={"input_cohort_sha256": changed_sha})
    filtered.write_text(oracle.model_dump_json())
    changed_evidence = evidence.model_copy(
        update={"original_cohort": reference(original), "oracle_filter": reference(filtered)}
    )
    with pytest.raises(ValueError, match="coverage"):
        verify_oracle_release(changed_evidence, original, filtered, output)


@pytest.mark.parametrize("publication", ["passing_only", "includes_pending", "wrong_pending_id"])
def test_passing_subset_preserves_pending_infrastructure(tmp_path, zero_release, publication):
    _, record = zero_release
    passed = TaskSpec.model_validate(json.loads(prebuilt_task("passed")["lowered_task_spec"])["task"]).model_copy(
        update={
            "resources": ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"true\n"),)),
            "execution_requirements": ExecutionRequirements(
                cpus=1, memory_mb=2048, storage_mb=2048, agent_timeout_sec=60, verifier_timeout_sec=60
            ),
        }
    )
    pending = passed.model_copy(update={"id": "pending"})
    rows = [{"id": task.id, "task_spec": task.model_dump_json(), "runtime": None} for task in (passed, pending)]
    original, output, filtered = (tmp_path / name for name in ("original.parquet", "tasks.parquet", "oracle.json"))
    pq.write_table(pa.Table.from_pylist(rows), original)
    pq.write_table(pa.Table.from_pylist(rows if publication == "includes_pending" else rows[:1]), output)
    unscored = MechanicalOracleTaskReceipt(
        task_sha256=canonical_sha256(pending.model_dump(mode="json")),
        runtime_sha256=None,
        has_oracle=True,
        exclusion_reason=OracleExclusionReason.INFRASTRUCTURE,
        evidence=(ContentEvidenceReference(uri="memory://unscored-build/result.json", sha256="e" * 64),),
    )
    canonical = oracle_receipt([passed])
    canonical = canonical.model_copy(
        update={
            "input_cohort_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "input_rows": 2,
            "tasks": {**canonical.tasks, pending.id: unscored},
        }
    )
    filtered.write_text(canonical.model_dump_json())

    def reference(path):
        return ContentEvidenceReference(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    evidence = OracleFiltrationEvidence.model_validate(
        {
            **record.filtration.model_dump(),
            "original_count": 2,
            "admitted_count": 1,
            "oracle_filter_version": canonical.version,
            "exclusion_counts": {OracleExclusionReason.INFRASTRUCTURE.value: 1},
            "pending_exclusions": [
                OraclePendingExclusion(
                    task_id="another-task" if publication == "wrong_pending_id" else pending.id,
                    reason=OraclePendingExclusionReason.INFRASTRUCTURE,
                )
            ],
            "original_cohort": reference(original),
            "oracle_filter": reference(filtered),
            "tasks_parquet": reference(output),
        }
    )
    if publication != "passing_only":
        with pytest.raises(ValueError, match=r"admission|pending exclusions"):
            verify_oracle_release(evidence, original, filtered, output)
        return
    observed = verify_oracle_release(evidence, original, filtered, output)
    assert observed.tasks[passed.id].passed
    assert observed.tasks[pending.id] == unscored and not observed.tasks[pending.id].passed
    restored = OracleFiltrationEvidence.model_validate_json(evidence.model_dump_json())
    assert restored.pending_exclusions == [
        OraclePendingExclusion(task_id=pending.id, reason=OraclePendingExclusionReason.INFRASTRUCTURE)
    ]
    assert restored.exclusion_counts == {"resource_calibration:infrastructure": 1}


def _two_passed_rows(tmp_path, zero_release):
    """A canonical receipt over two passing rows, with the parquet/JSON artifacts staged."""
    _, record = zero_release
    passed = TaskSpec.model_validate(json.loads(prebuilt_task("passed")["lowered_task_spec"])["task"]).model_copy(
        update={
            "resources": ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"true\n"),)),
            "execution_requirements": ExecutionRequirements(
                cpus=1, memory_mb=2048, storage_mb=2048, agent_timeout_sec=60, verifier_timeout_sec=60
            ),
        }
    )
    second = passed.model_copy(update={"id": "second"})
    rows = [{"id": task.id, "task_spec": task.model_dump_json(), "runtime": None} for task in (passed, second)]
    original, output, filtered = (tmp_path / name for name in ("original.parquet", "tasks.parquet", "oracle.json"))
    pq.write_table(pa.Table.from_pylist(rows), original)
    canonical = oracle_receipt([passed, second]).model_copy(
        update={"input_cohort_sha256": hashlib.sha256(original.read_bytes()).hexdigest(), "input_rows": 2}
    )
    return record, passed, second, rows, original, output, filtered, canonical


def _pin_evidence(record, *, original, output, filtered, canonical, admitted, counts, **extra):
    def reference(path):
        return ContentEvidenceReference(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    return OracleFiltrationEvidence.model_validate(
        {
            **record.filtration.model_dump(),
            "original_count": 2,
            "admitted_count": admitted,
            "oracle_filter_version": canonical.version,
            "exclusion_counts": counts,
            "original_cohort": reference(original),
            "oracle_filter": reference(filtered),
            "tasks_parquet": reference(output),
            **extra,
        }
    )


@pytest.mark.data_integration
def test_pin_rows_lower_to_the_iris_task_machines():
    """The 2026-12-01 placement ruling: both control rows' task machines run on
    the in-region Iris container placement (the maintained campaign route; no
    LOCAL bwrap backend), so each smoke manifest row lowers with an iris task
    machine and a daytona verifier machine. The check runs under the tree's
    vendor environment, the same environment the control stage runs in."""
    root = Path(__file__).resolve().parents[4]
    script = (
        "import json, sys\n"
        "from rigging.filesystem.s3_compat import configure_coreweave_s3\n"
        "from rigging.filesystem.storage_path import StoragePath\n"
        "configure_coreweave_s3()\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from experiments.post_training.task_curation.repaired_pin_controls import rollout_spec, load_row_task\n"
        "for manifest_uri in sys.argv[2:]:\n"
        "    entry = json.loads(StoragePath(manifest_uri).read_text())[0]\n"
        "    row = load_row_task(entry['repo'], entry['revision'], entry['task_id'])\n"
        "    lowered = json.loads(rollout_spec(row).model_dump_json())\n"
        "    assert lowered['task_machine']['backend'] == 'iris', lowered['task_machine']\n"
        "    assert lowered['verifier_machine']['backend'] == 'daytona', lowered['verifier_machine']\n"
        "    assert lowered['limits']['max_turns'] == 8, lowered['limits']\n"
        "    print('IRIS-LOWERED', entry['task_id'])\n"
    )
    vendor = (root / "vendor" / "skyrl").resolve()
    manifests = [
        "s3://marin-us-east-02a/marin/users/benfeuer/repaired-pin-controls/repaired-pin-controls-20261201b-smoke/rst-manifest.json",
        "s3://marin-us-east-02a/marin/users/benfeuer/repaired-pin-controls/repaired-pin-controls-20261201b-smoke/lego-manifest.json",
    ]
    result = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(vendor),
            "--python-preference",
            "system",
            "--python",
            "==3.12.*",
            "--no-python-downloads",
            "--frozen",
            "--extra",
            "cpu",
            "--no-group",
            "dev",
            "--group",
            "harbor-test",
            "python",
            "-c",
            script,
            str(root),
            *manifests,
        ],
        cwd=vendor,
        capture_output=True,
        text=True,
        timeout=1800,
        env=dict(os.environ),
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    lowered = [line for line in result.stdout.splitlines() if line.startswith("IRIS-LOWERED")]
    assert len(lowered) == 2, lowered


@pytest.mark.data_integration
def test_pin_lowering_lowers_the_smoke_manifest_rows(tmp_path):
    """The control stage's lowering produces the TaskRolloutSpec fields it consumes
    for the real repaired-pin smoke rows (one RST row, one Lego-X row).

    The lowering imports the vendored SkyRL runtime, which the marin test
    environment does not carry, so the check runs under the tree's vendor
    project — the same environment the rehearsal gate and the control shards
    use — and asserts the harness, the machine bindings and the turn limit on
    each lowered spec.
    """
    root = Path(__file__).resolve().parents[4]
    script = (
        "import json, sys, yaml\n"
        "from pathlib import Path\n"
        "from rigging.filesystem.s3_compat import configure_coreweave_s3\n"
        "from rigging.filesystem.storage_path import StoragePath\n"
        "configure_coreweave_s3()\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from experiments.post_training.task_curation.repaired_pin_controls import LOCAL, rollout_spec, load_row_task\n"
        "for manifest_uri in sys.argv[2:]:\n"
        "    entry = json.loads(StoragePath(manifest_uri).read_text())[0]\n"
        "    repo, revision, task_id = entry['repo'], entry['revision'], entry['task_id']\n"
        "    row = load_row_task(repo, revision, task_id)\n"
        "    lowered = json.loads(rollout_spec(row).model_dump_json())\n"
        "    assert lowered['harness'].split(':', 1)[0] == 'shellbox', lowered['harness'][:40]\n"
        "    task_machine = lowered['task_machine']\n"
        "    assert task_machine is not None and task_machine['backend'] == LOCAL['backend'], task_machine\n"
        "    assert lowered['verifier_machine'] is not None, 'the verifier machine must bind'\n"
        "    assert lowered['limits']['max_turns'] == 8, lowered['limits']\n"
        "    print('LOWERED', task_id)\n"
    )
    manifests = [
        "s3://marin-us-east-02a/marin/users/benfeuer/repaired-pin-controls/repaired-pin-controls-20261201b-smoke/rst-manifest.json",
        "s3://marin-us-east-02a/marin/users/benfeuer/repaired-pin-controls/repaired-pin-controls-20261201b-smoke/lego-manifest.json",
    ]
    vendor = (root / "vendor" / "skyrl").resolve()
    result = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(vendor),
            "--python-preference",
            "system",
            "--python",
            "==3.12.*",
            "--no-python-downloads",
            "--frozen",
            "--extra",
            "cpu",
            "--no-group",
            "dev",
            "--group",
            "harbor-test",
            "python",
            "-c",
            script,
            str(root),
            *manifests,
        ],
        cwd=vendor,
        capture_output=True,
        text=True,
        timeout=1800,
        env=dict(os.environ),
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    lowered = [line for line in result.stdout.splitlines() if line.startswith("LOWERED")]
    assert len(lowered) == 2, lowered


def test_ruled_subtraction_publishes_the_remaining_passing_rows(tmp_path, zero_release):
    """Ruling 2026-12-01 (a): published = canonical-passing MINUS the ruled set.

    Removing a coordinator-ruled row cannot make an oracle claim false; the
    ruling and its evidence bind the removal, and publishing the ruled row
    itself is refused.
    """
    record, passed, second, rows, original, output, filtered, canonical = _two_passed_rows(tmp_path, zero_release)
    filtered.write_text(canonical.model_dump_json())
    ruling_evidence = tmp_path / "ruling.json"
    ruling_evidence.write_text('{"ruling": "typed exclusion"}\n')
    ruled = RuledTaskExclusion(
        task_id=second.id,
        reason="build binds host port 3000; no placement can serve it",
        ruling="coordinator ruling 2026-12-01",
        evidence=[
            ContentEvidenceReference(
                uri=str(ruling_evidence), sha256=hashlib.sha256(ruling_evidence.read_bytes()).hexdigest()
            )
        ],
    )
    pq.write_table(pa.Table.from_pylist(rows[:1]), output)
    evidence = _pin_evidence(
        record,
        original=original,
        output=output,
        filtered=filtered,
        canonical=canonical,
        admitted=1,
        counts={"ruled_exclusion": 1},
        ruled_exclusions=[ruled],
    )
    observed = verify_oracle_release(evidence, original, filtered, output)
    assert {tid for tid, entry in observed.tasks.items() if entry.passed} == {passed.id, second.id}

    # Publishing the ruled row itself cannot be described by a consistent
    # accounting: every model-valid accounting refuses it (the verifier's
    # ruled-row check stays as defense in depth).
    pq.write_table(pa.Table.from_pylist(rows), output)
    with pytest.raises(ValueError, match=r"conserve|Ruled exclusions"):
        _pin_evidence(
            record,
            original=original,
            output=output,
            filtered=filtered,
            canonical=canonical,
            admitted=2,
            counts={"ruled_exclusion": 1},
            ruled_exclusions=[ruled],
        )
    with pytest.raises(ValueError, match="Ruled exclusions"):
        _pin_evidence(
            record,
            original=original,
            output=output,
            filtered=filtered,
            canonical=canonical,
            admitted=2,
            counts={},
            ruled_exclusions=[ruled],
        )


def test_changed_bytes_require_a_fresh_control(tmp_path, zero_release):
    """Ruling 2026-12-01 (b): a changed row has no oracle outcome at its current
    bytes — without a fresh passing control the publication is refused."""
    record, passed, _, rows, original, output, filtered, canonical = _two_passed_rows(tmp_path, zero_release)
    filtered.write_text(canonical.model_dump_json())
    changed = passed.model_copy(
        update={"resources": ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"true \n"),))}
    )
    pq.write_table(pa.Table.from_pylist([{**rows[0], "task_spec": changed.model_dump_json()}, rows[1]]), output)
    evidence = _pin_evidence(
        record,
        original=original,
        output=output,
        filtered=filtered,
        canonical=canonical,
        admitted=2,
        counts={},
    )
    with pytest.raises(ValueError, match="Changed bytes without a fresh control"):
        verify_oracle_release(evidence, original, filtered, output)

    # A control bound to other bytes does not verify the row either.
    control = TaskControlVerification(
        task_id=passed.id,
        task_sha256="d" * 64,
        oracle_reward=1.0,
        noop_reward=0.0,
        backend="local",
        evidence=ContentEvidenceReference(uri="memory://control.json", sha256="e" * 64),
    )
    wrong_bytes = _pin_evidence(
        record,
        original=original,
        output=output,
        filtered=filtered,
        canonical=canonical,
        admitted=2,
        counts={},
        control_verifications=[control],
    )
    with pytest.raises(ValueError, match="verifies other bytes"):
        verify_oracle_release(wrong_bytes, original, filtered, output)


def _resolution_rows(tmp_path, zero_release):
    """A canonical receipt whose row A carries an inline build, published resolved."""

    _, record = zero_release
    base_grader = TaskSpec.model_validate(json.loads(prebuilt_task("passed")["lowered_task_spec"])["task"]).grader
    build = DockerBuildContext(files=(inline_resource("Dockerfile", b"FROM scratch\nCOPY . /app\n"),))
    base = TaskSpec.model_validate(json.loads(prebuilt_task("passed")["lowered_task_spec"])["task"]).model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_build=build,
                working_directory="/app",
                setup_commands=("true",),
            ),
            "grader": base_grader.model_copy(
                update={
                    "environment": EnvironmentRequirements(
                        command_semantics=CommandSemantics.LINUX_PROCESS,
                        docker_build=build,
                        working_directory="/app",
                        setup_commands=("true",),
                    )
                }
            ),
            "execution_requirements": ExecutionRequirements(
                cpus=1, memory_mb=2048, storage_mb=2048, agent_timeout_sec=60, verifier_timeout_sec=60
            ),
        }
    )
    resolved_image = f"ghcr.io/test/image@sha256:{'1' * 64}"
    published = base.model_copy(
        update={
            "environment_requirements": base.environment_requirements.model_copy(
                update={"docker_build": None, "docker_image": resolved_image}
            ),
            "grader": base.grader.model_copy(
                update={
                    "environment": base.grader.environment.model_copy(
                        update={"docker_build": None, "docker_image": resolved_image}
                    )
                }
            ),
        }
    )
    unchanged = base.model_copy(update={"id": "second"})
    return record, base, published, unchanged, resolved_image


def test_build_resolution_admits_the_substitution_only_row(tmp_path, zero_release):
    """Ruling 2026-12-01 (alpha): a row whose ONLY delta is the docker_build ->
    pinned-image substitution keeps its canonical oracle outcome when the sealed
    artifacts prove the substitution, the context, and the binding, row by row."""

    record, base, published, unchanged, resolved_image = _resolution_rows(tmp_path, zero_release)
    context = base.environment_requirements.docker_build
    context_sha = _context_digest(context.model_dump(mode="json"))
    inventory = tmp_path / "inventory.jsonl"
    inventory.write_text(
        json.dumps(
            {
                "id": base.id,
                "heredoc_repaired": False,
                "images": {
                    "actor": {"context_sha256": context_sha, "image": resolved_image},
                    "grader": {"context_sha256": context_sha, "image": resolved_image},
                },
                "outcome": "bound",
                "slug": "rst",
            }
        )
        + "\n"
    )
    original_inventory_bytes = inventory.read_bytes()
    bindings = tmp_path / "bindings.json"
    bindings.write_text(json.dumps({"bindings": {context_sha: resolved_image}}) + "\n")

    def reference(path):
        return ContentEvidenceReference(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def evidence_for() -> OracleFiltrationEvidence:
        return OracleFiltrationEvidence.model_validate(
            {
                **record.filtration.model_dump(),
                "original_count": 2,
                "admitted_count": 2,
                "oracle_filter_version": canonical.version,
                "exclusion_counts": {},
                "original_cohort": reference(original),
                "oracle_filter": reference(filtered),
                "tasks_parquet": reference(output),
                "build_resolutions": {"inventory": reference(inventory), "bindings": reference(bindings)},
            }
        )

    rows = [
        {"id": base.id, "task_spec": published.model_dump_json(), "runtime": None},
        {"id": unchanged.id, "task_spec": unchanged.model_dump_json(), "runtime": None},
    ]
    canonical_rows = [
        {"id": base.id, "task_spec": base.model_dump_json(), "runtime": None},
        {"id": unchanged.id, "task_spec": unchanged.model_dump_json(), "runtime": None},
    ]
    original, output, filtered = (tmp_path / name for name in ("original.parquet", "tasks.parquet", "oracle.json"))
    pq.write_table(pa.Table.from_pylist(canonical_rows), original)
    pq.write_table(pa.Table.from_pylist(rows), output)
    canonical = oracle_receipt([base, unchanged]).model_copy(
        update={"input_cohort_sha256": hashlib.sha256(original.read_bytes()).hexdigest(), "input_rows": 2}
    )
    filtered.write_text(canonical.model_dump_json())
    evidence = evidence_for()
    observed = verify_oracle_release(evidence, original, filtered, output)
    assert {tid for tid, entry in observed.tasks.items() if entry.passed} == {base.id, unchanged.id}

    # Refusal 1: the row changes more than its build substitution.
    drifted = published.model_copy(
        update={"context": ConversationInput(events=(TextMessage(role="user", content="Changed."),))}
    )
    pq.write_table(pa.Table.from_pylist([{**rows[0], "task_spec": drifted.model_dump_json()}, rows[1]]), output)
    with pytest.raises(ValueError, match="changes more than its build substitution"):
        verify_oracle_release(evidence_for(), original, filtered, output)

    # Refusal 2: the pinned context differs from the canonical build context.
    pq.write_table(pa.Table.from_pylist(rows), output)
    refreshed = evidence_for()
    wrong_context = json.loads(inventory.read_text())
    wrong_context["images"]["actor"]["context_sha256"] = "2" * 64
    inventory.write_text(json.dumps(wrong_context, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="Resolution inventory bytes changed"):
        verify_oracle_release(refreshed, original, filtered, output)
    fresh_inventory = tmp_path / "inventory-wrong-context.jsonl"
    fresh_inventory.write_text(json.dumps(wrong_context, sort_keys=True) + "\n")
    stale_evidence = refreshed.model_copy(
        update={
            "build_resolutions": refreshed.build_resolutions.model_copy(update={"inventory": reference(fresh_inventory)})
        }
    )
    with pytest.raises(ValueError, match="differs from its canonical build context"):
        verify_oracle_release(stale_evidence, original, filtered, output)

    # Refusal 3: the sealed build-job receipt does not bind the context to the image.
    inventory.write_bytes(original_inventory_bytes)
    wrong_bindings = tmp_path / "bindings-wrong.json"
    wrong_bindings.write_text(json.dumps({"bindings": {context_sha: f"ghcr.io/test/other@sha256:{'3' * 64}"}}) + "\n")
    bound_evidence = refreshed.model_copy(
        update={
            "build_resolutions": refreshed.build_resolutions.model_copy(update={"bindings": reference(wrong_bindings)})
        }
    )
    with pytest.raises(ValueError, match="does not bind"):
        verify_oracle_release(bound_evidence, original, filtered, output)


def test_changed_bytes_with_a_passing_control_are_admitted_and_failures_excluded(tmp_path, zero_release):
    """Ruling 2026-12-01 (b): a passing fresh control admits the changed row; a
    failing control excludes it under the typed control_failed accounting."""
    record, passed, second, rows, original, output, filtered, canonical = _two_passed_rows(tmp_path, zero_release)
    filtered.write_text(canonical.model_dump_json())
    changed = passed.model_copy(
        update={"resources": ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"true \n"),))}
    )
    control_receipt = tmp_path / "control.json"
    control_receipt.write_text('{"oracle": 1.0, "noop": 0.0}\n')
    control = TaskControlVerification(
        task_id=passed.id,
        task_sha256=canonical_sha256(changed.model_dump(mode="json")),
        oracle_reward=1.0,
        noop_reward=0.0,
        backend="local",
        evidence=ContentEvidenceReference(
            uri=str(control_receipt), sha256=hashlib.sha256(control_receipt.read_bytes()).hexdigest()
        ),
    )
    pq.write_table(pa.Table.from_pylist([{**rows[0], "task_spec": changed.model_dump_json()}, rows[1]]), output)
    evidence = _pin_evidence(
        record,
        original=original,
        output=output,
        filtered=filtered,
        canonical=canonical,
        admitted=2,
        counts={},
        control_verifications=[control],
    )
    observed = verify_oracle_release(evidence, original, filtered, output)
    assert observed.tasks[passed.id].passed and observed.tasks[second.id].passed

    # A failing control excludes its row; publishing it anyway is refused.
    failed = control.model_copy(update={"noop_reward": 0.5})
    failed_receipt = tmp_path / "failed-control.json"
    failed_receipt.write_text('{"oracle": 1.0, "noop": 0.5}\n')
    failed = failed.model_copy(
        update={
            "evidence": ContentEvidenceReference(
                uri=str(failed_receipt), sha256=hashlib.sha256(failed_receipt.read_bytes()).hexdigest()
            )
        }
    )
    pq.write_table(pa.Table.from_pylist(rows[1:]), output)
    excluded = _pin_evidence(
        record,
        original=original,
        output=output,
        filtered=filtered,
        canonical=canonical,
        admitted=1,
        counts={"control_failed": 1},
        control_verifications=[failed],
    )
    observed = verify_oracle_release(excluded, original, filtered, output)
    assert observed.tasks[second.id].passed
    pq.write_table(pa.Table.from_pylist([{**rows[0], "task_spec": changed.model_dump_json()}]), output)
    published_anyway = _pin_evidence(
        record,
        original=original,
        output=output,
        filtered=filtered,
        canonical=canonical,
        admitted=1,
        counts={"control_failed": 1},
        control_verifications=[failed],
    )
    with pytest.raises(ValueError, match="fresh control failed"):
        verify_oracle_release(published_anyway, original, filtered, output)


@pytest.mark.parametrize("mutation", [None, "task", "runtime", "new_field"])
def test_frozen_shared_source_row_keeps_its_identity_after_schema_defaults(tmp_path, zero_release, mutation):
    _, record = zero_release
    current = TaskSpec.model_validate_json(json.dumps(json.loads(prebuilt_task("frozen")["lowered_task_spec"])["task"]))
    current = current.model_copy(
        update={
            "resources": ResourceGroups(oracle=(inline_resource("solution/solve.sh", b"true\n"),)),
            "integrity_contract": SharedIntegrityContract(
                id="shared-source",
                dependency_state=SharedDependencyState.AGENT_MUTABLE,
                reference_sha256="a" * 64,
                harness_sha256="b" * 64,
                native=SourceSharedRunner(family="scale-swe"),
            ),
        }
    )
    document = current.model_dump(mode="json")
    del document["integrity_contract"]["native"]["path_config_keys"]
    frozen_json = json.dumps(document)
    frozen = TaskSpec.model_validate_json(frozen_json)
    assert frozen.model_dump(mode="json")["integrity_contract"]["native"]["path_config_keys"] == []
    assert task_spec_sha256(frozen) == canonical_sha256(document)
    assert json.loads(task_spec_json(frozen)) == document
    assert task_spec_sha256(TaskSpec.model_validate_json(task_spec_json(frozen))) == task_spec_sha256(frozen)
    assert task_identity(frozen.model_copy(update={"labels": {"provenance": "updated"}})) == task_identity(frozen)
    original, output, filtered = (tmp_path / name for name in ("original.parquet", "tasks.parquet", "oracle.json"))
    row = {"id": frozen.id, "task_spec": frozen_json, "runtime": None}
    pq.write_table(pa.Table.from_pylist([row]), original)
    pq.write_table(pa.Table.from_pylist([row]), output)
    canonical = oracle_receipt([frozen]).model_copy(
        update={"input_cohort_sha256": hashlib.sha256(original.read_bytes()).hexdigest()}
    )
    filtered.write_text(canonical.model_dump_json())

    def reference(path):
        return ContentEvidenceReference(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    evidence = record.filtration.model_copy(
        update={
            "original_count": 1,
            "admitted_count": 1,
            "oracle_filter_version": canonical.version,
            "exclusion_counts": {},
            "original_cohort": reference(original),
            "oracle_filter": reference(filtered),
            "tasks_parquet": reference(output),
        }
    )
    observed = verify_oracle_release(evidence, original, filtered, output)
    assert observed.admits(frozen)
    assert frozen == TaskSpec.model_validate(frozen.model_dump(mode="json"))
    if mutation == "task":
        with pytest.raises(ValueError, match="changed after oracle filtering"):
            observed.admits(frozen.model_copy(update={"labels": {"changed": "yes"}}))
    elif mutation == "runtime":
        with pytest.raises(ValueError, match="Runtime changed"):
            observed.admits(frozen, {"changed": True})
    elif mutation == "new_field":
        document["integrity_contract"]["native"]["path_config_keys"] = ["test_paths"]
        with pytest.raises(ValueError, match="changed after oracle filtering"):
            observed.admits(TaskSpec.model_validate_json(json.dumps(document)))
