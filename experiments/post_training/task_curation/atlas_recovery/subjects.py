# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic gate subjects with real pinned code, workspace and runtime identities."""

from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID, uuid5

from finestore.atlas.commands import StartWork
from finestore.atlas.dispatch import DispatchPlan, DispatchResources, DispatchRetries, SecretReference
from finestore.atlas.execution_store import create_head, insert_row
from finestore.atlas.inputs import RunBinding, SourceCandidate, StageInput
from finestore.atlas.run_inputs import stage_reuse_key
from finestore.atlas.types import CommandContext, Workflow
from finestore.rl.curation import SourceUse
from rigging.filesystem.conditional_object import VersionedBytes
from sqlalchemy import Connection, Engine
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_recovery.control import check_manifest, manifest_sha256
from experiments.post_training.task_curation.atlas_recovery.credentials import COMMAND_PASSWORD, TLS_CERTIFICATE
from experiments.post_training.task_curation.atlas_recovery.manifest import Case, GateManifest, intent_id, jobs
from experiments.post_training.task_curation.atlas_recovery.runtime_identity import RUNTIME_PYTHON

ACTOR = "service:atlas-recovery-r1"
POLICY = (
    "Synthetic recovery fixture only; no admission or release authority. "
    "Ledger cost_microunits are labelled synthetic test units, never prices or observed provider costs. "
    "Real allocated CPU-hours are reserved and observed separately in atlas_recovery."
)
TASK_CONTRACT = {"schema_name": "task_spec", "schema_version": 1, "format": "parquet"}
WORKSPACE_CONTRACT = {"schema_name": "reviewed_code", "schema_version": 1, "format": "zip"}


def identity(manifest: GateManifest, label: str) -> UUID:
    return uuid5(manifest.id, label)


def seed_gate(connection: Connection, manifest: GateManifest, *, workspace: VersionedBytes, lockfile_text: str) -> None:
    """Import reviewed configuration into this newly bootstrapped scratch database."""
    check_manifest(connection, manifest)
    if (workspace.version, len(workspace.data), sha256(workspace.data).hexdigest()) != (
        manifest.workspace.object_version,
        manifest.workspace.bytes,
        manifest.workspace.sha256,
    ):
        raise ValueError("scratch bootstrap cannot verify the frozen code workspace")
    policy, contract, workspace_contract = (identity(manifest, key) for key in ("policy", "tasks", "code_zip"))
    environment, entrypoint = identity(manifest, "runtime"), identity(manifest, "entrypoint")
    lock = lockfile_text
    environment_digest = canonical_sha256({"image": manifest.runtime_image, "lock": sha256(lock.encode()).hexdigest()})
    for name, kind, digest in (
        ("policy", "policy", canonical_sha256({"description": POLICY})),
        ("tasks", "output_contract", canonical_sha256(TASK_CONTRACT)),
        ("code_zip", "output_contract", canonical_sha256(WORKSPACE_CONTRACT)),
        ("runtime", "environment_image", environment_digest),
        ("entrypoint", "converter", canonical_sha256({"entrypoint": __package__, "code": manifest.code.revision})),
    ):
        insert_row(
            connection,
            "definition",
            {
                "id": identity(manifest, name),
                "kind": kind,
                "name": f"atlas-recovery-r1/{name}",
                "version": manifest.code.revision,
                "digest": digest,
            },
        )
    for definition, fields, roles in (
        (contract, TASK_CONTRACT, (("tasks", "artifact"), ("receipt", "evidence"))),
        (workspace_contract, WORKSPACE_CONTRACT, (("code", "artifact"),)),
    ):
        insert_row(connection, "output_contract_definition", {"definition_id": definition, **fields})
        for role, kind in roles:
            insert_row(
                connection,
                "output_role_requirement",
                {
                    "definition_id": definition,
                    "role": role,
                    "kind": kind,
                    "minimum_count": 1,
                    "maximum_count": 1,
                },
            )
    insert_row(
        connection,
        "policy_definition",
        {
            "definition_id": policy,
            "policy_description": POLICY,
            "evaluator_entrypoint": __package__,
            "evaluator_revision": manifest.code.revision,
        },
    )
    insert_row(
        connection,
        "environment_image_definition",
        {
            "definition_id": environment,
            "image_digest": manifest.runtime_image,
            "lockfile_text": lock,
            "lockfile_sha256": sha256(lock.encode()).hexdigest(),
        },
    )
    insert_row(
        connection,
        "converter_definition",
        {
            "definition_id": entrypoint,
            "entrypoint": f"{__package__}.worker",
            "code_revision": manifest.code.revision,
            "output_contract_id": contract,
        },
    )
    execution, work, run = (
        identity(manifest, label) for label in ("bootstrap_execution", "bootstrap_work", "bootstrap_run")
    )
    insert_row(
        connection,
        "execution",
        {
            "id": execution,
            "workflow": "build",
            "source_id": None,
            "intended_use": None,
            "policy_id": policy,
            "requested_by": ACTOR,
            "request_sha256": canonical_sha256({"gate": str(manifest.id)}),
            "retry_budget": 0,
            "cost_budget_microunits": 0,
        },
    )
    insert_row(
        connection,
        "work_item",
        {
            "id": work,
            "execution_id": execution,
            "source_id": None,
            "source_version_id": None,
            "kind": "build",
            "priority": 0,
            "idempotency_key": str(work),
        },
    )
    insert_row(
        connection,
        "run",
        {
            "id": run,
            "execution_id": execution,
            "work_item_id": work,
            "stage_key": "scratch_configuration_import",
            "attempt": 1,
            "code_revision": manifest.code.revision,
            "code_tree_sha256": manifest.code.tree_sha256,
            "code_clean": True,
            "reuse_key": manifest.workspace.sha256,
            "output_contract_id": workspace_contract,
        },
    )
    workspace_id = identity(manifest, "workspace")
    insert_row(
        connection,
        "artifact",
        {
            "id": workspace_id,
            "kind": "workspace",
            "uri": manifest.workspace.uri,
            "object_version": manifest.workspace.object_version,
            "region": manifest.region,
            "sha256": manifest.workspace.sha256,
            "bytes": manifest.workspace.bytes,
            "imported_by_run_id": run,
            "output_contract_id": workspace_contract,
        },
    )
    create_head(connection, "artifact", workspace_id)
    insert_row(
        connection,
        "transition",
        {
            "id": identity(manifest, "workspace_verified"),
            "aggregate_type": "artifact",
            "aggregate_id": workspace_id,
            "revision": 1,
            "expected_revision": 0,
            "event": "verified",
            "from_state": "uninitialized",
            "to_state": "verified",
            "fencing_token": 0,
            "actor": ACTOR,
            "reason": "Imported scratch code verified against sealed workspace bytes and version",
        },
    )


def start_request(manifest: GateManifest, case: Case, *, manifest_uri: str) -> StartWork:
    """Reconstruct the exact request on every process restart without copying receipts."""
    job = next(job for job in jobs() if job.case == case)
    source = SourceCandidate(
        id=identity(manifest, f"source/{case.value}"),
        canonical_id=f"atlas-recovery-r1:{case.value}",
        display_name=f"Recovery fixture {case.value}",
        upstream_url="https://example.invalid/atlas-recovery",
        publisher=None,
    )
    stage = StageInput(
        run_id=identity(manifest, f"run/{case.value}"),
        stage_key="convert",
        attempt=1,
        code=manifest.code,
        reuse_key="0" * 64,
        output_contract_id=identity(manifest, "tasks"),
        bindings=(
            RunBinding(
                role="reviewed_code",
                kind="artifact",
                id=identity(manifest, "workspace"),
                digest=manifest.workspace.sha256,
            ),
        ),
    )
    stage = stage.model_copy(update={"reuse_key": stage_reuse_key(stage, canonical_sha256(TASK_CONTRACT))})
    plan = DispatchPlan(
        contract_version=1,
        intent_id=intent_id(case),
        target_cluster=manifest.cluster,
        scheduler_job_name=job.name,
        entrypoint_definition_id=identity(manifest, "entrypoint"),
        workspace_artifact_id=identity(manifest, "workspace"),
        environment_definition_id=identity(manifest, "runtime"),
        argv=(
            RUNTIME_PYTHON,
            "-m",
            f"{__package__}.worker",
            "worker",
            "--manifest",
            manifest_uri,
            "--sha256",
            manifest_sha256(manifest),
            "--case",
            case.value,
        ),
        resources=DispatchResources(
            cpu_millicores=job.cpu_millicores,
            memory_bytes=job.memory_bytes,
            disk_bytes=job.disk_bytes,
            gpu_count=0,
            gpu_kind=None,
            region=manifest.region,
            container_profile="default",
            network_mode="cluster",
        ),
        retries=DispatchRetries(
            failure_retries=job.failure_retries,
            preemption_retries=0,
            max_task_failures=job.failure_retries,
            timeout_seconds=job.timeout,
            scheduling_timeout_seconds=120,
        ),
        secrets=tuple(
            SecretReference(environment_name=name, provider="iris", reference=name)
            for name in (COMMAND_PASSWORD, TLS_CERTIFICATE, "CW_KEY_ID", "CW_KEY_SECRET")
        ),
        maximum_cost_microunits=20,
    )
    return StartWork(
        context=CommandContext(
            contract_version=2,
            dispatch_fence=None,
            request_id=identity(manifest, f"start/{case.value}"),
            actor=ACTOR,
            policy_id=identity(manifest, "policy"),
            policy_sha256=canonical_sha256({"description": POLICY}),
        ),
        execution_id=identity(manifest, f"execution/{case.value}"),
        work_item_id=identity(manifest, f"work/{case.value}"),
        workflow=Workflow.INGEST,
        source_id=source.id,
        source_version_id=None,
        intended_use=SourceUse.TRAIN,
        candidate=source,
        stage=stage,
        dispatch=plan,
        expected_registration=None,
        expected_lifecycle=None,
        lease_duration=900,
        retry_budget=2,
        cost_budget_microunits=100,
        idempotency_key=str(identity(manifest, f"work/{case.value}")),
    )


@dataclass(frozen=True)
class GateIntake:
    engine: Engine
    manifest: GateManifest

    def check(self, command: StartWork) -> None:
        if self.engine.url.database != self.manifest.database_name:
            raise ValueError("scratch intake cannot authorize another database")
        expected = tuple(identity(self.manifest, f"start/{case.value}") for case in Case)
        if command.context.request_id not in expected or command.context.actor != ACTOR:
            raise ValueError("only the sealed synthetic recovery requests have scratch intake authority")
        with self.engine.connect() as connection:
            check_manifest(connection, self.manifest)
