# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit source-region workers and a separate profile-selected SAMPLE root from the host."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.resources.state import JobState, is_job_finished
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.acceptance_controls import EVAL_KEY_SPEC
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.datasets.openswe.launch_fidelity_gate import eval_key
from experiments.post_training.task_curation.full_qc import SAMPLE_REVIEWER_VERSION, local_reviewer
from experiments.post_training.task_curation.ingest_stages import resurvey
from experiments.post_training.task_curation.ingest_stages.environment import (
    WORKER_CONTAINER_PROFILE,
    WORKER_EXTRAS,
    WORKER_PACKAGES,
)
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.guard import (
    BUNDLE_EXCLUDE_PATTERN,
    SourceWitness,
    assert_checkout_allowed,
    converter_directory,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig
from experiments.post_training.task_curation.ingest_stages.publication_parent import publication_inputs_sha256
from experiments.post_training.task_curation.ingest_stages.qc import (
    QCOutcome,
    QCRequest,
    sample_outcome,
    sample_root_cluster,
)
from experiments.post_training.task_curation.ingest_stages.worker import (
    LANDING_FILENAME,
    REQUEST_FILENAME,
    WorkerPhase,
    WorkerRequest,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.sample_qc_receipts import campaign_source

JOB_PREFIX = "atlas-ingest"
JOB_OWNER = "benfeuer"
SOURCE_CPU = 16
SOURCE_MEMORY = "64GB"
SOURCE_DISK = "128GB"
JOB_TIMEOUT = 259200
# The bundle keep-set lives in guard.py: the witness filter shares the same
# BUNDLE_EXCLUDE_PATTERN, so the witness attests exactly what the bundle carries.
WORKER_SECRETS = (
    "HF_TOKEN",
    "CW_KEY_ID",
    "CW_KEY_SECRET",
    "GITHUB_TOKEN",
    "TOGETHER_API_KEY",
    "DAYTONA_API_KEY",
    "DAYTONA_EVAL_API_KEY",
    "TASKFORGE_REGISTRY_CREDENTIAL",
    "GHCR_READ_PULL_DOCKER_CONFIG",
    "MARINA_DATABASE_URL",
)
"""The host secrets a worker job receives. TOGETHER_API_KEY serves the backend stage's
judge-graded controls (the served substitute judge); DAYTONA_API_KEY serves the RL-path
snapshot consumers and DAYTONA_EVAL_API_KEY the controls' eval-account declarative task
machines (ruling 2026-11-29); GHCR_READ_PULL_DOCKER_CONFIG serves the bake's
private-base pre-fetch job (grader-envs-2's nl2bash route, 2026-12-01); the others
serve acquisition, publication and issue writes."""


def submitted_job(job_id: str) -> bool:
    """Query the maintained controller before attempting a duplicate submission."""
    return submitted_job_state(job_id) is not None


def submitted_job_state(job_id: str) -> JobState | None:
    """The controller's state for a submitted job name, ``None`` when nothing owns it."""
    with connect_controller(cluster_name="marin") as endpoint:
        with IrisClient.remote(endpoint.url, credentials=endpoint.credentials) as client:
            for row in client.list_jobs(prefix=job_id):
                if str(row.job_id) == job_id:
                    return JobState(row.state)
    return None


def acceptance_job_state(job_id: str, cluster: str) -> JobState | None:
    """The controller's state for an acceptance job on its own cluster."""
    with connect_controller(cluster_name=cluster) as endpoint:
        with IrisClient.remote(endpoint.url, credentials=endpoint.credentials) as client:
            for row in client.list_jobs(prefix=job_id):
                if str(row.job_id) == job_id:
                    return JobState(row.state)
    return None


def verify_acceptance_evidence(policy: IngestConfig) -> None:
    """Refuse every entry path while the policy's named acceptance run is not succeeded.

    The census pod cannot resolve the cluster config, so the passing-acceptance
    verification runs here at submission — the staged-census launcher's
    fail-closed pattern. The census classifies safe-with-zero-snapshots only
    when the config names this run (ruling 2026-11-30); a pending or failed run
    never becomes census evidence.
    """
    evidence = policy.acceptance_evidence
    if evidence is None:
        return
    job_id = f"/{JOB_OWNER}/{evidence.job}"
    state = acceptance_job_state(job_id, evidence.cluster)
    if state is not JobState.SUCCEEDED:
        raise ValueError(
            f"REFUSED: the acceptance job {job_id} is not succeeded on {evidence.cluster} "
            f"({(state.value if state else 'not found')}); the census may not classify on "
            "unverified acceptance evidence"
        )


def job_name(execution: IngestExecution, phase: WorkerPhase) -> str:
    name = f"{JOB_PREFIX}-{execution.policy.digest()[:12]}-{execution.source_revision[:12]}-{phase.value}"
    if phase is WorkerPhase.PUBLICATION:
        return f"{name}-{publication_inputs_sha256(execution)[:12]}"
    return name


def sample_job_name(execution: IngestExecution) -> str:
    return f"{JOB_PREFIX}-{execution.policy.digest()[:12]}-{execution.source_revision[:12]}-sample"


def resurvey_job_name(execution: IngestExecution) -> str:
    return f"{JOB_PREFIX}-{execution.policy.digest()[:12]}-{execution.source_revision[:12]}-resurvey"


RESURVEY_EXCLUDES = (
    r"(^|/)\.venv(/|$)",
    # Trees the in-region resurvey worker never imports: the vendored RL/harbor stacks,
    # the evaluation experiments, the test suites, and the grafana/pulumi assets. The
    # tracked source-suffix bulk otherwise compresses to the iris cap's edge and the
    # landing worktree's staged proposals push it over (the multiturnchat run #14
    # resurvey refusal). The dependency locks stay: the in-region setup builds the
    # worker's environment from them.
    r"(^|/)vendor(/|$)",
    r"(^|/)experiments/evaluation(/|$)",
    r"(^|/)tests(/|$)",
    r"(^|/)infra/grafana(/|$)",
    r"(^|/)infra/pulumi(/|$)",
    r"(^|/)experiments/post_training/task_curation/ingest_stages/landing_proposals(/|$)",
)
RESURVEY_SECRETS = ("CW_KEY_ID", "CW_KEY_SECRET")
"""The resurvey reads registry and prepared-population bytes in-region; no other credentials."""
RESURVEY_CPU = 16
RESURVEY_MEMORY = "64GB"
RESURVEY_TIMEOUT = 3600


def upload_metadata(execution: IngestExecution) -> IngestExecution:
    references = {}
    for name, reference in execution.initial_artifacts.items():
        references[name] = seal_manifest(
            read_ref(reference), prefix_join(execution.artifact_root, f"inputs/{reference.sha256}.json")
        )
    return execution.model_copy(update={"initial_artifacts": references})


def worker_report(execution: IngestExecution, phase: WorkerPhase, repo_root: Path) -> ArtifactRef | None:
    """Reattach a submitted worker and verify its sealed execution report."""
    path = StoragePath(prefix_join(execution.artifact_root, f"{phase.value}-report.json"))
    job_id = f"/{JOB_OWNER}/{job_name(execution, phase)}"
    state = submitted_job_state(job_id)
    if not path.exists() and state is not None and not is_job_finished(state):
        subprocess.run(
            [
                "uv",
                "run",
                "--no-sync",
                "iris",
                "--cluster=marin",
                "job",
                "wait",
                job_id,
            ],
            cwd=repo_root,
            check=False,
        )
    if path.exists():
        if json.loads(path.read_bytes())["execution_sha256"] != canonical_sha256(execution.identity()):
            raise ValueError("Worker report belongs to another frozen execution")
        return ArtifactRef(uri=str(path), sha256=file_sha256(path))
    # A finished job without a sealed report is a failed attempt: resubmission replaces
    # it under the controller's default existing-job policy.
    return None


def worker_command(
    execution: IngestExecution, phase: WorkerPhase, converter: str, secret_names: tuple[str, ...]
) -> list[str]:
    """Construct the fixed regional worker command without submitting it."""
    command = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster=marin",
        "job",
        "run",
        "--target-cluster",
        execution.policy.cluster,
        "--job-name",
        job_name(execution, phase),
        "--user",
        JOB_OWNER,
        "--cpu",
        str(SOURCE_CPU),
        "--memory",
        SOURCE_MEMORY,
        "--disk",
        SOURCE_DISK,
        "--enable-extra-resources",
        "--container-profile",
        WORKER_CONTAINER_PROFILE,
        *[flag for extra in WORKER_EXTRAS for flag in ("--extra", extra)],
        *[flag for package in WORKER_PACKAGES for flag in ("--sync-package", package)],
        "--priority",
        "interactive",
        "--timeout",
        str(JOB_TIMEOUT),
        "--max-retries",
        "0",
        "--no-cancel-on-exit",
        "--exclude",
        BUNDLE_EXCLUDE_PATTERN,
        "--include",
        REQUEST_FILENAME,
        "--include",
        LANDING_FILENAME,
        "--include",
        f"{converter}/**",
    ]
    for name in secret_names:
        command.extend(["--secret", name, f"env:{name}"])
    if "TASKFORGE_REGISTRY_CREDENTIAL" not in secret_names:
        # The registry credential resolves from Secret Manager at submission when the
        # host environment does not carry it (the capability publisher's GSM secret).
        command.extend(
            [
                "--secret",
                "TASKFORGE_REGISTRY_CREDENTIAL",
                "gcp-secret://projects/hai-gcp-models/secrets/capability-registry-publisher/versions/1",
            ]
        )
    if "GHCR_READ_PULL_DOCKER_CONFIG" not in secret_names:
        # The bake's private-base pre-fetch resolves its read-only GHCR pull config
        # from Secret Manager at submission when the host environment does not carry
        # it (the same env-or-GSM pattern the registry credential uses).
        command.extend(
            [
                "--secret",
                "GHCR_READ_PULL_DOCKER_CONFIG",
                "gcp-secret://projects/hai-gcp-models/secrets/GHCR_READ_PULL_DOCKER_CONFIG/versions/latest",
            ]
        )
    if "DAYTONA_EVAL_API_KEY" not in secret_names:
        # The controls' eval-account key resolves from Secret Manager at submission when
        # the host environment does not carry it (the same env-or-GSM pattern the
        # acceptance controls' typed fail-closed path uses).
        command.extend(["--secret", "DAYTONA_EVAL_API_KEY", EVAL_KEY_SPEC])
    # Database URLs carry credentials and go through Iris secrets. Cloud SQL IAM
    # configuration is explicit non-secret worker metadata.
    for name in ("CLOUDSQL_CONNECTION", "PGDATABASE", "PGUSER", "ATLAS_DATABASE_SCHEMA"):
        if os.environ.get(name):
            command.extend(["--env-vars", name, os.environ[name]])
    # The vendored Harbor config models sit outside the workspace packages; the
    # native-shape census imports them from the synced bundle by path.
    command.extend(["--env-vars", "PYTHONPATH", "/app/vendor/harbor/src"])
    return [*command, "--", *execution.worker_argv]


def submit_worker(
    execution: IngestExecution,
    witness: SourceWitness,
    phase: WorkerPhase,
    repo_root: Path,
    landing_log: Path,
    *,
    require_landed: bool = True,
) -> ArtifactRef:
    """Bundle a clean landed revision; runtime documents never enter the checkout."""
    assert_checkout_allowed(repo_root, execution.policy, witness, landing_log, require_landed=require_landed)
    existing = worker_report(execution, phase, repo_root)
    if existing is not None:
        return existing
    request = WorkerRequest(phase=phase, execution=execution, witness=witness, measurement=not require_landed)
    with TemporaryDirectory(prefix=".atlas-ingest-bundle-", dir=repo_root.parent) as temporary:
        bundle = Path(temporary) / "checkout"
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(bundle), execution.source_revision], cwd=repo_root, check=True
        )
        try:
            (bundle / REQUEST_FILENAME).write_text(request.model_dump_json(indent=2) + "\n")
            (bundle / LANDING_FILENAME).write_bytes(landing_log.read_bytes())
            # Reuse the host's environment for the submission client. Iris excludes
            # this symlink; its normal setup builds the worker's own environment.
            (bundle / ".venv").symlink_to(repo_root / ".venv", target_is_directory=True)
            converter = converter_directory(repo_root, execution.policy).relative_to(repo_root).as_posix()
            secrets = tuple(name for name in WORKER_SECRETS if os.environ.get(name))
            if "DAYTONA_EVAL_API_KEY" not in secrets:
                # The controls' eval task machines need the eval key; the host
                # resolves it through GSM at submission (the OpenSWE fidelity-gate
                # pattern) when the operating environment does not carry it.
                secrets = (*secrets, "DAYTONA_EVAL_API_KEY")
            submission_env = {**os.environ}
            if not submission_env.get("DAYTONA_EVAL_API_KEY"):
                submission_env["DAYTONA_EVAL_API_KEY"] = eval_key()
            subprocess.run(
                worker_command(execution, phase, converter, secrets), cwd=bundle, check=True, env=submission_env
            )
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(bundle)], cwd=repo_root, check=True)
    completed = worker_report(execution, phase, repo_root)
    if completed is None:
        raise ValueError("Completed source worker has no sealed report")
    return completed


def review_sample(prepared_report: ArtifactRef, execution: IngestExecution, repo_root: Path) -> ArtifactRef:
    """Use the maintained launcher from the host so QC has its own regional root."""
    qc_cluster = sample_root_cluster(repo_root, local_reviewer(SAMPLE_REVIEWER_VERSION))
    report = read_ref(prepared_report)
    request_ref = ArtifactRef.model_validate(report["sample_request"])
    request = QCRequest.model_validate(read_ref(request_ref))
    if request.source_id != execution.policy.source_id or request.source_revision != execution.source_revision:
        raise ValueError("SAMPLE request belongs to another source execution")
    outcome_path = StoragePath(report["qc_outcome_uri"])
    if outcome_path.exists():
        outcome = QCOutcome.model_validate_json(outcome_path.read_bytes())
        if outcome.request_sha256 != request_ref.sha256:
            raise ValueError("Existing QC outcome belongs to another request")
        verified = sample_outcome(request_ref, outcome.job_id, 1 if outcome.review is None else 0)
        if outcome != verified:
            raise ValueError("Existing QC outcome differs from current verified observations")
        return ArtifactRef(uri=str(outcome_path), sha256=file_sha256(outcome_path))
    if campaign_source(request.output_root, request.source_id) is not None:
        outcome = sample_outcome(request_ref, f"/{JOB_OWNER}/{sample_job_name(execution)}", 0)
        return seal_manifest(outcome.model_dump(mode="json"), report["qc_outcome_uri"])
    job_id = f"/{JOB_OWNER}/{sample_job_name(execution)}"
    state = submitted_job_state(job_id)
    if state is not None and not is_job_finished(state):
        completed = subprocess.run(
            ["uv", "run", "--no-sync", "iris", "--cluster=marin", "job", "wait", job_id],
            cwd=repo_root,
            check=False,
        )
        outcome = sample_outcome(request_ref, job_id, completed.returncode)
        return seal_manifest(outcome.model_dump(mode="json"), report["qc_outcome_uri"])
    # A finished sample job without a sealed outcome is a failed attempt (a wedged
    # campaign, a controller-shutdown casualty, a kill): waiting on it would seal
    # infra failure as an unavailable QC verdict, so the launcher resubmits and the
    # controller's existing-job policy replaces the finished job (the math-stack
    # sample campaign, cancelled after 30h in apt-get setup, 2026-12-01).
    panels = read_ref(request.queue)["panels"]
    array_path = StoragePath(request.queue.uri).parent / "queue.json"
    payload = (json.dumps(panels, sort_keys=True, indent=2) + "\n").encode()
    if array_path.exists() and array_path.read_bytes() != payload:
        raise ValueError("SAMPLE launch queue changed after its request was sealed")
    array_path.write_bytes(payload, auto_mkdir=True)
    queue_sha = file_sha256(array_path)
    name = sample_job_name(execution)
    command = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "experiments.post_training.task_curation.launch_sample_qc",
        "--revision",
        execution.source_revision,
        "--queue-uri",
        str(array_path),
        "--queue-sha256",
        queue_sha,
        "--output-root",
        request.output_root,
        "--review-cache",
        prefix_join(request.output_root, "cache"),
        "--job-name",
        name,
        "--target-cluster",
        qc_cluster,
    ]
    launched = subprocess.run(command, cwd=repo_root, check=False)
    job_id = f"/{JOB_OWNER}/{name}"
    code = launched.returncode
    if not code:
        completed = subprocess.run(
            ["uv", "run", "--no-sync", "iris", "--cluster=marin", "job", "wait", job_id],
            cwd=repo_root,
            check=False,
        )
        code = completed.returncode
    outcome = sample_outcome(request_ref, job_id, code)
    return seal_manifest(outcome.model_dump(mode="json"), report["qc_outcome_uri"])


def resurvey_command(execution: IngestExecution, checkout: Path) -> list[str]:
    """Construct the fixed regional resurvey command without submitting it."""
    command = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster=marin",
        "job",
        "run",
        "--target-cluster",
        execution.policy.cluster,
        "--job-name",
        resurvey_job_name(execution),
        "--user",
        JOB_OWNER,
        "--cpu",
        str(RESURVEY_CPU),
        "--memory",
        RESURVEY_MEMORY,
        "--disk",
        SOURCE_DISK,
        # iris requires the extra-resources gate at this memory size.
        "--enable-extra-resources",
        "--priority",
        "interactive",
        "--timeout",
        str(RESURVEY_TIMEOUT),
        "--max-retries",
        "0",
        "--no-cancel-on-exit",
        "--enable-extra-resources",
        # The resurvey worker imports the same package family as the ingest
        # worker; scope the container's uv-sync to the same members instead of
        # syncing every workspace member.
        *[flag for package in WORKER_PACKAGES for flag in ("--sync-package", package)],
        "--exclude",
        BUNDLE_EXCLUDE_PATTERN,
        "--include",
        resurvey.REQUEST_FILENAME,
    ]
    # prepare_landing_environment builds the bundle worktree a REAL .venv (its gates
    # validate the bundle's own code), and the landing worktree carries the staged
    # proposals: both are bulk the worker never needs.
    for pattern in RESURVEY_EXCLUDES:
        command.extend(["--exclude", pattern])
    for name in RESURVEY_SECRETS:
        command.extend(["--secret", name, f"env:{name}"])
    return [
        *command,
        "--",
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "experiments.post_training.task_curation.ingest_stages.resurvey",
        "--request",
        resurvey.REQUEST_FILENAME,
    ]


def run_resurvey(execution: IngestExecution, request_path: Path, checkout: Path, report: ArtifactRef) -> None:
    """Submit the regional resurvey once and wait for its sealed attempt report."""
    job_id = f"/{JOB_OWNER}/{resurvey_job_name(execution)}"
    if submitted_job(job_id) and not StoragePath(report.uri).exists():
        subprocess.run(
            ["uv", "run", "--no-sync", "iris", "--cluster=marin", "job", "wait", job_id],
            cwd=checkout,
            check=False,
        )
        if StoragePath(report.uri).exists():
            return
    subprocess.run(resurvey_command(execution, checkout), cwd=checkout, check=True)
    subprocess.run(
        ["uv", "run", "--no-sync", "iris", "--cluster=marin", "job", "wait", job_id],
        cwd=checkout,
        check=True,
    )
    if not StoragePath(report.uri).exists():
        raise ValueError("Completed resurvey has no sealed report")
