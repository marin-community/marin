# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One watchdog-owned controller for all difficulty remediation children."""

import json
import logging
import os
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx
import requests
from connectrpc.errors import ConnectError
from dotenv import dotenv_values
from finestore.rl.difficulty import PROTOCOL_ID, Solver
from iris.client.client import iris_ctx
from iris.rpc import job_pb2
from rigging.auth import MARIN_DESKTOP_OAUTH_CLIENT, IapRefreshTokenProvider
from rigging.credential_store import load_credentials
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret

from experiments.post_training.task_curation.difficulty.alerts import alert_key, detect_burn_signatures
from experiments.post_training.task_curation.difficulty.campaign import campaign_record
from experiments.post_training.task_curation.difficulty.capacity import available_provider_solvers
from experiments.post_training.task_curation.difficulty.catalog import (
    available_artifact_uris,
    quarantine_catalog_sources,
    served_catalog,
)
from experiments.post_training.task_curation.difficulty.executor import EscalationLog, collect_finished, reconcile_once
from experiments.post_training.task_curation.difficulty.iris_backend import IrisBackend
from experiments.post_training.task_curation.difficulty.launch import cpu_job_command
from experiments.post_training.task_curation.difficulty.ledger import read_rows
from experiments.post_training.task_curation.difficulty.protocols import require_protocol_activation
from experiments.post_training.task_curation.difficulty.report import cells_for_catalog
from experiments.post_training.task_curation.difficulty.runtime import (
    solver_pool_endpoint_names,
    solver_pool_record,
)
from experiments.post_training.task_curation.difficulty.state import CoveragePolicy, GapReason, Outcome, TerminalRuling
from experiments.post_training.task_curation.difficulty.tpu import CHIP_BUDGET, REGION, SHAPES
from experiments.post_training.task_curation.difficulty_config import (
    SELF_HOSTED_SOLVERS,
    SOLVER_POOL_GPU_COUNT,
    TOGETHER_API_KEY_ENV,
)
from experiments.post_training.task_curation.difficulty_output_budget import require_solver_protocol
from experiments.post_training.task_curation.difficulty_report import list_iris_jobs

LOGGER = logging.getLogger(__name__)
CONTROLLER_INTERVAL = 60
CONTROLLER_FAILURE_RETRIES = 3
# Consecutive unexpected cycle failures tolerated in-process before re-raising: each
# process death costs a full ledger re-warm and one of the job's Iris retries, so a
# failing cycle backs off and retries instead of crashing the controller.
CONTROLLER_CYCLE_FAILURE_LIMIT = 3
CONTROLLER_BACKOFF_CAP = 900
CONTROLLER_JOB_PREFIX = "atlas-difficulty-reconciler-controller-"
# A pool endpoint can blip while its owner replaces a slice; probe the union of
# its link and direct slice endpoints with retries before withholding the solver.
POOL_PROBE_ATTEMPTS = 3
POOL_PROBE_BACKOFF = 20
REFRESH_TOKEN_ENV = "DIFFICULTY_MARINA_REFRESH"
CONTROLLER_SECRET_NAMES = (
    "CW_KEY_ID",
    "CW_KEY_SECRET",
    "HF_TOKEN",
    "GLM_BULK_TOKEN",
    # Skopeo authfile JSON for the private ghcr actor images (repair-lane GHCR
    # credential shape); grader machine images still resolve through it.
    "GHCR_REGISTRY_AUTHFILE",
)
# The DATA organization serves every difficulty grader machine (2026-12-04
# coordinator ruling); its key lives in Google Secret Manager, not the
# submitter's environment, so the job bundle sources this reference directly
# and every inheriting child resolves it through the same name. The RL
# organization keeps training and its snapshot budget.
DAYTONA_DATA_API_KEY_SECRET_REF = "gcp-secret://projects/hai-gcp-models/secrets/DAYTONA_DATA_API_KEY/versions/1"
# Provider keys live in Google Secret Manager, not the submitter's environment:
# the job bundle sources this reference directly, and every inheriting child
# resolves it through the same name.
TOGETHER_API_KEY_SECRET_REF = "gcp-secret://projects/hai-gcp-models/secrets/TOGETHER_API_KEY/versions/1"


def run_controller(
    ledger: str,
    applet_id: str,
    once: bool,
    providers: frozenset[Solver],
    budget_gpu_hours: float | None,
    serving_pool: str | None = None,
    *,
    excluded_sources: frozenset[str],
    excluded_cpu_tpu_names: tuple[str, ...] = (),
    large_protocol_id: str = PROTOCOL_ID,
) -> None:
    require_protocol_activation(ledger, large_protocol_id)
    context = iris_ctx()
    backend = IrisBackend(context.client, context.job_id, ledger, serving_pool, excluded_cpu_tpu_names)
    notifications = EscalationLog(ledger)
    policy = CoveragePolicy(large_protocol_id=large_protocol_id)
    campaign = campaign_record(ledger)
    if campaign is not None:
        policy = CoveragePolicy(
            large_protocol_id=large_protocol_id,
            terminal_rulings=tuple(
                TerminalRuling(
                    hold["source_id"],
                    solver,
                    GapReason(hold["reason"]),
                    hold["registry_revision"],
                    campaign["parent_seal"]["uri"],
                )
                for hold in campaign["holds"]
                for solver in Solver
            ),
        )
    provider = IapRefreshTokenProvider(
        MARIN_DESKTOP_OAUTH_CLIENT.client_id,
        MARIN_DESKTOP_OAUTH_CLIENT.client_secret,
        require_secret("MARINA_IAP_REFRESH_TOKEN"),
    )
    while serving_pool is not None and campaign is None:
        if not all((StoragePath(serving_pool) / f"{solver.value}.json").exists() for solver in SELF_HOSTED_SOLVERS):
            LOGGER.info("DIFFICULTY_WAITING_FOR_MEASURED_SOLVER_POOLS %s", serving_pool)
            time.sleep(CONTROLLER_INTERVAL)
            continue
        pools = [solver_pool_record(solver, serving_pool) for solver in SELF_HOSTED_SOLVERS]
        if sum(pool["gpu_count"] for pool in pools) != SOLVER_POOL_GPU_COUNT:
            raise ValueError("GPU solver pool allocation differs from the protocol's 64 GPUs")
        break
    reporting_started = datetime.now(UTC)
    if excluded_sources:
        LOGGER.warning("DIFFICULTY_SOURCE_QUARANTINE %s", json.dumps(sorted(excluded_sources)))
    retired_reported: frozenset[str] = frozenset()
    cycle_failures = 0
    while True:
        qualified = qualified_tpu_solvers(serving_pool, policy) if campaign is not None and serving_pool else None
        try:
            quarantine = quarantine_catalog_sources(
                served_catalog(applet_id, token_provider=provider, ledger=ledger), excluded_sources
            )
        except (requests.ConnectionError, requests.Timeout):
            LOGGER.exception("DIFFICULTY_CATALOG_UNAVAILABLE; retrying after %d seconds", CONTROLLER_INTERVAL)
            time.sleep(CONTROLLER_INTERVAL)
            continue
        if frozenset(quarantine.retired) != retired_reported:
            retired_reported = frozenset(quarantine.retired)
            if retired_reported:
                LOGGER.warning(
                    "DIFFICULTY_QUARANTINE_RETIRED %s",
                    json.dumps(
                        {"excluded_source_ids": sorted(retired_reported), "note": "absent from the served catalog"}
                    ),
                )
        catalog = quarantine.sources
        rows = read_rows(ledger)
        cells = cells_for_catalog(rows, catalog, policy)
        available = available_artifact_uris(cells)
        waiting = any(gap.reason == GapReason.PROVIDER_CAPACITY_WAIT for cell in cells for gap in cell.gaps)
        capacity = (
            (qualified & providers if providers else qualified)
            if qualified is not None
            else (
                frozenset(Solver)
                if serving_pool
                else providers or (available_provider_solvers(ledger) if waiting else frozenset())
            )
        )
        try:
            result = reconcile_once(
                ledger, catalog, policy, backend, notifications, capacity, available, budget_gpu_hours, serving_pool
            )
            cycle_failures = 0
        except StopIteration:
            # Control-flow escape (a caller's loop-termination convention), not a failure.
            raise
        except Exception:
            cycle_failures += 1
            if cycle_failures > CONTROLLER_CYCLE_FAILURE_LIMIT:
                raise
            delay = min(2**cycle_failures * CONTROLLER_INTERVAL, CONTROLLER_BACKOFF_CAP)
            LOGGER.exception(
                "DIFFICULTY_CYCLE_FAILED attempts=%d backoff_seconds=%d limit=%d",
                cycle_failures,
                delay,
                CONTROLLER_CYCLE_FAILURE_LIMIT,
            )
            time.sleep(delay)
            continue
        LOGGER.info("DIFFICULTY_RECONCILED %s", json.dumps(result, sort_keys=True))
        now = datetime.now(UTC)
        rows = read_rows(ledger)
        scored = Counter(
            row.solver.value
            for row in rows
            if row.outcome == Outcome.SCORED and row.recorded_at >= reporting_started.isoformat()
        )
        elapsed = (now - reporting_started).total_seconds()
        LOGGER.info(
            "DIFFICULTY_SCORED_RATE %s",
            json.dumps(
                {
                    "since": reporting_started.isoformat(),
                    "until": now.isoformat(),
                    "scored": dict(scored),
                    "scored_attempts": sum(scored.values()),
                    "scored_attempts_per_hour": sum(scored.values()) * 3600 / elapsed,
                    "elapsed_seconds": elapsed,
                },
                sort_keys=True,
            ),
        )
        for alert in detect_burn_signatures(rows, now):
            notifications.write(
                alert_key(alert["signature"], now),
                "burn signature detected: " + json.dumps(alert, sort_keys=True),
            )
        if once:
            while any(job.active and job.job_id.startswith(str(context.job_id) + "/") for job in backend.jobs()):
                time.sleep(CONTROLLER_INTERVAL)
            collect_finished(read_rows(ledger), backend.jobs(), ledger, notifications)
            return
        time.sleep(CONTROLLER_INTERVAL)


def _endpoint_advertises_model(pool: dict, name: str, endpoint: str) -> str | None:
    """Return None when an endpoint advertises the frozen solver, else the failure reason."""
    try:
        response = httpx.get(endpoint.rstrip("/") + "/v1/models", timeout=10)
        response.raise_for_status()
        if pool["model"] in {model["id"] for model in response.json()["data"]}:
            return None
        return "frozen_model_not_advertised"
    except (ConnectError, httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        return f"{type(error).__name__}:{name}"


def _tpu_pool_is_live(pool: dict) -> bool:
    """A retained qualification receipt can outlive its owner's registered endpoint.

    The receipt names the owner's router link plus every direct slice endpoint;
    a live slice keeps the pool qualified even while the link itself is being
    replaced. Transient failures retry before the pool is declared unavailable,
    but a pool with no responsive endpoint is never admitted.
    """
    try:
        names = solver_pool_endpoint_names(pool)
        if not names:
            raise ValueError("pool record names no serving endpoint")
        resolve = iris_ctx().client.resolve_endpoint
        targets = []
        for name in names:
            try:
                targets.append((name, resolve(name)))
            except ConnectError:
                # A withdrawn link is one dead endpoint, not a dead pool; the
                # remaining direct slices still decide qualification.
                LOGGER.info("DIFFICULTY_POOL_ENDPOINT_WITHDRAWN solver=%s endpoint=%s", pool["solver"], name)
        if not targets:
            raise ValueError("no_resolvable_endpoint")
    except (ConnectError, httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        reason = type(error).__name__
        LOGGER.warning("DIFFICULTY_POOL_UNAVAILABLE solver=%s reason=%s", pool["solver"], reason)
        return False
    for attempt in range(1, POOL_PROBE_ATTEMPTS + 1):
        reasons = [
            reason
            for name, endpoint in targets
            for reason in (_endpoint_advertises_model(pool, name, endpoint),)
            if reason
        ]
        if not reasons:
            return True
        if attempt < POOL_PROBE_ATTEMPTS:
            LOGGER.warning(
                "DIFFICULTY_POOL_PROBE_RETRY solver=%s attempt=%d reasons=%s",
                pool["solver"],
                attempt,
                json.dumps(reasons, sort_keys=True),
            )
            time.sleep(POOL_PROBE_BACKOFF)
    LOGGER.warning("DIFFICULTY_POOL_UNAVAILABLE solver=%s reason=%s", pool["solver"], ",".join(sorted(set(reasons))))
    return False


def qualified_tpu_solvers(registry: str, policy: CoveragePolicy = CoveragePolicy()) -> frozenset[Solver]:
    """Admit each solver only after its complete allocation publishes measured readiness."""
    available = {Solver.HOSTED}
    chips = 0
    qualification = {}
    for solver, shape in SHAPES.items():
        if not (StoragePath(registry) / f"{solver.value}.json").exists():
            continue
        pool = solver_pool_record(solver, registry)
        if pool.get("platform") != "tpu" or pool.get("region") != REGION:
            raise ValueError("TPU campaign has a non-regional or non-TPU solver pool")
        target = shape.chips * shape.replicas
        if pool["chip_count"] > target:
            raise ValueError(f"TPU solver pool exceeds its measured allocation: {solver}")
        chips += pool["chip_count"]
        # Pool capacity and the served source mix are independent axes: report each
        # solver's chip state separately from its protocol (source-mix) state so a
        # recovering pool is never mistaken for an admissibility problem.
        qualification[solver.value] = {
            "chips": pool["chip_count"],
            "target_chips": target,
            "pool_capacity": "complete" if pool["chip_count"] == target else "recovering",
            # Receipt freshness distinguishes a live pool from a retained one
            # whose owner died and is re-warming; the probe decides admission.
            "receipt_updated_at": pool.get("updated_at"),
            "owner_job": pool.get("owner_job"),
        }
        if pool.get("solver_protocol_id", PROTOCOL_ID) != policy.solver_protocol_id(solver):
            qualification[solver.value]["source_mix"] = "protocol_mismatch"
            LOGGER.warning("DIFFICULTY_POOL_PROTOCOL_MISMATCH solver=%s", solver)
            continue
        qualification[solver.value]["source_mix"] = "served"
        if pool["chip_count"] == target and _tpu_pool_is_live(pool):
            available.add(solver)
        else:
            qualification[solver.value]["endpoint"] = (
                "unverified" if pool["chip_count"] == target else "waiting_for_chips"
            )
    if chips > CHIP_BUDGET:
        raise ValueError("TPU campaign exceeds the 256-chip allocation")
    LOGGER.info("DIFFICULTY_QUALIFIED_SOLVERS %s", json.dumps(sorted(available)))
    LOGGER.info("DIFFICULTY_SOLVER_QUALIFICATION %s", json.dumps(qualification, sort_keys=True))
    return frozenset(available)


def controller_environment(secrets_env: Path | None) -> dict[str, str]:
    """Resolve storage and provider credentials before invoking the Iris submitter."""
    if secrets_env is not None and not secrets_env.is_file():
        raise FileNotFoundError(secrets_env)
    supplied = dotenv_values(secrets_env) if secrets_env is not None else {}
    environment = dict(os.environ)
    for name in CONTROLLER_SECRET_NAMES:
        environment[name] = supplied.get(name) or require_secret(name)
    return environment


def launch_controller(
    ledger: str,
    applet_id: str,
    once: bool,
    providers: frozenset[Solver],
    generation: str,
    budget_gpu_hours: float | None,
    secrets_env: Path | None = None,
    serving_pool: str | None = None,
    *,
    excluded_sources: frozenset[str],
    handover_from: str | None = None,
    excluded_cpu_tpu_names: tuple[str, ...] = (),
    large_protocol_id: str = PROTOCOL_ID,
) -> None:
    """Submit a controller, optionally handing over without canceling existing children."""
    name = CONTROLLER_JOB_PREFIX + generation[:16]
    require_solver_protocol(Solver.LARGE, large_protocol_id)
    require_protocol_activation(ledger, large_protocol_id)
    active = [
        job for job in list_iris_jobs() if job.job_id.rsplit("/", 1)[-1].startswith(CONTROLLER_JOB_PREFIX) and job.active
    ]
    if handover_from is not None:
        if not handover_from.rsplit("/", 1)[-1].startswith(CONTROLLER_JOB_PREFIX):
            raise ValueError("Handover requires a controller parent job ID")
        if any(job.job_id != handover_from and job.job_id.rsplit("/", 1)[-1] != name for job in active):
            raise ValueError("Handover refuses an unrelated active controller")
    same = next((job for job in active if job.job_id.rsplit("/", 1)[-1] == name), None)
    if same is not None:
        print(json.dumps({"controller_job": same.job_id, "state": same.state}))
        return
    if handover_from is not None:
        # Freeze-only-after-warm: this submission never cancels the old root; the old
        # root stays serving until the new controller proves warm (its readiness
        # receipt) and the operator then cancels it. The submission itself must not
        # hand control to a controller that cannot even read its solver pools, so a
        # handover prelights the pool registry: every self-hosted record must exist
        # and decode. Recovery (degraded chips) is fine — a missing registry is not.
        preflight = {"from": handover_from, "to": name, "ledger": ledger, "pool_preflight": None}
        if serving_pool is not None:
            missing = [
                solver.value
                for solver in SELF_HOSTED_SOLVERS
                if not (StoragePath(serving_pool) / f"{solver.value}.json").exists()
            ]
            if missing:
                raise ValueError(f"Handover pool preflight failed; missing solver pool records: {missing}")
            preflight["pool_preflight"] = {
                solver.value: solver_pool_record(solver, serving_pool)["chip_count"] for solver in SELF_HOSTED_SOLVERS
            }
        LOGGER.info("DIFFICULTY_CONTROLLER_HANDOVER %s", json.dumps(preflight, sort_keys=True))
    elif active:
        print(json.dumps({"controller_job": active[0].job_id, "state": active[0].state}))
        return
    record = load_credentials("marin")
    if record is None or not record.edge_refresh_token:
        raise ValueError("Controller needs a refreshable Marina login; run iris login")
    environment = controller_environment(secrets_env)
    environment[REFRESH_TOKEN_ENV] = record.edge_refresh_token
    command = cpu_job_command(name)
    if campaign_record(ledger) is not None:
        command[command.index("--timeout") + 1] = "0"
        command.remove("--target-cluster=cw-rno2a")
        command.extend(
            [
                "--region",
                "us-central2",
                "--zone",
                "us-central2-b",
                "--env-vars",
                "MARIN_TEMP_PREFIX",
                "gs://marin-us-central2",
            ]
        )
        command[command.index("--max-retries") + 1] = str(CONTROLLER_FAILURE_RETRIES)
        command[command.index("--memory") + 1] = "8GB"
        command[command.index("--disk") + 1] = "64GB"
    elif serving_pool is not None:
        command[command.index("--target-cluster=cw-rno2a")] = "--target-cluster=cw-us-east-08a"
        command[command.index("--priority") + 1] = "production"
        command[command.index("--max-retries") + 1] = str(CONTROLLER_FAILURE_RETRIES)
        command[command.index("--memory") + 1] = "16GB"
        command[command.index("--disk") + 1] = "64GB"
    # Task tokens can delegate an elevated child profile only when the parent holds it.
    command.extend(["--container-profile", job_pb2.ContainerProfile.Name(job_pb2.CONTAINER_PROFILE_PRIVILEGED)])
    command.extend(["--egress-policy", job_pb2.EgressPolicy.Name(job_pb2.EGRESS_POLICY_CLUSTER)])
    command.extend(["--secret", "MARINA_IAP_REFRESH_TOKEN", "env:" + REFRESH_TOKEN_ENV])
    for name in CONTROLLER_SECRET_NAMES:
        command.extend(["--secret", name, "env:" + name])
    command.extend(["--secret", TOGETHER_API_KEY_ENV, TOGETHER_API_KEY_SECRET_REF])
    command.extend(["--secret", "DAYTONA_DATA_API_KEY", DAYTONA_DATA_API_KEY_SECRET_REF])
    command.extend(
        [
            "--",
            "python",
            "-m",
            "experiments.post_training.task_curation.difficulty",
            "reconcile",
            "--ledger",
            ledger,
            "--applet-id",
            applet_id,
        ]
    )
    command.extend(
        ["--unlimited-gpu-hours"] if budget_gpu_hours is None else ["--gpu-hour-budget", str(budget_gpu_hours)]
    )
    if serving_pool is not None:
        command.extend(["--serving-pool", serving_pool])
    if large_protocol_id != PROTOCOL_ID:
        command.extend(["--large-protocol-id", large_protocol_id])
    for source in sorted(excluded_sources):
        command.extend(["--exclude-source", source])
    for name in sorted(set(excluded_cpu_tpu_names)):
        command.extend(["--exclude-cpu-tpu-name", name])
    if once:
        command.append("--once")
    for solver in sorted(providers):
        command.extend(["--provider-available", solver.value])
    subprocess.run(command, check=True, env=environment)
