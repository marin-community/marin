"""Diagnose TaskSpecs through the production worker and test bounded repair hypotheses."""

import argparse
import asyncio
import csv
import hashlib
import io
import json
import logging
import os
import platform
import socket
import time
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
from cloud.iris.launch_config import load_launch_config
from daytona import DaytonaNotFoundError
from omegaconf import DictConfig, OmegaConf, open_dict
from openai import AsyncOpenAI
from rigging.filesystem.storage_path import StoragePath
from rigging.redaction import redact_value
from rigging.secrets import require_secret
from rolloutengine.agents.model_relay import VllmTokenizer
from rolloutengine.chat import ChatModel
from shellbox.backends.daytona.connection import DaytonaConnection
from skyrl_train.config.utils import generation_context_limit, get_default_config
from skyrl_train.dataset.tasks import SourceTaskDataset
from skyrl_train.json_serialization import to_jsonable
from skyrl_train.rollouts.task_diagnostics import (
    Diagnosis,
    DiagnosisCode,
    RemediationProposal,
    RemediationStatus,
    assess_remediation,
    contract_diagnoses,
    diagnose,
    exception_diagnosis,
    propose_remediation,
    task_digest,
)
from skyrl_train.rollouts.task_worker import TaskRolloutWorker, TaskRolloutWorkerSpec
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.rollouts.workers import WorkerShard
from skyrl_train.task_inputs import TaskInput
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch
from taskcompendium.grading_result import Outcome
from transformers import AutoTokenizer

from iris.client.client import iris_ctx
from iris.cluster.types import JobName


class SandboxEvidence(logging.Handler):
    """Observe native creation events without replacing a backend or its lifecycle."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        sandbox_id = record.__dict__.get("daytona_sandbox_id")
        if isinstance(sandbox_id, str):
            self.ids.append(sandbox_id)


class StageFailure(RuntimeError):
    def __init__(self, diagnosis: Diagnosis):
        super().__init__(diagnosis.explanation)
        self.diagnosis = diagnosis


@contextmanager
def diagnostic_stage(stage: str):
    """Preserve boundary context and the original exception when preparation fails."""
    try:
        yield
    except StageFailure:
        raise
    except Exception as error:
        raise StageFailure(exception_diagnosis(stage, error)) from error


@dataclass(frozen=True)
class Probe:
    label: str
    row: TaskInput
    result: TrainingRollout | None
    diagnoses: tuple[Diagnosis, ...]
    sandbox_ids: tuple[str, ...]
    total_seconds: float


def write_json(path: StoragePath, value: object) -> None:
    path.write_text(json.dumps(to_jsonable(value), indent=2) + "\n")


def check_config(launch: Path | None, output: StoragePath, max_output_tokens: int | None) -> DictConfig:
    """Bind a hosted check to a deployment recipe or standard worker defaults."""
    config = get_default_config() if launch is None else load_launch_config(launch).skyrl
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    with open_dict(config):
        config.runtime = {"attempt_id": "task-check-" + uuid4().hex, "run_id": None}
        config.trainer.export_path = str(output)
        config.environment.task_sessions.task_spec.session.trace = "messages"
        config.generator.sampling_params.logprobs = None
        if max_output_tokens is not None:
            config.generator.sampling_params.max_generate_length = max_output_tokens
        if launch is None:
            # The task supplies image/setup, not a cloud account or allocation. Reuse the
            # standard image-machine allocation; leave harness and tool binding to the loader.
            sessions = config.environment.task_sessions
            sessions.daytona = {"api_key_env": "DAYTONA_RL_API_KEY", "ttl_minutes": 60}
            sessions.task_spec.task_machine_by_command_semantics = {
                "linux_process": OmegaConf.to_container(sessions.task_spec.image_verifier, resolve=True)
            }
    return config


def resolve_endpoint(args: argparse.Namespace) -> str:
    if args.base_url is not None:
        return args.base_url.rstrip("/")
    client = iris_ctx().client
    if client is None:
        raise RuntimeError("An endpoint job requires an Iris job context")
    endpoints = client.resolver_for_job(JobName.from_string(args.endpoint_job)).resolve(args.model).endpoints
    if not endpoints:
        raise RuntimeError("The requested model endpoint has no registered instances")
    url = endpoints[0].url.rstrip("/")
    return url if url.endswith("/v1") else url + "/v1"


def bind_credentials(config: DictConfig) -> None:
    sessions = config.environment.task_sessions
    if daytona := sessions.get("daytona"):
        for field in ("api_key_env", "eval_api_key_env"):
            if name := daytona.get(field):
                os.environ[name] = require_secret(name)
    if judge := sessions.get("remote_judge"):
        os.environ[judge.api_key_env] = require_secret(judge.api_key_env)


async def probe(
    worker: TaskRolloutWorker, row: TaskInput, label: str, output: StoragePath, observer: SandboxEvidence
) -> Probe:
    """Keep each failed probe as a diagnostic observation, never a synthetic reward zero."""
    started = time.monotonic()
    first_id = len(observer.ids)
    write_json(output / label / "spec.json", json.loads(row.spec.model_dump_json()))
    try:
        with diagnostic_stage("execution"):
            (result,) = await worker.generate(
                TaskRequestBatch(
                    (row,), batch_metadata=BatchMetadata(None, "eval", evaluation="container-check/" + label)
                )
            )
    except StageFailure as error:
        result = None
        diagnoses = (*contract_diagnoses(row.spec), error.diagnosis)
    else:
        diagnoses = diagnose(row.spec, result)
        write_json(output / label / "rollout.json", result)
    observation = Probe(label, row, result, diagnoses, tuple(observer.ids[first_id:]), time.monotonic() - started)
    write_json(output / label / "diagnoses.json", diagnoses)
    return observation


def candidate_row(
    proposal: RemediationProposal, tokenizer, config: DictConfig, output: StoragePath
) -> tuple[TaskInput | None, Diagnosis | None]:
    """Publish and reload the candidate through the same loader, without changing its budgets."""
    serialized = proposal.task.model_dump_json()
    buffer = io.BytesIO()
    pq.write_table(
        pa.Table.from_pylist(
            [{"task_spec": serialized, "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(), "runtime": "{}"}]
        ),
        buffer,
    )
    data = buffer.getvalue()
    uri = output / "candidate.parquet"
    uri.write_bytes(data)
    write_json(
        output / "proposal.json",
        {
            "rule": proposal.rule,
            "parent_loaded_task_digest": proposal.parent_digest,
            "candidate_digest": proposal.candidate_digest,
            "changes": [change.model_dump(mode="json") for change in proposal.changes],
            "candidate_uri": str(uri),
            "task_id": proposal.task.id,
            "qualification": "not_admitted",
        },
    )
    with TemporaryDirectory(prefix="task-check-candidate-") as directory:
        local = Path(directory) / "candidate.parquet"
        local.write_bytes(data)
        sessions = OmegaConf.to_container(config.environment.task_sessions, resolve=True)
        dataset = SourceTaskDataset(
            [str(local)],
            tokenizer,
            int(config.generator.max_input_length),
            environment_configs=sessions,
            num_workers=1,
            input_artifacts={str(local): (str(uri), hashlib.sha256(data).hexdigest())},
        )
        if not len(dataset):
            return None, Diagnosis(
                DiagnosisCode.INPUT_BUDGET_EXCEEDED,
                "remediation_load",
                "task_or_runtime_budget",
                "The production loader excluded the candidate at the unchanged prompt budget. No limit was widened.",
                {
                    "max_input_tokens": int(config.generator.max_input_length),
                    "dropped_rows": dataset.prompts_dropped_too_long,
                },
            )
        return dataset.collate_fn(list(dataset))[0]["input"], None


async def verify_cleanup(config: DictConfig, ids: list[str]) -> dict[str, object]:
    """Query only exact IDs observed from this process, using the configured accounts."""
    if not ids:
        return {"confirmed": True, "scope": "no_daytona_ids_observed", "sandboxes": []}
    daytona = config.environment.task_sessions.get("daytona")
    if daytona is None:
        return {"confirmed": False, "scope": "missing_account_binding", "sandboxes": ids}
    names = tuple(
        dict.fromkeys(daytona.get(field) for field in ("api_key_env", "eval_api_key_env") if daytona.get(field))
    )
    if not names:
        return {"confirmed": False, "scope": "missing_account_binding", "sandboxes": ids}
    records = []
    async with AsyncExitStack() as stack:
        clients = [
            (name, await stack.enter_async_context(DaytonaConnection(api_key=require_secret(name)).client_factory()()))
            for name in names
        ]
        for sandbox_id in ids:
            found = []
            for name, client in clients:
                try:
                    sandbox = await client.get(sandbox_id)
                except DaytonaNotFoundError:
                    continue  # An intentional exact-ID absence check, not a swallowed provider error.
                found.append({"account_env": name, "state": str(sandbox.state)})
            records.append(
                {"sandbox_id": sandbox_id, "status": "present" if found else "confirmed_absent", "found": found}
            )
    return {
        "confirmed": all(item["status"] == "confirmed_absent" for item in records),
        "scope": "configured_accounts_exact_ids",
        "checked_at": datetime.now(UTC).isoformat(),
        "sandboxes": records,
    }


def write_timings(output: StoragePath, probes: list[Probe], model: str) -> None:
    rows = []
    for item in probes:
        steps = (
            []
            if item.result is None
            else [step for conversation in item.result.conversations for step in conversation.steps]
        )
        rows.append(
            {
                "stem": item.row.spec.task.id,
                "n_residues": None,
                "n_pairs": None,
                "mode": item.label,
                "elapsed_seconds": None
                if item.result is None
                else sum(step.turn.metadata["model_call_seconds"] for step in steps),
                "model_load_seconds": None,
                "total_seconds": item.total_seconds,
                "model_nickname": model,
                "runner_tag": "iris" if iris_ctx().client is not None else "local",
                "gpu_name": None,
                "gpu_total_memory_gb": None,
                "gpu_compute_capability": None,
                "hostname": socket.gethostname(),
                "platform": platform.platform(),
                "torch_version": None,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "completed_model_turns": len(steps),
            }
        )
    if not rows:
        return
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (output / "timings.csv").write_text(stream.getvalue())


async def execute_check(args: argparse.Namespace, output: StoragePath) -> dict[str, object]:
    with diagnostic_stage("configuration"):
        config = check_config(args.launch_config, output, args.max_output_tokens)
        write_json(output / "resolved_config.json", redact_value(OmegaConf.to_container(config, resolve=True)))
    with diagnostic_stage("load"):
        tokenizer = AutoTokenizer.from_pretrained(config.trainer.policy.model.path, revision=args.tokenizer_revision)
        sessions = OmegaConf.to_container(config.environment.task_sessions, resolve=True)
        dataset = SourceTaskDataset(
            args.tasks, tokenizer, int(config.generator.max_input_length), environment_configs=sessions, num_workers=1
        )
        if not len(dataset):
            diagnosis = Diagnosis(
                DiagnosisCode.INPUT_BUDGET_EXCEEDED,
                "load",
                "task_or_runtime_budget",
                "No inputs survived the production prompt filter.",
                {"dropped_rows": dataset.prompts_dropped_too_long},
            )
            raise StageFailure(diagnosis)
        rows = tuple(
            item["input"]
            for item in dataset.collate_fn([dataset[index] for index in range(min(args.limit, len(dataset)))])
        )
    write_json(
        output / "inputs.json",
        {
            "paths": args.tasks,
            "loaded_rows": len(dataset),
            "dropped_rows": dataset.prompts_dropped_too_long,
            "selected": [
                {
                    "task_id": row.spec.task.id,
                    "task_digest": task_digest(row.spec.task),
                    "spec": json.loads(row.spec.model_dump_json()),
                }
                for row in rows
            ],
        },
    )
    with diagnostic_stage("configuration"):
        bind_credentials(config)
        endpoint = resolve_endpoint(args)
        key = require_secret(args.api_key_env)
    observer = SandboxEvidence()
    logger = logging.getLogger("shellbox.backends.daytona.machine")
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(observer)
    probes: list[Probe] = []
    reports = []
    shutdown_error = None
    started = time.monotonic()
    try:
        async with AsyncOpenAI(base_url=endpoint, api_key=key, max_retries=0, timeout=args.http_timeout) as client:
            model = ChatModel(
                client, args.model, max_tokens=None, context_window=generation_context_limit(config.generator)
            )
            worker = TaskRolloutWorkerSpec.from_config(config, []).build(
                tokenizer, WorkerShard(0, 1), message_model=model, prompt_tokenizer=VllmTokenizer(client, args.model)
            )
            try:
                await worker.startup()
                await worker.start_eval_session(run_name="container-check", eval_step=0, val_set_name=None)
                for index, row in enumerate(rows):
                    baseline = await probe(worker, row, f"row-{index:04}/original", output, observer)
                    probes.append(baseline)
                    report = {
                        "task_id": row.spec.task.id,
                        "original_digest": task_digest(row.spec.task),
                        "original": {
                            "label": baseline.label,
                            "diagnoses": baseline.diagnoses,
                            "reported_reward": None if baseline.result is None else baseline.result.grade.reward,
                            "native_rollout_id": None if baseline.result is None else baseline.result.rollout_id,
                        },
                        "remediation": {
                            "status": RemediationStatus.NOT_ATTEMPTED,
                            "reason": "disabled" if not args.remediate else "no_applicable_safe_rule",
                        },
                        "qualification": "not_admitted",
                    }
                    retry_safe = (
                        baseline.result is not None
                        and baseline.result.failure is None
                        and not baseline.result.grade.diagnostics.get("cleanup_errors")
                        and baseline.result.grade.failure is None
                        and baseline.result.grade.status == Outcome.GRADED
                    )
                    proposal = propose_remediation(row.spec) if args.remediate and retry_safe else None
                    if args.remediate and not retry_safe:
                        report["remediation"] = {
                            "status": RemediationStatus.BLOCKED,
                            "reason": "Resolve the baseline execution/grader/cleanup failure before changing a task.",
                        }
                    if proposal is not None:
                        location = output / f"row-{index:04}/remediation-001"
                        try:
                            with diagnostic_stage("remediation_load"):
                                candidate, rejection = candidate_row(proposal, tokenizer, config, location)
                        except StageFailure as error:
                            candidate, rejection = None, error.diagnosis
                        report["remediation"] = {
                            "rule": proposal.rule,
                            "changes": [change.model_dump(mode="json") for change in proposal.changes],
                            "candidate_digest": proposal.candidate_digest,
                            "status": RemediationStatus.BLOCKED,
                            "candidate_executed": False,
                            "reported_reward": None,
                            "diagnoses": [] if rejection is None else [rejection],
                        }
                        if candidate is not None:
                            rerun = await probe(worker, candidate, f"row-{index:04}/remediation-001", output, observer)
                            probes.append(rerun)
                            report["remediation"].update(
                                probe=rerun.label,
                                diagnoses=rerun.diagnoses,
                                candidate_executed=True,
                                reported_reward=None if rerun.result is None else rerun.result.grade.reward,
                                native_rollout_id=None if rerun.result is None else rerun.result.rollout_id,
                            )
                    reports.append(report)
                    write_json(output / "diagnostics.json", reports)
                    write_timings(output, probes, args.model)
            finally:
                try:
                    await worker.stop_eval_session()
                finally:
                    try:
                        with diagnostic_stage("cleanup"):
                            await worker.shutdown()
                    except StageFailure as error:
                        shutdown_error = error
            cleanup_error = None
            try:
                with diagnostic_stage("cleanup"):
                    cleanup = await verify_cleanup(config, observer.ids)
            except StageFailure as error:
                cleanup_error = error
                cleanup = {"confirmed": False, "diagnosis": error.diagnosis}
            write_json(output / "cleanup.json", cleanup)
            remaining = sum(len(factory.machines) for factory in worker.factories.values())
            clean = bool(cleanup["confirmed"]) and remaining == 0 and shutdown_error is None and cleanup_error is None
            by_label = {item.label: item for item in probes}
            for report in reports:
                if not clean and not any(
                    issue.code == DiagnosisCode.CLEANUP_ERROR for issue in report["original"]["diagnoses"]
                ):
                    report["original"]["diagnoses"] = (
                        *report["original"]["diagnoses"],
                        Diagnosis(
                            DiagnosisCode.CLEANUP_ERROR,
                            "cleanup",
                            "infrastructure_or_runner",
                            "Worker shutdown or the exact-ID provider absence check did not confirm clean teardown.",
                            {
                                "remaining_owned_machines": remaining,
                                "provider_confirmed": cleanup["confirmed"],
                                "shutdown_exception": None if shutdown_error is None else type(shutdown_error).__name__,
                            },
                        ),
                    )
                remediation = report["remediation"]
                if label := remediation.get("probe"):
                    rerun = by_label[label]
                    remediation["assessment"] = assess_remediation(
                        by_label[report["original"]["label"]].row.spec,
                        rerun.row.spec,
                        rerun.result,
                        cleanup_confirmed=clean,
                    )
                    remediation["status"] = remediation["assessment"].status
            summary = {
                "assessment_completed": True,
                "qualification": "not_admitted",
                "grader_controls": "not_run",
                "entrypoint": "TaskRolloutWorkerSpec.build -> TaskRolloutWorker.generate",
                "model": args.model,
                "trace": "messages",
                "training_enabled": False,
                "checker_mutated_original_tasks": False,
                "cleanup_confirmed": clean,
                "remaining_owned_machines": remaining,
                "elapsed_seconds": time.monotonic() - started,
                "original_gate": "findings_require_review"
                if any(report["original"]["diagnoses"] for report in reports)
                else "no_error_observed",
                "reports": reports,
            }
            if shutdown_error is not None:
                summary["shutdown_diagnosis"] = shutdown_error.diagnosis
            if cleanup_error is not None:
                summary["provider_cleanup_diagnosis"] = cleanup_error.diagnosis
            write_json(output / "diagnostics.json", reports)
            write_json(output / "summary.json", summary)
            print(json.dumps(to_jsonable(summary), indent=2))
            if shutdown_error is not None and cleanup_error is not None:
                raise ExceptionGroup(
                    "Worker shutdown and provider verification failed", [shutdown_error, cleanup_error]
                )
            if shutdown_error is not None:
                raise shutdown_error
            if cleanup_error is not None:
                raise cleanup_error
            return summary
    finally:
        logger.removeHandler(observer)
        logger.setLevel(previous_level)
        write_json(output / "owned_sandboxes.json", {"sandbox_ids": observer.ids})


async def run_check(args: argparse.Namespace) -> dict[str, object]:
    if args.limit < 1:
        raise ValueError("Select at least one task")
    output = StoragePath(args.output)
    if output.exists():
        raise ValueError("Use a fresh output directory; do not overwrite prior evidence")
    output.mkdirs()
    try:
        return await execute_check(args, output)
    except Exception as error:
        diagnosis = error.diagnosis if isinstance(error, StageFailure) else exception_diagnosis("pipeline", error)
        write_json(
            output / "failure.json",
            {"assessment_completed": False, "diagnosis": diagnosis, "qualification": "not_admitted"},
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--launch-config", type=Path)
    endpoint = parser.add_mutually_exclusive_group(required=True)
    endpoint.add_argument("--base-url")
    endpoint.add_argument("--endpoint-job")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--http-timeout", type=float)
    parser.add_argument("--remediate", action="store_true", help="Try one allowlisted, versioned task repair per input")
    parser.add_argument(
        "--require-healthy", action="store_true", help="Exit 2 when original-task findings require review"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    summary = asyncio.run(run_check(args))
    if args.require_healthy and summary["original_gate"] != "no_error_observed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
