"""Check TaskSpecs through the production rollout worker using a hosted chat policy."""

import argparse
import asyncio
import csv
from datetime import UTC, datetime
import io
import json
import logging
import os
import platform
import socket
from pathlib import Path
import time
from uuid import uuid4

from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from omegaconf import DictConfig, OmegaConf, open_dict
from openai import AsyncOpenAI
from rigging.filesystem.storage_path import StoragePath
from rigging.redaction import redact_value
from rigging.secrets import require_secret
from rolloutengine.agents.model_relay import VllmTokenizer
from rolloutengine.chat import ChatModel
from skyrl_train.config.utils import get_default_config, generation_context_limit
from skyrl_train.dataset.tasks import SourceTaskDataset
from skyrl_train.json_serialization import to_jsonable
from skyrl_train.rollouts.task_worker import TaskRolloutWorkerSpec
from skyrl_train.rollouts.workers import WorkerShard
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch
from transformers import AutoTokenizer

from cloud.iris.launch_config import load_launch_config


class SandboxEvidence(logging.Handler):
    """Record native backend creation events without wrapping machine factories."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        sandbox_id = record.__dict__.get("daytona_sandbox_id")
        if not isinstance(sandbox_id, str):
            return
        self.ids.append(sandbox_id)


def write_json(path: StoragePath, value: object) -> None:
    path.write_text(json.dumps(to_jsonable(value), indent=2) + "\n")


def check_config(launch: Path | None, output: StoragePath, max_output_tokens: int | None) -> DictConfig:
    """Bind a hosted check to a deployment recipe or the standard worker defaults."""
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
            # TaskSpec defines the image, workdir and setup, not a cloud allocation. For a container
            # check without a deployment document, reuse the standard image-machine resource profile.
            # Harness selection and tool declarations remain the production loader's responsibility.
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
        name = judge.api_key_env
        os.environ[name] = require_secret(name)


async def run_check(args: argparse.Namespace) -> None:
    if args.limit < 1:
        raise ValueError("Select at least one task")
    output = StoragePath(args.output)
    if output.exists():
        raise ValueError("Use a fresh output directory; task checks do not overwrite prior evidence")
    output.mkdirs()
    config = check_config(args.launch_config, output, args.max_output_tokens)
    write_json(output / "resolved_config.json", redact_value(OmegaConf.to_container(config, resolve=True)))
    tokenizer = AutoTokenizer.from_pretrained(
        config.trainer.policy.model.path, revision=args.tokenizer_revision
    )
    sessions = OmegaConf.to_container(config.environment.task_sessions, resolve=True)
    dataset = SourceTaskDataset(
        args.tasks, tokenizer, int(config.generator.max_input_length), environment_configs=sessions, num_workers=1
    )
    if not len(dataset):
        raise ValueError("No tasks remain after the production dataset loader's prompt filter")
    selected = range(min(args.limit, len(dataset)))
    rows = tuple(item["input"] for item in dataset.collate_fn([dataset[index] for index in selected]))
    write_json(output / "inputs.json", {
        "input_paths": args.tasks, "loaded_rows": len(dataset),
        "prompts_dropped_too_long": dataset.prompts_dropped_too_long,
        "selected": [{"task_id": row.spec.task.id, "spec": json.loads(row.spec.model_dump_json())} for row in rows],
        "tokenizer": str(config.trainer.policy.model.path), "tokenizer_revision": args.tokenizer_revision,
    })
    bind_credentials(config)
    endpoint = resolve_endpoint(args)
    key = require_secret(args.api_key_env)
    observer = SandboxEvidence()
    backend_logger = logging.getLogger("shellbox.backends.daytona.machine")
    previous_level = backend_logger.level
    backend_logger.setLevel(logging.INFO)
    backend_logger.addHandler(observer)
    metadata = BatchMetadata(None, "eval", evaluation="container-check")
    started = time.monotonic()
    try:
        async with AsyncOpenAI(base_url=endpoint, api_key=key, max_retries=0, timeout=args.http_timeout) as client:
            model = ChatModel(client, args.model, max_tokens=None, context_window=generation_context_limit(config.generator))
            worker = TaskRolloutWorkerSpec.from_config(config, []).build(
                tokenizer, WorkerShard(0, 1), message_model=model, prompt_tokenizer=VllmTokenizer(client, args.model)
            )
            try:
                await worker.startup()
                await worker.start_eval_session(run_name="container-check", eval_step=0, val_set_name=None)
                results = []
                timings = []
                for row in rows:
                    attempt_started = time.monotonic()
                    (result,) = await worker.generate(TaskRequestBatch((row,), batch_metadata=metadata))
                    results.append(result)
                    steps = [step for conversation in result.conversations for step in conversation.steps]
                    timings.append({
                        "stem": result.task_id, "n_residues": None, "n_pairs": None,
                        "mode": "production-worker-message-check",
                        "elapsed_seconds": sum(step.turn.metadata["model_call_seconds"] for step in steps),
                        "model_load_seconds": None, "total_seconds": time.monotonic() - attempt_started,
                        "model_nickname": args.model, "runner_tag": "iris" if iris_ctx().client is not None else "local",
                        "gpu_name": None, "gpu_total_memory_gb": None, "gpu_compute_capability": None,
                        "hostname": socket.gethostname(), "platform": platform.platform(), "torch_version": None,
                        "timestamp_utc": datetime.now(UTC).isoformat(), "completed_model_turns": len(steps),
                    })
                    write_json(output / "rollouts.json", results)
                    stream = io.StringIO()
                    writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
                    writer.writeheader()
                    writer.writerows(timings)
                    (output / "timings.csv").write_text(stream.getvalue())
            finally:
                try:
                    await worker.stop_eval_session()
                finally:
                    await worker.shutdown()
            summary = {
                "entrypoint": "TaskRolloutWorkerSpec.build -> TaskRolloutWorker.generate",
                "model": args.model, "trace": "messages", "training_enabled": False,
                "uses_launch_document": args.launch_config is not None,
                "checker_mutated_task_contracts": False, "owned_sandbox_ids": observer.ids,
                "remaining_owned_machines": sum(len(factory.machines) for factory in worker.factories.values()),
                "elapsed_seconds": time.monotonic() - started,
                "results": [{"task_id": result.task_id, "grade": to_jsonable(result.grade),
                             "failure": to_jsonable(result.failure), "stop_reason": result.stop_reason,
                             "tool_calls": sum(len(step.turn.message.get("tool_calls", []))
                                               for conversation in result.conversations for step in conversation.steps)}
                            for result in results],
            }
            write_json(output / "summary.json", summary)
            print(json.dumps(summary, indent=2))
            if any(result.failure is not None for result in results):
                raise RuntimeError("Task execution failed; inspect native rollout records before scoring")
    except Exception as error:
        write_json(output / "failure.json", {"exception_type": type(error).__name__, "training_enabled": False})
        raise
    finally:
        backend_logger.removeHandler(observer)
        backend_logger.setLevel(previous_level)
        write_json(output / "owned_sandboxes.json", {"sandbox_ids": observer.ids})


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
    parser.add_argument("--http-timeout", type=float, help="Optional transport deadline; otherwise task limits apply")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_check(args))


if __name__ == "__main__":
    main()
