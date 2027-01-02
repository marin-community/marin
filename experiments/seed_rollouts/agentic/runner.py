# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one teacher's agentic seed-task shard queue in one region against one served endpoint.

The plan gives every (task, teacher) pair one rollout in eight passes, and each teacher works through
its own shard queue at its own speed. One runner holds one subset of that queue: a strided slice when a
teacher's queue is split across several replicas, so every replica stays in the same pass. Each shard
is resumable through ``marin.rollouts.shards``, so a preemption loses only the shard in flight, and a
finished shard's rows are left alone.

Every shard's ledger row is written under ``<out-root>/ledger/<shard-id>.json`` as it finishes, which
is what the coordinator's check-ins read.

    uv run --no-sync python experiments/seed_rollouts/agentic/runner.py \
      --manifest s3://.../agentic/manifest.parquet --teacher deepseek-v4.1-flash-1214 \
      --region cw-rno2a --endpoint /serve/teacher-deepseek --concurrency 24
"""

import argparse
import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

import httpx
import pyarrow.parquet as pq
from iris.client.client import iris_ctx
from levanter.compat.hf_checkpoints import load_tokenizer
from marin.evaluation.task_worker import MODEL_REQUEST_RETRIES, execution_config
from marin.inference.routing import DEFAULT_REGISTRATION_WAIT_SECONDS, openai_base_url, router_for
from marin.rollouts import shards
from marin.rollouts.evaluation import (
    EpisodeBudget,
    EvaluationInfrastructureError,
    EvaluationRunConfig,
    HarnessFactory,
    JudgeIdentity,
    ModelIdentity,
    TrialScope,
)
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret
from rolloutengine.agents.model_relay import VllmTokenizer
from rolloutengine.agents.opencode.agent import OPENCODE_HARNESS, OPENCODE_INSTALL, OpencodeOptions, opencode_harness
from rolloutengine.agents.pi.agent import PiOptions, PiThinking, PiThinkingFormat, pi_harness
from rolloutengine.agents.pi.install import PiInstall
from rolloutengine.chat import ChatModel
from rolloutengine.completion import CompletionModel
from rolloutengine.harness.conversational import CONVERSATIONAL_HARNESS, ConversationalToolUseHarness
from rolloutengine.harness.core import Harness
from rolloutengine.harness.providers import default_tool_providers
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import RolloutLimits
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account
from shellbox.deployment import ShellboxConfig
from shellbox.machine import DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES, Backend, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.runtime.shell import ShellToolConfig
from verifyit.modes.grade_judge import JudgeConnection

from experiments.seed_rollouts.agentic.geoguesser import INTERFACE as GEOGUESSER_INTERFACE
from experiments.seed_rollouts.agentic.geoguesser import GeoGuesserProvider
from experiments.seed_rollouts.agentic.office_desktop import INTERFACE as OFFICE_DESKTOP_INTERFACE
from experiments.seed_rollouts.agentic.office_desktop import (
    OfficeDesktopProvider,
    desktop_request_image_limit,
    office_desktop_model,
    task_declares_office_desktop,
)
from experiments.seed_rollouts.agentic.placement import verified_vision_slots
from experiments.seed_rollouts.agentic.teachers import Teacher, teachers
from experiments.seed_rollouts.agentic.toolscale import INTERFACE as TOOLSCALE_INTERFACE
from experiments.seed_rollouts.agentic.toolscale import ToolScaleProvider
from experiments.seed_rollouts.autobalance.conversational_schemas import conversational_tool
from experiments.seed_rollouts.source_holds import (
    ROLLOUT_ADMISSION_BLOCKED_SOURCES,
    includes_legacy_silicongym_tasks,
)
from experiments.seed_rollouts.training_quarantine import pack_training_exclusion

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("seed-agentic-runner")

# The pinned Pi bundle the harness installs into task images that ship none: pool environments carry
# the task's own toolchain, never Pi or Node.
PI_INSTALL = PiInstall(
    node_url="https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-x64.tar.xz",
    node_sha256="d97f6cf3dcda8aac8401ffc168b0e6b6debb387a10816752e40e4bc88de33fa2",
    package="@earendil-works/pi-coding-agent@0.87.0",
    version="0.87.0",
)
# The provider's per-sandbox maximum, which a larger request is refused for.
SANDBOX_CPUS = 4
SANDBOX_MEMORY_MB = 8192
SANDBOX_DISK_MB = 10 * 1024
SANDBOX_CLAIMANT_LABEL = "marin_shard_claimant"
DEFAULT_MAX_TOKENS = 32768
SOURCE_MAX_TOKENS = {"ccore/ThreeJS-3D-Scenes-v2": 65536}
PROGRAMGYM_SOURCE = "ProgramGym/programgym-1648"
SYSTEMVERILOG_SOURCE = "AI-Institute-BSC/SystemVerilog-RL-12k"
CUA_DESKTOP_SOURCE = "xlangai/CUA-Gym"
PROGRAMGYM_OUTPUT_BYTES = 4_096
PROGRAMGYM_CONTEXT_RESERVE_DIVISOR = 16
MODEL_TURN_TIMEOUT = 3600.0
"""A single model reply's deadline: long enough for maximum reasoning effort on a long prompt."""
EPISODE_TIMEOUT = 7200.0
"""How long one agent episode may run; a task that needs longer is rare, and this bounds a stuck agent."""
ATTEMPT_TIMEOUT = EPISODE_TIMEOUT + 600.0
SANDBOX_ORG_KEYS = ACCOUNT_KEY_ENVS
TOGETHER_JUDGE_HOST = "api.together.xyz"
TOGETHER_JUDGE_BASE_URL = f"https://{TOGETHER_JUDGE_HOST}/v1"
TOGETHER_JUDGE_MODEL = "zai-org/GLM-5.3-Flash"


@dataclass(frozen=True)
class QueueRow:
    """One manifest row with the queue position that orders it."""

    shard: shards.ShardRow
    pass_number: int
    queue_position: int


def read_queue(manifest: str, teacher: str, region: str, stream: int) -> list[QueueRow]:
    """The shards one runner owns, in queue order."""
    with StoragePath(manifest).open("rb") as handle:
        rows = pq.read_table(handle).to_pylist()
    queue = []
    for row in rows:
        if row["source"] in ROLLOUT_ADMISSION_BLOCKED_SOURCES:
            continue
        if row["teacher"] != teacher or row["region"] != region or int(row["runner_stream"]) != stream:
            continue
        shard = shards.ShardRow.model_validate(row)
        queue.append(QueueRow(shard=shard, pass_number=int(row["pass"]), queue_position=int(row["queue_position"])))
    queue.sort(key=lambda item: (item.pass_number, item.queue_position))
    return queue


def sandbox_claimant_id(job: str) -> str:
    """Return a provider-safe label value for an Iris claimant."""
    return hashlib.blake2s(job.encode(), digest_size=12).hexdigest()


def shard_uses_office_desktop(shard: shards.ShardRow) -> bool:
    """True when any pool row in the shard requires the office desktop provider."""
    rows = shards.read_seed_rows(shard.pool, shard.task_keys)
    for position, key in enumerate(shard.task_keys):
        row = rows.get(key)
        if row is None:
            continue
        task = shards.seed_task_spec(row, shard=shard, source_row=f"{shard.shard_id}:{position}")
        if task_declares_office_desktop(task):
            return True
    return False


def run_config(
    teacher: Teacher,
    *,
    org: str,
    concurrency: int,
    backend: str = "daytona",
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> EvaluationRunConfig:
    """The run's identity and limits for one teacher, one sandbox account and one replica's rate.

    ``backend`` selects where a task's machine runs: Daytona for the providers' managed sandboxes, or the
    local bwrap backend on the runner's own CPU host for an image whose disk needs pass Daytona's 10 GB
    cap (the Lean grader's Mathlib image does not fit in a Daytona sandbox).
    """
    return EvaluationRunConfig(
        model=ModelIdentity(
            name=teacher.served_model,
            revision=teacher.revision,
            tokenizer=teacher.repo,
            tokenizer_revision=teacher.revision,
            context_window=teacher.context_window,
            serving={"max_model_len": str(teacher.context_window)},
        ),
        max_tokens=max_tokens,
        generation_extra_body=dict(teacher.extra_gen_kwargs),
        chat_template_kwargs=dict(teacher.chat_template_kwargs),
        thinking_off_template_kwargs=dict(teacher.thinking_off_template_kwargs),
        agent_extra_body=dict(teacher.agent_extra_body),
        judge=(
            JudgeIdentity(
                deployment="together",
                default_model=TOGETHER_JUDGE_MODEL,
                models={TOGETHER_JUDGE_MODEL: TOGETHER_JUDGE_MODEL},
            )
            if get_secret("TOGETHER_API_KEY")
            else JudgeIdentity(
                deployment="in-cluster-vllm",
                default_model=teacher.served_model,
                models={teacher.served_model: teacher.revision},
            )
        ),
        pi_thinking_format=PiThinkingFormat(teacher.thinking_format),
        terminus_interleaved_thinking=teacher.interleaved_thinking,
        concurrency=concurrency,
        limits=RolloutLimits(
            max_turns=None,
            max_total_tokens=None,
            model_turn_timeout=MODEL_TURN_TIMEOUT,
            tool_turn_timeout=None,
            total_turn_timeout=EPISODE_TIMEOUT,
            attempt_timeout=ATTEMPT_TIMEOUT,
            verifier_timeout=None,
            cleanup_timeout=60,
        ),
        deployment=(
            ShellboxConfig(order=(Backend.LOCAL,))
            if backend == "local"
            else ShellboxConfig(
                order=(Backend.DAYTONA,),
                options={
                    Backend.DAYTONA: {
                        "api_key_env": SANDBOX_ORG_KEYS[Account(org)],
                        "image_build": "declarative",
                    }
                },
            )
        ),
        task_machine=MachineRuntimeSpec(
            network=NetworkPolicy.ALLOW,
            cpus=SANDBOX_CPUS,
            memory_mb=SANDBOX_MEMORY_MB,
            # The local bwrap backend does not quota disk; Daytona caps it at the provider maximum.
            storage_mb=None if backend == "local" else SANDBOX_DISK_MB,
            gpus=0,
            startup_timeout=900,
            cleanup_timeout=60,
        ),
    )


def harnesses(
    config: EvaluationRunConfig,
    client,
    teacher: Teacher,
    *,
    shell_output_limit_bytes: int = DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
) -> dict[str, HarnessFactory]:
    """Standard agentic harnesses (pi, opencode, shell) with pinned installs for pool images."""
    tokenizer = VllmTokenizer(client, config.model.name)
    assert config.pi_thinking_format is not None
    options = PiOptions(
        model=config.model.name,
        thinking_format=config.pi_thinking_format,
        max_input_tokens=config.model.context_window,
        max_output_tokens=config.max_tokens,
        install=PI_INSTALL,
        thinking=None if teacher.thinking is None else PiThinking(teacher.thinking),
        input_modalities=teacher.input_modalities,
    )

    def opencode(_agent, budget: EpisodeBudget) -> Harness:
        return opencode_harness(
            OpencodeOptions(
                model=config.model.name,
                max_input_tokens=budget.max_input_tokens,
                max_output_tokens=budget.max_output_tokens,
                install=OPENCODE_INSTALL,
            )
        )

    return {
        "pi": lambda _agent, _budget: pi_harness(options, tokenizer),
        OPENCODE_HARNESS: opencode,
        "shell": lambda _agent, _budget: ShellHarness(
            command_timeout=None,
            output_limit_bytes=shell_output_limit_bytes,
            shell_tool=ShellToolConfig(name="bash", command_parameter="command"),
            tools={
                **default_tool_providers(client=client, model=config.model.name),
                GEOGUESSER_INTERFACE: GeoGuesserProvider(),
                OFFICE_DESKTOP_INTERFACE: OfficeDesktopProvider(),
                TOOLSCALE_INTERFACE: ToolScaleProvider(),
            },
        ),
        CONVERSATIONAL_HARNESS: lambda _agent, _budget: ConversationalToolUseHarness(
            client=client,
            model=config.model.name,
            tool_adapter=conversational_tool,
        ),
    }


class EndpointRefreshingTransport(httpx.AsyncHTTPTransport):
    """Resolve an Iris endpoint dynamically so teacher pod restarts do not pin the runner to a dead IP."""

    def __init__(self, endpoint_name: str, *, wait_seconds: float = DEFAULT_REGISTRATION_WAIT_SECONDS) -> None:
        super().__init__()
        self._router = router_for(endpoint_name)
        self._wait_seconds = wait_seconds

    async def _pick_base(self) -> httpx.URL:
        base = await asyncio.to_thread(self._router.base_url, wait_seconds=self._wait_seconds)
        return httpx.URL(base)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(3):
            base = await self._pick_base()
            rewritten = request.url.copy_with(scheme=base.scheme, host=base.host, port=base.port)
            new_req = httpx.Request(
                method=request.method,
                url=rewritten,
                headers=request.headers,
                stream=request.stream,
                extensions=request.extensions,
            )
            try:
                return await super().handle_async_request(new_req)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as err:
                last_error = err
                self._router.record_connection_failure(str(base))
                logger.warning(
                    "Endpoint %s connection error to %s (attempt %d/3), refreshing instances: %s",
                    self._router.name,
                    base,
                    attempt + 1,
                    err,
                )
        assert last_error is not None
        raise last_error


def resolve_endpoint(name: str, wait: float) -> str:
    """The OpenAI base URL of the least-outstanding live replica, waiting for one to answer."""
    return openai_base_url(name, wait_seconds=wait)


def current_root() -> str:
    """The root job that owns this task, for the ledger."""
    parts = str(iris_ctx().job_id).strip("/").split("/")
    return "/" + "/".join(parts[:2])


def write_ledger(out_root: str, entry: dict[str, Any]) -> None:
    """Record one shard's state where the coordinator's check-ins read it."""
    path = StoragePath(f"{out_root.rstrip('/')}/ledger/{entry['shard_id']}.json")
    path.parent.mkdirs()
    path.write_text(json.dumps({**entry, "updated_at": datetime.now(UTC).isoformat()}, indent=1, sort_keys=True))


def written_rows(rollout_parquet: str) -> list[dict[str, Any]]:
    """The shard's rollout rows as the parquet holds them."""
    path = StoragePath(rollout_parquet)
    if not path.exists():
        return []
    with path.open("rb") as handle:
        return pq.read_table(handle).to_pylist()


async def run_one(
    queue_row: QueueRow,
    *,
    teacher: Teacher,
    org: str,
    concurrency: int,
    endpoint_name: str,
    corpus_root: str,
    archive_root: str,
    rollout_parquet: str,
    endpoint: str,
    backend: str = "daytona",
    accept_observed_egress: bool = False,
    claimant: str | None = None,
    report_pending_trials: Callable[[int], Awaitable[None]] | None = None,
    trial_scope: TrialScope | None = None,
    verify_claim: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run one shard to its current end and report what it wrote."""
    shard = queue_row.shard
    bounded_context = shard.source == PROGRAMGYM_SOURCE and shard.harness == shards.HARNESS_SHELL
    max_tokens = SOURCE_MAX_TOKENS.get(shard.source, DEFAULT_MAX_TOKENS)
    if bounded_context:
        max_tokens = min(max_tokens, max(1, teacher.context_window // PROGRAMGYM_CONTEXT_RESERVE_DIVISOR))
    config = execution_config(
        run_config(
            teacher,
            org=org,
            concurrency=concurrency,
            backend=backend,
            max_tokens=max_tokens,
        )
    )
    # Agent episodes render inside their harness, which uses the serving endpoint's tokenizer.
    tokenizer = None
    if trial_scope is None or not shard.agentic:
        tokenizer = await asyncio.to_thread(
            load_tokenizer,
            config.model.tokenizer,
            revision=config.model.tokenizer_revision,
            trust_remote_code=teacher.trust_remote_code,
        )
    failure: Exception | None = None
    started = time.monotonic()

    async def run() -> None:
        together_key = get_secret("TOGETHER_API_KEY")
        judge_conn = (
            JudgeConnection(
                base_url=TOGETHER_JUDGE_BASE_URL,
                api_key=together_key,
                default_model=TOGETHER_JUDGE_MODEL,
            )
            if together_key
            else JudgeConnection(
                base_url=endpoint,
                api_key="unused",
                default_model=config.model.name,
            )
        )
        deployment_config = config.deployment
        if backend == "daytona" and (claimant or accept_observed_egress):
            if accept_observed_egress and config.task_secrets:
                raise ValueError("Observed Daytona egress requires a secret-free task configuration")
            daytona = deployment_config.options[Backend.DAYTONA]
            if claimant:
                daytona = {**daytona, "labels": {SANDBOX_CLAIMANT_LABEL: sandbox_claimant_id(claimant)}}
            if accept_observed_egress:
                daytona = {**daytona, "accept_observed_egress": True}
                if shard.source in (SYSTEMVERILOG_SOURCE, CUA_DESKTOP_SOURCE):
                    daytona["image_build"] = "snapshot"
            deployment_config = deployment_config.model_copy(
                update={
                    "options": {
                        **deployment_config.options,
                        Backend.DAYTONA: daytona,
                    }
                }
            )
        deployment = deployment_config.context(cleanup_timeout=config.limits.cleanup_timeout)
        http_client = httpx.AsyncClient(
            transport=EndpointRefreshingTransport(endpoint_name),
            timeout=config.limits.model_turn_timeout,
        )
        client = AsyncOpenAI(
            base_url=endpoint,
            api_key="unused",
            max_retries=MODEL_REQUEST_RETRIES,
            timeout=config.limits.model_turn_timeout,
            http_client=http_client,
        )
        async with client, deployment as machines:
            chat_model = ChatModel(
                client,
                config.model.name,
                max_tokens=None,
                context_window=teacher.context_window if bounded_context else None,
            )
            uses_office_desktop = await asyncio.to_thread(shard_uses_office_desktop, shard)
            image_limit = desktop_request_image_limit(endpoint_name, config.model.name, teacher.label)
            model = office_desktop_model(chat_model, image_limit=image_limit) if uses_office_desktop else chat_model
            await shards.run_shard(
                shard,
                corpus_root=corpus_root,
                archive_root=archive_root,
                rollout_parquet=rollout_parquet,
                config=config,
                model=model,
                machines=machines,
                harnesses=harnesses(
                    config,
                    client,
                    teacher,
                    shell_output_limit_bytes=(
                        PROGRAMGYM_OUTPUT_BYTES if bounded_context else DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES
                    ),
                ),
                completion_model=CompletionModel(client, config.model.name),
                tokenizer=tokenizer,
                judge_connection=judge_conn,
                report_pending_trials=report_pending_trials,
                training_exclusion=pack_training_exclusion,
                trial_scope=trial_scope,
                verify_claim=verify_claim,
            )

    try:
        await run()
    except EvaluationInfrastructureError as error:
        # A shard that finished some tasks keeps them; the rest retry in a later shard.
        failure = error
    except Exception as error:
        # A shard whose first attempts all fail the same way raises out of the pass, and one teacher
        # that cannot serve a harness at all must not take its whole queue down with it.
        logger.exception("Shard %s raised out of its pass", shard.shard_id)
        failure = error
    rows = await asyncio.to_thread(written_rows, rollout_parquet)
    completed_rows = sum(1 for row in rows if row.get("outcome") not in shards.RETRYABLE_OUTCOMES)
    complete = completed_rows == len(shard.task_keys) and failure is None
    return {
        "shard_id": shard.shard_id,
        "teacher": shard.teacher,
        "region": shard.region,
        "endpoint": endpoint_name,
        "org": org,
        "pass": queue_row.pass_number,
        "tasks": len(shard.task_keys),
        "rows_written": len(rows),
        "failures": len(rows) - completed_rows,
        "wall_seconds": round(time.monotonic() - started, 1),
        "state": "complete" if complete else "partial",
        "error": None if failure is None else str(failure)[:400],
        "root": current_root(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Agentic shard manifest parquet.")
    parser.add_argument("--teacher", required=True, help="Teacher label, as the manifest names it.")
    parser.add_argument("--region", required=True, help="Cluster this runner works in.")
    parser.add_argument("--endpoint", required=True, help="Endpoint name serving the teacher in this region.")
    parser.add_argument("--concurrency", type=int, required=True, help="Sandboxes in flight in this runner.")
    parser.add_argument("--out-root", required=True, help="Root for the shards' corpora, archives and ledger.")
    parser.add_argument("--stream", type=int, required=True, help="This runner's slot in its teacher's placement.")
    parser.add_argument("--vision-receipt", help="Verified production text and image probes for the selected endpoint.")
    parser.add_argument("--max-shards", type=int, default=None, help="Stop after this many shards.")
    parser.add_argument(
        "--revisit-passes",
        type=int,
        default=2,
        help="Extra passes over shards that finished with tasks still pending on infrastructure.",
    )
    parser.add_argument(
        "--stop-after-empty",
        type=int,
        default=2,
        help="Stop the stream after this many consecutive shards that write no rows.",
    )
    parser.add_argument("--wait-endpoint", type=float, default=1800, help="Seconds to wait for the endpoint.")
    parser.add_argument(
        "--backend",
        default="daytona",
        choices=("daytona", "local"),
        help="Where a task's machine runs: a Daytona sandbox, or the runner host's local bwrap backend.",
    )
    parser.add_argument(
        "--start-delay",
        type=float,
        default=0.0,
        help="Seconds to wait before the first shard, so a fleet restart does not burst the provider's create rate.",
    )
    arguments = parser.parse_args()
    configure_coreweave_s3()
    teacher = teachers()[arguments.teacher]
    if arguments.vision_receipt:
        receipt = json.loads(StoragePath(arguments.vision_receipt).read_text())
        label, slot = verified_vision_slots(receipt)[arguments.endpoint]
        if (label, slot.region, slot.stream) != (arguments.teacher, arguments.region, arguments.stream):
            raise ValueError("The vision receipt does not certify this runner's placement")
        if "image" not in teacher.input_modalities:
            teacher = replace(teacher, input_modalities=(*teacher.input_modalities, "image"))
    queue = read_queue(arguments.manifest, arguments.teacher, arguments.region, arguments.stream)
    if arguments.max_shards is not None:
        queue = queue[: arguments.max_shards]
    logger.info(
        "%s %s stream %d on %s: %d shards, %d tasks",
        arguments.teacher,
        arguments.region,
        arguments.stream,
        arguments.endpoint,
        len(queue),
        sum(len(row.shard.task_keys) for row in queue),
    )
    endpoint = resolve_endpoint(arguments.endpoint, arguments.wait_endpoint)
    if arguments.start_delay > 0:
        logger.info("%s: waiting %.0f s before its first shard", arguments.endpoint, arguments.start_delay)
        time.sleep(arguments.start_delay)
    pending: list[QueueRow] = []
    empty = 0
    for queue_row in queue:
        entry = run_shard_row(
            queue_row,
            teacher=teacher,
            concurrency=arguments.concurrency,
            endpoint_name=arguments.endpoint,
            out_root=arguments.out_root,
            endpoint=endpoint,
            backend=arguments.backend,
        )
        if entry["state"] != "complete":
            pending.append(queue_row)
        empty = 0 if entry["rows_written"] else empty + 1
        if empty >= arguments.stop_after_empty:
            logger.error(
                "%s: %d consecutive shards wrote nothing, so this stream stops instead of failing the queue",
                arguments.endpoint,
                empty,
            )
            return
    # A task whose attempt failed on infrastructure (a quota rejection during a restart, a lost sandbox)
    # stays pending, so give those shards one more pass rather than leaving gaps in the pass.
    for attempt in range(arguments.revisit_passes):
        if not pending:
            return
        logger.info("%s: revisiting %d incomplete shards", arguments.endpoint, len(pending))
        progressed = 0
        still: list[QueueRow] = []
        for queue_row in pending:
            entry = run_shard_row(
                queue_row,
                teacher=teacher,
                concurrency=arguments.concurrency,
                endpoint_name=arguments.endpoint,
                out_root=arguments.out_root,
                endpoint=endpoint,
                backend=arguments.backend,
            )
            if entry["state"] != "complete":
                still.append(queue_row)
            progressed += int(entry["rows_written"] or 0)
        logger.info(
            "%s: revisit %d left %d incomplete and wrote %d rows", arguments.endpoint, attempt, len(still), progressed
        )
        pending = still
        if not progressed:
            return


async def run_shard_row_async(
    queue_row: QueueRow,
    *,
    teacher: Teacher,
    concurrency: int,
    endpoint_name: str,
    out_root: str,
    endpoint: str,
    backend: str = "daytona",
    accept_observed_egress: bool = False,
    claimant: str | None = None,
    report_pending_trials: Callable[[int], Awaitable[None]] | None = None,
    trial_scope: TrialScope | None = None,
    verify_claim: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Record a shard as running, run it, and record what it produced."""
    shard = queue_row.shard
    if shard.source in ROLLOUT_ADMISSION_BLOCKED_SOURCES:
        raise ValueError(f"Shard {shard.shard_id} contains an Atlas-excluded source")
    if includes_legacy_silicongym_tasks(shard.task_ids, shard.task_keys, pool_revision=shard.pool_revision):
        raise ValueError(f"Shard {shard.shard_id} contains invalid legacy SiliconGym tasks")
    owner = claimant or current_root()
    if shard.sandbox_org not in SANDBOX_ORG_KEYS:
        raise ValueError(f"Shard {shard.shard_id} names no sandbox account")
    await asyncio.to_thread(
        write_ledger,
        out_root,
        {
            "shard_id": shard.shard_id,
            "teacher": shard.teacher,
            "region": shard.region,
            "root": owner,
            "state": "running",
            "rows_written": None,
            "failures": None,
        },
    )
    root = out_root.rstrip("/")
    entry = await run_one(
        queue_row,
        teacher=teacher,
        org=shard.sandbox_org,
        concurrency=concurrency,
        endpoint_name=endpoint_name,
        corpus_root=f"{root}/corpora",
        archive_root=f"{root}/archives",
        rollout_parquet=f"{root}/rollouts/{shard.shard_id}.parquet",
        endpoint=endpoint,
        backend=backend,
        accept_observed_egress=accept_observed_egress,
        claimant=claimant,
        report_pending_trials=report_pending_trials,
        trial_scope=trial_scope,
        verify_claim=verify_claim,
    )
    entry["root"] = owner
    await asyncio.to_thread(write_ledger, out_root, entry)
    print(json.dumps(entry, sort_keys=True), flush=True)
    return entry


def run_shard_row(
    queue_row: QueueRow,
    *,
    teacher: Teacher,
    concurrency: int,
    endpoint_name: str,
    out_root: str,
    endpoint: str,
    backend: str = "daytona",
    accept_observed_egress: bool = False,
    claimant: str | None = None,
    report_pending_trials: Callable[[int], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Run a shard with its own trial slots."""
    return asyncio.run(
        run_shard_row_async(
            queue_row,
            teacher=teacher,
            concurrency=concurrency,
            endpoint_name=endpoint_name,
            out_root=out_root,
            endpoint=endpoint,
            backend=backend,
            accept_observed_egress=accept_observed_egress,
            claimant=claimant,
            report_pending_trials=report_pending_trials,
        )
    )


if __name__ == "__main__":
    main()
