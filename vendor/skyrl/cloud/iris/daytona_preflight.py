"""Find and reclaim stale Daytona snapshots before submitting an RL job."""

import asyncio
import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from typing import Any
from urllib.parse import urlsplit

import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf
from rolloutengine.harness.core import Harness
from rolloutengine.models import TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from rolloutengine.validation import machine_requests
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, MachineCapability

from cloud.iris.rl_config_translation import CHECKPOINT_EXPORT_ENTRYPOINT, RL_ENTRYPOINTS, RLEntrypoint
from marinskyrl.agent_harnesses import AgentHarnessSettings, TaskAgentHarnesses
from marinskyrl.remote_io import filesystem_and_path
from marinskyrl.resource_locator import join_resource_path
from marinskyrl.runtime_options import shellbox_configs
from marinskyrl.task_sources import DirectoryDataSource, data_source
from skyrl_train.config.rollout_validation import FAMILY_COLUMN
from skyrl_train.config.utils import generation_context_limit
from skyrl_train.dataset.dataset import read_prompt_files
from skyrl_train.dataset.tasks import TASK_SPEC_COLUMN, canonical_row_task, source_row_task
from skyrl_train.evaluation_profiles import resolve_evaluation_profiles

logger = logging.getLogger(__name__)
ROUTING_BATCH_SIZE = 256


TaskSource = str | Mapping[str, Any]


def _source_uri(entry: TaskSource) -> str:
    if isinstance(entry, str):
        return entry
    source = data_source(entry)
    if not isinstance(source, DirectoryDataSource):
        raise ValueError(f"Daytona snapshot preflight requires task rows, got {source.kind}")
    return join_resource_path(source.uri, source.relative_path)


def _task_rows(uri: str) -> Iterator[Mapping[str, Any]]:
    """Read prompt rows, projecting only routing columns when available in Parquet."""
    if not urlsplit(uri).path.lower().endswith(".parquet"):
        yield from read_prompt_files([uri])
        return
    fs, path = filesystem_and_path(uri)
    with fs.open(path, "rb") as stream, pq.ParquetFile(stream) as parquet:
        columns = parquet.schema_arrow.names
        if TASK_ROLLOUT_COLUMN in columns:
            selected = [TASK_ROLLOUT_COLUMN]
        elif TASK_SPEC_COLUMN in columns:
            selected = [name for name in (TASK_SPEC_COLUMN, FAMILY_COLUMN) if name in columns]
        else:
            selected = None
        for batch in parquet.iter_batches(batch_size=ROUTING_BATCH_SIZE, columns=selected):
            yield from batch.to_pylist()


def _task_specs(sources: Sequence[TaskSource], sessions: Mapping[str, Any]) -> Iterator[TaskRolloutSpec]:
    """Yield lowered rollout specs from the inputs inspected for routing."""
    for entry in sources:
        uri = _source_uri(entry)
        with closing(_task_rows(uri)) as rows:
            for index, row in enumerate(rows):
                if TASK_ROLLOUT_COLUMN in row:
                    yield TaskRolloutSpec.from_artifact(row[TASK_ROLLOUT_COLUMN])
                elif TASK_SPEC_COLUMN in row:
                    yield canonical_row_task(row, environment_configs=sessions)
                else:
                    yield source_row_task(row, index, source_name=uri, environment_configs=sessions)


async def _no_tokenization(_payload: dict[str, Any]) -> Any:
    raise RuntimeError("Snapshot preflight cannot tokenize model requests")


def _agent_harnesses(config: DictConfig, sessions: Mapping[str, Any]) -> dict[str, Harness]:
    settings = sessions.get("agent_harnesses")
    if not settings:
        return {}
    generator = config.skyrl.generator
    return TaskAgentHarnesses(AgentHarnessSettings.model_validate(settings), _no_tokenization).bind(
        generation_context_limit(generator), int(generator.sampling_params.max_generate_length)
    )


def _uses_daytona_snapshots(
    sources: Sequence[TaskSource],
    sessions: Mapping[str, Any],
    deployment: ShellboxConfig,
    harnesses: Mapping[str, Harness],
) -> bool:
    if not sources:
        return False
    context = deployment.context()
    rows = _task_specs(sources, sessions)
    try:
        for spec in rows:
            harness = harnesses.get(spec.harness)
            capabilities = MachineCapability.NONE if harness is None else harness.required_machine_capabilities
            if any(
                context.primary_backend(request) == Backend.DAYTONA
                for request in machine_requests(spec, required_capabilities=capabilities)
            ):
                return True
    finally:
        rows.close()
    return False


def _snapshot_credentials(config: DictConfig) -> Iterator[str]:
    if config.runtime.entrypoint == CHECKPOINT_EXPORT_ENTRYPOINT:
        return
    settings = OmegaConf.select(config, "skyrl.environment.task_sessions")
    sessions = {} if settings is None else OmegaConf.to_container(settings, resolve=True)
    assert isinstance(sessions, dict)
    training, evaluation = shellbox_configs(sessions)
    generation = config.runtime.entrypoint == RL_ENTRYPOINTS[RLEntrypoint.GENERATE]
    training_key = None if generation else training.daytona_snapshot_credential()
    evaluation_key = evaluation.daytona_snapshot_credential()
    if training_key is None and evaluation_key is None:
        return
    harnesses = _agent_harnesses(config, sessions)
    if training_key is not None:
        if _uses_daytona_snapshots(config.inputs.train_data, sessions, training, harnesses):
            yield training_key
    if evaluation_key is not None:
        trainer = config.skyrl.trainer
        extra_evals = config.inputs.get("evaluation_data") or {}
        probe = trainer.get("mismatch_probe") or {}
        profiles = resolve_evaluation_profiles(config.skyrl)
        use_validation = generation or trainer.get("eval_interval", 0) > 0 or profiles or (
            probe.get("enabled") and probe.get("reuse_probe") is None
        )
        sources: list[TaskSource] = list(config.inputs.validation_data) if use_validation else []
        for name, profile in profiles.items():
            sources.extend(extra_evals[name] if name in extra_evals else (profile.data_files or ()))
        if _uses_daytona_snapshots(sources, sessions, evaluation, harnesses):
            yield evaluation_key


async def _purge_accounts(credentials: Sequence[str], secrets: Mapping[str, str]) -> None:
    from shellbox.backends.daytona.snapshot import purge_stale_snapshots  # noqa: PLC0415 - optional SDK

    for name in credentials:
        async with DaytonaConnection(api_key=secrets[name]).client_factory()() as client:
            report = await purge_stale_snapshots(client)
        logger.info(
            "Daytona snapshot preflight (%s): deleted=%d referenced=%d kept=%d pending_removal=%d",
            name,
            len(report.deleted),
            len(report.referenced),
            len(report.skipped) + len(report.unclassified),
            len(report.remaining),
        )


def purge_launch_snapshots(config: DictConfig, secrets: Mapping[str, str]) -> None:
    """Purge once per distinct credential used by a primary Daytona snapshot route."""
    names = dict.fromkeys(_snapshot_credentials(config))
    by_key = {secrets[name]: name for name in names}
    if by_key:
        asyncio.run(_purge_accounts(tuple(by_key.values()), secrets))
