"""Find and reclaim stale Daytona snapshots before submitting an RL job."""

import asyncio
import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf
from rolloutengine.agents.pi.agent import PI_HARNESS
from rolloutengine.agents.pi.worker import WORKER_PI_HARNESS
from rolloutengine.models import TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from rolloutengine.validation import machine_requests
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.deployment import ShellboxConfig
from shellbox.http_service import HTTP_SERVICE_CAPABILITIES
from shellbox.machine import Backend, MachineCapability

from cloud.iris.rl_config_translation import CHECKPOINT_EXPORT_ENTRYPOINT, RL_ENTRYPOINTS, RLEntrypoint
from marinskyrl.remote_io import filesystem_and_path
from marinskyrl.resource_locator import join_resource_path
from marinskyrl.runtime_options import shellbox_configs
from marinskyrl.task_sources import DirectoryDataSource, data_source
from skyrl_train.config.rollout_validation import FAMILY_COLUMN
from skyrl_train.dataset.tasks import TASK_SPEC_COLUMN, canonical_row_task, source_row_task

logger = logging.getLogger(__name__)
ROUTING_BATCH_SIZE = 256


def _task_specs(sources: Sequence[Mapping[str, Any]], sessions: Mapping[str, Any]) -> Iterator[TaskRolloutSpec]:
    """Read the same pinned task rows as the worker, without staging or tokenizing prompts."""
    for fields in sources:
        source = data_source(fields)
        if not isinstance(source, DirectoryDataSource):
            raise ValueError(f"Daytona snapshot preflight requires task rows, got {source.kind}")
        uri = join_resource_path(source.uri, source.relative_path)
        fs, path = filesystem_and_path(uri)
        with fs.open(path, "rb") as stream, pq.ParquetFile(stream) as parquet:
            columns = parquet.schema_arrow.names
            if TASK_ROLLOUT_COLUMN in columns:
                for batch in parquet.iter_batches(batch_size=ROUTING_BATCH_SIZE, columns=[TASK_ROLLOUT_COLUMN]):
                    for row in batch.column(0):
                        yield TaskRolloutSpec.from_artifact(row.as_py())
            elif TASK_SPEC_COLUMN in columns:
                selected = [name for name in (TASK_SPEC_COLUMN, FAMILY_COLUMN) if name in columns]
                for batch in parquet.iter_batches(batch_size=ROUTING_BATCH_SIZE, columns=selected):
                    for row in batch.to_pylist():
                        yield canonical_row_task(row, environment_configs=sessions)
            else:
                for index, row in enumerate(
                    row for batch in parquet.iter_batches(batch_size=ROUTING_BATCH_SIZE) for row in batch.to_pylist()
                ):
                    yield source_row_task(row, index, source_name=uri, environment_configs=sessions)


def _uses_daytona_snapshots(
    sources: Sequence[Mapping[str, Any]], sessions: Mapping[str, Any], deployment: ShellboxConfig
) -> bool:
    if not sources:
        return False
    context = deployment.context()
    rows = _task_specs(sources, sessions)
    try:
        for spec in rows:
            capabilities = (
                HTTP_SERVICE_CAPABILITIES
                if spec.harness in {PI_HARNESS, WORKER_PI_HARNESS}
                else MachineCapability.NONE
            )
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
    if not generation and (credential := training.daytona_snapshot_credential()):
        if _uses_daytona_snapshots(config.inputs.train_data, sessions, training):
            yield credential
    if credential := evaluation.daytona_snapshot_credential():
        trainer = config.skyrl.trainer
        extra_evals = config.inputs.get("evaluation_data") or {}
        probe = trainer.get("mismatch_probe") or {}
        profiles = any(callback.get("additional_evaluations") for callback in trainer.get("callbacks") or ())
        use_validation = generation or trainer.get("eval_interval", 0) > 0 or profiles or (
            probe.get("enabled") and probe.get("reuse_probe") is None
        )
        sources = list(config.inputs.validation_data) if use_validation else []
        sources.extend(source for group in extra_evals.values() for source in group)
        if _uses_daytona_snapshots(sources, sessions, evaluation):
            yield credential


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
