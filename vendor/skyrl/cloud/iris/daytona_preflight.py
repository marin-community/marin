"""Find and reclaim stale Daytona snapshots before submitting an RL job."""

import asyncio
import logging
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Never

from omegaconf import DictConfig, OmegaConf
from rolloutengine.harness.core import Harness
from rolloutengine.models import TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from rolloutengine.validation import machine_requests
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, MachineCapability
from transformers import PreTrainedTokenizerBase

from cloud.iris.paths import resolve_repo_path
from cloud.iris.rl_config_translation import (
    CHECKPOINT_EXPORT_ENTRYPOINT,
    RL_ENTRYPOINTS,
    RLEntrypoint,
    TaskLocalSkyRLValues,
    apply_task_local_values,
)
from cloud.iris.task_runtime import prepare_policy_model, prepare_policy_tokenizer
from marinskyrl.agent_harnesses import AgentHarnessSettings, TaskAgentHarnesses
from marinskyrl.resource_locator import RolloutModelLoading, is_cloud_uri, join_resource_path
from marinskyrl.runtime_options import shellbox_configs
from marinskyrl.task_sources import DirectoryDataSource, data_source
from skyrl_train.config.utils import generation_context_limit
from skyrl_train.dataset.tasks import SourceTaskDataset
from skyrl_train.evaluation_profiles import needs_validation_data, resolve_evaluation_profiles
from skyrl_train.inference_engines.chat_template import get_custom_chat_template
from skyrl_train.tokenizer import create_tokenizer
from skyrl_train.utils.trainer_utils import select_evaluation_dataset

logger = logging.getLogger(__name__)


def _source_uri(entry: Mapping[str, Any]) -> str:
    source = data_source(entry)
    if not isinstance(source, DirectoryDataSource):
        raise ValueError(f"Daytona snapshot preflight requires task rows, got {source.kind}")
    return join_resource_path(source.uri, source.relative_path)


def _policy_tokenizer(config: DictConfig) -> PreTrainedTokenizerBase:
    model = config.inputs.model
    source = model.tokenizer_uri or model.uri
    revision = model.tokenizer_revision
    if is_cloud_uri(source):
        if model.tokenizer_uri:
            staged = prepare_policy_tokenizer(Namespace(policy_tokenizer=source, policy_tokenizer_revision=revision))
            assert staged is not None
            source = staged.local_path
        else:
            staged_model = prepare_policy_model(
                Namespace(
                    model_source_uri=source,
                    model_source_identity=model.identity,
                    runtime_profile=config.runtime.profile,
                    rollout_model_loading=RolloutModelLoading.STREAM,
                )
            )
            assert staged_model is not None
            source = staged_model.local_path
        revision = None

    skyrl = config.skyrl
    tokenizer = create_tokenizer(
        source, disable_fast_tokenizer=skyrl.trainer.disable_fast_tokenizer, revision=revision
    )
    template = get_custom_chat_template(skyrl.generator.chat_template)
    if template is None and model.chat_template:
        template = resolve_repo_path(model.chat_template).read_text()
    if template is not None:
        tokenizer.chat_template = template
    return tokenizer


async def _no_tokenization(_payload: dict[str, Any]) -> Never:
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
    rows: Sequence,
    deployment: ShellboxConfig,
    harnesses: Mapping[str, Harness],
) -> bool:
    context = deployment.context()
    for index in range(len(rows)):
        _, _, extras, _ = rows[index]
        spec = TaskRolloutSpec.from_artifact(extras[TASK_ROLLOUT_COLUMN])
        harness = harnesses.get(spec.harness)
        capabilities = MachineCapability.NONE if harness is None else harness.required_machine_capabilities
        if any(
            context.primary_backend(request) == Backend.DAYTONA
            for request in machine_requests(spec, required_capabilities=capabilities)
        ):
            return True
    return False


def _snapshot_credentials(config: DictConfig) -> Iterator[str]:
    if config.runtime.entrypoint == CHECKPOINT_EXPORT_ENTRYPOINT:
        return
    settings = OmegaConf.select(config, "skyrl.environment.task_sessions")
    sessions = {} if settings is None else OmegaConf.to_container(settings, resolve=True)
    assert isinstance(sessions, dict)
    sessions.get("task_spec", {}).pop("by_dataset", None)
    training, evaluation = shellbox_configs(sessions)
    generation = config.runtime.entrypoint == RL_ENTRYPOINTS[RLEntrypoint.GENERATE]
    training_key = None if generation else training.daytona_snapshot_credential()
    evaluation_key = evaluation.daytona_snapshot_credential()
    if training_key is None and evaluation_key is None:
        return

    skyrl = apply_task_local_values(
        config.skyrl,
        TaskLocalSkyRLValues(
            train_data=tuple(_source_uri(entry) for entry in config.inputs.train_data),
            validation_data=tuple(_source_uri(entry) for entry in config.inputs.validation_data),
            evaluation_data=tuple(
                (name, tuple(_source_uri(entry) for entry in sources))
                for name, sources in (config.inputs.get("evaluation_data") or {}).items()
            ),
        ),
    )
    profiles = resolve_evaluation_profiles(skyrl)
    sources = []
    if training_key and skyrl.data.train_data:
        sources.append((skyrl.data.train_data, training, training_key, False))
    if evaluation_key:
        if skyrl.data.val_data and (generation or needs_validation_data(skyrl, profile_count=len(profiles))):
            sources.append((skyrl.data.val_data, evaluation, evaluation_key, True))
        for profile in profiles.values():
            if profile.data_files:
                sources.append((profile.data_files, evaluation, evaluation_key, True))
    if not sources:
        return

    tokenizer = _policy_tokenizer(config)
    harnesses = _agent_harnesses(config, sessions)
    routed = set()
    for files, deployment, credential, is_eval in sources:
        if credential in routed:
            continue
        dataset = SourceTaskDataset(
            files,
            tokenizer,
            skyrl.trainer.max_prompt_length,
            environment_configs=sessions,
            num_workers=1,
            chat_template_kwargs=dict(skyrl.generator.chat_template_kwargs),
        )
        rows = (
            select_evaluation_dataset(dataset, skyrl.trainer.eval_num_prompts, skyrl.trainer.seed)
            if is_eval
            else dataset
        )
        if _uses_daytona_snapshots(rows, deployment, harnesses):
            routed.add(credential)
            yield credential


async def _purge_snapshot_accounts(credentials: Sequence[str], secrets: Mapping[str, str]) -> None:
    from shellbox.backends.daytona.snapshot import purge_stale_snapshots  # noqa: PLC0415 - optional SDK

    for name in credentials:
        async with DaytonaConnection(api_key=secrets[name]).client_factory()() as client:
            report = await purge_stale_snapshots(client)
        logger.info(
            "Daytona snapshot preflight (%s): deleted=%d referenced=%d kept=%d pending_removal=%d",
            name,
            len(report.deleted),
            len(report.referenced),
            report.fresh_count + len(report.skipped) + len(report.unclassified),
            len(report.remaining),
        )


def purge_launch_snapshots(config: DictConfig, secrets: Mapping[str, str]) -> None:
    """Purge once per distinct credential used by a primary Daytona snapshot route."""
    names = dict.fromkeys(_snapshot_credentials(config))
    by_key = {secrets[name]: name for name in names}
    if by_key:
        asyncio.run(_purge_snapshot_accounts(tuple(by_key.values()), secrets))
