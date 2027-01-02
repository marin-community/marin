"""Find and reclaim stale Daytona snapshots before submitting an RL job."""

import asyncio
from argparse import Namespace
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, Never

from loguru import logger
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
from skyrl_train.config.callbacks import has_explicit_callbacks
from skyrl_train.config.utils import generation_context_limit
from skyrl_train.dataset.tasks import SourceTaskDataset
from skyrl_train.evaluation_profiles import DEFAULT_EVALUATION_STEPS, needs_validation_data, resolve_evaluation_profiles
from skyrl_train.inference_engines.chat_template import get_custom_chat_template
from skyrl_train.tokenizer import create_tokenizer
from skyrl_train.utils.trainer_utils import select_evaluation_dataset

def _source_uri(entry: Mapping[str, Any]) -> str:
    source = data_source(entry)
    if not isinstance(source, DirectoryDataSource):
        raise ValueError(f"Daytona snapshot preflight requires task rows, got {source.kind}")
    return join_resource_path(source.uri, source.relative_path)


def _policy_tokenizer(config: DictConfig) -> PreTrainedTokenizerBase:
    model = config.inputs.model
    source = model.tokenizer_uri or model.uri
    revision = model.tokenizer_revision
    skyrl = config.skyrl
    if not model.tokenizer_uri and not is_cloud_uri(source):
        policy = skyrl.trainer.policy.model
        source = policy.tokenizer_path
        revision = policy.get("tokenizer_revision")
    if is_cloud_uri(source):
        if model.tokenizer_uri:
            staged = prepare_policy_tokenizer(
                Namespace(policy_tokenizer=source, policy_tokenizer_revision=revision),
                trust_remote_code=False,
            )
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

    tokenizer = create_tokenizer(
        source,
        disable_fast_tokenizer=skyrl.trainer.disable_fast_tokenizer,
        revision=revision,
        trust_remote_code=False,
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


def _has_primary_daytona_route(
    rows: Iterable[tuple[list[dict[str, Any]], str | None, Mapping[str, Any], str]],
    deployment: ShellboxConfig,
    harnesses: Mapping[str, Harness],
) -> bool:
    context = deployment.context()
    for _, _, extras, _ in rows:
        spec = TaskRolloutSpec.from_artifact(extras[TASK_ROLLOUT_COLUMN])
        harness = harnesses.get(spec.harness)
        capabilities = MachineCapability.NONE if harness is None else harness.required_machine_capabilities
        if any(
            context.primary_backend(request) == Backend.DAYTONA
            for request in machine_requests(spec, required_capabilities=capabilities)
        ):
            return True
    return False


def _runs_evaluation(config: DictConfig, *, probe_only: bool) -> bool:
    trainer = config.trainer
    if not has_explicit_callbacks(config):
        return trainer.get("eval_interval", DEFAULT_EVALUATION_STEPS) > 0
    for callback in trainer.callbacks:
        if callback.get("type") != "evaluation":
            continue
        # A final-only profile needs a positive training step. With a
        # zero-update probe, preflight cannot assume a resumed step exists.
        if not probe_only and any(
            (profile or {}).get("schedule") == "final"
            for profile in (callback.get("additional_evaluations") or {}).values()
        ):
            return True
        if callback.get("eval_steps", DEFAULT_EVALUATION_STEPS) > 0 and (
            not probe_only or callback.get("eval_on_train_end", True)
        ):
            return True
    return False


def _selected_rows(
    dataset: SourceTaskDataset, trainer: DictConfig, *, eval_subset: bool, probe_count: int
) -> Iterator[tuple[list[dict[str, Any]], str | None, Mapping[str, Any], str]]:
    if len(dataset) < probe_count:
        raise ValueError(
            f"mismatch probe requested {probe_count} validation prompts but only {len(dataset)} exist"
        )
    yield from (dataset[index] for index in range(probe_count))
    if eval_subset:
        selected = select_evaluation_dataset(dataset, trainer.eval_num_prompts, trainer.seed)
        yield from (selected[index] for index in range(len(selected)))
    elif not probe_count:
        yield from (dataset[index] for index in range(len(dataset)))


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
    probe = skyrl.trainer.get("mismatch_probe") or {}
    probing = not generation and probe.get("enabled", False)
    probe_only = probing and probe.get("updates") == 0
    probe_count = probe["prompts"]["count"] if probing and probe.get("reuse_probe") is None else 0
    ordinary_eval = generation or (
        needs_validation_data(skyrl, profile_count=len(profiles))
        and _runs_evaluation(skyrl, probe_only=probe_only)
    )
    sources = []
    if training_key and skyrl.data.train_data and not probe_only:
        sources.append((skyrl.data.train_data, training, training_key, False, 0))
    if evaluation_key and skyrl.data.val_data:
        if ordinary_eval or probe_count:
            sources.append((skyrl.data.val_data, evaluation, evaluation_key, ordinary_eval, probe_count))
        if ordinary_eval:
            for profile in profiles.values():
                if profile.data_files:
                    sources.append((profile.data_files, evaluation, evaluation_key, True, 0))
    if not sources:
        return

    tokenizer = _policy_tokenizer(config)
    harnesses = _agent_harnesses(config, sessions)
    routed = set()
    for files, deployment, credential, is_eval, prefix in sources:
        if credential in routed:
            continue
        dataset = SourceTaskDataset.from_config(skyrl, files, tokenizer, num_workers=1)
        rows = _selected_rows(dataset, skyrl.trainer, eval_subset=is_eval, probe_count=prefix)
        if _has_primary_daytona_route(rows, deployment, harnesses):
            routed.add(credential)
            yield credential


async def _purge_snapshot_accounts(credentials: Sequence[str], secrets: Mapping[str, str]) -> None:
    from shellbox.backends.daytona.snapshot import purge_stale_snapshots  # noqa: PLC0415 - optional SDK

    for name in credentials:
        async with DaytonaConnection(api_key=secrets[name]).client_factory()() as client:
            report = await purge_stale_snapshots(client)
        logger.info(
            "Daytona snapshot preflight ({}): deleted={} referenced={} kept={} pending_removal={}",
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
